"""The uploader's brain: what to show, and one job at a time that uploads or copies the footage.

The screen has no state of its own. It draws what ``view()`` says, so closing the window, or the whole
computer losing power, changes nothing: the job is written down and goes on where it stopped.

Files under ``<data>/uploader``:

- ``sent.json``    every file that arrived, by fingerprint, and how (uploaded, or copied to a drive)
- ``sent.log``     the same for files since the app started, a line each: a shift is thousands of files
- ``job.json``     the job that is running, if any
- ``pairs.json``   headsets that were seen working together, so a missing one can be named
- ``set-pairs.json``  who works with whom, as set with ``duetcal uploader-pairs``
- ``parts/``       the finished pieces of files that are partly uploaded
"""
from __future__ import annotations

import collections
import contextlib
import errno
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .cards import check_video, has_card
from .cloud import Blocked, Changed, Offline, SourceGone, Unreadable
from .fleet import Store, iso, known_pairs, utcnow, write_json
from .recordings import DRIVE_FOLDER, Finder, Group, Item, group, has_recordings, pairs_from_clips, volumes
from .site import StillCopying, _copy_checked, _same_disk

log = logging.getLogger(__name__)
SLOW_HOURS = 14.0                   # longer than this and it is not done before the next shift comes in
SPEED_GOOD_FOR_S = 600.0
RETRY_S = (3, 5, 10, 20, 30)


class Stopped(Exception):
    pass


class DriveGone(Exception):
    pass


def _load(path: Path, empty):
    """A file that was damaged is kept beside a fresh one. Losing ``sent.json`` only means sending again."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(d, type(empty)):
            return d
    except FileNotFoundError:
        return empty
    except (OSError, ValueError):
        pass
    with contextlib.suppress(OSError):
        os.replace(path, path.with_name(f"{path.stem}.damaged-{int(time.time())}.json"))
    log.warning("%s could not be read; starting a new one", path)
    return empty


class Sent(dict):
    """Everything that arrived, by fingerprint. A new line on disk for every file; the whole list only when the app starts."""
    def __init__(self, folder: Path, job: str | None):
        self.path, self.log = folder / "sent.json", folder / "sent.log"
        super().__init__(_load(self.path, {}))
        try:
            lines = self.log.read_text(encoding="utf-8").splitlines()
        except (OSError, ValueError):
            lines = []
        for line in lines:
            with contextlib.suppress(ValueError):           # the last line can be cut off by a power loss
                self.update(json.loads(line))
        if lines:
            for fp, e in self.items():                      # of a finished job only this is needed again
                if e.get("job") != job:
                    super().__setitem__(fp, {k: e[k] for k in ("serial", "day", "via") if k in e})
            self.save()

    def save(self) -> None:
        write_json(self.path, dict(self))
        self.log.unlink(missing_ok=True)

    def add(self, fp: str, entry: dict) -> None:
        with open(self.log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({fp: entry}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self[fp] = entry


class Job:
    def __init__(self, mode: str, serials: list[str], drive: str | None = None, id: str | None = None, paused: bool = False, solo: bool = False):
        self.mode, self.serials, self.drive = mode, list(serials), drive     # mode: "upload" or "copy"
        self.id = id or uuid.uuid4().hex[:12]
        self.phase = "running"      # running, offline, unplugged, drive_gone, problem, done
        self.why = {}               # what the phase is about: {"serial": ...} or {"code": ..., "detail": ...}
        self.paused, self.solo = paused, solo               # solo: count headsets on the screen, not pairs
        self.bad: dict[str, str] = {}           # fingerprint -> headset, of files the card would not give
        self.cancel, self.nudge = threading.Event(), threading.Event()
        self.owed: dict[str, list] = {}         # fingerprint -> [headset, bytes, name] of what was seen and has not arrived
        self.skipped: list[str] = []            # headsets the person gave up on after they were unplugged
        self.bytes: dict[str, float] = {}       # fingerprint -> bytes there so far, for the file on its way
        self.trail: collections.deque = collections.deque(maxlen=120)        # (when, bytes), for the time left

    def saved(self) -> dict:
        return {"id": self.id, "mode": self.mode, "serials": self.serials, "drive": self.drive, "paused": self.paused,
                "owed": self.owed, "skipped": self.skipped, "solo": self.solo, "bad": self.bad, "done": self.phase == "done"}


class Courier:
    def __init__(self, data: Path, cloud=None, finder=None, copier=_copy_checked, site: str = "site", slow_hours: float = SLOW_HOURS,
                 scan_every_s: float = 3.0, retry_s=RETRY_S, volumes=volumes, free=lambda p: shutil.disk_usage(p).free,
                 same_disk=_same_disk):
        self.data, self.dir = Path(data), Path(data) / "uploader"
        (self.dir / "parts").mkdir(parents=True, exist_ok=True)
        self.cloud, self.site, self.copier = cloud, site, copier            # cloud None: this laptop has no key yet
        self.finder = finder or Finder(self.data / "inbox")
        self.slow_hours, self.scan_every_s, self.retry_s = slow_hours, scan_every_s, retry_s
        self.volumes, self.free, self.same_disk = volumes, free, same_disk
        self.lock = threading.RLock()
        j = _load(self.dir / "job.json", {})
        self.sent = Sent(self.dir, j.get("id"))
        self.remembered = _load(self.dir / "pairs.json", [])
        self.set_pairs = [tuple(p) for p in _load(self.dir / "set-pairs.json", [])]
        self.items: list[Item] = []
        self.pairs: list[tuple[str, str]] = []
        self.scanned = threading.Event()
        self.rate, self.rate_at, self.net = None, 0.0, "unknown"            # net: unknown, ok, offline, blocked
        self.net_why = {}
        self.accepted: frozenset = frozenset()      # headsets the person said to go on without
        self.alone: frozenset = frozenset()         # headsets to send without their partner
        self.eager = False                          # Upload was pressed while the internet was still being measured
        self.wants_drive = False
        self.drives_before: set[str] = set()
        self.notice = ""
        self.job: Job | None = None
        self.stopping = threading.Event()
        self.probe_soon = threading.Event()
        if j.get("mode") in ("upload", "copy") and isinstance(j.get("serials"), list):
            self.job = Job(j["mode"], j["serials"], j.get("drive"), j.get("id"), bool(j.get("paused")), bool(j.get("solo")))
            self.job.bad = dict(j.get("bad") or {})
            self.job.owed, self.job.skipped = dict(j.get("owed") or {}), list(j.get("skipped") or [])
            self.finder.folders = [str(f) for f in j.get("folders") or []]
            if j.get("done"):
                self.job.phase = "done"

    # running ---------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._scan_forever, name="scan", daemon=True).start()
        threading.Thread(target=self._probe_forever, name="probe", daemon=True).start()
        if self.job and self.job.phase != "done":
            self._launch(self.job)

    def stop(self) -> None:
        self.stopping.set()
        if self.job:
            self.job.cancel.set()

    def _launch(self, job: Job) -> None:
        self.job = job
        self._save_job()
        threading.Thread(target=self._work, args=(job,), name=f"job-{job.mode}", daemon=True).start()

    def _save_job(self) -> None:
        write_json(self.dir / "job.json", {**self.job.saved(), "folders": self.finder.folders} if self.job else {})

    def _scan_forever(self) -> None:
        while not self.stopping.is_set():
            try:
                self.look()
            except Exception:
                log.exception("looking for recordings failed")
            self.stopping.wait(self.scan_every_s)

    def look(self) -> None:
        items = self.finder.scan()
        known = []
        try:
            known = sorted(known_pairs(Store(self.data)))
        except Exception as e:      # the dashboard's own files are none of the uploader's business: do without
            log.warning("the dashboard's pairs could not be read: %s", e)
        with self.lock:
            fresh = pairs_from_clips(items, [*known, *map(tuple, self.remembered)])
            pairs = list(dict.fromkeys([*fresh, *self.set_pairs, *(tuple(sorted(s.upper() for s in p)) for p in known), *map(tuple, self.remembered)]))
            keep = [list(p) for p in dict.fromkeys([*fresh, *map(tuple, self.remembered)])][:500]
            if keep != self.remembered:
                self.remembered = keep
                write_json(self.dir / "pairs.json", keep)
            self.items, self.pairs = items, pairs
            self.scanned.set()
            if self.wants_drive:
                self._spot_new_drive()

    def _probe_forever(self) -> None:
        while not self.stopping.is_set():
            self.probe_soon.wait(2.0)
            self.probe_soon.clear()
            try:
                self.probe()
            except Exception:
                log.exception("the speed check failed")
            if self.net in ("offline", "blocked"):
                self.probe_soon.wait(10.0)

    def probe(self) -> None:
        """Measure the internet, when there is something to upload and nothing is running."""
        with self.lock:
            busy = self.job is not None or not self.cloud or not self.left()
            if busy or (self.net == "ok" and time.monotonic() - self.rate_at < SPEED_GOOD_FOR_S):
                return
        try:
            rate, net, why = self.cloud.speed(), "ok", {}
        except Offline:
            rate, net, why = None, "offline", {}
        except Blocked as e:
            log.error("the store refused this laptop: %s", e)
            rate, net, why = None, "blocked", {"code": e.code, "detail": e.detail}
        with self.lock:
            self.rate, self.net, self.net_why, self.rate_at = rate, net, why, time.monotonic()
            eager, self.eager = self.eager, False
            if eager and self._screen_ready() == "found":
                self.do_upload()

    def forget_drive_copies(self) -> int:
        """A drive got lost: what was on it counts as not sent, so it can be uploaded or copied again."""
        lost = [fp for fp, e in self.sent.items() if e.get("via") == "copy"]
        for fp in lost:
            del self.sent[fp]
        self.sent.save()
        return len(lost)

    # what there is ---------------------------------------------------
    def left(self, serials=None) -> list[Item]:
        return [i for i in self.items if i.fp not in self.sent and (serials is None or i.serial in serials)]

    def _went(self) -> set[tuple[str, str]]:
        return {(e["serial"], e["day"]) for e in self.sent.values()}

    def groups(self) -> list[Group]:
        return group(self.left(), self.pairs, self._went())

    @staticmethod
    def _solo(groups: list[Group], serials) -> bool:
        return any(g.solo and g.serials[0] in serials for g in groups)

    def _chosen(self, groups: list[Group]) -> list[str]:
        return [s for g in groups if g.missing is None or set(g.serials) <= self.alone for s in g.serials]

    # what the person does --------------------------------------------
    def act(self, what: str, **kw) -> None:
        with self.lock:
            getattr(self, "do_" + what)(**kw)

    def do_upload(self) -> None:
        groups = self.groups()
        serials = self._chosen(groups)
        if self.job or not serials:
            return
        if not self.cloud:
            raise ValueError("this laptop is not set up to upload yet")
        self.wants_drive, self.notice = False, ""
        self._launch(Job("upload", serials, solo=self._solo(groups, serials)))

    def do_without_missing(self) -> None:
        """Go on with the whole pairs. The headset whose partner is missing stays here."""
        self.accepted = frozenset(s for g in self.groups() if g.missing is not None for s in g.serials)
        self._upload_if_fast()

    def do_with_alone(self) -> None:
        self.alone = frozenset(s for g in self.groups() if g.missing is not None for s in g.serials)
        self._upload_if_fast()

    def _upload_if_fast(self) -> None:
        ready = self._screen_ready()
        self.eager = ready == "checking"
        if ready == "found":
            self.do_upload()

    def do_copy(self) -> None:
        """Go to "Plug in a drive". An upload that is under way stops; what already arrived stays uploaded."""
        if self.job and self.job.phase == "done":
            return
        if self.job:
            self.alone = self.alone | {s for g in self.groups() if g.missing is not None for s in g.serials if s in self.job.serials}
            self._drop_job()
        self.wants_drive, self.notice = True, ""
        self.drives_before = {str(v) for v in self.volumes()}

    def do_back(self) -> None:
        self.wants_drive, self.notice = False, ""

    def do_drive(self, path: str) -> None:
        if self.job or not self.wants_drive:
            return
        groups = self.groups()
        serials = self._chosen(groups) or [s for g in groups for s in g.serials]
        need, path = sum(i.size for i in self.left(serials)), Path(path)
        try:
            free = self.free(path)
            same = any(self.same_disk(s, path) for s, _ in self.finder.sources() if s.exists())
        except OSError:
            self.notice = "That drive cannot be opened. Try another one."
            return
        if same:
            self.notice = "The recordings are already on that disk. Plug in a different drive."
        elif free < need + (1 << 30):
            self.notice = f"That drive has only {free / 1e9:.0f} GB free. Plug in a bigger one."
        else:
            self.wants_drive, self.notice = False, ""
            self._launch(Job("copy", serials, str(path), solo=self._solo(groups, serials)))

    def _spot_new_drive(self) -> None:
        now = {str(v) for v in self.volumes()}
        new, self.drives_before = sorted(now - self.drives_before), self.drives_before & now
        for d in new:
            self.drives_before.add(d)
            if has_card(Path(d)) or any(i.path.startswith(d) for i in self.items):
                continue                                    # a headset's card, not a drive
            self.do_drive(d)
            if self.job:
                return

    def do_pause(self) -> None:
        if self.job and self.job.phase != "done":
            self.job.paused = not self.job.paused
            self.job.trail.clear()
            self._save_job()

    def do_retry(self) -> None:
        self.probe_soon.set()
        if self.job:
            self.job.nudge.set()

    def do_skip_unplugged(self) -> None:
        """Finish without what is on a headset that is not coming back. It stays on that headset."""
        if self.job and self.job.phase == "unplugged":
            here = {i.fp for i in self.items}
            lost = {fp for fp in self.job.owed if fp not in here and fp not in self.sent}
            self.job.skipped = sorted({*self.job.skipped, *(self.job.owed[fp][0] for fp in lost)})
            self.job.owed = {fp: o for fp, o in self.job.owed.items() if fp not in lost}
            self._save_job()
            self.job.nudge.set()

    def do_done(self) -> None:
        if self.job and self.job.phase == "done":
            self._drop_job()
            self.finder.folders, self.accepted, self.alone, self.notice = [], frozenset(), frozenset(), ""

    def do_folder(self, path: str) -> None:
        if not self._look_in(path):
            self.notice = "There are no headset recordings in that folder."
            return
        self.notice = ""
        if path not in self.finder.folders:
            self.finder.folders.append(path)

    def _look_in(self, path: str):
        return has_recordings(Path(path))

    def _drop_job(self) -> None:
        self.job.cancel.set()
        self.job = None
        self._save_job()

    # the job ---------------------------------------------------------
    def _gate(self, job: Job) -> None:
        while job.paused and not job.cancel.is_set():
            time.sleep(0.2)
        if job.cancel.is_set():
            raise Stopped

    def _wait(self, job: Job, seconds: float) -> None:
        job.nudge.wait(seconds)
        job.nudge.clear()
        self._gate(job)

    def _phase(self, job: Job, phase: str, **why) -> None:
        with self.lock:
            if phase != job.phase:
                job.trail.clear()
            job.phase, job.why = phase, why

    def _work(self, job: Job) -> None:
        with keep_awake():
            tries = 0
            while True:
                moved = len(self.sent), sum(job.bytes.values())
                try:
                    self._gate(job)
                    if self._pass(job):
                        with self.lock:
                            self._gate(job)
                            job.phase, job.why = "done", {}
                            self._save_job()
                        return
                    tries = 0
                    continue
                except Stopped:
                    return
                except (Changed, StillCopying):             # the next look sees the file as it is now
                    pause = 1.0
                except Offline as e:
                    log.info("no connection: %s", e)
                    if (len(self.sent), sum(job.bytes.values())) > moved:
                        tries = 0
                    self._phase(job, "offline")
                    pause = self.retry_s[min(tries, len(self.retry_s) - 1)]
                except SourceGone as e:
                    self._phase(job, "unplugged", serial=str(e))
                    pause = 2.0
                except DriveGone:
                    self._phase(job, "drive_gone")
                    pause = 2.0
                except Blocked as e:
                    log.error("the job cannot go on (%s): %s", e.code, e.detail)
                    self._phase(job, "problem", code=e.code, detail=e.detail)
                    pause = 30.0
                except Exception as e:                      # say so on the screen; never look busy while nothing moves
                    log.exception("the job failed")
                    self._phase(job, "problem", code="bug", detail=f"{type(e).__name__}: {e}")
                    pause = 30.0
                tries += 1
                try:
                    self._wait(job, pause)
                except Stopped:
                    return

    def _pass(self, job: Job) -> bool:
        """Send everything that is ready now. True when nothing of these headsets is left."""
        self.scanned.wait()
        with self.lock:
            left = [i for i in self.left(job.serials) if i.fp not in job.bad]
            order = {s: n for n, s in enumerate(job.serials)}
            rows = [g for g in group(left, self.pairs) if g.items]
        if job.mode == "upload" and not self.cloud:
            raise Blocked("setup")
        ready = [i for i in left if i.ready]
        self._note_owed(job, ready)
        trouble = None
        for g in sorted(rows, key=lambda g: min(order[s] for s in g.serials)):
            lanes = [[i for i in ready if i.serial == s] for s in g.serials]
            if job.mode == "upload":                        # two files at a time: one-minute files are too small to fill the line
                lanes = [l[k::2] for l in lanes for k in (0, 1)]
            try:
                self._side_by_side(job, [l for l in lanes if l])
            except (SourceGone, Changed, StillCopying) as e:        # one headset's trouble does not hold up the other pairs
                trouble = trouble or e
        if trouble:
            raise trouble
        with self.lock:
            here = {i.fp for i in self.items}
            gone = [o[0] for fp, o in job.owed.items() if fp not in here and fp not in self.sent and fp not in job.bad]
        if gone:
            raise SourceGone(gone[0])
        if not left:
            self._write_manifest(job)
            return True
        if not ready:                                       # still coming off the headset
            self._phase(job, "running")
            self._wait(job, 1.0)
        return False

    def _note_owed(self, job: Job, ready: list[Item]) -> None:
        """A headset that is unplugged half way must not look finished, so what it still owes is written down."""
        with self.lock:
            owed = {fp: o for fp, o in job.owed.items() if fp not in self.sent}
            owed.update({i.fp: [i.serial, i.size, i.name] for i in ready})
            if owed != job.owed:
                job.owed = owed
                self._save_job()

    def _side_by_side(self, job: Job, lanes: list[list[Item]]) -> None:
        """Both headsets of a pair at the same time."""
        errors, halt = [], threading.Event()

        def lane(items: list[Item]):
            try:
                for i in items:
                    if halt.is_set():
                        return
                    self._send_one(job, i, halt)
            except Exception as e:
                errors.append(e)
                halt.set()

        threads = [threading.Thread(target=lane, args=(l,), daemon=True) for l in lanes]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:                                          # Stopped may only be the other lane being called off
            raise next((e for e in errors if not isinstance(e, Stopped)), errors[0])

    def _send_one(self, job: Job, item: Item, halt: threading.Event) -> None:
        def gate():
            self._gate(job)
            if halt.is_set():
                raise Stopped

        def there(n):
            with self.lock:
                if n > job.bytes.get(item.fp, 0) and job.phase in ("offline", "unplugged", "drive_gone", "problem"):
                    job.phase, job.why = "running", {}
                    job.trail.clear()
                job.bytes[item.fp] = n

        try:
            self._deliver(job, item, there, gate)
        except (Changed, StillCopying):                     # that file is no more; the next look finds what took its place
            with self.lock:
                job.owed.pop(item.fp, None)
                job.bytes.pop(item.fp, None)
            raise
        except Unreadable as e:                             # the rest of the card may be fine
            log.error("%s of %s cannot be read: %s", item.name, item.serial, e)
            with self.lock:
                job.bad[item.fp] = item.serial
                job.owed.pop(item.fp, None)
                job.bytes.pop(item.fp, None)
                self._save_job()

    def _deliver(self, job: Job, item: Item, there, gate) -> None:
        key = f"{self.site}/{item.day}/{item.serial}/{item.name}"
        check = {}
        if item.frames:
            check = {"check": self._check(item, gate)}
            if check["check"] not in ("ok", "no checksums"):
                log.error("%s of %s: %s", item.name, item.serial, check["check"])
        if job.mode == "upload":
            entry = self.cloud.send(item, key, self.dir / "parts" / f"{item.fp}.json", there, gate)
        else:
            entry = self._copy_one(job, item, key, there, gate)
        with self.lock:
            there(item.size)
            self.sent.add(item.fp, {"name": item.name, "serial": item.serial, "kind": item.kind, "bytes": item.size, "day": item.day,
                                  "whole": item.whole, "via": job.mode, "job": job.id, "at": time.time(), "utc": iso(utcnow()), **check, **entry})
            job.bytes.pop(item.fp, None)
            if job.phase != "running":
                job.phase, job.why = "running", {}

    def _check(self, item: Item, gate) -> str:
        """A damaged video is sent all the same: the good part of it is still worth having."""
        try:
            return check_video(item.path, item.frames, gate)
        except OSError as e:
            if not os.path.exists(item.path):
                raise SourceGone(item.serial) from e
            return "could not be read"                      # sending it finds out whether it is the video or only its list

    def _copy_one(self, job: Job, item: Item, key: str, there, gate) -> dict:
        from .footage import sha256
        root, src = Path(job.drive), Path(item.path)
        done = 0

        def tick(n):
            nonlocal done
            gate()
            done += n
            there(min(done / 2, item.size))                 # half for writing, half for reading it back

        try:
            dst = root / DRIVE_FOLDER / key
            if not root.exists():
                raise DriveGone
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                digest = sha256(dst)
                if digest == sha256(src):
                    return {"key": key, "sha256": digest, "drive": job.drive}
                dst = dst.parent / item.fp / dst.name       # another file with this name: both are kept
                dst.parent.mkdir(exist_ok=True)
            digest = self.copier(src, dst, tick)
            return {"key": dst.relative_to(root / DRIVE_FOLDER).as_posix(), "sha256": digest, "drive": job.drive}
        except Stopped:
            dst.with_name(dst.name + ".part").unlink(missing_ok=True)
            raise
        except OSError as e:
            if not root.exists():
                raise DriveGone from e
            if not src.exists():
                raise SourceGone(item.serial) from e
            if not _readable(src):
                dst.with_name(dst.name + ".part").unlink(missing_ok=True)
                raise Unreadable(str(e)) from e
            if e.errno == errno.ENOSPC:
                raise Blocked("full", str(e)) from e
            if item.size >= 1 << 32 and e.errno in (errno.EFBIG, errno.EINVAL):     # a drive in the old FAT32 format
                raise Blocked("fat32", str(e)) from e
            raise Blocked("drive", str(e)) from e

    def _write_manifest(self, job: Job) -> None:
        """One list per job of what was sent, with the checksums, beside the footage."""
        with self.lock:
            files = [{"fingerprint": fp, **{k: v for k, v in e.items() if k not in ("job", "drive", "at")}}
                     for fp, e in self.sent.items() if e.get("job") == job.id]
            rows = {tuple(p) for p in self.pairs if set(p) <= set(job.serials)}
        if not files:
            return
        d = {"site": self.site, "job": job.id, "finished_utc": iso(utcnow()), "headsets": job.serials, "known_pairs": sorted(rows), "unreadable": len(job.bad), "files": files}
        name = f"{self.site}/_lists/{utcnow():%Y-%m-%d}-{job.id}.json"
        if job.mode == "upload":
            self.cloud.put_json(name, d)
        else:
            try:
                write_json(Path(job.drive) / DRIVE_FOLDER / name, d)
            except OSError as e:
                raise (Blocked("drive", str(e)) if Path(job.drive).exists() else DriveGone()) from e

    # the screen ------------------------------------------------------
    def _screen_ready(self) -> str:
        """Which screen, once it is settled what to send."""
        if not self.cloud:
            return "setup"
        if self.net == "blocked":
            return "problem"
        if self.net == "offline":
            return "nointernet"
        if self.net == "unknown":
            return "checking"
        need = sum(i.size for i in self.left(self._chosen(self.groups())))
        return "slow" if need / max(self.rate, 1) > self.slow_hours * 3600 else "found"

    def view(self) -> dict:
        with self.lock:
            job, groups = self.job, self.groups()
            v = {"notice": self.notice, "mode": job.mode if job else "upload", "paused": bool(job and job.paused), "slow": False,
                 "why": job.why if job else self.net_why}
            if job:
                return {**v, "screen": {"running": "sending", "drive_gone": "drivegone"}.get(job.phase, job.phase), **self._job_view(job)}
            whole = [g for g in groups if g.missing is None or set(g.serials) <= self.alone]
            waiting = [g for g in groups if g not in whole]
            size = sum(i.size for i in self.left(self._chosen(groups))) or sum(i.size for i in self.left())
            solo = any(g.solo for g in whole)
            v.update(rows=[self._row(g) for g in groups], solo=solo, ready=sum(len(g.serials) for g in whole) if solo else len(whole), bytes=size,
                     seconds=size / self.rate if self.rate else None)
            if self.wants_drive:
                return {**v, "screen": "drive"}
            if not groups:
                return {**v, "screen": "empty" if self.scanned.is_set() else "looking"}
            if waiting and not (whole and set(s for g in waiting for s in g.serials) <= self.accepted):
                return {**v, "screen": "missing", "waiting": len(waiting), "here": waiting[0].serials[0], "missing": waiting[0].missing, "then": self._screen_ready()}
            return {**v, "screen": self._screen_ready()}

    def _row(self, g: Group) -> dict:
        secs = [sum(i.seconds or 0 for i in g.items if i.serial == s) for s in g.serials]
        return {"serials": g.serials, "missing": None if set(g.serials) <= self.alone else g.missing, "fill": [0.0] * len(g.serials),
                "status": "arriving" if any(not i.ready for i in g.items) else "ready", "seconds": max(secs), "bytes": sum(i.size for i in g.items)}

    def _job_view(self, job: Job) -> dict:
        mine, total = {s: 0.0 for s in job.serials}, {s: 0.0 for s in job.serials}
        for e in self.sent.values():
            if e.get("job") == job.id and e["serial"] in mine:
                mine[e["serial"]] += e["bytes"]
                total[e["serial"]] += e["bytes"]
        still = {fp: (o[0], o[1]) for fp, o in job.owed.items()}                    # also what is on an unplugged headset
        still.update({i.fp: (i.serial, i.size) for i in self.left(job.serials) if i.fp not in job.bad})
        for fp, (serial, size) in still.items():
            if fp not in self.sent and serial in mine:
                mine[serial] += min(job.bytes.get(fp, 0), size)
                total[serial] += size
        have, need = sum(mine.values()), sum(total.values())
        done = job.phase == "done"
        rows, seen = [], set()
        for a, b in self.pairs:
            if a in mine and b in mine and not {a, b} & seen:
                rows.append([a, b])
                seen |= {a, b}
        rows += [[s] for s in job.serials if s not in seen]
        rows.sort(key=lambda r: job.serials.index(r[0]))
        out, busy = [], False
        for r in rows:
            fill = [1.0 if done else mine[s] / total[s] if total[s] else 0.0 for s in r]
            finished = done or all(f >= 1 for f in fill)
            out.append({"serials": r, "missing": None, "fill": fill, "status": "sent" if finished else "next" if busy else "now"})
            busy = busy or not finished
        for g in self.groups():             # a headset that stays behind
            if g.missing is not None and not set(g.serials) & set(job.serials):
                out.append(self._row(g))
        now = time.monotonic()
        if job.phase == "running" and not job.paused and (not job.trail or now - job.trail[-1][0] >= 1):
            job.trail.append((now, have))
        fixed = getattr(self.cloud, "fixed_rate" if job.mode == "upload" else "copy_rate", None)      # the demo's
        rate = fixed or (self.rate if job.mode == "upload" else None)
        if not fixed and len(job.trail) > 15:
            (t0, b0), (t1, b1) = job.trail[0], job.trail[-1]
            rate = (b1 - b0) / (t1 - t0) if b1 > b0 else None
        seconds = (need - have) / rate if rate else None
        return {"rows": out, "solo": job.solo, "ready": len(job.serials) if job.solo else len(rows), "percent": 100 if done else min(int(100 * have / need), 99) if need else 0, "seconds": seconds, "skipped": job.skipped,
                "damaged": sorted({*job.bad.values(), *(e["serial"] for e in self.sent.values() if e.get("job") == job.id and e.get("check", "ok") not in ("ok", "no checksums"))}),
                "slow": job.mode == "upload" and bool(seconds and seconds > self.slow_hours * 3600), "bytes": need}


def _readable(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            while fh.read(1 << 20):
                pass
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- keep the laptop awake
@contextlib.contextmanager
def keep_awake():
    """Hold off sleep while a job runs. A closed lid still sends most laptops to sleep."""
    helper = None
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    else:
        cmd = ["caffeinate", "-ims", "-w", str(os.getpid())] if sys.platform == "darwin" else \
              ["systemd-inhibit", "--what=sleep:idle", "--who=Duet", "--why=Uploading footage", "sleep", "infinity"]
        with contextlib.suppress(OSError):
            helper = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        elif helper:
            helper.terminate()
            helper.wait()
