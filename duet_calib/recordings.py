"""What is there to upload: the headset files on this computer, and which two headsets belong together.

Files are looked for on the headsets' memory cards (``cards.py``), in the dashboard's inbox, and in folders the
person picked. Nothing is ever changed or deleted here.

A file is known by its content, not by where it is: the same clip found on a card and in the inbox is one
clip, and a clip whose name was used again next month is a new one.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import os
import re
import string
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .cards import NO_NAME, ROOT as CARD_ROOT, CardReader, sessions
from .fleet import KIND_ORDER, PAIR_KINDS, VIDEO_EXT, _clip_time, _sidecar_for, _split_pairs, read_sidecar_anchor

FILE_RE = re.compile(
    r"^(?P<serial>[A-Za-z0-9][A-Za-z0-9-]*)_(?P<kind>calib|check|sync|pose|work)(?:_(?P<tag>[A-Za-z0-9-]+?))??(?:_(?P<cam>L|R|SBS))?"
    r"\.(?P<ext>mp4|mov|mkv|avi|ts\.csv|imu\.csv)$", re.IGNORECASE)
SERIAL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*\Z")
DRIVE_FOLDER = "duet-footage"      # what a copy goes into. A disk that holds it is a delivery drive, not a headset
SETTLE_S = 5.0                     # a file has to stay the same for this long before it counts as all there
CUT_SHORT_AFTER_S = 600.0          # a video that never got its ending (a flat battery) is sent as it is after this
CARD_DEPTH = 3                     # folders deep to look on a memory card (DCIM/100DUET/...)


@dataclass(frozen=True)
class Item:
    path: str
    name: str
    serial: str
    kind: str
    size: int
    mtime_ns: int
    day: str                       # recording date, YYYY-MM-DD
    fp: str                        # what the file is known by, see ``fingerprint``
    ready: bool = True             # False: still being copied from the headset
    whole: bool = True             # False: the video has no ending (cut by a power loss)
    seconds: float | None = None   # length, for the left camera of work footage
    card: bool = False             # from a headset's memory card, where the name includes the recording's folder
    frames: str | None = None      # the list with this video's checksums


@dataclass
class Group:
    """One row on the screen: a pair, or one headset whose partner is not here."""
    serials: list[str]             # one or two headsets that are here
    missing: str | None = None     # the partner's name, "" when nobody knows who it is, None when nothing is missing
    items: list[Item] = field(default_factory=list)
    solo: bool = False             # from a card, and nobody has said who it works with: it goes by itself


def fingerprint(path: Path, size: int) -> str:
    """Name, size, and the first and last 64 KB. The end of an mp4 is its index, which lists every frame's size."""
    h = hashlib.sha256(f"{path.name}\0{size}\0".encode())
    with open(path, "rb") as fh:
        h.update(fh.read(65536))
        if size > 65536:
            fh.seek(max(size - 65536, 65536))
            h.update(fh.read(65536))
    return h.hexdigest()[:20]


def clip_seconds(ts_path: Path) -> float | None:
    """Length of a clip from the first and last lines of its timestamp file."""
    a = read_sidecar_anchor(ts_path)
    if not a:
        return None
    try:
        with open(ts_path, "rb") as fh:
            fh.seek(max(os.path.getsize(ts_path) - 200, 0))
            last = fh.read().decode("utf-8", "replace").strip().splitlines()[-1].split(",")
        with open(ts_path, encoding="utf-8", errors="replace") as fh:
            cols = next((l for l in fh if l.strip() and not l.startswith("#")), "").lower().strip().split(",")
        if "t_host_ns" not in cols:
            return None
        s = (int(last[cols.index("t_host_ns")]) - a[1]) / 1e9
        return s if 0 < s < 48 * 3600 else None
    except (OSError, ValueError, IndexError):
        return None


# ---------------------------------------------------------------- disks
def _is_system(root: Path) -> bool:
    try:
        return os.stat(root).st_dev == os.stat(Path.home()).st_dev
    except OSError:
        return True


def volumes() -> list[Path]:
    """Every disk that is plugged in, apart from the one the computer runs from."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetErrorMode(1)                                   # no "insert a disk" box for an empty card reader
        bits, system = k.GetLogicalDrives(), os.environ.get("SystemDrive", "C:").upper()
        found = [f"{c}:\\" for i, c in enumerate(string.ascii_uppercase) if bits >> i & 1 and f"{c}:" != system]
        # 2 is removable and 3 is fixed: big USB drives say "fixed"
        return [Path(d) for d in found if k.GetDriveTypeW(d) in (2, 3) and os.path.isdir(d)]
    if sys.platform == "darwin":
        spots = list(Path("/Volumes").glob("*"))
    else:
        spots = [p for g in ("media/*", "media/*/*", "run/media/*/*", "mnt/*") for p in Path("/").glob(g)]
    out = []
    for p in spots:
        try:
            if os.path.ismount(p) and not _is_system(p):
                out.append(p)
        except OSError:
            pass
    return sorted(out)


def _walk(root: Path, depth: int):
    try:
        with os.scandir(root) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError:
        return
    for e in entries:
        if e.name.startswith((".", "$")) or e.name in (DRIVE_FOLDER, "System Volume Information") or e.name.lower() == CARD_ROOT:
            continue
        try:
            if e.is_dir(follow_symlinks=False):
                if depth > 0:
                    yield from _walk(Path(e.path), depth - 1)
            elif FILE_RE.match(e.name):
                yield Path(e.path), e.stat()
        except OSError:
            continue


def has_recordings(folder: Path) -> bool:
    return bool(sessions(folder)) or any(True for _ in _walk(folder, CARD_DEPTH))


# ---------------------------------------------------------------- looking
class Finder:
    def __init__(self, inbox: Path, settle_s: float = SETTLE_S, volumes=volumes):
        self.inbox, self.settle_s, self.volumes = Path(inbox), settle_s, volumes
        self.folders: list[str] = []                        # picked by hand
        self.cards = CardReader(settle_s)
        self._seen: dict[str, tuple[tuple, float]] = {}     # path -> (size and date, since when)
        self._known: dict[str, tuple[tuple, Item]] = {}     # path -> (size and date, finished answer)

    def sources(self) -> list[tuple[Path, int]]:
        cards = []
        for v in self.volumes():
            try:
                if not (v / DRIVE_FOLDER).exists():
                    cards.append((v, CARD_DEPTH))
            except OSError:
                pass
        return [(self.inbox, 0), *cards, *((Path(f), CARD_DEPTH) for f in self.folders)]

    def scan(self) -> list[Item]:
        now, out, present = time.monotonic(), {}, set()
        sources = self.sources()
        for item in self.cards.scan(r for r, _ in sources[1:]):         # all but the inbox
            if item.fp not in out:
                out[item.fp] = item
        for root, depth in sources:
            for path, st in _walk(root, depth):
                key, sig = str(path), (st.st_size, st.st_mtime_ns)
                if key in present:
                    continue
                present.add(key)
                if self._seen.get(key, (None,))[0] != sig:
                    self._seen[key] = (sig, now)
                item = self._item(path, sig, now - self._seen[key][1])
                if item and (item.fp not in out or (item.ready and not out[item.fp].ready)):
                    out[item.fp] = item
        for gone in self._seen.keys() - present:
            del self._seen[gone]
            self._known.pop(gone, None)
        return sorted(out.values(), key=lambda i: (i.serial, KIND_ORDER[i.kind], i.name))

    def _item(self, path: Path, sig: tuple, still_for: float) -> Item | None:
        hit = self._known.get(str(path))
        if hit and hit[0] == sig:
            return hit[1]
        from .footage import video_finished
        m = FILE_RE.match(path.name)
        video = path.suffix.lower() in VIDEO_EXT
        settled = still_for >= self.settle_s
        try:
            whole = not video or (settled and video_finished(path))
            ready = settled and sig[0] > 0 and (whole or still_for >= CUT_SHORT_AFTER_S)
            # a file that is still growing changes its fingerprint every time, so it goes by its name until it is still
            fp = fingerprint(path, sig[0]) if ready else f"arriving:{path.name}"
            base = path.name[: -len(m["ext"]) - 1]
            ts = path if m["ext"].lower() == "ts.csv" else path.with_name(base + ".ts.csv")
            if m["ext"].lower() == "imu.csv":
                ts = next((t for c in ("L", "R", "SBS") if (t := path.with_name(f"{base}_{c}.ts.csv")).exists()), ts)
            anchor = read_sidecar_anchor(ts)
            seconds = clip_seconds(ts) if video and m["kind"].lower() == "work" and (m["cam"] or "").upper() in ("L", "SBS") else None
        except OSError:                                     # unplugged this very moment
            return None
        try:
            t = _dt.datetime.fromtimestamp(anchor[0] / 1e9 if anchor else sig[1] / 1e9, _dt.timezone.utc)
        except (OverflowError, OSError, ValueError):
            t = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
        item = Item(str(path), path.name, m["serial"].upper(), m["kind"].lower(), sig[0], sig[1], f"{t:%Y-%m-%d}", fp, ready, whole, seconds)
        if ready:
            self._known[str(path)] = (sig, item)
        return item


# ---------------------------------------------------------------- who belongs with whom
def pairs_from_clips(items: list[Item], known=()) -> list[tuple[str, str]]:
    """Pairs that this footage itself shows, newest first: two headsets whose sync or pose clips share a tag."""
    known = {frozenset(s.upper() for s in p) for p in known}
    groups: dict[tuple, dict[str, dict[str, Path]]] = {}
    for i in items:
        m = None if i.card else FILE_RE.match(i.name)
        if not m or i.kind not in PAIR_KINDS or not m["cam"] or "." + m["ext"].lower() not in VIDEO_EXT:
            continue
        ts = _sidecar_for(Path(i.path))
        for day in (i.day, ""):                             # "": two clocks on either side of midnight. It counts for less
            files = groups.setdefault((day == "", i.kind, day, (m["tag"] or "").lower()), {}).setdefault(i.serial, {})
            files[m["cam"].upper()] = Path(i.path)
            if ts:
                files[m["cam"].upper() + "_ts"] = ts
    found: dict[tuple[str, str], tuple] = {}
    for (loose, *_), by_serial in sorted(groups.items(), key=lambda g: g[0]):
        try:
            split = _split_pairs(by_serial, known)
            when = max(_clip_time(f)[0] for f in by_serial.values())
        except OSError:
            continue
        for g in split:
            if len(g) == 2:
                p = (min(g), max(g))
                found[p] = max(found.get(p, (False, 0)), (not loose, when))
    return sorted(found, key=lambda p: found[p], reverse=True)


def group(items: list[Item], pairs=(), here=()) -> list[Group]:
    """Rows for the screen. ``pairs`` is who belongs with whom, surest first; ``here`` is what already went, as
    (headset, day): a partner that comes later the same day is not alone."""
    by_serial: dict[str, list[Item]] = {}
    for i in items:
        by_serial.setdefault(i.serial, []).append(i)
    left, out = set(by_serial), []
    for a, b in pairs:                                      # both here
        if a in left and b in left:
            out.append(Group([a, b], None, by_serial[a] + by_serial[b]))
            left -= {a, b}
    for s in sorted(left):
        partner = next((b if a == s else a for a, b in pairs if s in (a, b)), "")
        if s == NO_NAME or (not partner and all(i.card for i in by_serial[s])):      # nothing on a card says who it worked with
            out.append(Group([s], None, by_serial[s], solo=True))
            continue
        days = {i.day for i in by_serial[s]}
        out.append(Group([s], None if partner and all((partner, d) in here for d in days) else partner, by_serial[s]))
    return sorted(out, key=lambda g: (g.missing is not None, g.serials))
