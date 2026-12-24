"""Fleet bookkeeping for the dashboard: inbox sessions, the report store, and
the rules that decide whether a headset's recordings are purchasable.

Nothing here touches OpenCV, so it is fast and easy to test.

Inbox file names
----------------
The dock uploads every clip into one inbox folder. A file name says which
headset it came from, what the clip is for, and which camera::

    <SERIAL>_<kind>[_<tag>]_<cam>.<ext>      plus  <same name>.ts.csv

    HB-0042_calib_L.mp4            HB-0042_calib_L.ts.csv
    HB-0042_check_d2start_R.mp4    HB-0042_check_d2start_R.ts.csv
    HB-0041_sync_d2start_L.mp4     (sync needs the left camera only)
    HB-0041_pose_d2start_L.mp4     HB-0041_pose_d2start_R.mp4
    HB-0041_work_d2am-01_L.mp4     HB-0041_work_d2am-01_R.mp4   (+ HB-0041_work_d2am-01.imu.csv)

``kind`` is calib, check, sync, pose or work. ``work`` is the footage itself,
one session per recorded part (the headset starts a new file every 30 minutes);
see ``footage.py``. ``cam`` is L, R or SBS (one
side-by-side video). ``tag`` is free text without underscores; two headsets
whose sync (or pose) clips share a tag are treated as one pair session.
(This ``tag`` is a label in the file name. The AprilTag on a headband is
always called a "headband tag" here.)

Purchasability
--------------
Every passing check or calibration is a point in time where the headset is
known to be good. The span between two consecutive points is a *window*:

- certified:  good at the start, a passing check at the end, same calibration
- affected:   the end check failed (or the start was already bad); the
              headset may have moved at any time inside, so the whole window
              is suspect
- unverified: good at the start, but the headset was recalibrated before
              anyone checked it again, so nobody knows if it held
- open:       good at the start and no end check yet (recording now)
- uncalibrated: no passing calibration yet
"""
from __future__ import annotations

import collections
import datetime as _dt
import hashlib
import itertools
import json
import logging
import math
import os
import re
import time
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .sidecar import sidecar_anchor
from .tagplan import DEFAULT_TAG_MM, HEADBAND_IDS, assign_tags

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi"}
NAME_RE = re.compile(
    r"^(?P<serial>[A-Za-z0-9][A-Za-z0-9-]*)_(?P<kind>calib|check|sync|pose|work)(?:_(?P<tag>[A-Za-z0-9-]+))?_(?P<cam>L|R|SBS)$",
    re.IGNORECASE,
)
SERIAL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*\Z")   # \Z, not $: "$" also matches before a trailing newline
# Every inbox-session state the backend can emit -> (pill tone, icon, label).
# "done" is shown from the result (Pass/Fail). The dashboard renders from this
# table (sent in /api/state), so a new state is added here, once.
SESSION_STATES = {
    "new": ("neutral", "dot", "Not processed"),
    "incomplete": ("neutral", "up", "Uploading"),
    "queued": ("neutral", "clock", "Queued"),
    "running": ("neutral", "spin", "Processing"),
    "waiting": ("neutral", "clock", "Waiting for calibration"),
    "error": ("critical", "alert", "Could not process"),
    "stalled": ("critical", "alert", "Upload stalled"),
    "clock": ("critical", "clock", "Headset clock wrong"),
}

# A recording time outside this range means the headset's clock was reset or never set. Every window,
# hour count and pair match is built on that time, so such a clip is stopped, not filed under a wrong date.
CLOCK_FLOOR = _dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc)
CLOCK_AHEAD = _dt.timedelta(minutes=10)

KIND_ORDER = {"calib": 0, "check": 1, "sync": 2, "pose": 3, "work": 4}
PAIR_KINDS = ("sync", "pose")   # recorded by two headsets together; grouped by tag, filed under the pair


def utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def iso(t: _dt.datetime) -> str:
    return t.astimezone(_dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_iso(s: str) -> _dt.datetime:
    return _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def to_jsonable(o):
    """json.dumps default: numpy scalars and arrays, paths."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def not_finite(o, path: str = "") -> tuple[str, float] | None:
    """Where the first NaN or infinity in ``o`` is, as ("views.HB-0041.range_m", nan), or None.
    Python writes those as bare ``NaN`` / ``Infinity``, which is not JSON: a browser refuses the whole reply."""
    if isinstance(o, float):
        return None if math.isfinite(o) else (path, o)
    if isinstance(o, dict):
        hits = (not_finite(v, f"{path}.{k}" if path else str(k)) for k, v in o.items())
    elif isinstance(o, (list, tuple)):
        hits = (not_finite(v, f"{path}[{i}]") for i, v in enumerate(o))
    elif hasattr(o, "tolist") or hasattr(o, "item"):       # numpy scalars and arrays, as to_jsonable writes them
        return not_finite(to_jsonable(o), path)
    else:
        return None
    return next((h for h in hits if h), None)


def write_json(path: Path, data, allow_nan: bool = True) -> None:
    text = json.dumps(data, indent=2, default=to_jsonable, allow_nan=allow_nan)   # before any file is touched
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())   # on the disk before it takes the old file's place: a power cut leaves the old one or the new one
    for wait in (0.05, 0.2, 0.5, None):
        try:
            os.replace(tmp, path)  # atomic, so the UI never reads half a file
            return
        except PermissionError:    # Windows: a virus scanner or a reader has the old file open for a moment
            if wait is None:
                raise
            time.sleep(wait)


# --------------------------------------------------------------------------
# Sidecar timing
# --------------------------------------------------------------------------
def read_sidecar_anchor(ts_path: Path) -> tuple[int, int] | None:
    """(wall_clock_at_start_ns, first host timestamp in ns) from a headset sidecar, if present.

    Parsed by the same code that loads frame timestamps, so units always agree.
    Remembered per file until it changes: the inbox is looked through every 5 s."""
    try:
        st = os.stat(ts_path)
    except OSError:
        return None
    sig = (st.st_mtime_ns, st.st_size)
    hit = _ANCHORS.get(str(ts_path))
    if hit is None or hit[0] != sig:
        if len(_ANCHORS) > 100_000:
            _ANCHORS.clear()
        hit = _ANCHORS[str(ts_path)] = (sig, sidecar_anchor(ts_path))
    return hit[1]


_ANCHORS: dict[str, tuple[tuple, tuple[int, int] | None]] = {}


def clock_problem(recorded: _dt.datetime, now: _dt.datetime | None = None) -> str | None:
    """Why a sidecar's recording time cannot be right, or None."""
    if recorded < CLOCK_FLOOR:
        return f"the headset's clock was wrong when it recorded this (it says {recorded:%Y-%m-%d %H:%M} UTC, so it was reset or never set)"
    if recorded > (now or utcnow()) + CLOCK_AHEAD:
        return f"the headset's clock was wrong when it recorded this (it says {recorded:%Y-%m-%d %H:%M} UTC, which has not happened yet)"
    return None


def boot_offset_s(anchor: tuple[int, int] | None) -> float | None:
    """host clock minus wall clock, in seconds. Constant within one boot of a
    headset and jumps when it restarts, so it names the clock domain a sync
    offset is valid in."""
    return None if anchor is None else (anchor[1] - anchor[0]) / 1e9


# --------------------------------------------------------------------------
# Inbox
# --------------------------------------------------------------------------
@dataclass
class Session:
    key: str
    kind: str
    serials: list[str]
    tag: str
    files: dict[str, dict[str, str]]      # serial -> {"L": path, "L_ts": path, ...}
    recorded_utc: str
    time_source: str                       # "sidecar" or "file time"
    fingerprint: str
    complete: bool
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    clock: str | None = None               # why the recording time cannot be right (see clock_problem)
    clock_serials: list[str] = field(default_factory=list)   # the headsets whose clock was wrong; the partner's is fine
    arrived: float | None = None           # when the last of its files reached the inbox (epoch s)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _sidecar_for(video: Path) -> Path | None:
    p = video.with_name(video.stem + ".ts.csv")
    return p if p.exists() else None


def _anchor_time(files: dict[str, Path]) -> _dt.datetime | None:
    for cam in ("L", "SBS", "R"):
        a = read_sidecar_anchor(files[cam + "_ts"]) if cam + "_ts" in files else None
        if a:
            try:
                return _dt.datetime.fromtimestamp(a[0] / 1e9, _dt.timezone.utc)
            except (OverflowError, OSError, ValueError):   # a number no calendar has: treat it as "never set"
                return _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
    return None


def _clip_time(files: dict[str, Path]) -> tuple[float, str]:
    """(epoch seconds, where it came from: "sidecar" or "file")."""
    t = _anchor_time(files)
    return (t.timestamp(), "sidecar") if t else (min(p.stat().st_mtime for p in files.values()), "file")


def _split_pairs(by_serial: dict[str, dict[str, Path]], known: set[frozenset]) -> list[list[str]]:
    """Split the headsets that share one sync tag into pairs.

    A pair is known from the store (it has synced before) or the ``pairs``
    setting; if exactly two headsets are left over they are a pair; else
    clips recorded in clearly separate bursts are paired in order. Anything
    still unclear is returned as one group, which the caller reports."""
    serials = sorted(by_serial)
    if len(serials) <= 2:
        return [serials]
    cands = [(a, b) for a, b in itertools.combinations(serials, 2) if frozenset((a, b)) in known]
    uses = collections.Counter(s for c in cands for s in c)
    out = [list(c) for c in cands if uses[c[0]] == 1 and uses[c[1]] == 1]
    rest = [s for s in serials if not any(s in g for g in out)]
    if len(rest) == 2 and out:
        out.append(rest)
    elif len(rest) > 2 and len(rest) % 2 == 0:
        clock = {s: _clip_time(by_serial[s]) for s in rest}
        rest.sort(key=lambda s: clock[s][0])
        t = [clock[s][0] for s in rest]
        within = max(t[i + 1] - t[i] for i in range(0, len(t), 2))
        cross = min(t[i + 1] - t[i] for i in range(1, len(t) - 1, 2))
        same_source = len({src for _, src in clock.values()}) == 1   # sidecar wall time vs file mtime are not comparable
        if same_source and cross > 3 * within:
            out += [sorted(rest[i:i + 2]) for i in range(0, len(rest), 2)]
        else:
            out.append(sorted(rest))
    elif rest:
        out.append(rest)
    return sorted(out)


def scan_inbox(inbox: Path, known_pairs=(), arrived: dict[str, float] | None = None) -> list[Session]:
    """Group the inbox files into sessions. Unrecognised files are ignored.

    ``arrived`` (file name -> epoch s) says when each file reached the inbox. A recording
    time is judged against that, not against now: a clock an hour fast must not look
    right again once an hour has gone by.

    ``known_pairs`` (iterable of serial pairs) is how two pairs can share one
    sync or pose tag; see ``_split_pairs``."""
    if not inbox.exists():
        return []
    known = {frozenset(s.upper() for s in p) for p in known_pairs}
    groups: dict[tuple, dict[str, dict[str, Path]]] = {}
    for p in sorted(inbox.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT or p.name.startswith("."):
            continue
        m = NAME_RE.match(p.stem)
        if not m:
            continue
        serial, kind = m["serial"].upper(), m["kind"].lower()
        tag, cam = (m["tag"] or ""), m["cam"].upper()
        gkey = (kind, tag) if kind in PAIR_KINDS else (kind, tag, serial)
        files = groups.setdefault(gkey, {}).setdefault(serial, {})
        files[cam] = p
        ts = _sidecar_for(p)
        if ts:
            files[cam + "_ts"] = ts
        if kind == "work":
            imu = p.with_name(p.stem[: -len(cam) - 1] + ".imu.csv")
            if imu.exists():
                files["imu"] = imu

    units = []  # (kind, tag, files by serial): one session each
    for gkey, by_serial in groups.items():
        if gkey[0] in PAIR_KINDS:
            units += [(gkey[0], gkey[1], {s: by_serial[s] for s in g}) for g in _split_pairs(by_serial, known)]
        else:
            units.append((gkey[0], gkey[1], by_serial))

    sessions = []
    for kind, tag, by_serial in units:
        serials = sorted(by_serial)
        problems, warnings = [], []
        if kind in PAIR_KINDS:
            key = f"{kind}:{tag}:{'+'.join(serials)}"
            t = tag or "(none)"
            if len(serials) == 1:
                problems.append(f"{kind} tag '{t}': only {serials[0]} has uploaded; waiting for its partner's clip")
            elif len(serials) > 2:
                problems.append(
                    f"{kind} tag '{t}' is used by {len(serials)} headsets ({', '.join(serials)}) and the pairs cannot be "
                    f"told apart. Rename each pair's {kind} clips to their own tag (for example '{tag or 'pair'}-1' and '{tag or 'pair'}-2'), "
                    f"or list the pairs in the 'pairs' setting")
            for s in serials:
                f = by_serial[s]
                if "L" not in f and "SBS" not in f:
                    problems.append(f"{s}: waiting for the left camera clip")
                elif kind == "pose" and "SBS" not in f and "R" not in f:
                    problems.append(f"{s}: waiting for the right camera clip")   # pose uses both cameras
                elif kind == "sync" and not (f.get("L_ts") or f.get("SBS_ts")):
                    warnings.append(f"{s}: no timestamp sidecar; timing comes from the video frame rate")
                elif kind == "pose" and "SBS" not in f and not (f.get("L_ts") and f.get("R_ts")):
                    warnings.append(f"{s}: no timestamp sidecars: left/right frames are paired by number, "
                                    "so one dropped frame will mismatch every pair after it")
        else:
            s = serials[0]
            key = f"{kind}:{s}:{tag}"
            f = by_serial[s]
            if "SBS" not in f:
                for cam, name in (("L", "left"), ("R", "right")):
                    if cam not in f:
                        problems.append(f"waiting for the {name} camera clip")
                if "L" in f and "R" in f and not (f.get("L_ts") and f.get("R_ts")):
                    warnings.append("no timestamp sidecars: left/right frames are paired by number, "
                                    "so one dropped frame will mismatch every pair after it")

        # When was this recorded? Prefer the sidecar wall-clock anchor.
        recorded, source, clock, clock_serials = None, "file time", None, []
        here = [arrived[p.name] for f in by_serial.values() for p in f.values() if p.name in (arrived or {})]
        got = max(here, default=None)
        for s in serials:
            t = _anchor_time(by_serial[s])
            if t is None:
                continue
            bad = clock_problem(t, _dt.datetime.fromtimestamp(got, _dt.timezone.utc) if got else None)
            if bad:
                clock_serials.append(s)
                clock = clock or f"{s}: {bad}. Set the headset's clock, then record this again"
            if recorded is None:
                recorded, source = t, "sidecar"
        if clock and kind != "work":    # work footage cannot be recorded again, so it is still looked at (footage.py says the time is wrong)
            problems.append(clock)
        all_paths = [p for f in by_serial.values() for p in f.values()]
        if recorded is None:
            recorded = _dt.datetime.fromtimestamp(min(p.stat().st_mtime for p in all_paths), _dt.timezone.utc)
            warnings.append("recording time taken from the file date; add wall_clock_at_start_ns to the sidecar")

        h = hashlib.sha1()
        for p in sorted(all_paths):
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode())
        sessions.append(Session(
            key=key, kind=kind, serials=serials, tag=tag,
            files={s: {k: str(v) for k, v in f.items()} for s, f in by_serial.items()},
            recorded_utc=iso(recorded), time_source=source, fingerprint=h.hexdigest()[:16],
            complete=not problems, problems=problems, warnings=warnings, clock=clock,
            clock_serials=clock_serials, arrived=got,
        ))
    sessions.sort(key=lambda s: (s.recorded_utc, KIND_ORDER[s.kind], s.key))
    return sessions

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------
DEFAULT_SETTINGS = {
    "board_json": None,               # path; None = the default 11x8 board
    "measured_square_mm": None,       # caliper reading of the printed board
    "expected_baseline_mm": 60.0,
    "baseline_tol_mm": 2.0,
    "model": "rational",
    "step": 3,                        # use every Nth frame
    "check_due_hours": 14.0,          # a check older than this means "check due"
    "auto_process": True,
    "pairs": [],                      # [["HB-0041", "HB-0042"], ...]: tells apart pairs that share a sync tag
    "supervisor_name": "",            # shown to workers: "give this one to <name>"
    "headband_tag_mm": DEFAULT_TAG_MM,  # caliper reading of the black square of a printed headband tag
    "headband_tags": {},              # {"HB-0041": 50, ...}: which AprilTag id each headset wears
    "headband_tags_cleared": [],      # ["HB-0007", ...]: ids cleared on Setup; these get no id until one is typed
}


# key -> (type, low, high, nullable). One place that says what a setting may be;
# check_setting applies it on every write and every read.
SETTINGS_SCHEMA = {
    "board_json": ("path", None, None, True),
    "measured_square_mm": ("float", 1, 200, True),
    "expected_baseline_mm": ("float", 1, 1000, False),
    "baseline_tol_mm": ("float", 0.01, 100, False),
    "model": ("enum", ("rational", "standard"), None, False),
    "step": ("int", 1, 1000, False),
    "check_due_hours": ("float", 0.1, 24 * 365, False),
    "auto_process": ("bool", None, None, False),
    "supervisor_name": ("text", None, 40, False),
    "pairs": ("pairs", None, None, False),
    "headband_tag_mm": ("float", 10, 500, False),
    "headband_tags": ("tagmap", None, None, False),
    "headband_tags_cleared": ("serials", None, None, False),
}
assert SETTINGS_SCHEMA.keys() == DEFAULT_SETTINGS.keys()


def check_setting(key: str, value):
    """Validate and normalise one setting; raise ValueError with a message fit for the UI."""
    if key not in SETTINGS_SCHEMA:
        raise ValueError(f"unknown setting {key}")
    kind, lo, hi, nullable = SETTINGS_SCHEMA[key]
    label = key.replace("_", " ")
    if value is None or (isinstance(value, str) and value.strip() == "" and kind in ("float", "int", "path")):
        if nullable:
            return None
        raise ValueError(f"{label} is required")
    if kind in ("float", "int"):
        if isinstance(value, bool):
            raise ValueError(f"{label} must be a number")
        try:
            v = float(value)
        except (TypeError, ValueError, OverflowError):   # OverflowError: an integer too big for a float
            raise ValueError(f"{label} must be a number") from None
        if not math.isfinite(v) or (kind == "int" and v != int(v)):
            raise ValueError(f"{label} must be {'a whole number' if kind == 'int' else 'a finite number'}")
        if not lo <= v <= hi:
            raise ValueError(f"{label} must be between {lo} and {hi}")
        return int(v) if kind == "int" else v
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{label} must be true or false")
        return value
    if kind == "pairs":
        if not isinstance(value, list):
            raise ValueError(f"{label} must be a list of headset pairs")
        out = []
        for p in value:
            if (not isinstance(p, (list, tuple)) or len(p) != 2 or len(set(p)) != 2
                    or not all(isinstance(x, str) and SERIAL_RE.match(x) for x in p)):
                raise ValueError(f"each of the {label} must be two different headset serials")
            out.append(sorted(x.upper() for x in p))
        return out
    if kind == "tagmap":
        if not isinstance(value, dict):
            raise ValueError(f"{label} must map each headset serial to its tag id")
        out = {}
        for serial, tag_id in value.items():
            if not (isinstance(serial, str) and SERIAL_RE.match(serial)):
                raise ValueError(f"{label}: {serial!r} is not a headset serial")
            # Whole-number test without float(): an integer of 309 digits or more cannot be turned into one.
            if isinstance(tag_id, bool) or not isinstance(tag_id, (int, float)) \
                    or (isinstance(tag_id, float) and not tag_id.is_integer()) or int(tag_id) not in HEADBAND_IDS:
                raise ValueError(f"{label}: {serial} needs a whole tag id from {HEADBAND_IDS.start} to {HEADBAND_IDS.stop - 1}")
            out[serial.upper()] = int(tag_id)
        wearers: dict[int, list[str]] = {}
        for serial, tag_id in sorted(out.items()):
            wearers.setdefault(tag_id, []).append(serial)
        for tag_id, who in sorted(wearers.items()):
            if len(who) > 1:
                raise ValueError(f"{label}: tag id {tag_id} is given to both {who[0]} and {who[1]}; "
                                 "two headsets cannot wear the same tag id")
        return out
    if kind == "serials":
        if not isinstance(value, list):
            raise ValueError(f"{label} must be a list of headset serials")
        for serial in value:
            if not (isinstance(serial, str) and SERIAL_RE.match(serial)):
                raise ValueError(f"{label}: {serial!r} is not a headset serial")
        return sorted({serial.upper() for serial in value})
    if kind == "enum":
        if value not in lo:
            raise ValueError(f"{label} must be one of {', '.join(lo)}")
        return value
    if not isinstance(value, str):
        raise ValueError(f"{label} must be text")
    return value.strip()[:hi] if kind == "text" else value


UNREADABLE = "unreadable"


class Store:
    """Everything the dashboard writes lives under one data folder.

    data/
      settings.json
      ledger.json                     session key -> what happened to it
      headsets/<SERIAL>/<report id>.json   calibrations and checks
      pairs/<A>__<B>/<report id>.json      syncs and pose checks
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._parsed: dict[Path, dict[str, tuple]] = {}   # report folder -> {file name: (file signature, parsed report)}
        self._warned: dict[str, dict[str, str]] = {}      # what _warn_once has already said

    def _warn_once(self, group: str, problems: dict[str, str]) -> None:
        """Log a problem when it appears or its text changes, not on every read:
        each open screen polls every 2 s, and one bad entry would bury every
        other line of the log. ``problems`` is everything wrong in ``group``
        right now, so one that goes away and comes back is logged again."""
        said = self._warned.get(group, {})
        for key, text in problems.items():
            if said.get(key) != text:
                log.warning("%s", text)
        if problems:
            self._warned[group] = problems
        else:
            self._warned.pop(group, None)

    # settings ---------------------------------------------------------
    def _settings_on_file(self) -> dict:
        """settings.json as it is on file, unchecked ({} when there is none yet).
        Raises ValueError when it cannot be read or is not a JSON object."""
        p = self.root / "settings.json"
        try:
            raw = json.loads(p.read_text()) if p.exists() else {}
        except (OSError, ValueError) as e:
            raise ValueError(f"{p.name} cannot be read ({e})") from None
        if not isinstance(raw, dict):
            raise ValueError(f"{p.name} cannot be read (it is not a JSON object)")
        return raw

    def settings(self) -> dict:
        """Defaults overlaid with settings.json. Every value goes through the
        same schema as a write, so a hand-edited or old file can never hand a
        consumer a value of the wrong type: a bad entry falls back to its default."""
        s = dict(DEFAULT_SETTINGS)
        problems = {}
        try:
            raw = self._settings_on_file()
        except ValueError as e:
            raw = {}
            problems["the file"] = f"{e}; using the default settings"
        for k, v in raw.items():
            if k not in DEFAULT_SETTINGS:
                continue
            try:
                s[k] = check_setting(k, v)
            except ValueError as e:
                problems[k] = f"settings.json: {e}; using the default {DEFAULT_SETTINGS[k]!r}"
        self._warn_once("settings", problems)
        return s

    def update_settings(self, changes: dict) -> dict:
        """Save some settings. Only the keys in ``changes`` are rewritten in
        settings.json: every other entry stays as it is on file, valid or not,
        so saving one thing can never erase another. (A headband tag list that
        is not valid stays on file, flagged, until it is repaired; it is never
        swapped for an empty one that the next poll would fill with new ids.)

        All or nothing: a value that is not valid, or a file that cannot be
        read, raises ValueError and nothing is written."""
        with self.lock:
            try:
                raw = self._settings_on_file()
            except ValueError as e:
                raise ValueError(f"{e}, so nothing was saved. Correct that file by hand: the dashboard "
                                 "does not overwrite a settings file it cannot read") from None
            changes = dict(changes)
            tags = changes.get("headband_tags")
            if isinstance(tags, dict):
                # The form a person saves can be older than the list on file (new headsets
                # get ids by themselves), so its rows are merged into the entries on file,
                # never swapped for them. An empty id takes that headset off the list, and
                # the headset is remembered as cleared so no poll hands it an id again.
                on_file, was = raw.get("headband_tags"), raw.get("headband_tags_cleared")
                merged = {k.upper(): v for k, v in on_file.items()} if isinstance(on_file, dict) else {}
                cleared = {x.upper() for x in was if isinstance(x, str) and SERIAL_RE.match(x)} if isinstance(was, list) else set()
                for serial, tag_id in tags.items():
                    key = serial.upper() if isinstance(serial, str) else serial
                    if tag_id is None or tag_id == "":
                        merged.pop(key, None)
                        if isinstance(key, str) and SERIAL_RE.match(key):
                            cleared.add(key)
                    else:
                        merged[key] = tag_id
                        cleared.discard(key)
                changes["headband_tags"] = merged
                changes.setdefault("headband_tags_cleared", sorted(cleared))
            clean = {k: check_setting(k, v) for k, v in changes.items()}   # all or nothing
            raw.update(clean)               # only these entries change; the rest of the file stays as it is
            write_json(self.root / "settings.json", raw)
            return self.settings()

    def tag_ids(self, serials=()) -> dict[str, int]:
        """Which headband tag id each headset wears. A serial not on file yet
        gets the lowest free id, and that is saved at once, so the printed
        sheet, the pose check and the Setup page can never disagree. A headset
        whose id was cleared on the Setup page gets none until someone types one.

        Raises ValueError when the list on file cannot be read or is not valid.
        Ids are never made up around a broken list, because two callers would
        make up different ones; a list that is not valid is repaired on the
        Setup page, a file that cannot be read by hand. A serial is absent from
        the result when it was cleared or no id is free."""
        p = self.root / "settings.json"
        with self.lock:
            try:
                raw = self._settings_on_file()
            except ValueError as e:
                raise ValueError(f"the headband tag list cannot be used: {e}. Correct that file by hand; "
                                 "the Setup page cannot save anything until it can be read") from None
            try:
                current = check_setting("headband_tags", raw.get("headband_tags", {}))
                cleared = check_setting("headband_tags_cleared", raw.get("headband_tags_cleared", []))
            except ValueError as e:
                raise ValueError(f"the headband tag list in {p.name} cannot be used ({e}). On the Setup page, type the right "
                                 "id for the headset named here and save (the other ids on file are kept), or correct the "
                                 "file by hand") from None
            wanted = assign_tags(current, [s.upper() for s in serials if s.upper() not in cleared])
            if wanted != current:
                raw["headband_tags"] = wanted   # only this entry changes; the rest of the file stays as it is
                write_json(p, raw)
            return wanted

    # ledger -----------------------------------------------------------
    def ledger(self) -> dict:
        """What happened to each inbox session. A file that cannot be read (power cut, full disk) is set
        aside and rebuilt from the reports, which hold everything in it but the error messages."""
        p = self.root / "ledger.json"
        with self.lock:
            try:
                led = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(led, dict) or not all(isinstance(e, dict) for e in led.values()):
                    raise ValueError("not a ledger")
                return led
            except FileNotFoundError:
                return {}
            except ValueError as e:
                aside = p.with_name(f"ledger.damaged-{utcnow():%Y%m%dT%H%M%S}.json")
                log.error("%s cannot be read (%s): kept as %s and rebuilt from the reports", p.name, e, aside.name)
                os.replace(p, aside)
                led = self._ledger_from_reports()
                write_json(p, led)
                return led

    def _ledger_from_reports(self) -> dict:
        led = {}
        for f in sorted(self.root.glob("*/*/*.json")):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
                m = r["_meta"]
                entry = {"fingerprint": m["fingerprint"], "state": "done", "passed": bool(r.get("passed")), "fix": classify(r),
                         "report": f.relative_to(self.root).as_posix(), "processed_utc": m.get("processed_utc"), "error": None}
                old = led.get(m["session_key"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            if old is None or (old["processed_utc"] or "") <= (entry["processed_utc"] or ""):
                led[m["session_key"]] = entry
        return led

    def mark(self, key: str, **entry) -> None:
        with self.lock:
            led = self.ledger()
            led[key] = {**led.get(key, {}), **entry}
            write_json(self.root / "ledger.json", led)

    # reports ----------------------------------------------------------
    def headset_dir(self, serial: str) -> Path:
        if not SERIAL_RE.match(serial):
            raise ValueError("bad serial")
        return self.root / "headsets" / serial

    def pair_dir(self, a: str, b: str) -> Path:
        if not (SERIAL_RE.match(a) and SERIAL_RE.match(b)):
            raise ValueError("bad serial")
        return self.root / "pairs" / f"{a}__{b}"

    def save_report(self, folder: Path, rid: str, data: dict) -> Path:
        """File a report. One that holds NaN or infinity is refused (ValueError,
        nothing written): a measurement that came out as "not a number" is not a
        result, and that one file would stop every screen from reading the state."""
        bad = not_finite(data)
        if bad:
            raise ValueError(f"the measurement gave a value that is not a number ({bad[0]} = {bad[1]}), "
                             "so no report was saved. Record this clip again")
        with self.lock:
            p = folder / f"{rid}.json"
            write_json(p, data, allow_nan=False)
            return p

    def footage_dir(self, serial: str) -> Path:
        """Reports on work footage. Kept apart from ``headsets/``: they say nothing about the calibration,
        so they can never reach the windows or the worker screen."""
        if not SERIAL_RE.match(serial):
            raise ValueError("bad serial")
        return self.root / "footage" / serial

    def footage(self) -> dict[str, list[dict]]:
        """Every footage report by headset, oldest first."""
        d = self.root / "footage"
        out = {}
        for sub in sorted(d.iterdir()) if d.exists() else []:
            if sub.is_dir() and SERIAL_RE.match(sub.name):
                out[sub.name] = sorted(self._json_files(sub), key=lambda r: r["_meta"].get("recorded_utc", ""))
        return out

    def _json_files(self, d: Path) -> list[dict]:
        """Every report file in a folder. Non-reports (hidden files, other
        extensions) are ignored. An unreadable ``*.json`` is NOT ignored: it may
        be a failing check, so it comes back as a placeholder with
        ``_meta.kind == "unreadable"`` that makes ``windows`` fail closed.

        A file is parsed once and kept until its time, size or inode changes.
        Every open screen asks for the state every 2 s and the inbox is scanned
        every 5 s; parsing months of reports each time is what made the screens
        fall behind. The per-frame list, most of a pose or check report, is not
        kept: it stays in the file, and nothing that reads reports through the
        store uses it. Each caller gets its own top level and ``_meta``; treat
        what is nested deeper as read-only."""
        old, new, out, problems = self._parsed.get(d, {}), {}, [], {}
        for p in sorted(d.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                st = p.stat()
                sig = (st.st_mtime_ns, st.st_size, st.st_ino)   # inode: a report is replaced by a new file, even within one clock tick
            except OSError:
                sig = None                                      # it just went away: the read below says so
            hit = old.get(p.name)
            if sig is None or hit is None or hit[0] != sig:
                try:
                    r = json.loads(p.read_text())
                    if not isinstance(r, dict) or not isinstance(r.setdefault("_meta", {}), dict):
                        raise ValueError("not a report")
                    if isinstance(r.get("frames"), (list, dict)):
                        del r["frames"]
                    hit = (sig, r)
                except ValueError as e:     # what is in the file is wrong, and stays wrong until the file changes
                    hit = (sig, str(e))
                except OSError as e:        # it could not be opened this time: try again on the next read
                    hit = (None, str(e))
            if hit[0] is not None:
                new[p.name] = hit
            r = hit[1]                      # the report, or why it could not be read
            if isinstance(r, str):
                problems[p.name] = f"unreadable report {p}: {r}"
                out.append({"_meta": {"id": p.stem, "kind": UNREADABLE, "recorded_utc": ""},
                            "passed": False, UNREADABLE: f"{p.name} ({r})"})
            else:
                out.append({**r, "_meta": {**r["_meta"], "id": p.stem}})
        if new:
            self._parsed[d] = new
        else:
            self._parsed.pop(d, None)
        self._warn_once(f"reports in {d}", problems)
        return out

    def _forget(self, parent: Path, present) -> None:
        """Drop what is remembered about report folders under ``parent`` that are no longer there."""
        for d in [k for k in list(self._parsed) if k.parent == parent and k not in present]:
            self._parsed.pop(d, None)
            self._warned.pop(f"reports in {d}", None)

    def cached_reports(self) -> int:
        """How many report files are held in memory (one per file on disk, never more)."""
        return sum(len(files) for files in list(self._parsed.values()))

    def serials(self) -> list[str]:
        d = self.root / "headsets"
        found = sorted(p.name for p in d.iterdir() if p.is_dir() and SERIAL_RE.match(p.name)) if d.exists() else []
        self._forget(d, {d / name for name in found})
        return found

    def reports(self, serial: str) -> list[dict]:
        d = self.headset_dir(serial)
        if not d.is_dir():
            return []
        # Only calibrations and checks are window evidence; an unreadable sync is
        # reported on the Pairs page (Store.pairs) instead of voiding this headset's hours.
        out = self._json_files(d)
        out.sort(key=lambda r: (r["_meta"].get("recorded_utc", ""), KIND_ORDER.get(r["_meta"].get("kind"), 9)))
        return out

    def report_path(self, serial: str, rid: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", rid):
            raise ValueError("bad report id")
        return self.headset_dir(serial) / f"{rid}.json"

    def pairs(self) -> list[dict]:
        d = self.root / "pairs"
        out, kept, problems = [], set(), {}
        for pd in sorted(d.iterdir()) if d.exists() else []:
            a, sep, b = pd.name.partition("__")
            if not (pd.is_dir() and sep and SERIAL_RE.match(a) and SERIAL_RE.match(b)):
                problems[pd.name] = f"skipping {pd}: not a pair folder"
                continue
            kept.add(pd)
            files = self._json_files(pd)
            good = sorted((r for r in files if r["_meta"].get("kind") != UNREADABLE),
                          key=lambda r: r["_meta"].get("recorded_utc", ""))
            poses = [r for r in good if r["_meta"].get("kind") == "pose"]
            syncs = [r for r in good if r["_meta"].get("kind") != "pose"]
            try:
                drift = pair_drift(syncs)
            except Exception as e:   # one malformed report must not hide every pair
                problems[pd.name] = f"cannot compute drift for {pd.name}: {e}"
                drift = []
            out.append({"a": a, "b": b, "syncs": syncs, "poses": poses, "drift": drift,
                        "unreadable": [r[UNREADABLE] for r in files if r["_meta"].get("kind") == UNREADABLE]})
        self._warn_once("pairs", problems)
        self._forget(d, kept)
        return out

    def latest_passing_calibration(self, serial: str, before_utc: str | None = None) -> dict | None:
        best = None
        for r in self.reports(serial):
            m = r["_meta"]
            if m.get("kind") != "calib" or not r.get("passed"):
                continue
            if before_utc and m["recorded_utc"] > before_utc:
                continue
            best = r
        return best


def report_id(kind: str, recorded_utc: str, tag: str) -> str:
    stamp = recorded_utc.replace("-", "").replace(":", "").replace("Z", "")
    return f"{stamp}_{kind}" + (f"_{tag}" if tag else "")


# --------------------------------------------------------------------------
# What kind of failure is it?
# --------------------------------------------------------------------------
REDO_BOARD = ("The cameras barely saw the board. Hold it 25 to 55 cm from your face in good light, "
              "keep it still, and keep it in view for the full 20 seconds.")
REDO_SYNC = "Both of you look at the sync screen together for 10 seconds, close enough to fill your view."
REDO_POSE = "Stand 0.5 to 1.5 m apart and look at each other's headsets for 5 seconds, then dock both."


def was_measured(r: dict) -> bool:
    """Did the engine actually measure something? Reports carry an explicit
    ``measured`` flag. Reports written before the flag existed are told apart
    by the one key only a real measurement has."""
    if "measured" in r:
        return bool(r["measured"])
    return "rotation_drift_deg" in r


def classify(r: dict) -> str:
    """Who has to act on this report?

    ok          nothing to do
    redo        the capture was bad and measured nothing (board not seen,
                sync screen not seen, partner's headband tag not seen). The
                worker just does it again. Not evidence about the headset, so
                it does not touch the windows.
    swap        the measurement worked and the cameras have moved. Take the
                headset out of use; a technician recalibrates it.
    supervisor  something only a supervisor or technician can fix (a full
                calibration failed; a headband tag is the wrong one, the
                wrong size, or not flat).
    """
    if r.get("passed"):
        return "ok"
    kind = r.get("_meta", {}).get("kind")
    if kind == "check":
        return "swap" if was_measured(r) else "redo"
    if kind == "pose":
        return "supervisor" if was_measured(r) else "redo"
    if kind == "sync":
        return "redo"
    return "supervisor"   # a failed calibration, and work footage that cannot be used


# --------------------------------------------------------------------------
# Purchasability
# --------------------------------------------------------------------------
def _event(r: dict) -> dict:
    m = r["_meta"]
    return {"id": m["id"], "kind": m["kind"], "t": m["recorded_utc"], "passed": bool(r.get("passed")),
            "calibration_id": m["id"] if m["kind"] == "calib" else m.get("calibration_id"),
            "reasons": r.get("reasons", [])}


def _evidence(reports: list[dict]) -> list[dict]:
    """Calibrations and checks that measured something (redo-class failures did not)."""
    return [r for r in reports if r.get("_meta", {}).get("kind") in ("calib", "check") and classify(r) != "redo"]


def windows(reports: list[dict], now: _dt.datetime | None = None) -> list[dict]:
    """Split a headset's history into windows and grade each one (see module doc)."""
    now = now or utcnow()
    ev = [_event(r) for r in _evidence(reports)]
    ev.sort(key=lambda e: (e["t"], KIND_ORDER[e["kind"]]))
    out = []
    active = None  # id of the calibration in force
    for i, e in enumerate(ev):
        if e["kind"] == "calib" and e["passed"]:
            active = e["id"]
        nxt = ev[i + 1] if i + 1 < len(ev) else None
        w = {"start": e["t"], "end": nxt["t"] if nxt else iso(now), "calibration_id": active,
             "start_event": e["id"], "end_event": nxt["id"] if nxt else None}
        if active is None:
            w.update(status="uncalibrated", reason="no passing calibration yet")
        elif not e["passed"]:
            what = "check" if e["kind"] == "check" else "calibration"
            w.update(status="affected", reason=f"starts with a failed {what}; do not record until it is fixed")
            if e["kind"] == "check":
                w["calibration_id"] = None
        elif nxt is None:
            w.update(status="open", reason="no end check yet")
        elif nxt["kind"] == "calib":
            w.update(status="unverified", reason="recalibrated before anyone checked the old calibration")
        elif not nxt["passed"]:
            w.update(status="affected", reason="end check failed: " + "; ".join(nxt["reasons"]))
        elif nxt["calibration_id"] != active:
            w.update(status="unverified", reason="end check was scored against a different calibration")
        else:
            w.update(status="certified", reason="passing checks at both ends")
        out.append(w)
    bad = unreadable_files(reports)
    if bad:   # fail closed: an unreadable report may have been a failing check
        for w in out:
            if w["status"] == "certified":
                w.update(status="unverified", reason="a report file could not be read: " + "; ".join(bad))
    return out


def unreadable_files(reports: list[dict]) -> list[str]:
    return [r[UNREADABLE] for r in reports if r.get("_meta", {}).get("kind") == UNREADABLE]


def headset_status(reports: list[dict], check_due_hours: float, now: _dt.datetime | None = None) -> dict:
    """One headline per headset, in the words an ops person acts on.

    ``fix`` says who acts: ok, redo (worker repeats the check), swap
    (cameras moved: take it out of use), supervisor.
    """
    now = now or utcnow()
    cal = [r for r in reports if r["_meta"].get("kind") == "calib"]
    good_cal = [r for r in cal if r.get("passed")]
    attempts = [r for r in reports if r["_meta"].get("kind") in ("calib", "check")]
    ev = _evidence(reports)
    last = ev[-1] if ev else None
    # Redo-class attempts since the last real measurement.
    redos = []
    for r in reversed(attempts):
        if classify(r) != "redo":
            break
        redos.append(r)
    warnings = [f"unreadable report file {f}; its hours cannot be certified until it is fixed"
                for f in unreadable_files(reports)]
    if good_cal and not good_cal[-1]["_meta"].get("measured_square_mm"):
        warnings.append("calibrated with the nominal square size; measure the printed board with calipers")
    latest = attempts[-1] if attempts else None
    if latest is not None:
        pr = latest.get("pairing") or {}
        if pr.get("paired_by") == "frame index":
            warnings.append("last clip had no timestamp sidecars")
        if (pr.get("lr_skew_max_ms") or 0) > 1.0:
            warnings.append(f"left/right cameras up to {pr['lr_skew_max_ms']:.1f} ms apart (spec 1 ms)")

    if not good_cal:
        if cal:
            st = ("recalibrate", "Calibration failed", "supervisor",
                  "Redo the full calibration: " + "; ".join(cal[-1].get("reasons", [])))
        else:
            st = ("uncalibrated", "Not calibrated", "supervisor", "Run a full calibration before recording")
    elif last is not None and not last["passed"]:
        if last["_meta"]["kind"] == "check":
            st = ("recalibrate", "Cameras moved", "swap",
                  "Take it out of use and recalibrate: " + "; ".join(last.get("reasons", [])))
        else:
            st = ("recalibrate", "Calibration failed", "supervisor", "Recalibrate this headset before recording")
    elif redos:
        n = len(redos)
        st = ("redo", "Redo check", "supervisor" if n >= 2 else "redo",
              f"The last {'check' if n == 1 else f'{n} checks'} could not see the board well enough; "
              + ("get a supervisor to watch the next try" if n >= 2 else "do the 20 s board check again"))
    else:
        age_h = (now - parse_iso(last["_meta"]["recorded_utc"])).total_seconds() / 3600
        if age_h > check_due_hours:
            st = ("due", "Check due", "redo", f"Last good check was {age_h:.0f} h ago; run the 20 s board check")
        else:
            st = ("ready", "Ready", "ok", "OK to record")
    if unreadable_files(reports) and st[2] not in ("swap", "supervisor"):
        # Fail closed on the floor too: the unreadable file may be the check that failed.
        st = ("recalibrate", "Report unreadable", "supervisor",
              "A report file could not be read; a supervisor must fix or replace it before this headset records")
    code, label, fix, action = st
    return {"code": code, "label": label, "fix": fix, "action": action, "warnings": warnings,
            "redo_attempts": len(redos),
            "last_event_utc": latest["_meta"]["recorded_utc"] if latest else None,
            "calibration_id": good_cal[-1]["_meta"]["id"] if good_cal else None}


def worker_state(status: dict, pending: list[dict], last_sync: dict | None, supervisor: str,
                 last_pose: dict | None = None) -> dict:
    """What a factory worker sees on the kiosk: one colour, one instruction.

    ``pending`` are this headset's inbox sessions not yet processed (see
    ``App.pending_for``); ``last_sync`` and ``last_pose`` are the latest sync
    and pose reports for its pair.
    Text is keyed by ``code`` so it can be translated on the screen.

    Precedence is the RULES list below, first match wins. A measured
    "cameras moved" comes first: a spinner must never hide "Don't use"; a fresh
    upload may still outrank "needs a supervisor", since it can change that
    answer. Only fresh work (queued / running / new / a clip still uploading)
    counts as busy; a stuck ("stalled") or failed ("error") session is a
    problem to act on, not a spinner.
    """
    sup = supervisor or "your supervisor"
    busy = any(s["state"] in ("queued", "running", "new", "incomplete") for s in pending)
    problem = any(s["state"] in ("error", "stalled") for s in pending)
    clock = any(s["state"] == "clock" for s in pending)
    stop = lambda title, line, code="get_supervisor": {"code": code, "tone": "stop", "title": title, "line": line}
    redo = lambda code, title, line: {"code": code, "tone": "redo", "title": title, "line": line}
    RULES = [   # (applies?, screen)
        (status["fix"] == "swap",
         lambda: stop("Don't use", f"The cameras moved. Take a spare headset and give this one to {sup}.", "swap")),
        (clock, lambda: stop("Clock is wrong", f"This headset has the wrong date or time. Give it to {sup}.", "clock")),
        (busy, lambda: {"code": "checking", "tone": "busy", "title": "Checking…",
                        "line": "Results in about a minute. Leave the headset in the dock."}),
        (status["code"] == "uncalibrated" or status["fix"] == "supervisor",
         lambda: stop("Don't use", f"Take a spare headset. Give this one to {sup}.")),
        (problem, lambda: stop("Upload problem", f"Dock it again. If this stays, tell {sup}.", "upload")),
        (status["code"] == "redo", lambda: redo("redo", "Do the board check again", REDO_BOARD)),
        (last_sync is not None and not last_sync.get("passed"),
         lambda: redo("redo_sync", "Do the sync again", REDO_SYNC)),
        (last_pose is not None and classify(last_pose) == "redo",
         lambda: redo("redo_pose", "Look at your partner again", REDO_POSE)),
        (status["code"] == "due", lambda: redo("due", "Do the board check",
                                               "Hold the board in front of the headset for 20 seconds, then dock it.")),
    ]
    for applies, screen in RULES:
        if applies:
            return screen()
    return {"code": "ready", "tone": "go", "title": "Ready", "line": "Go record."}


def certificate(serial: str, reports: list[dict], now: _dt.datetime | None = None) -> dict:
    """What a buyer gets: which hours are good and which calibration goes with them."""
    now = now or utcnow()
    ws = windows(reports, now)
    cals = {r["_meta"]["id"]: r for r in reports if r["_meta"].get("kind") == "calib"}

    def hours(st):
        return round(sum((parse_iso(w["end"]) - parse_iso(w["start"])).total_seconds()
                         for w in ws if w["status"] == st) / 3600, 2)

    return {
        "schema": "duet.purchasability_certificate/1",
        "serial": serial,
        "generated_utc": iso(now),
        "summary_hours": {s: hours(s) for s in ("certified", "affected", "unverified", "open", "uncalibrated")},
        "how_to_use": ("Recordings whose wall-clock time falls in a 'certified' window were made with both cameras "
                       "verified against the listed calibration at both ends. Use that calibration file for them. "
                       "Do not sell recordings from 'affected' or 'uncalibrated' windows without recalibrating; "
                       "'unverified' and 'open' windows need review."),
        "windows": ws,
        "calibrations": {cid: {k: c.get(k) for k in ("created_utc", "image_size", "model", "left", "right", "stereo",
                                                      "rectification", "board")}
                         for cid, c in cals.items() if any(w["calibration_id"] == cid for w in ws)},
    }


def known_pairs(store: Store) -> set[tuple[str, str]]:
    """Headset pairs the dashboard can trust: those with a PASSING sync or pose
    check on file plus the ``pairs`` setting. A failed one proves nothing (it
    may be the wrongly grouped clips themselves), so it never teaches the grouping."""
    out = set()
    for p in store.pairs():
        if any(s.get("passed") for s in p["syncs"] + p["poses"]):
            out.add((p["a"], p["b"]))
    for p in store.settings().get("pairs") or []:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            out.add((str(p[0]), str(p[1])))
    return out


def _same_boot(s0: dict, s1: dict, dt: float) -> bool:
    """True only if both headsets of the pair kept the same boot-relative host
    clock between the two syncs (see ``boot_offset_s``). The host-minus-wall
    value may wander a little as the two clocks drift, so allow 5 s plus 100 ppm."""
    h0 = s0.get("_meta", {}).get("host_minus_wall_s") or {}
    h1 = s1.get("_meta", {}).get("host_minus_wall_s") or {}
    for role in ("a", "b"):
        v0, v1 = h0.get(s0.get(role)), h1.get(s1.get(role))
        if v0 is None or v1 is None or abs(v1 - v0) > 5.0 + 1e-4 * dt:
            return False
    return True


def drift_between(s0: dict, s1: dict, dt: float) -> dict:
    """Clock drift of one pair between two sync reports ``dt`` seconds apart
    (the one implementation; the dashboard and the CLI both use it).

    Raises ValueError for reports that cannot give a drift (failed, or measured
    nothing, or ``dt`` <= 0). Returns ``drift_ppm`` None with a ``reason`` when
    a headset restarted in between, since boot-relative offsets are not comparable."""
    for name, r in (("first", s0), ("second", s1)):
        if not r.get("passed") or not r.get("measured", True) or r.get("offset_ms") is None:
            why = "; ".join(r.get("reasons") or []) or "it did not pass"
            raise ValueError(f"the {name} sync report cannot be used for drift: {why}. Redo that sync.")
    if dt <= 0:
        raise ValueError("the second sync must come after the first")
    if _same_boot(s0, s1, dt):
        return {"drift_ppm": (s1["offset_ms"] - s0["offset_ms"]) / dt * 1000.0, "reason": None,
                "offset_ms_at_start": s0["offset_ms"],
                "how_to_use": "offset_ms(t) = offset_ms_at_start + drift_ppm/1000 * (t - start), t in seconds"}
    return {"drift_ppm": None,
            "reason": "a headset restarted between these syncs (or a report has no boot information), "
                      "so their offsets are not comparable"}


def pair_drift(syncs: list[dict]) -> list[dict]:
    """Clock drift between consecutive passing syncs of one pair."""
    ok = [s for s in syncs if s.get("passed") and s.get("measured", True) and s.get("offset_ms") is not None]
    out = []
    for s0, s1 in zip(ok, ok[1:]):
        dt = (parse_iso(s1["_meta"]["recorded_utc"]) - parse_iso(s0["_meta"]["recorded_utc"])).total_seconds()
        if dt <= 0:
            continue
        out.append({"from": s0["_meta"]["id"], "to": s1["_meta"]["id"], "hours": round(dt / 3600, 2),
                    **drift_between(s0, s1, dt)})
    return out
