"""Reading a headset's memory card: which recordings are on it, whose they are, and whether the video reads back whole.

A card holds ``duocam/stereo0``, ``duocam/stereo1`` and so on, one folder per recording, and ``duocam/calibration0``
and so on. In each are ``session.json``, a folder per camera (``mipi0`` left, ``mipi1`` right) with one ``.h264`` and
one ``.csv`` a minute, and ``imu``. A name ending in ``.part`` is a minute that a power cut left unfinished.

The folder numbers start again on a wiped card, and one card can hold recordings from several headsets. So a
recording is known by its content, and its headset by the ``device_id`` inside it.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import os
import re
import time
import zlib
from pathlib import Path

ROOT = "duocam"
SESSION_RE = re.compile(r"^(stereo|calibration)\d+$", re.IGNORECASE)
DEVICE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}\Z")
LEFTOVER_RE = re.compile(r"^cal\d+\.bin$", re.IGNORECASE)       # calibration scratch files
NO_NAME = "unknown"             # a recording that does not say which headset made it
NO_DATE = "no-date"             # the headset's clock was not set
MINUTE = 60.0


def sessions(root: Path) -> list[Path]:
    """Recording folders on a card, or in a folder picked by hand: the card itself, ``duocam``, one recording, or a
    folder that holds copies of several cards."""
    def dirs(p: Path) -> list[Path]:
        try:
            with os.scandir(p) as it:
                return sorted(Path(e.path) for e in it if e.is_dir(follow_symlinks=False) and not e.name.startswith((".", "$")))
        except OSError:
            return []
    if SESSION_RE.match(root.name):
        return [root]
    tops = [root] if root.name.lower() == ROOT else []
    for d in dirs(root):
        tops += [d] if d.name.lower() == ROOT else [x for x in dirs(d) if x.name.lower() == ROOT]
    return [s for t in tops for s in dirs(t) if SESSION_RE.match(s.name)]


def has_card(root: Path) -> bool:
    try:
        return (root / ROOT).is_dir()
    except OSError:
        return False


def _files(folder: Path) -> list[tuple[str, int, int]]:
    """(path inside the recording, size, date) of everything in it, apart from scratch and empty files."""
    out = []

    def walk(d: Path, inside: str, depth: int):
        with os.scandir(d) as it:
            for e in it:
                if e.name.startswith(".") or LEFTOVER_RE.match(e.name):
                    continue
                if e.is_dir(follow_symlinks=False):
                    if depth:
                        walk(Path(e.path), f"{inside}{e.name}/", depth - 1)
                elif e.is_file(follow_symlinks=False) and (st := e.stat()).st_size:
                    out.append((inside + e.name, st.st_size, st.st_mtime_ns))
    walk(folder, "", 2)
    return sorted(out)


def _device(folder: Path) -> str:
    try:
        d = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        return d["device_id"] if DEVICE_RE.match(d["device_id"]) else NO_NAME
    except (OSError, ValueError, KeyError, TypeError):      # the power went in the first seconds, or the card is failing
        return NO_NAME


def _content_id(folder: Path, files: list) -> str:
    """The same for every copy of a recording: the left camera's first list of frames, which holds its exact timings."""
    names = {f[0] for f in files}
    for first in ("mipi0/000000.csv", "mipi0/000000.csv.part", "mipi1/000000.csv", "mipi1/000000.csv.part"):
        if first in names:
            try:
                return hashlib.sha256((folder / first).read_bytes()).hexdigest()
            except OSError:
                pass
    return hashlib.sha256(repr([f[:2] for f in files]).encode()).hexdigest()


def _rows(path: Path, *columns: str) -> list[tuple[str, ...]]:
    """These columns of every complete line. The last line can be cut off in the middle."""
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        lines = csv.reader(fh)
        head = [c.strip() for c in next(lines, [])]
        at = [head.index(c) for c in columns]               # ValueError when there is no such column
        return [tuple(r[i].strip() for i in at) for r in lines if len(r) == len(head)]


def _last_seconds(folder: Path, rel: str) -> float:
    """Length of the last minute, which is mostly a shorter one."""
    try:
        t = _rows(folder / _list_of(rel), "frame_ns")
        return min(max((int(t[-1][0]) - int(t[0][0])) / 1e9, 0.0), 2 * MINUTE)
    except (OSError, ValueError, IndexError):
        return 0.0


def _list_of(rel: str) -> str:
    return rel.replace(".h264", ".csv")


def _day(files: list) -> str:
    """Roughly when it was recorded. Cards keep the date without a time zone, so it can be a day off."""
    t = _dt.datetime.fromtimestamp(min(f[2] for f in files) / 1e9, _dt.timezone.utc)
    return f"{t:%Y-%m-%d}" if t.year >= 2025 else NO_DATE


class CardReader:
    """Looks at recording folders again and again, and reads each one only once."""
    def __init__(self, settle_s: float):
        self.settle_s = settle_s
        self._seen: dict[str, list] = {}                    # folder -> [what is in it, since when, finished answer]

    def scan(self, roots) -> list:
        out, present = [], set()
        for root in roots:
            for folder in sessions(Path(root)):
                if str(folder) not in present:
                    present.add(str(folder))
                    try:
                        out += self._one(folder)
                    except OSError:                         # taken out this very moment
                        pass
        for gone in self._seen.keys() - present:
            del self._seen[gone]
        return out

    def _one(self, folder: Path) -> list:
        files = _files(folder)
        if not any(f[0].count("/") and ".log" not in f[0] for f in files):
            return []                                       # started, but nothing was recorded
        seen = self._seen.get(str(folder))
        if not seen or seen[0] != files:
            seen = self._seen[str(folder)] = [files, time.monotonic(), None]
        if seen[2] is None:
            # A card does not change while it is in a reader, but somebody may still be copying this folder from one.
            ready = time.monotonic() - seen[1] >= self.settle_s
            items = self._items(folder, files, ready)
            if not ready:
                return items
            seen[2] = items
        return seen[2]

    def _items(self, folder: Path, files: list, ready: bool) -> list:
        from .recordings import Item
        what = SESSION_RE.match(folder.name)[1].lower()
        serial, day = _device(folder), _day(files)
        cid = _content_id(folder, files) if ready else ""
        names = {f[0] for f in files}
        left = [f[0] for f in files if f[0].startswith("mipi0/") and ".h264" in f[0]] if what == "stereo" else []
        out = []
        for rel, size, mtime in files:
            fp = hashlib.sha256(f"{serial}\0{cid}\0{rel}\0{size}".encode()).hexdigest()[:20] if ready else f"arriving:{folder}/{rel}"
            seconds = None if rel not in left else MINUTE if rel != left[-1] else _last_seconds(folder, rel) if ready else 0.0
            frames = str(folder / _list_of(rel)) if rel.endswith(".h264") and _list_of(rel) in names else None
            out.append(Item(str(folder / rel), f"{what}-{cid[:12]}/{rel}", serial, "work" if what == "stereo" else "calib", size, mtime,
                            day, fp, ready, not rel.endswith(".part"), seconds, True, frames))
        return out


def check_video(path: str, frames: str, gate=lambda: None) -> str:
    """Reads a minute of video back and compares every frame with the checksum the headset wrote: "ok", "no checksums",
    or what is wrong. This finds a failing card. It says nothing about the picture. OSError when it cannot be read."""
    try:
        rows = [(int(o), int(n), c) for o, n, c in _rows(Path(frames), "offset", "length", "crc32")]
    except ValueError:
        return "no checksums"
    bad, at = 0, 0
    with open(path, "rb") as fh:
        for n, (offset, length, crc) in enumerate(rows):
            if n % 100 == 0:
                gate()
            if offset != at or length < 0:
                return f"the frame list does not fit the video from frame {n}"
            bad += not _same_crc(zlib.crc32(fh.read(length)), crc)
            at += length
        extra = os.path.getsize(path) - at
    if bad:
        return f"{bad} of {len(rows)} frames are damaged"
    return "ok" if extra == 0 else f"the video is {abs(extra)} bytes {'longer' if extra > 0 else 'shorter'} than its frame list"


def _same_crc(crc: int, written: str) -> bool:
    for base in (10, 16):
        try:
            if int(written, base) == crc:
                return True
        except ValueError:
            pass
    return False
