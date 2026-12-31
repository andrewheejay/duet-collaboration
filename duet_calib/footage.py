"""Is the work footage itself usable? Run at the site, before a card is wiped.

The board check says the cameras are where they should be. It says nothing about
the hours recorded in between: a lens can be covered by a cap, a headset can lie
on a bench for an hour, an encoder can drop frames, a file can be cut short. This
module looks at each recorded part of a shift (the ``work`` clips in the inbox)
and then at both headsets of a pair together, because an hour only counts when
both of them recorded it.

Two halves:

- ``check_footage`` opens one part and gives a report. It reads every timestamp
  but only looks at one picture every few seconds, so it keeps up with a shift.
- ``pair_days`` adds the reports up per pair and day, with no video opened.

The limits are starting values. The dropped-frame, motion-sensor and brightness
ones come from duetv0's take check; the rest are guesses until real factory
footage has been through here. They sit in ``FootageThresholds``, and each report
carries the ones it was judged by. No face is detected and no picture is saved.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .fleet import parse_iso, windows
from .sidecar import read_sidecar

LOOK_WIDTH = 320    # pictures are judged at this width: enough for dark, covered and still, and cheap


@dataclass
class FootageThresholds:
    look_every_s: float = 5.0            # one picture is looked at this often
    hands_every_s: float = 10.0
    max_dropped_fail: float = 0.05       # share of frames missing
    max_dropped_warn: float = 0.01
    max_gap_s: float = 0.5               # a hole this long is cut out of the usable time
    min_imu_coverage: float = 0.95       # share of the clip with motion-sensor readings
    max_imu_gap_s: float = 0.1
    max_skew_ms: float = 1.0             # left and right cameras fire together (hardware spec)
    min_brightness: float = 20.0         # mean grey level, 0 to 255: under this nothing can be seen
    warn_brightness: float = 40.0
    min_contrast: float = 10.0           # grey-level spread: a covered lens is flat even when it is not dark
    max_still_change: float = 0.8        # mean grey-level change between two looks: under this nothing moved
    min_still_s: float = 60.0            # a headset on a head never holds this still for this long
    min_usable_fail: float = 0.50        # share of the clip that is usable
    min_usable_warn: float = 0.80
    min_hands_warn: float = 0.30         # share of looks with a hand in view; never fails a clip on its own


# ---------------------------------------------------------------- files
def video_finished(path: str | Path) -> bool:
    """Is this mp4 or mov all there? Reads only the box sizes, so it costs nothing on a 2 GB file.

    An mp4 lists its parts with their lengths, and the index (``moov``) is written when the
    recording is closed. A half-copied file, one whose space was reserved before the copy (the size
    looks right from the first second), and a recording cut by a power loss all fail here.
    Other kinds of file cannot be told and count as finished."""
    path = Path(path)
    if path.suffix.lower() not in (".mp4", ".mov"):
        return True
    try:
        size, at, index = path.stat().st_size, 0, False
        with open(path, "rb") as fh:
            while at + 8 <= size:
                fh.seek(at)
                n, name = struct.unpack(">I4s", fh.read(8))
                if n == 1:
                    n = struct.unpack(">Q", fh.read(8))[0]
                elif n == 0:                    # "runs to the end of the file"
                    n = size - at
                if n < 8 or not all(32 <= c < 127 for c in name):
                    return False
                index |= name == b"moov"
                at += n
        return index and at == size
    except (OSError, struct.error):
        return False


def sha256(path: str | Path, chunk: int = 1 << 20, tick=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
            if tick:
                tick(len(block))
    return h.hexdigest()


# ---------------------------------------------------------------- timing
def timing(ts: np.ndarray, max_gap_s: float) -> dict:
    """Frame rate, missing frames and holes, from one camera's timestamps (seconds)."""
    rows = len(ts)
    ts = ts[np.isfinite(ts)]
    if len(ts) < 2:
        return {"frames": len(ts), "rows": rows, "duration_s": 0.0, "fps": None, "missing": 0, "dropped": 0.0, "gaps": [], "backwards": 0}
    d = np.diff(ts)
    step = float(np.median(d))
    if step <= 0:
        return {"frames": len(ts), "rows": rows, "duration_s": 0.0, "fps": None, "missing": 0, "dropped": 0.0, "gaps": [],
                "backwards": int((d <= 0).sum())}
    missing = int(np.maximum(np.round(d[d > 0] / step) - 1, 0).sum())
    holes = np.flatnonzero(d > max_gap_s)
    return {"frames": len(ts), "rows": rows, "duration_s": float(ts[-1] - ts[0] + step), "fps": 1.0 / step, "missing": missing,
            "dropped": missing / (missing + len(ts)), "backwards": int((d <= 0).sum()),
            "gaps": [[float(ts[i] - ts[0]), float(ts[i + 1] - ts[0])] for i in holes[:200]]}


def imu_coverage(path: str | Path, t0: float, duration_s: float, max_gap_s: float) -> dict:
    """How much of the clip the motion sensor covers. The file is a sidecar like the
    camera's: a header whose time column starts with ``t``, on the same host clock."""
    try:
        t = np.sort(read_sidecar(path)[0])
    except (OSError, ValueError, IndexError) as e:
        return {"present": True, "coverage": 0.0, "why": f"the file cannot be read ({e})"}
    t = t[np.isfinite(t)] - t0
    t = t[(t >= -1.0) & (t <= duration_s + 1.0)]
    if len(t) < 2:
        return {"present": True, "coverage": 0.0, "why": "it holds no readings from the time of this clip"}
    d = np.diff(t)
    return {"present": True, "coverage": float(min(d[d <= max_gap_s].sum() / max(duration_s, 1e-6), 1.0)),
            "rate_hz": float(1.0 / max(np.median(d), 1e-6))}


# ---------------------------------------------------------------- pictures
def _look(cap, frame: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    return img if ok and img is not None else None


def _small(img: np.ndarray) -> np.ndarray:
    h = max(int(img.shape[0] * LOOK_WIDTH / img.shape[1]), 1)
    return cv2.cvtColor(cv2.resize(img, (LOOK_WIDTH, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def merge(spans) -> list[list[float]]:
    """Sorted spans with overlaps joined."""
    out: list[list[float]] = []
    for a, b in sorted((a, b) for a, b in spans if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def subtract(span: tuple[float, float], holes) -> list[list[float]]:
    out, at = [], span[0]
    for a, b in merge(holes):
        if a > at:
            out.append([at, min(a, span[1])])
        at = max(at, b)
        if at >= span[1]:
            break
    if at < span[1]:
        out.append([at, span[1]])
    return [s for s in out if s[1] > s[0]]


def intersect(xs, ys) -> list[list[float]]:
    return merge([max(a, c), min(b, d)] for a, b in xs for c, d in ys if min(b, d) > max(a, c))


def _runs(flags: np.ndarray, at: np.ndarray, every: float) -> list[list[float]]:
    """Spans of time where ``flags`` holds; each look stands for the time up to the next one."""
    return merge([float(t), float(t) + every] for f, t in zip(flags, at) if f)


class HandFinder:
    """Counts pictures with a hand in them: MediaPipe's palm detector (Apache 2.0) run by OpenCV,
    so nothing extra is installed. (Google's own ``mediapipe`` package is not used: it contains
    code that reports usage to Google.) Optional: without the model file, hands are not looked for.

    It is a rough signal. It finds a hand that fills about a sixth of the picture's width or more, and has
    not been tried on headset footage or on gloves, so it can raise a note and never fails a clip."""

    MIN_SCORE = 0.5

    def __init__(self, model: str | Path | None):
        self.why, self.det = None, None
        if not model or not Path(model).exists():
            self.why = "the hand model is not installed"
            return
        try:
            self.det = cv2.dnn.readNet(str(model))
            self.sees_hand(np.zeros((192, 192, 3), np.uint8))
        except Exception as e:   # a bad model file must not stop the rest of the check
            self.det, self.why = None, f"the hand finder did not start ({type(e).__name__}: {str(e)[:120]})"

    def sees_hand(self, img: np.ndarray) -> bool:
        """The detector takes a small square, so the picture goes in as overlapping squares."""
        h, w = img.shape[:2]
        side = min(h, w)
        n = 1 if w <= side else int(np.ceil((w - side) / (0.5 * side))) + 1
        for x in np.linspace(0, w - side, n).astype(int):
            sq = cv2.resize(img[:side, x:x + side], (192, 192), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            self.det.setInput((sq.astype(np.float32) / 255.0)[None])
            score = next(o for o in self.det.forward(self.det.getUnconnectedOutLayersNames()) if o.shape[-1] == 1)
            if score.max() > np.log(self.MIN_SCORE / (1 - self.MIN_SCORE)):
                return True
        return False


# ---------------------------------------------------------------- one part
def check_footage(files: dict[str, str], th: FootageThresholds | None = None, hand_model=None,
                  progress=lambda msg, frac: None, checksums: bool = True) -> dict:
    """Report on one recorded part. ``files`` is a session's file list for one headset
    (``L``, ``R`` or ``SBS``, their ``_ts`` sidecars, ``imu``)."""
    th = th or FootageThresholds()
    fails, warns = [], []
    cams = ["SBS"] if "SBS" in files else ["L", "R"]
    name = {"L": "left", "R": "right", "SBS": "side-by-side"}
    rep: dict = {"schema": "duet.footage_check/1", "thresholds": dict(th.__dict__), "cameras": {}}
    damaged, times, looks, bad = [], {}, {}, []
    counts = {}

    for cam in cams:
        path = files[cam]
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if n else 0.0
        info = {"file": Path(path).name, "bytes": Path(path).stat().st_size, "frames_in_video": n,
                "size": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))] if n else None}
        rep["cameras"][cam] = info
        cap.release()
        if not n or not fps or not video_finished(path):
            damaged.append(cam)
            fails.append(f"the {name[cam]} camera file is damaged or cut short and cannot be read to the end")
            continue
        counts[cam] = n
        ts = None
        if files.get(cam + "_ts"):
            try:
                ts = read_sidecar(files[cam + "_ts"])[0]
            except (OSError, ValueError, IndexError) as e:
                warns.append(f"the {name[cam]} timestamp file cannot be read ({e})")
        info["has_timestamps"] = ts is not None and np.isfinite(ts).sum() > 1
        if not info["has_timestamps"]:
            ts = np.arange(n) / fps
        times[cam] = ts
        info.update(timing(ts, th.max_gap_s))
        if info["has_timestamps"] and abs(info["frames"] - n) > max(2, 0.001 * n):
            warns.append(f"the {name[cam]} video has {n} frames but its timestamp file has {info['frames']}")
        if info["backwards"]:
            fails.append(f"the {name[cam]} timestamps jump backwards {info['backwards']} times")
        if info["dropped"] > th.max_dropped_fail:
            fails.append(f"the {name[cam]} camera dropped {info['dropped']:.1%} of its frames (the limit is {th.max_dropped_fail:.0%})")
        elif info["dropped"] > th.max_dropped_warn:
            warns.append(f"the {name[cam]} camera dropped {info['dropped']:.1%} of its frames")

    main = next((c for c in cams if c in times), None)
    if main is None:
        rep.update(duration_s=0.0, usable_s=0.0, usable_spans=[], bad_spans=[])
        return _finish(rep, files, fails, warns, checksums, progress)
    if not all(rep["cameras"][c].get("has_timestamps") for c in times):
        warns.append("no per-frame timestamps: dropped frames cannot be seen and the two headsets cannot be lined up exactly")
    t0 = float(times[main][np.isfinite(times[main])][0])
    duration = rep["cameras"][main]["duration_s"]
    clocked = all(rep["cameras"][c].get("has_timestamps") for c in times)
    for cam, ts in times.items():
        # Everything is placed on the main camera's clock: the other one can start late or stop early.
        # (Without timestamps nothing says where, so both are taken to start together.)
        lead = float(ts[np.isfinite(ts)][0]) - t0 if clocked else 0.0
        end = lead + rep["cameras"][cam]["duration_s"]
        rep["cameras"][cam]["starts_s"] = round(lead, 3)
        bad += [[a + lead, b + lead] for a, b in rep["cameras"][cam]["gaps"]]
        bad += [span for span in ([0.0, min(lead, duration)], [max(end, 0.0), duration]) if span[1] - span[0] > th.max_gap_s]
    if damaged:
        bad.append([0.0, duration])       # one camera alone gives no depth
    elif len(cams) == 2:
        if abs(rep["cameras"]["R"]["duration_s"] - duration) > 1.0:
            warns.append(f"the left camera recorded {_mins(rep['cameras']['L']['duration_s'])} and the right {_mins(rep['cameras']['R']['duration_s'])}")
        if all(rep["cameras"][c]["has_timestamps"] for c in cams):
            l, r = (np.sort(times[c][np.isfinite(times[c])]) for c in cams)
            near = np.clip(np.searchsorted(r, l), 1, len(r) - 1)
            gap = np.minimum(np.abs(r[near] - l), np.abs(r[near - 1] - l))
            paired = gap < 0.4 * float(np.median(np.diff(l)))
            rep["pairing"] = {"frames_paired": float(paired.mean()),
                              "lr_skew_p95_ms": float(np.percentile(gap[paired], 95) * 1000) if paired.any() else None}
            if not paired.any() or paired.mean() < 0.95:
                fails.append(f"only {paired.mean():.0%} of left frames have a right frame taken at the same moment")
            elif rep["pairing"]["lr_skew_p95_ms"] > th.max_skew_ms:
                warns.append(f"left and right cameras fire {rep['pairing']['lr_skew_p95_ms']:.1f} ms apart (the limit is {th.max_skew_ms:g} ms)")

    # Look at one picture every few seconds.
    hands = HandFinder(hand_model)
    seen_hands, asked_hands = 0, 0
    for k, cam in enumerate(c for c in cams if c in times):
        ts = times[cam]
        want = np.arange(0.0, max(duration, 1e-3), th.look_every_s)
        fin = np.flatnonzero(np.isfinite(ts[:counts[cam]]))
        idx = fin[np.clip(np.searchsorted(ts[fin] - t0, want), 0, len(fin) - 1)] if len(fin) else np.array([], int)
        cap = cv2.VideoCapture(files[cam])
        rows, prev, lost, next_hand = [], None, 0, 0.0
        for j, f in enumerate(idx):
            img = _look(cap, int(f))
            if img is None:
                lost += 1
                rows.append((np.nan, np.nan, np.nan))
                prev = None
                continue
            g = _small(img[:, : img.shape[1] // 2] if cam == "SBS" else img)
            change = float(np.abs(g.astype(np.int16) - prev).mean()) if prev is not None else np.nan
            rows.append((float(g.mean()), float(g.std()), change))
            prev = g.astype(np.int16)
            if k == 0 and hands.det is not None and want[j] >= next_hand:
                next_hand = want[j] + th.hands_every_s
                asked_hands += 1
                seen_hands += hands.sees_hand(img[:, : img.shape[1] // 2] if cam == "SBS" else img)
            if j % 10 == 0:
                progress(f"looking at the {name[cam]} camera: {_mins(want[j])} of {_mins(duration)}",
                         (k + (j + 1) / max(len(idx), 1)) / len(times) * (0.7 if checksums else 0.95))
        cap.release()
        looks[cam] = np.array(rows, float).reshape(-1, 3)
        m = looks[cam]
        info = rep["cameras"][cam]
        at = want[: len(m)]
        every = min(th.look_every_s, duration)
        dark = m[:, 0] < th.min_brightness
        flat = ~dark & (m[:, 1] < th.min_contrast)
        # The first of two alike looks was still too, so a run reaches back one look.
        still = m[:, 2] < th.max_still_change
        still[:-1] |= still[1:].copy()
        spans = {"unreadable": _runs(np.isnan(m[:, 0]), at, every), "dark": _runs(dark, at, every), "covered": _runs(flat, at, every),
                 "still": [s for s in _runs(still & ~dark & ~flat, at, every) if s[1] - s[0] >= th.min_still_s]}
        info["brightness"] = float(np.nanmedian(m[:, 0])) if np.isfinite(m[:, 0]).any() else None
        info["seconds"] = {w: round(sum(min(b, duration) - a for a, b in s), 1) for w, s in spans.items()}
        for w, s in spans.items():
            bad += s
        words = {"unreadable": "cannot be read", "dark": "too dark to see anything, or the lens is covered",
                 "covered": "covered or fogged (nothing but one flat colour)"}
        for w, text in words.items():
            if info["seconds"][w]:
                warns.append(f"{name[cam]} camera: {_mins(info['seconds'][w])} {text}")
        if info["brightness"] is not None and th.min_brightness <= info["brightness"] < th.warn_brightness:
            warns.append(f"{name[cam]} camera: the picture is dark overall")
    still_s = max(rep["cameras"][c]["seconds"]["still"] for c in looks)
    if still_s:
        warns.append(f"nothing moves for {_mins(still_s)}: the headset was probably not being worn")
    rep["hands"] = ({"measured": True, "looks": asked_hands, "in_view": seen_hands / asked_hands} if asked_hands
                    else {"measured": False, "why": hands.why or "the clip is too short"})
    if asked_hands and seen_hands / asked_hands < th.min_hands_warn:
        warns.append(f"a hand is in view in only {seen_hands / asked_hands:.0%} of the pictures looked at; "
                     "check that the headset points at the work")

    if files.get("imu"):
        rep["imu"] = imu_coverage(files["imu"], t0, duration, th.max_imu_gap_s)
        if rep["imu"]["coverage"] < th.min_imu_coverage:
            fails.append(f"the motion sensor covers only {rep['imu']['coverage']:.0%} of this clip"
                         + (f": {rep['imu']['why']}" if rep["imu"].get("why") else ""))
    else:
        rep["imu"] = {"present": False, "coverage": None}
        warns.append("no motion-sensor file came with this clip")

    good = subtract((0.0, duration), bad)
    usable = sum(b - a for a, b in good)
    rep.update(duration_s=duration, usable_s=usable, usable_spans=[[round(a, 2), round(b, 2)] for a, b in good],
               bad_spans=[[round(a, 2), round(min(b, duration), 2)] for a, b in merge(bad) if a < duration])
    share = usable / duration if duration else 0.0
    if share < th.min_usable_fail:
        fails.append(f"only {share:.0%} of this clip is usable")
    elif share < th.min_usable_warn:
        warns.append(f"{share:.0%} of this clip is usable")
    return _finish(rep, files, fails, warns, checksums, progress)


def _finish(rep: dict, files: dict, fails: list, warns: list, checksums: bool, progress) -> dict:
    if checksums:
        rep["sha256"] = {}
        for k, f in enumerate(sorted(set(files.values()))):
            progress(f"fingerprinting {Path(f).name}", 0.7 + 0.3 * k / max(len(files), 1))
            rep["sha256"][Path(f).name] = sha256(f)
    rep.update(passed=not fails, verdict="fail" if fails else "warn" if warns else "good", reasons=fails, notes=warns, measured=True)
    return rep


def _mins(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


# ---------------------------------------------------------------- a day of a pair
def _wall_spans(rep: dict, key: str) -> list[list[float]]:
    """A report's spans as wall-clock seconds. ``key``: "all" or "usable". A part whose
    clock was wrong, or whose time is only the file date, cannot be placed next to the partner's."""
    if rep["_meta"].get("time_source") != "sidecar" or rep["_meta"].get("clock"):
        return []
    t0 = parse_iso(rep["_meta"]["recorded_utc"]).timestamp()
    if key == "all":
        return [[t0, t0 + rep.get("duration_s", 0.0)]] if rep.get("duration_s") else []
    return [[t0 + a, t0 + b] for a, b in rep.get("usable_spans", [])] if rep.get("passed") else []


def _hours(spans) -> float:
    return round(sum(b - a for a, b in spans) / 3600, 3)


def _by_day(spans, tz) -> dict[str, list[list[float]]]:
    """Spans cut at local midnight, by date."""
    out: dict[str, list[list[float]]] = {}
    for a, b in spans:
        while a < b:
            d = _dt.datetime.fromtimestamp(a, _dt.timezone.utc).astimezone(tz)
            # Naive midnight, then made local: right on the days the clocks change too.
            midnight = _dt.datetime.combine(d.date() + _dt.timedelta(days=1), _dt.time())
            stop = min(b, (midnight.replace(tzinfo=tz) if tz else midnight).timestamp())
            out.setdefault(d.date().isoformat(), []).append([a, stop])
            a = stop
    return out


def _same_clock(sync: dict, serial: str, rep: dict, at: float) -> bool:
    """Was this part recorded in the same boot of the headset as the sync? (See ``fleet._same_boot``.)"""
    s, r = (sync["_meta"].get("host_minus_wall_s") or {}).get(serial), rep["_meta"].get("host_minus_wall_s")
    far = abs(at - parse_iso(sync["_meta"]["recorded_utc"]).timestamp())
    return s is not None and r is not None and abs(s - r) <= 5.0 + 1e-4 * far


def _synced(a: str, b: str, footage: dict, syncs: list[dict]) -> tuple[list, list]:
    """(spans whose clocks were matched, those matched to within the goal).

    A sync gives the offset at one moment, and two headset clocks wander apart by milliseconds
    within minutes. So footage counts only between two good syncs, with neither headset
    restarted in between: the two offsets then give the one for every moment."""
    good = sorted((s for s in syncs if s.get("passed")), key=lambda s: s["_meta"]["recorded_utc"])
    when = [parse_iso(s["_meta"]["recorded_utc"]).timestamp() for s in good]
    every, close = [], []
    placed = lambda x: sorted(((*s, r) for r in footage.get(x, []) for s in _wall_spans(r, "all")), key=lambda p: p[0])
    parts_b, first = placed(b), 0
    longest = max((hi - lo for lo, hi, _ in parts_b), default=0.0)
    for a0, a1, ra in placed(a):
        while first < len(parts_b) and parts_b[first][0] + longest <= a0:
            first += 1                              # over before this part of A starts, and so before every later one
        for b0, b1, rb in parts_b[first:]:
            if b0 >= a1:
                break
            for lo, hi in intersect([[a0, a1]], [[b0, b1]]):
                ok = [k for k, s in enumerate(good) if _same_clock(s, a, ra, lo) and _same_clock(s, b, rb, lo)]
                for i, j in zip(ok, ok[1:]):
                    span = intersect([[lo, hi]], [[when[i], when[j]]])
                    every += span
                    if good[i].get("within_target") and good[j].get("within_target"):
                        close += span
    return merge(every), merge(close)


def pair_days(footage: dict[str, list[dict]], pairs, headset_reports, syncs, tz=None) -> list[dict]:
    """Per pair and day: how much both headsets recorded, and how much of it can be used.

    Each figure is what is left after one more test, so the biggest step down is the
    problem to fix: ``both`` (the partner recorded at the same time), ``usable`` (both
    clips passed and neither camera was covered or lying still), ``calibrated`` (both
    headsets passed a board check before and after), ``synced`` (the clocks were matched
    before and after, see ``_synced``). ``synced`` is the number of hours to count.

    Everything is matched on one timeline and only then cut into local days, so a
    night shift adds up the same as a day shift.

    ``headset_reports(serial)`` gives calibration reports, ``syncs(a, b)`` the pair's syncs."""
    out, certified, paired = [], {}, set()

    def cert(serial):
        if serial not in certified:
            certified[serial] = [[parse_iso(w["start"]).timestamp(), parse_iso(w["end"]).timestamp()]
                                 for w in windows(headset_reports(serial)) if w["status"] == "certified"]
        return certified[serial]

    def add(a, b, serials):
        of = lambda x, key: merge(s for r in footage.get(x, []) for s in _wall_spans(r, key))
        both = intersect(of(a, "all"), of(b, "all")) if b else []
        usable = intersect(of(a, "usable"), of(b, "usable")) if b else []
        calibrated = intersect(intersect(usable, cert(a)), cert(b)) if b else []
        good = syncs(a, b) if b else []
        matched, close = _synced(a, b, footage, good) if b else ([], [])
        synced = intersect(calibrated, matched)
        cut = {k: _by_day(v, tz) for k, v in (("both", both), ("usable", usable), ("calibrated", calibrated), ("synced", synced),
                                              ("close", intersect(synced, close)))}
        recorded = {x: _by_day(of(x, "all"), tz) for x in serials}
        starts: dict[str, list[dict]] = {}
        for x in serials:
            for r in footage.get(x, []):
                for s in _wall_spans(r, "all"):
                    starts.setdefault(next(iter(_by_day([s], tz))), []).append(r)
        for day in sorted({d for x in serials for d in recorded[x]}):
            h = {k: _hours(v.get(day, [])) for k, v in cut.items()}
            parts = starts.get(day, [])
            out.append({"a": a, "b": b, "day": day, "recorded_h": {x: _hours(recorded[x].get(day, [])) for x in serials},
                        "both_h": h["both"], "usable_h": h["usable"], "calibrated_h": h["calibrated"], "synced_h": h["synced"],
                        "sync_within_target": h["synced"] > 0 and h["close"] >= h["synced"],
                        "parts": len(parts), "parts_failed": sum(not r.get("passed") for r in parts)})

    for a, b in sorted({tuple(sorted(p)) for p in pairs}):
        if a in footage or b in footage:
            paired |= {a, b}
            add(a, b, (a, b))
    for x in sorted(set(footage) - paired):
        add(x, None, (x,))
    return sorted(out, key=lambda d: (d["day"], d["a"]), reverse=True)
