"""Frame sources: videos, side-by-side videos, or image folders.

Every source yields (frame_index, timestamp_s, image). Timestamps come from a
per-frame CSV when the headset logs one (preferred), else index / fps.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_timestamps(path: str | Path | None) -> np.ndarray | None:
    """Per-frame timestamps, returned in seconds, one entry per video frame.

    Accepts the headset sidecar format (``frame,t_host_ns`` with optional
    ``#`` comment lines such as the wall-clock anchor), a single ``t_ms`` /
    ``t_s`` column, or bare numbers. Column names containing 'ms', 'us' or
    'ns' set the unit; otherwise seconds. With a ``frame`` column, missing
    frame numbers become NaN so indices still line up with the video.
    """
    if path is None:
        return None
    lines = [l.strip() for l in Path(path).read_text().splitlines()]
    lines = [l for l in lines if l and not l.startswith("#")]
    header = lines[0].lower()
    if not any(ch.isalpha() for ch in header):
        return np.array([float(r.split(",")[-1]) for r in lines])
    cols = [c.strip() for c in header.split(",")]
    tcol = next((i for i, c in enumerate(cols) if c.startswith("t") or "time" in c), len(cols) - 1)
    name = cols[tcol]
    scale = 1e-3 if "ms" in name else 1e-6 if "us" in name else 1e-9 if "ns" in name else 1.0
    rows = [r.split(",") for r in lines[1:]]
    t = np.array([float(r[tcol]) for r in rows]) * scale
    if "frame" in cols:
        fcol = cols.index("frame")
        idx = np.array([int(r[fcol]) for r in rows])
        out = np.full(int(idx.max()) + 1, np.nan)
        out[idx] = t
        return out
    return t


def _iter_video(path: Path) -> Iterator[tuple[int, float | None, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield i, (i / fps if fps > 0 else None), img
        i += 1
    cap.release()


def _iter_folder(path: Path) -> Iterator[tuple[int, float | None, np.ndarray]]:
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)
    for i, f in enumerate(files):
        yield i, None, cv2.imread(str(f), cv2.IMREAD_COLOR)


def iter_frames(path: str | Path, timestamps: str | Path | None = None,
                fps: float | None = None, step: int = 1,
                max_frames: int | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
    path = Path(path)
    ts = load_timestamps(timestamps)
    src = _iter_folder(path) if path.is_dir() else _iter_video(path)
    n = 0
    for i, t, img in src:
        if i % step:
            continue
        if ts is not None:
            if i >= len(ts):
                break
            t = float(ts[i])
            if not np.isfinite(t):
                continue  # frame missing from the sidecar
        elif fps:
            t = i / fps
        elif t is None:
            t = float(i)  # unknown rate: index as time; fine for calibration
        yield i, t, img
        n += 1
        if max_frames and n >= max_frames:
            break


class PairingStats:
    """What happened while pairing two separately encoded camera files."""

    def __init__(self):
        self.paired = 0
        self.left_only = 0
        self.right_only = 0
        self.skew_s: list[float] = []
        self.paired_by = "frame index"

    def to_dict(self) -> dict:
        sk = np.abs(np.array(self.skew_s))
        return {
            "paired_frames": self.paired,
            "paired_by": self.paired_by,
            "left_frames_without_partner": self.left_only,
            "right_frames_without_partner": self.right_only,
            "lr_skew_median_ms": float(np.median(sk) * 1000) if len(sk) else None,
            "lr_skew_max_ms": float(np.max(sk) * 1000) if len(sk) else None,
        }


def iter_stereo(left: str | Path | None = None, right: str | Path | None = None,
                sbs: str | Path | None = None, timestamps: str | Path | None = None,
                fps: float | None = None, step: int = 1,
                max_frames: int | None = None,
                left_timestamps: str | Path | None = None,
                right_timestamps: str | Path | None = None,
                stats: PairingStats | None = None,
                tolerance_s: float | None = None) -> Iterator[tuple[int, float, np.ndarray, np.ndarray]]:
    """Yield (left_frame_index, t, left_img, right_img).

    - ``sbs``: one video with left|right side by side.
    - ``left`` + ``right`` + per-camera timestamp sidecars (the production
      headset): frames are paired by timestamp, so a frame dropped by one
      encoder is skipped instead of shifting every later pair. Pass a
      ``PairingStats`` to see how many were dropped and the L/R skew.
    - ``left`` + ``right`` without sidecars: paired by frame index (only
      safe when you know no frame was dropped).
    """
    st = stats if stats is not None else PairingStats()
    if sbs is not None:
        for i, t, img in iter_frames(sbs, timestamps, fps, step, max_frames):
            w = img.shape[1] // 2
            st.paired += 1
            yield i, t, img[:, :w], img[:, w:]
        return
    if left is None or right is None:
        raise ValueError("Give either sbs, or both left and right.")

    if left_timestamps is None or right_timestamps is None:
        gl = iter_frames(left, timestamps, fps, step, max_frames)
        gr = iter_frames(right, timestamps, fps, step, max_frames)
        while True:
            x, y = next(gl, None), next(gr, None)
            if x is None or y is None:
                # One file ran out first: count what is left so a dropped
                # frame shows up in the report instead of silently mispairing.
                st.left_only += (x is not None) + sum(1 for _ in gl)
                st.right_only += (y is not None) + sum(1 for _ in gr)
                return
            (i, t, a), (j, _, b) = x, y
            if i != j:
                raise ValueError("Left/right frame indices diverged; are the files from the same session?")
            st.paired += 1
            yield i, t, a, b

    # Timestamp pairing: walk both files once, match nearest within tolerance.
    st.paired_by = "timestamp"
    tl = load_timestamps(left_timestamps)
    tr = load_timestamps(right_timestamps)
    if tolerance_s is None:
        d = np.diff(tl[np.isfinite(tl)])
        tolerance_s = 0.4 * float(np.median(d)) if len(d) else 0.005
    gl = iter_frames(left, left_timestamps)
    gr = iter_frames(right, right_timestamps)
    r = next(gr, None)
    n_out = 0
    for i, t, a in gl:
        while r is not None and r[1] < t - tolerance_s:
            st.right_only += 1
            r = next(gr, None)
        if r is None or abs(r[1] - t) > tolerance_s:
            st.left_only += 1
            continue
        st.paired += 1
        st.skew_s.append(r[1] - t)
        j, tr_, b = r
        r = next(gr, None)
        if (st.paired - 1) % step:
            continue
        yield i, t, a, b
        n_out += 1
        if max_frames and n_out >= max_frames:
            return
    while r is not None:
        st.right_only += 1
        r = next(gr, None)
