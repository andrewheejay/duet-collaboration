"""The one parser for headset timestamp sidecars (``*.ts.csv``).

Both the frame loader (``io.load_timestamps``) and the dashboard's wall-clock
anchor (``fleet.read_sidecar_anchor``) read sidecars through here, so a unit
or column rule can never differ between them.

Accepted: ``#`` comment lines (``# key=value`` is kept as metadata, e.g.
``wall_clock_at_start_ns``), then either bare numbers (seconds, last column)
or a header row. Header names containing 'ms', 'us' or 'ns' set the unit,
otherwise seconds. With a ``frame`` column, missing frame numbers become NaN
so indices still line up with the video.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_META_RE = re.compile(r"^#\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\S+)")


def read_sidecar(path: str | Path) -> tuple[np.ndarray, dict[str, str]]:
    """(timestamps in seconds, ``# key=value`` metadata). Raises ValueError if empty."""
    raw = [l.strip() for l in Path(path).read_text().splitlines()]
    meta = {m[1]: m[2] for m in map(_META_RE.match, raw) if m}
    lines = [l for l in raw if l and not l.startswith("#")]
    if not lines:
        raise ValueError(f"{path}: no timestamps")
    header = lines[0].lower()
    if not any(ch.isalpha() for ch in header):
        return np.array([float(r.split(",")[-1]) for r in lines]), meta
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
        return out, meta
    return t, meta


def sidecar_anchor(path: str | Path) -> tuple[int, int] | None:
    """(wall_clock_at_start_ns, first host timestamp in ns), or None if either is missing."""
    try:
        t, meta = read_sidecar(path)
        wall = int(meta["wall_clock_at_start_ns"])
    except (OSError, ValueError, KeyError):
        return None
    ok = t[np.isfinite(t)]
    return (wall, int(round(float(ok[0]) * 1e9))) if len(ok) else None
