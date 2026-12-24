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
    return _parse(Path(path).read_text(encoding="utf-8", errors="replace"), path)


def _parse(text: str, path) -> tuple[np.ndarray, dict[str, str]]:
    raw = [l.strip() for l in text.splitlines()]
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
        with open(path, "rb") as fh:
            head = fh.read(HEAD_BYTES)
        if len(head) == HEAD_BYTES:
            # Both numbers are at the top, and a 30-minute sidecar has 54,000 rows: the inbox is
            # looked through every few seconds, so only the top is read. The last line may be cut.
            try:
                found = _anchor(*_parse(head[:head.rfind(b"\n") + 1].decode("utf-8", "replace"), path))
                if found:
                    return found
            except (ValueError, KeyError, IndexError):
                pass    # a long header: read it all
        return _anchor(*read_sidecar(path))
    except (OSError, ValueError, KeyError, IndexError):
        return None


HEAD_BYTES = 4096


def _anchor(t: np.ndarray, meta: dict[str, str]) -> tuple[int, int] | None:
    ok = t[np.isfinite(t)]
    return (int(meta["wall_clock_at_start_ns"]), int(round(float(ok[0]) * 1e9))) if len(ok) else None
