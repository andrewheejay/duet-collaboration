"""Time sync between two headsets (and between L/R inside one headset).

How it works
------------
A phone or laptop shows a full-screen AprilTag (family 36h11, ids 150 to 586,
see ``tagplan``) whose id counts up every ``period_ms``. Both workers look at the screen together for about 10 s.
Every camera frame decodes the code it saw. The moment the code changes
from n-1 to n is a physical event that both headsets observed, so matching
those change moments across the two recordings gives the clock offset.

The screen's own timing errors cancel out, because both headsets see the
same transitions. Only the camera frame period limits precision, and that
averages down over many transitions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from .tagplan import SYNC_IDS
from .tags import family_dictionary, tag_cells

CODE_MOD = len(SYNC_IDS)  # 437 codes; code n is shown as tag id SYNC_IDS.start + n
DEFAULT_PERIOD_MS = 70.0  # deliberately not a multiple of 16.67 ms (60 fps)


def wrap_s(period_ms: float = DEFAULT_PERIOD_MS) -> float:
    """How long until the code repeats (30.6 s at 70 ms). A rough guess of the
    clock offset has to be right to within half of this."""
    return CODE_MOD * period_ms / 1000.0


# --------------------------------------------------------------------------
# Display page
# --------------------------------------------------------------------------
def _marker_bits() -> list[str]:
    """The 6 x 6 data bits of every sync tag, row by row ("1" = white)."""
    out = []
    for i in SYNC_IDS:
        inner = tag_cells(i)[1:7, 1:7]
        out.append("".join("1" if v > 127 else "0" for v in inner.flatten()))
    return out


def write_sync_page(out_html: str | Path, period_ms: float = DEFAULT_PERIOD_MS) -> Path:
    bits = _marker_bits()
    html = _SYNC_HTML.replace("__BITS__", json.dumps(bits)).replace("__PERIOD__", str(float(period_ms)))
    out = Path(out_html)
    out.write_text(html, encoding="utf-8")
    return out


_SYNC_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Duet sync display</title>
<style>
  html,body{margin:0;height:100%;background:#fff;font-family:system-ui,sans-serif;overflow:hidden}
  #wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%}
  canvas{image-rendering:pixelated}
  #hud{position:fixed;bottom:8px;left:0;right:0;text-align:center;color:#666;font-size:13px}
  button{position:fixed;top:10px;right:10px;font-size:15px;padding:8px 12px}
</style></head><body>
<div id="wrap"><canvas id="c"></canvas></div>
<div id="hud">Both workers look at this screen together for 10 seconds. Max brightness.</div>
<button id="fs">Full screen</button>
<script>
const BITS = __BITS__;
const PERIOD = __PERIOD__;
const c = document.getElementById('c'), ctx = c.getContext('2d');
let cell = 0, last = -1;
function size(){
  const s = Math.floor(Math.min(innerWidth, innerHeight) * 0.9);
  cell = Math.floor(s / 10);         // 6 bits + black border + white quiet zone each side
  c.width = c.height = cell * 10;
  last = -1;
}
function draw(n){
  ctx.fillStyle = '#fff'; ctx.fillRect(0,0,c.width,c.height);
  ctx.fillStyle = '#000'; ctx.fillRect(cell, cell, cell*8, cell*8);
  const b = BITS[n];
  for (let i=0;i<36;i++){
    if (b[i] === '1'){ ctx.fillStyle='#fff'; ctx.fillRect((2+(i%6))*cell, (2+Math.floor(i/6))*cell, cell, cell); }
  }
}
function tick(now){
  const n = Math.floor(now / PERIOD) % BITS.length;
  if (n !== last){ draw(n); last = n; }
  requestAnimationFrame(tick);
}
addEventListener('resize', size); size(); requestAnimationFrame(tick);
document.getElementById('fs').onclick = () => document.documentElement.requestFullscreen && document.documentElement.requestFullscreen();
if ('wakeLock' in navigator) { navigator.wakeLock.request('screen').catch(()=>{}); }
</script></body></html>
"""


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------
class CodeReader:
    def __init__(self):
        self.det = cv2.aruco.ArucoDetector(family_dictionary(), cv2.aruco.DetectorParameters())

    def read(self, img: np.ndarray) -> int | None:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        best, best_area = None, 0.0
        if ids is None:
            return None
        for c, i in zip(corners, np.asarray(ids).reshape(-1)):
            if int(i) not in SYNC_IDS:
                continue  # the partner's headband tag or the board in view is not a sync code
            # Biggest sync tag wins (the sync screen should dominate the view).
            area = cv2.contourArea(c.reshape(-1, 2).astype(np.float32))
            if area > best_area:
                best, best_area = int(i) - SYNC_IDS.start, area
        return best


def read_codes(frames: Iterable[tuple[int, float, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Return (timestamps_s, codes) where code is -1 when nothing decoded."""
    reader = CodeReader()
    ts, codes = [], []
    for _, t, img in frames:
        c = reader.read(img)
        ts.append(t)
        codes.append(-1 if c is None else c)
    return np.asarray(ts, float), np.asarray(codes, int)


# --------------------------------------------------------------------------
# Transitions and offset
# --------------------------------------------------------------------------
def unwrap_codes(ts: np.ndarray, codes: np.ndarray, period_s: float) -> np.ndarray:
    """Turn codes (which repeat every CODE_MOD) into a continuous count; misreads become -1.

    Every true reading satisfies code ~= t / period + phase (mod CODE_MOD) for one
    shared phase. We find that phase by voting, so a single misread (even the
    very first frame) cannot derail the rest.
    """
    out = np.full(len(codes), -1, dtype=np.int64)
    ok = codes >= 0
    if not ok.any():
        return out
    est = ts[ok] / period_s
    delta = np.mod(codes[ok] - est, CODE_MOD)
    hist, edges = np.histogram(delta, bins=CODE_MOD, range=(0, CODE_MOD))
    # Smooth circularly so a phase sitting on a bin edge still wins.
    smooth = hist + np.roll(hist, 1) + np.roll(hist, -1)
    phase = edges[int(np.argmax(smooth))] + 0.5
    near = delta[np.abs(((delta - phase + CODE_MOD / 2) % CODE_MOD) - CODE_MOD / 2) <= 2.5]
    phase = float(np.median(near)) if len(near) else phase

    idx = np.flatnonzero(ok)
    prev = -np.inf
    for i in idx:
        c, e = codes[i], ts[i] / period_s
        u = c + CODE_MOD * round((e + phase - c) / CODE_MOD)
        if abs(u - (e + phase)) > 2.5 or u < prev:
            continue  # misdecode
        out[i] = u
        prev = u
    return out


def transitions(ts: np.ndarray, ucodes: np.ndarray, max_gap_s: float | None = None) -> dict[int, tuple[float, float]]:
    """Map code n -> (estimated time it appeared, half-width uncertainty).

    Uses only clean steps where consecutive decoded frames show n-1 then n.
    """
    idx = np.flatnonzero(ucodes >= 0)
    out: dict[int, tuple[float, float]] = {}
    for a, b in zip(idx[:-1], idx[1:]):
        ca, cb = ucodes[a], ucodes[b]
        if cb != ca + 1:
            continue
        ta, tb = ts[a], ts[b]
        if max_gap_s is not None and tb - ta > max_gap_s:
            continue
        out[int(cb)] = (0.5 * (ta + tb), 0.5 * (tb - ta))
    return out


@dataclass
class OffsetResult:
    offset_ms: float          # t_B - t_A for the same physical instant
    std_err_ms: float         # scatter of the code changes; does NOT see a phase lock, so never use it alone
    bound_ms: float           # half a frame of the slower camera
    rate_ppm: float           # (B clock rate / A clock rate - 1) * 1e6; noisy over 10 s
    n_transitions: int
    residual_rms_ms: float
    span_s: float
    code_shift: int           # how B's code numbering was aligned to A's
    notes: list[str] = field(default_factory=list)
    n_alignments: int = 1     # how many whole-cycle alignments fit; above 1 the coarse guess decided
    fps_a: float = 0.0        # measured frame rate of each recording
    fps_b: float = 0.0
    expected_error_ms: float = float("inf")  # 95% of syncs filmed this way are within this (see expected_error_ms)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def estimate_offset(
    ts_a: np.ndarray, codes_a: np.ndarray,
    ts_b: np.ndarray, codes_b: np.ndarray,
    period_ms: float = DEFAULT_PERIOD_MS,
    coarse_offset_s: float = 0.0,
    fit_rate: bool = False,
) -> OffsetResult:
    """Estimate clock offset between two recordings of the same sync display.

    ``coarse_offset_s`` is a rough guess of t_B - t_A (e.g. from device RTCs).
    It only resolves the wrap ambiguity of the code (it repeats every
    ``wrap_s()``, 30.6 s), so it needs to be right to within about +/-15 s.

    The guess is not needed only when the two looks at the screen TOGETHER,
    from the first one starting to the last one stopping, fit inside one
    cycle. That is about what was looked at, not how long each clip is:

    - When the two looks together cover more than one cycle and overlap, more
      than one alignment fits (``n_alignments`` > 1) and the result is only as
      good as the guess: a caller with no real guess must not trust it.
    - When they do not overlap at all (one worker looked after the other),
      only a wrong alignment may fit, with ``n_alignments`` == 1 and an offset
      a whole cycle or more out. Nothing in the codes shows that: a caller
      with a real guess must compare the offset with it.
    """
    period_s = period_ms / 1000.0
    ua = unwrap_codes(ts_a, codes_a, period_s)
    ub = unwrap_codes(ts_b, codes_b, period_s)
    tra = transitions(ts_a, ua)
    trb = transitions(ts_b, ub)
    if not tra or not trb:
        raise ValueError("No clean code transitions found in one of the recordings.")

    # Align the two numberings. Each wrap is CODE_MOD codes. Choose the shift
    # whose implied offset is closest to the coarse guess and has overlap.
    # Every shift that lets the two recordings share a code is tried: a guess
    # from the middles of the two recordings misses the true one when one
    # headset watched the screen minutes longer than the other.
    a_keys = np.array(sorted(tra))
    b_keys = np.array(sorted(trb))
    best = None
    n_alignments = 0
    k_first = int(np.ceil((a_keys[0] - b_keys[-1]) / CODE_MOD))
    k_last = int(np.floor((a_keys[-1] - b_keys[0]) / CODE_MOD))
    for k in range(k_first, k_last + 1):
        shift = k * CODE_MOD
        common = np.intersect1d(a_keys, b_keys + shift)
        if len(common) < 5:
            continue
        n_alignments += 1
        ta = np.array([tra[c][0] for c in common])
        tb = np.array([trb[c - shift][0] for c in common])
        off = float(np.median(tb - ta))
        score = abs(off - coarse_offset_s)
        if best is None or score < best[0]:
            best = (score, shift, common, ta, tb)
    if best is None:
        raise ValueError("The two recordings do not share enough sync codes. Did both workers look at the screen at the same time?")
    _, shift, common, ta, tb = best

    notes = []
    # A code change is only known to lie between two frames, so the offset read from one change can
    # be off by up to half a frame of each camera, in either direction. Everything inside that is a
    # valid reading and must stay in the mean; only a misread code lands outside it. (A tighter
    # limit throws away one whole side when the two cameras run at the same rate, and shifts the
    # answer by up to half a frame.)
    frame_a, frame_b = float(np.median(np.diff(ts_a))), float(np.median(np.diff(ts_b)))
    honest = 1.05 * max(frame_a, frame_b)
    # Robust fit with one round of outlier rejection.
    keep = np.ones(len(common), bool)
    for _ in range(2):
        if fit_rate and keep.sum() >= 10:
            A = np.vstack([ta[keep] - ta[keep].mean(), np.ones(keep.sum())]).T
            coef, *_ = np.linalg.lstsq(A, tb[keep], rcond=None)
            slope, icpt = coef
            pred = slope * (ta - ta[keep].mean()) + icpt
            offset_center = icpt - ta[keep].mean()  # value of tb - ta at mean ta
        else:
            slope = 1.0
            d = tb - ta
            offset_center = float(np.median(d[keep]))
            pred = ta + offset_center
        resid = tb - pred
        mad = np.median(np.abs(resid[keep] - np.median(resid[keep]))) + 1e-9
        new_keep = np.abs(resid - np.median(resid[keep])) < max(5 * 1.4826 * mad, honest)
        if new_keep.sum() == keep.sum():
            break
        keep = new_keep
    if (~keep).sum():
        notes.append(f"dropped {(~keep).sum()} outlier transitions")

    d = (tb - ta)[keep]
    if fit_rate and keep.sum() >= 10:
        offset = float(offset_center)
        resid = (tb - pred)[keep]
    else:
        offset = float(np.mean(d))
        resid = d - offset
    n = int(keep.sum())
    rms = float(np.sqrt(np.mean(resid ** 2)))
    # Transitions are not independent (frame phases drift slowly against the
    # screen), so use an effective sample size; calibrated in simulation.
    se = rms / np.sqrt(max(n / 8.0, 1.0))
    span = float(ta[keep].max() - ta[keep].min())
    if span < 5:
        notes.append("short sync window; look at the screen for at least 10 s")
    if n < 30:
        notes.append("few clean transitions; check screen brightness and distance")

    return OffsetResult(
        offset_ms=offset * 1000.0,
        std_err_ms=se * 1000.0,
        bound_ms=0.5 * max(frame_a, frame_b) * 1000.0,
        rate_ppm=(slope - 1.0) * 1e6,
        n_transitions=n,
        residual_rms_ms=rms * 1000.0,
        span_s=span,
        code_shift=int(shift),
        notes=notes,
        n_alignments=n_alignments,
        fps_a=1.0 / frame_a,
        fps_b=1.0 / frame_b,
        expected_error_ms=expected_error_ms(1.0 / frame_a, 1.0 / frame_b, span, period_ms, n_used=n),
    )


def expected_error_ms(fps_a: float, fps_b: float, span_s: float, period_ms: float = DEFAULT_PERIOD_MS,
                      screen_hz: tuple = (60.0, 120.0), trials: int = 200, n_used: int | None = None) -> float:
    """How far off a sync filmed at these frame rates can be: 95% of them are closer than this.

    The scatter inside one recording cannot show this. A phone redraws 60 or 120 times a
    second, so a camera at exactly 30 or 60 fps catches the code changes at the same few
    points of its frame every time, and the mean keeps the same error however long the
    workers look. A rate that is not a clean fraction of 60 (29 or 59 fps) slides past the
    screen and averages out. So the recording is replayed here with random starting points
    and the error is counted; the worse of the two common screens is returned.
    ``n_used`` is how many code changes were really read, when some were missed."""
    period, exposure = period_ms / 1000.0, 0.008
    rng = np.random.default_rng(0)      # same rates in, same number out
    n = max(int(span_s / period), 2)
    worst = 0.0
    for hz in screen_hz:
        start = rng.uniform(0, 600, (trials, 1))
        change = np.ceil((np.floor(start / period) + 1 + np.arange(n)) * period * hz - 1e-6) / hz
        read = []
        for fps in (fps_a, fps_b):
            phase = rng.uniform(0, 1 / fps, (trials, 1))
            # Within the exposure of one frame both codes are on the sensor and either can win.
            seen = change - exposure / 2 + rng.uniform(-exposure / 2, exposure / 2, change.shape)
            first = np.ceil((seen - phase) * fps)
            read.append(phase + (first - 0.5) / fps)
        used = rng.random(change.shape) < min((n_used or n) / n, 1.0)
        used[:, 0] = True
        err = np.abs(np.average(read[1] - read[0], axis=1, weights=used))
        worst = max(worst, float(np.percentile(err, 95)))
    return worst * 1000.0



def lr_consistency(codes_l: Sequence[int], codes_r: Sequence[int]) -> dict:
    """Inside one headset: fraction of frames where L and R read different codes.

    With hardware-triggered cameras this should be ~0. A few mismatches right
    at code changes are normal with rolling shutter.
    """
    cl = np.asarray(codes_l)
    cr = np.asarray(codes_r)
    both = (cl >= 0) & (cr >= 0)
    if both.sum() == 0:
        return {"frames_both_decoded": 0, "mismatch_rate": None}
    mism = (cl[both] != cr[both]).mean()
    return {"frames_both_decoded": int(both.sum()), "mismatch_rate": float(mism)}
