"""Fill an inbox with two days of synthetic uploads from a small fleet.

Known answers, so you can see every state the dashboard has:

- HB-0041: calibrated, passes three checks, then gets bumped 0.2 degrees on
  day 2. Day 2's end check fails, so that window is "affected".
- HB-0042: calibrated, passes every check, but day 2's end check barely
  shows the board. That is a "redo" (nothing was measured), so day 2 stays
  "open" instead of turning "affected".
- HB-0043: never calibrated; its check clip cannot be scored.
- HB-0041 + HB-0042 are a pair: syncs at both day starts. Headset B's
  clock is 2.5 s ahead and runs 20 ppm fast.
- The pair also does a pose check at both day starts: each sees the other's
  headband tag (HB-0041 wears tag 50, HB-0042 wears tag 51) from 0.90 m on
  day 1 and 1.10 m on day 2.

Files use the production format: separate L/R mp4s plus ``.ts.csv`` sidecars
with a wall-clock anchor. The right encoder drops one frame in each
calibration clip.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import cv2

from .board import BoardSpec
from .synth import (SynthClock, SynthRig, random_tag_poses, render_calibration_session, render_sync_video,
                    render_tag_session)
from .tagplan import DEFAULT_TAG_MM, HEADBAND_IDS

FPS = 60
HOLD = 3  # each board pose is held for 3 frames, as a person holding a board would


def _sidecar(path: Path, wall: _dt.datetime, host_ns: list[int]) -> None:
    rows = [f"# wall_clock_at_start_ns={int(wall.timestamp() * 1e9)}", "frame,t_host_ns"]
    rows += [f"{k},{t}" for k, t in enumerate(host_ns)]
    path.write_text("\n".join(rows) + "\n")


def _stereo_clip(out: Path, name: str, spec: BoardSpec, rig: SynthRig, n_views: int, seed: int,
                 wall: _dt.datetime, drop_right: bool) -> None:
    wl = cv2.VideoWriter(str(out / f"{name}_L.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, rig.size)
    wr = cv2.VideoWriter(str(out / f"{name}_R.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, rig.size)
    tl, tr = [], []
    host0 = 5_000_000_000 + seed * 1_000_000  # boot-relative host clock
    k = 0
    for i, _, L, R in render_calibration_session(spec, rig, n_views, seed=seed):
        for _ in range(HOLD):
            t = host0 + int(k * 1e9 / FPS)
            wl.write(L)
            tl.append(t)
            if not (drop_right and k == (n_views * HOLD) // 2):
                wr.write(R)
                tr.append(t + 300_000)  # 0.3 ms exposure skew, inside the 1 ms spec
            k += 1
    wl.release()
    wr.release()
    _sidecar(out / f"{name}_L.ts.csv", wall, tl)
    _sidecar(out / f"{name}_R.ts.csv", wall, tr)


def _sync_clip(out: Path, name: str, clock: SynthClock, true_start: float, origin: _dt.datetime) -> None:
    ts = render_sync_video(out / f"{name}_L.mp4", clock, true_start, 10)
    wall = origin + _dt.timedelta(seconds=true_start + clock.phase_s)
    _sidecar(out / f"{name}_L.ts.csv", wall, [int(t * 1e9) for t in ts])


def _pose_clip(out: Path, name: str, rig: SynthRig, tag_id: int, range_m: float, n_views: int, seed: int,
               wall: _dt.datetime, size_mm: float = DEFAULT_TAG_MM) -> None:
    """A headset looking at its partner, who wears ``tag_id``, from ``range_m`` away."""
    import numpy as np
    wl = cv2.VideoWriter(str(out / f"{name}_L.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, rig.size)
    wr = cv2.VideoWriter(str(out / f"{name}_R.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, rig.size)
    host0 = 5_000_000_000 + seed * 1_000_000
    ts = []
    poses = random_tag_poses(np.random.default_rng(seed), n_views, z_m=(range_m, range_m))
    for _, _, L, R in render_tag_session(tag_id, size_mm / 1000, rig, poses, seed=seed):
        for _ in range(HOLD):
            wl.write(L)
            wr.write(R)
            ts.append(host0 + int(len(ts) * 1e9 / FPS))
    wl.release()
    wr.release()
    _sidecar(out / f"{name}_L.ts.csv", wall, ts)
    _sidecar(out / f"{name}_R.ts.csv", wall, [t + 300_000 for t in ts])


def make_demo_fleet(inbox: str | Path, now: _dt.datetime | None = None, quick: bool = False, log=print) -> Path:
    out = Path(inbox)
    out.mkdir(parents=True, exist_ok=True)
    now = now or _dt.datetime.now(_dt.timezone.utc)
    day1 = (now - _dt.timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)
    if day1 + _dt.timedelta(hours=34) > now:  # keep every event in the past
        day1 -= _dt.timedelta(days=1)
    day2 = day1 + _dt.timedelta(days=1)
    h = lambda base, hours: base + _dt.timedelta(hours=hours)

    spec = BoardSpec()
    rig41 = SynthRig()
    rig42 = SynthRig(rot_deg=(-0.2, 0.4, 0.1), baseline_m=0.0605)
    n_cal, n_chk = (24, 8) if quick else (40, 10)

    plan = [
        ("HB-0041_calib", rig41, n_cal, 1, h(day1, -0.5), True),
        ("HB-0042_calib", rig42, n_cal, 2, h(day1, -0.4), True),
        ("HB-0041_check_d1start", rig41, n_chk, 11, h(day1, 0.0), False),
        ("HB-0042_check_d1start", rig42, n_chk, 12, h(day1, 0.05), False),
        ("HB-0041_check_d1end", rig41, n_chk, 13, h(day1, 9.0), False),
        ("HB-0042_check_d1end", rig42, n_chk, 14, h(day1, 9.05), False),
        ("HB-0041_check_d2start", rig41, n_chk, 15, h(day2, 0.0), False),
        ("HB-0042_check_d2start", rig42, n_chk, 16, h(day2, 0.05), False),
        ("HB-0041_check_d2end", rig41.perturbed((0.2, 0, 0)), n_chk, 17, h(day2, 9.0), False),  # bumped
        ("HB-0042_check_d2end", rig42, 3, 19, h(day2, 9.05), False),  # board barely in view: a redo, not a fail
        ("HB-0043_check_d2start", SynthRig(), n_chk, 18, h(day2, 0.1), False),
    ]
    if quick:
        plan = [p for p in plan if "d1end" not in p[0] and "HB-0043" not in p[0] and p[0] != "HB-0042_check_d2end"]
    for name, rig, n, seed, wall, drop in plan:
        log(f"  rendering {name} ({n} board poses)")
        _stereo_clip(out, name, spec, rig, n, seed, wall, drop_right=drop)

    # Pair syncs. "True time" 0 is `origin`; B is 2.5 s ahead and 20 ppm fast.
    origin = h(day1, -1.0)
    A = SynthClock(fps=60.0, offset_s=1000.0, phase_s=0.004)
    B = SynthClock(fps=59.94, offset_s=1002.5, rate_ppm=20.0, phase_s=0.011)
    for tag, at in (("d1start", h(day1, 0.02)), ("d2start", h(day2, 0.02))):
        t = (at - origin).total_seconds()
        log(f"  rendering sync {tag}")
        _sync_clip(out, f"HB-0041_sync_{tag}", A, t, origin)
        _sync_clip(out, f"HB-0042_sync_{tag}", B, t + 0.4, origin)
    # Pair pose checks: each headset sees the other's headband tag. Ids follow the
    # dashboard's own rule (lowest free id in serial order): HB-0041 -> 50, HB-0042 -> 51.
    tag41, tag42 = HEADBAND_IDS.start, HEADBAND_IDS.start + 1
    for tag, at, dist, seed in (("d1start", h(day1, 0.03), 0.90, 31), ("d2start", h(day2, 0.03), 1.10, 33)):
        log(f"  rendering pose {tag}")
        _pose_clip(out, f"HB-0041_pose_{tag}", rig41, tag42, dist, 12, seed, at)
        _pose_clip(out, f"HB-0042_pose_{tag}", rig42, tag41, dist, 12, seed + 1, at)
    log(f"wrote demo uploads to {out}")
    return out
