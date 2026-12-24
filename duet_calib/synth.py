"""Synthetic headsets with known ground truth.

Used by the tests, and handy for building the UI before hardware arrives:
``duetcal demo`` writes fake calibration and sync recordings you can feed
through the real pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .board import BoardSpec, board_image
from .detect import BoardDetector
from .sync import CODE_MOD
from .tagplan import SYNC_IDS
from .tags import tag_image


# --------------------------------------------------------------------------
# Camera model
# --------------------------------------------------------------------------
@dataclass
class SynthRig:
    size: tuple[int, int] = (1920, 1080)
    K_left: np.ndarray = field(default_factory=lambda: np.array([[700.0, 0, 962.0], [0, 700.0, 538.0], [0, 0, 1]]))
    D_left: np.ndarray = field(default_factory=lambda: np.array([-0.15, 0.03, 0.0004, -0.0003, 0.0]))
    K_right: np.ndarray = field(default_factory=lambda: np.array([[703.0, 0, 957.0], [0, 703.5, 542.0], [0, 0, 1]]))
    D_right: np.ndarray = field(default_factory=lambda: np.array([-0.145, 0.028, -0.0002, 0.0005, 0.0]))
    baseline_m: float = 0.060
    rot_deg: tuple[float, float, float] = (0.3, -0.5, 0.2)  # small mounting error

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.radians(np.array(self.rot_deg, float)).reshape(3, 1))[0]

    @property
    def T(self) -> np.ndarray:
        # Right camera sits +x of left, so a point's x is smaller in the right frame.
        return np.array([[-self.baseline_m], [0.0], [0.0]])

    def perturbed(self, extra_rot_deg=(0.0, 0.0, 0.0), extra_t_mm=(0.0, 0.0, 0.0)) -> "SynthRig":
        R = cv2.Rodrigues(np.radians(np.array(extra_rot_deg, float)).reshape(3, 1))[0] @ self.R
        new = SynthRig(self.size, self.K_left, self.D_left, self.K_right, self.D_right, self.baseline_m)
        new._R_override = R
        new._T_override = self.T + np.array(extra_t_mm, float).reshape(3, 1) / 1000
        return new


def _R(rig):
    return getattr(rig, "_R_override", rig.R)


def _T(rig):
    return getattr(rig, "_T_override", rig.T)


class PlaneRenderer:
    """A flat printed thing (the board, a tag) seen through the rig's lenses.

    ``M`` maps plane coordinates in metres to texture pixels. With
    ``mip=True`` the texture is shrunk before sampling when the plane is far
    away, so a small tag is averaged like a real sensor would instead of
    point-sampled."""

    def __init__(self, tex: np.ndarray, M: np.ndarray, rig: SynthRig, mip: bool = False):
        self.rig, self.mip = rig, mip
        self.tex, self.M, self.Minv = tex, M, np.linalg.inv(M)
        self._levels = {0: (tex, self.Minv)}
        w, h = rig.size
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
        self.ideal = {}
        for name, K, D in (("L", rig.K_left, rig.D_left), ("R", rig.K_right, rig.D_right)):
            crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-10)
            u = cv2.undistortPoints(pts, K, D, P=K, criteria=crit).reshape(-1, 2)
            # Distortion polynomials fold over at wide angles; keep only pixels
            # whose undistort -> redistort round trip is exact, else ghosts appear.
            n = np.linalg.solve(K, np.vstack([u.T, np.ones(len(u))])).T
            back, _ = cv2.projectPoints(n.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
            bad = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1) > 0.05
            z = np.ones(len(u), np.float32)
            z[bad] = np.nan
            self.ideal[name] = np.dstack([u.reshape(h, w, 2), z.reshape(h, w)])

    def _level(self, K, tb):
        """(texture, metres->texture inverse) shrunk so about 2 texture pixels land on one image pixel."""
        if not self.mip:
            return self._levels[0]
        per_px = abs(self.M[0, 0]) * float(tb.ravel()[2]) / float(K[0, 0])   # texture px per image px, facing the camera
        lv = int(max(0, np.floor(np.log2(max(per_px, 1e-9))) - 1))
        if lv not in self._levels:
            f = 2 ** lv
            tex = cv2.resize(self.tex, (self.tex.shape[1] // f, self.tex.shape[0] // f), interpolation=cv2.INTER_AREA)
            S = np.array([[1 / f, 0, 0.5 / f - 0.5], [0, 1 / f, 0.5 / f - 0.5], [0, 0, 1.0]])   # pixel centres
            self._levels[lv] = (tex, np.linalg.inv(S @ self.M))
        return self._levels[lv]

    def render(self, cam: str, K, Rb, tb, rng) -> np.ndarray:
        tex, Minv = self._level(K, tb)
        H = K @ np.column_stack([Rb[:, 0], Rb[:, 1], tb.ravel()]) @ Minv
        Hi = np.linalg.inv(H)
        g = self.ideal[cam] @ Hi.T
        # Rays that hit the plane behind the camera would mirror it.
        h_ray = self.ideal[cam].copy()
        h_ray[..., :2] = (h_ray[..., :2] - K[:2, 2]) / [K[0, 0], K[1, 1]]
        n_cam = Rb[:, 2]
        denom = h_ray @ n_cam
        lam = float(n_cam @ tb.ravel()) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
        g[(lam <= 0) | ~np.isfinite(lam)] = np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            mx = (g[..., 0] / g[..., 2]).astype(np.float32)
            my = (g[..., 1] / g[..., 2]).astype(np.float32)
        mx[~np.isfinite(mx)] = -1e4
        my[~np.isfinite(my)] = -1e4
        img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=110)
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        noise = rng.normal(0, 3.0, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


class _Renderer(PlaneRenderer):
    """The calibration board."""

    def __init__(self, spec: BoardSpec, rig: SynthRig, pps: int = 120):
        tex = board_image(spec, px_per_square=pps)
        pad = pps
        tex = cv2.copyMakeBorder(tex, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        # Board metres -> texture pixels, measured by detecting the texture itself.
        det = BoardDetector(spec, min_corners=4).detect(tex)
        M, _ = cv2.findHomography(det.obj_pts[:, :2], det.img_pts)
        self.center = det.obj_pts[:, :2].mean(0)
        super().__init__(tex, M, rig)


def _random_pose(rng, rig: SynthRig, center_xy: np.ndarray):
    """Board pose in the left camera, aimed somewhere across the view."""
    w, h = rig.size
    K = rig.K_left
    for _ in range(200):
        z = rng.uniform(0.25, 0.55)
        u = rng.uniform(0.12, 0.88) * w
        v = rng.uniform(0.12, 0.88) * h
        ray = np.linalg.inv(K) @ np.array([u, v, 1.0])
        c = ray * z
        ang = np.radians([rng.uniform(-40, 40), rng.uniform(-40, 40), rng.uniform(-25, 25)])
        Rb = cv2.Rodrigues(ang.reshape(3, 1))[0]
        tb = c.reshape(3, 1) - Rb @ np.array([[center_xy[0]], [center_xy[1]], [0.0]])
        # Board must face the camera.
        if (Rb @ np.array([0, 0, 1.0]))[2] < 0.3:
            continue
        return Rb, tb
    raise RuntimeError("could not sample a pose")


def render_calibration_session(spec: BoardSpec, rig: SynthRig, n_views: int, seed: int = 0):
    """Yield (index, t, left, right) like a real stereo recording."""
    rng = np.random.default_rng(seed)
    r = _Renderer(spec, rig)
    R, T = _R(rig), _T(rig)
    for i in range(n_views):
        Rb, tb = _random_pose(rng, rig, r.center)
        L = r.render("L", rig.K_left, Rb, tb, rng)
        Rr, tr = R @ Rb, R @ tb + T
        Rimg = r.render("R", rig.K_right, Rr, tr, rng)
        yield i, i / 30.0, cv2.cvtColor(L, cv2.COLOR_GRAY2BGR), cv2.cvtColor(Rimg, cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------
# Headband tags
# --------------------------------------------------------------------------
def rig_calibration(rig: SynthRig, serial: str | None = None) -> dict:
    """The calibration a perfect run on this rig would save (same JSON layout)."""
    R, T = _R(rig), _T(rig)
    return {
        "schema": "duet.stereo_calibration/1", "serial": serial, "image_size": list(rig.size), "model": "standard",
        "board": BoardSpec().to_dict(),
        "left": {"K": rig.K_left.tolist(), "D": rig.D_left.tolist(), "rms_px": 0.0, "views": 0, "coverage": 1.0},
        "right": {"K": rig.K_right.tolist(), "D": rig.D_right.tolist(), "rms_px": 0.0, "views": 0, "coverage": 1.0},
        "stereo": {"R": R.tolist(), "T_m": T.ravel().tolist(), "baseline_mm": float(np.linalg.norm(T) * 1000),
                   "rms_px": 0.0, "views": 0},
        "passed": True, "reasons": [],
    }


class TagRenderer(PlaneRenderer):
    """One headband tag of a given size, with its white border."""

    def __init__(self, tag_id: int, size_m: float, rig: SynthRig, cell_px: int = 48):
        tex = tag_image(tag_id, cell_px=cell_px, quiet_cells=2)
        s = 8 * cell_px / size_m                                  # texture px per metre
        c = (tex.shape[0] - 1) / 2.0                              # tag centre, pixel-centre coordinates
        super().__init__(tex, np.array([[s, 0, c], [0, s, c], [0, 0, 1.0]]), rig, mip=True)


def random_tag_poses(rng, n: int, z_m=(0.8, 1.0), tilt_deg: float = 20.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Tag poses (R, t) in the left camera: the partner standing ``z_m`` in front
    (measured along the camera axis), head moving a little."""
    out = []
    for _ in range(n):
        z = rng.uniform(*z_m)
        ang = np.radians([rng.uniform(-tilt_deg, tilt_deg), rng.uniform(-tilt_deg, tilt_deg), rng.uniform(-8, 8)])
        t = np.array([[rng.uniform(-0.25, 0.25) * z], [rng.uniform(-0.15, 0.15) * z], [z]])
        out.append((cv2.Rodrigues(ang.reshape(3, 1))[0], t))
    return out


def render_tag_session(tag_id: int, size_m: float, rig: SynthRig, poses, seed: int = 0):
    """Yield (index, t, left, right): the headset looking at a tag held at each pose in turn."""
    rng = np.random.default_rng(seed)
    r = TagRenderer(tag_id, size_m, rig)
    R, T = _R(rig), _T(rig)
    for i, (Rb, tb) in enumerate(poses):
        L = r.render("L", rig.K_left, Rb, tb, rng)
        Rimg = r.render("R", rig.K_right, R @ Rb, R @ tb + T, rng)
        yield i, i / 30.0, cv2.cvtColor(L, cv2.COLOR_GRAY2BGR), cv2.cvtColor(Rimg, cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------
# Sync simulation
# --------------------------------------------------------------------------
@dataclass
class SynthClock:
    fps: float = 60.0
    offset_s: float = 0.0      # headset clock reading at true time 0
    rate_ppm: float = 0.0      # clock runs fast by this much
    phase_s: float = 0.0       # when the first frame fires (true time)
    exposure_s: float = 0.008


def simulate_codes(clock: SynthClock, start_true_s: float, dur_s: float,
                   period_ms: float = 70.0, screen_hz: float = 120.0,
                   fail_rate: float = 0.05, misread_rate: float = 0.005,
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (headset timestamp, decoded code) as a camera would produce them."""
    rng = np.random.default_rng(seed)
    period = period_ms / 1000.0
    n = int(dur_s * clock.fps)
    t_true = start_true_s + clock.phase_s + np.arange(n) / clock.fps
    ts, codes = [], []

    def shown(t):
        t_v = np.floor(t * screen_hz) / screen_hz   # screen only changes at vsync
        return int(np.floor(t_v / period)) % CODE_MOD

    for t in t_true:
        a, b = shown(t), shown(t + clock.exposure_s)
        if a != b:
            r = rng.random()
            c = a if r < 0.35 else b if r < 0.7 else -1     # mixed exposure
        else:
            c = a
        if c >= 0 and rng.random() < fail_rate:
            c = -1
        if c >= 0 and rng.random() < misread_rate:
            c = int(rng.integers(0, CODE_MOD))
        t_head = clock.offset_s + (t + clock.exposure_s / 2) * (1 + clock.rate_ppm * 1e-6)
        ts.append(t_head)
        codes.append(c)
    return np.array(ts), np.array(codes)


def render_sync_video(path: str | Path, clock: SynthClock, start_true_s: float, dur_s: float,
                      period_ms: float = 70.0, size=(640, 360), seed: int = 0) -> np.ndarray:
    """Write a small video of the sync screen as seen by a headset; returns timestamps."""
    rng = np.random.default_rng(seed)
    period = period_ms / 1000.0
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), clock.fps, size)
    n = int(dur_s * clock.fps)
    ts = []
    side = int(h * 0.55)
    for k in range(n):
        t = start_true_s + clock.phase_s + k / clock.fps
        code = int(np.floor(np.floor((t + clock.exposure_s / 2) * 120) / 120 / period)) % CODE_MOD
        m = tag_image(SYNC_IDS.start + code, cell_px=side // 8, quiet_cells=1)
        frame = np.full((h, w), 60, np.uint8)
        jitter = rng.integers(-6, 7, 2)
        y0 = (h - m.shape[0]) // 2 + jitter[1]
        x0 = (w - m.shape[1]) // 2 + jitter[0]
        frame[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
        frame = cv2.GaussianBlur(frame, (0, 0), 1.0)
        vw.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        ts.append(clock.offset_s + (t + clock.exposure_s / 2) * (1 + clock.rate_ppm * 1e-6))
    vw.release()
    return np.array(ts)
