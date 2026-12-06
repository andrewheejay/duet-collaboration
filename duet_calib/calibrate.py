"""Full stereo calibration from a recorded calibration session."""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from . import __version__
from .board import BoardSpec
from .detect import BoardDetector, CoverageTracker, Detection, common

MODELS = {
    "standard": 0,                               # k1 k2 p1 p2 k3
    "rational": cv2.CALIB_RATIONAL_MODEL,        # + k4 k5 k6, better for ~120 deg lenses
}


@dataclass
class Thresholds:
    min_views: int = 15
    max_mono_rms_px: float = 0.8
    max_stereo_rms_px: float = 1.0
    max_epipolar_px: float = 0.6     # median |y_left - y_right| after rectification
    min_coverage: float = 0.6        # fraction of image grid cells with corners
    baseline_mm: tuple[float, float] | None = None  # (expected, tolerance) if known


@dataclass
class View:
    frame: int
    t: float
    left: Detection
    right: Detection


@dataclass
class CalibResult:
    data: dict
    passed: bool
    reasons: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.data, indent=2))


# --------------------------------------------------------------------------
def collect_views(frames: Iterable[tuple[int, float, np.ndarray, np.ndarray]],
                  detector: BoardDetector, min_common: int = 10,
                  progress=None) -> tuple[list[View], tuple[int, int], list[Detection], list[Detection]]:
    """Detect the board in every stereo frame.

    Returns stereo views (board seen by both), image size, and the per-camera
    detections (which include frames where only one camera saw the board;
    those still help intrinsics).
    """
    views, only_l, only_r = [], [], []
    size = None
    for k, (i, t, L, R) in enumerate(frames):
        size = (L.shape[1], L.shape[0])
        dl, dr = detector.detect(L), detector.detect(R)
        if dl is not None:
            only_l.append(dl)
        if dr is not None:
            only_r.append(dr)
        if dl is not None and dr is not None:
            cl, cr = common(dl, dr)
            if len(cl) >= min_common:
                views.append(View(i, t, cl, cr))
        if progress:
            progress(k, len(views))
    if size is None:
        raise ValueError("No frames read.")
    return views, size, only_l, only_r


def _view_features(det: Detection, size) -> np.ndarray:
    w, h = size
    c = det.img_pts.mean(0) / [w, h]
    hull = cv2.convexHull(det.img_pts.reshape(-1, 1, 2))
    area = np.sqrt(cv2.contourArea(hull) / (w * h))
    # Perspective cue: homography board->image; its projective terms grow with tilt.
    H, _ = cv2.findHomography(det.obj_pts[:, :2], det.img_pts)
    tilt = np.zeros(2) if H is None else np.clip(H[2, :2] / (abs(H[2, 2]) + 1e-9), -50, 50) / 10.0
    return np.array([c[0], c[1], area * 1.5, tilt[0], tilt[1]])


def select_diverse(dets: list, size, key=lambda d: d, n: int = 40) -> list:
    """Farthest-point sampling on position, size and tilt; drops blurry frames first."""
    if len(dets) <= n:
        return list(dets)
    sharp = np.array([key(d).sharpness for d in dets])
    keep = sharp >= 0.35 * np.median(sharp)
    pool = [d for d, k in zip(dets, keep) if k]
    if len(pool) <= n:
        return pool
    F = np.array([_view_features(key(d), size) for d in pool])
    chosen = [int(np.argmax([len(key(d)) for d in pool]))]
    dist = np.linalg.norm(F - F[chosen[0]], axis=1)
    while len(chosen) < n:
        j = int(np.argmax(dist))
        chosen.append(j)
        dist = np.minimum(dist, np.linalg.norm(F - F[j], axis=1))
    return [pool[j] for j in chosen]


def _mono(dets: list[Detection], size, flags) -> tuple[float, np.ndarray, np.ndarray, list[Detection], np.ndarray]:
    def run(ds):
        obj = [d.obj_pts.reshape(-1, 1, 3) for d in ds]
        img = [d.img_pts.reshape(-1, 1, 2) for d in ds]
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-9)
        rms, K, D, rv, tv, _, _, per = cv2.calibrateCameraExtended(obj, img, size, None, None, flags=flags, criteria=crit)
        return rms, K, D, per.reshape(-1)

    rms, K, D, per = run(dets)
    # One round of per-view outlier rejection.
    thr = max(3.0 * np.median(per), 0.5)
    good = [d for d, e in zip(dets, per) if e <= thr]
    if len(good) < len(dets) and len(good) >= 8:
        rms, K, D, per = run(good)
        dets = good
    return rms, K, D, dets, per


def _coverage(dets: list[Detection], size) -> float:
    cov = CoverageTracker(size)
    for d in dets:
        cov.add(d)
    return cov.fraction


def _rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


def calibrate_stereo(views: list[View], size: tuple[int, int],
                     mono_left: list[Detection], mono_right: list[Detection],
                     spec: BoardSpec, model: str = "rational",
                     thresholds: Thresholds | None = None,
                     serial: str | None = None, max_views: int = 40) -> CalibResult:
    th = thresholds or Thresholds()
    flags = MODELS[model]
    reasons = []

    if len(views) < th.min_views:
        reasons.append(f"only {len(views)} stereo views; need {th.min_views}")
        if len(views) < 6:
            return CalibResult({"error": "not enough views"}, False, reasons)

    # 1) Intrinsics per camera, from all frames that camera saw.
    selL = select_diverse(mono_left, size, n=max_views)
    selR = select_diverse(mono_right, size, n=max_views)
    rmsL, KL, DL, usedL, _ = _mono(selL, size, flags)
    rmsR, KR, DR, usedR, _ = _mono(selR, size, flags)

    # 2) Extrinsics with intrinsics fixed, from views both cameras saw.
    sv = select_diverse(views, size, key=lambda v: v.left, n=max_views)

    def stereo(vs):
        obj = [v.left.obj_pts.reshape(-1, 1, 3) for v in vs]
        il = [v.left.img_pts.reshape(-1, 1, 2) for v in vs]
        ir = [v.right.img_pts.reshape(-1, 1, 2) for v in vs]
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-10)
        R0, T0 = np.eye(3), np.zeros((3, 1))
        out = cv2.stereoCalibrateExtended(obj, il, ir, KL, DL, KR, DR, size, R0, T0,
                                          flags=cv2.CALIB_FIX_INTRINSIC | flags, criteria=crit)
        rms, R, T, per = out[0], out[5], out[6], out[-1]
        return rms, R, T, np.asarray(per).reshape(len(vs), -1).max(1)

    rmsS, R, T, per = stereo(sv)
    thr = max(3.0 * np.median(per), 0.6)
    good = [v for v, e in zip(sv, per) if e <= thr]
    if 8 <= len(good) < len(sv):
        rmsS, R, T, per = stereo(good)
        sv = good

    # 3) Rectification and an epipolar check on the actual corners.
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, DL, KR, DR, size, R, T, alpha=0)
    ydiff = []
    for v in sv:
        ul = cv2.undistortPoints(v.left.img_pts.reshape(-1, 1, 2), KL, DL, R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(v.right.img_pts.reshape(-1, 1, 2), KR, DR, R=R2, P=P2).reshape(-1, 2)
        ydiff.append(np.abs(ul[:, 1] - ur[:, 1]))
    epi = float(np.median(np.concatenate(ydiff)))

    covL, covR = _coverage(usedL, size), _coverage(usedR, size)
    baseline_mm = float(np.linalg.norm(T) * 1000)

    if rmsL > th.max_mono_rms_px:
        reasons.append(f"left camera error {rmsL:.2f} px > {th.max_mono_rms_px}")
    if rmsR > th.max_mono_rms_px:
        reasons.append(f"right camera error {rmsR:.2f} px > {th.max_mono_rms_px}")
    if rmsS > th.max_stereo_rms_px:
        reasons.append(f"stereo error {rmsS:.2f} px > {th.max_stereo_rms_px}")
        if rmsS > 10 * th.max_stereo_rms_px and max(rmsL, rmsR) <= th.max_mono_rms_px:
            reasons.append("each camera is fine alone but they disagree badly: left and right frames are "
                           "probably mismatched (a dropped frame); pair them with the timestamp sidecars")
    if epi > th.max_epipolar_px:
        reasons.append(f"rectified row mismatch {epi:.2f} px > {th.max_epipolar_px}")
    if min(covL, covR) < th.min_coverage:
        reasons.append(f"coverage {min(covL, covR):.0%} < {th.min_coverage:.0%}; move the board into the corners")
    if th.baseline_mm is not None:
        exp, tol = th.baseline_mm
        if abs(baseline_mm - exp) > tol:
            reasons.append(f"baseline {baseline_mm:.1f} mm, expected {exp}+/-{tol} mm; check square size")

    data = {
        "schema": "duet.stereo_calibration/1",
        "software": f"duet_calib {__version__}",
        "serial": serial,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "image_size": list(size),
        "model": model,
        "board": spec.to_dict(),
        "left": {"K": KL.tolist(), "D": DL.ravel().tolist(), "rms_px": rmsL, "views": len(usedL), "coverage": covL},
        "right": {"K": KR.tolist(), "D": DR.ravel().tolist(), "rms_px": rmsR, "views": len(usedR), "coverage": covR},
        "stereo": {
            "R": R.tolist(), "T_m": T.ravel().tolist(),
            "baseline_mm": baseline_mm, "rotation_deg": _rot_deg(R),
            "rms_px": float(rmsS), "views": len(sv), "epipolar_median_px": epi,
            "frames_used": [int(v.frame) for v in sv],
        },
        "rectification": {"R1": R1.tolist(), "R2": R2.tolist(), "P1": P1.tolist(), "P2": P2.tolist(), "Q": Q.tolist()},
        "thresholds": {k: v for k, v in th.__dict__.items()},
    }
    passed = not reasons
    data["passed"] = passed
    data["reasons"] = reasons
    return CalibResult(data, passed, reasons)


def load_calibration(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    for cam in ("left", "right"):
        d[cam]["K"] = np.array(d[cam]["K"], float)
        d[cam]["D"] = np.array(d[cam]["D"], float)
    d["stereo"]["R"] = np.array(d["stereo"]["R"], float)
    d["stereo"]["T_m"] = np.array(d["stereo"]["T_m"], float).reshape(3, 1)
    return d
