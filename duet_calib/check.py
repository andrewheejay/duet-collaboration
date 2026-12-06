"""Quick drift check: is a saved calibration still valid for this headset?

Run at the start and end of every shift on a ~20 s clip of the board.
It answers one question: have the two cameras moved relative to each other
(or has a lens shifted) since the last full calibration?
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import cv2
import numpy as np

from . import __version__
from .calibrate import View, _rot_deg, select_diverse


@dataclass
class CheckThresholds:
    max_rotation_drift_deg: float = 0.10   # Amol's "0.1 degree" failure mode
    max_baseline_drift_mm: float = 1.0
    max_cross_err_px: float = 1.5          # left pose predicts right corners
    max_reproj_px: float = 1.0             # each camera alone (intrinsics still fine?)
    min_views: int = 5


def _pnp(det, K, D):
    ok, rv, tv = cv2.solvePnP(det.obj_pts, det.img_pts, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rv, tv = cv2.solvePnPRefineLM(det.obj_pts, det.img_pts, K, D, rv, tv)
    proj, _ = cv2.projectPoints(det.obj_pts, rv, tv, K, D)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - det.img_pts) ** 2, 1))))
    return rv, tv, err


def quick_check(calib: dict, views: list[View], size, thresholds: CheckThresholds | None = None) -> dict:
    th = thresholds or CheckThresholds()
    KL, DL = calib["left"]["K"], calib["left"]["D"]
    KR, DR = calib["right"]["K"], calib["right"]["D"]
    R0, T0 = calib["stereo"]["R"], calib["stereo"]["T_m"]

    per_frame = []
    for v in views:
        pl = _pnp(v.left, KL, DL)
        pr = _pnp(v.right, KR, DR)
        if pl is None or pr is None:
            continue
        rvl, tvl, el = pl
        Rl = cv2.Rodrigues(rvl)[0]
        # Predict right corners from the left pose and the stored extrinsics.
        Rp = R0 @ Rl
        tp = R0 @ tvl + T0
        proj, _ = cv2.projectPoints(v.right.obj_pts, cv2.Rodrigues(Rp)[0], tp, KR, DR)
        cross = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - v.right.img_pts) ** 2, 1))))
        per_frame.append({"frame": v.frame, "reproj_left_px": el, "reproj_right_px": pr[2], "cross_px": cross})

    reasons = []
    if len(per_frame) < th.min_views:
        return {"passed": False, "reasons": [f"board seen clearly in only {len(per_frame)} frames; need {th.min_views}"],
                "frames": per_frame}

    # Re-estimate extrinsics on this clip with intrinsics fixed. Much more
    # precise than any single frame, which is what lets us see 0.1 degree.
    sv = select_diverse(views, size, key=lambda v: v.left, n=30)
    obj = [v.left.obj_pts.reshape(-1, 1, 3) for v in sv]
    il = [v.left.img_pts.reshape(-1, 1, 2) for v in sv]
    ir = [v.right.img_pts.reshape(-1, 1, 2) for v in sv]
    flags = cv2.CALIB_FIX_INTRINSIC | (cv2.CALIB_RATIONAL_MODEL if len(DL) >= 8 else 0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-10)
    out = cv2.stereoCalibrate(obj, il, ir, KL, DL, KR, DR, size, R0.copy(), T0.copy(), flags=flags, criteria=crit)
    R1, T1 = out[5], out[6]
    rot_drift = _rot_deg(R1 @ R0.T)
    base0 = float(np.linalg.norm(T0) * 1000)
    base1 = float(np.linalg.norm(T1) * 1000)

    cross = float(np.median([f["cross_px"] for f in per_frame]))
    rl = float(np.median([f["reproj_left_px"] for f in per_frame]))
    rr = float(np.median([f["reproj_right_px"] for f in per_frame]))

    if rot_drift > th.max_rotation_drift_deg:
        reasons.append(f"cameras rotated {rot_drift:.3f} deg relative to each other (limit {th.max_rotation_drift_deg})")
    if abs(base1 - base0) > th.max_baseline_drift_mm:
        reasons.append(f"baseline changed {base1 - base0:+.2f} mm (limit {th.max_baseline_drift_mm})")
    if cross > th.max_cross_err_px:
        reasons.append(f"left-to-right prediction off by {cross:.2f} px (limit {th.max_cross_err_px})")
    if max(rl, rr) > th.max_reproj_px:
        reasons.append(f"single-camera error {max(rl, rr):.2f} px; a lens or focus may have moved")

    return {
        "schema": "duet.calibration_check/1",
        "software": f"duet_calib {__version__}",
        "serial": calib.get("serial"),
        "calibration_created_utc": calib.get("created_utc"),
        "checked_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "passed": not reasons,
        "action": "OK to record" if not reasons else "Recalibrate this headset before recording",
        "reasons": reasons,
        "rotation_drift_deg": rot_drift,
        "baseline_mm_saved": base0,
        "baseline_mm_now": base1,
        "cross_err_median_px": cross,
        "reproj_left_median_px": rl,
        "reproj_right_median_px": rr,
        "frames_scored": len(per_frame),
        "frames": per_frame,
    }
