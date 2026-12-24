"""Ground-truth tests on synthetic headsets. Run: python -m pytest -q"""
import numpy as np
import pytest

from duet_calib.board import BoardSpec
from duet_calib.calibrate import calibrate_stereo, collect_views, load_calibration
from duet_calib.check import quick_check
from duet_calib.detect import BoardDetector
from duet_calib.sync import CODE_MOD, estimate_offset, lr_consistency, unwrap_codes
from duet_calib.synth import SynthClock, SynthRig, render_calibration_session, simulate_codes

SPEC = BoardSpec()


@pytest.fixture(scope="module")
def calib(tmp_path_factory):
    rig = SynthRig()
    det = BoardDetector(SPEC)
    views, size, ml, mr = collect_views(render_calibration_session(SPEC, rig, 30, seed=5), det)
    res = calibrate_stereo(views, size, ml, mr, SPEC, serial="TEST")
    path = tmp_path_factory.mktemp("c") / "calib.json"
    res.save(path)
    return rig, res, load_calibration(path)


def test_calibration_recovers_truth(calib):
    rig, res, cal = calib
    assert res.passed, res.reasons
    assert abs(cal["stereo"]["baseline_mm"] - 60.0) < 0.3
    R = cal["stereo"]["R"]
    import cv2
    err = np.degrees(np.linalg.norm(cv2.Rodrigues(R @ rig.R.T)[0]))
    assert err < 0.02
    assert abs(cal["left"]["K"][0, 0] - rig.K_left[0, 0]) < 2.0


@pytest.mark.parametrize("rot,trans,should_pass", [
    ((0, 0, 0), (0, 0, 0), True),
    ((0.2, 0, 0), (0, 0, 0), False),      # the 0.1 degree class of failure
    ((0, 0, 0), (2.0, 0, 0), False),      # 2 mm baseline change
])
def test_quick_check_flags_drift(calib, rot, trans, should_pass):
    rig, _, cal = calib
    det = BoardDetector(SPEC)
    views, size, _, _ = collect_views(render_calibration_session(SPEC, rig.perturbed(rot, trans), 10, seed=9), det)
    rep = quick_check(cal, views, size)
    assert rep["passed"] == should_pass, rep["reasons"]


def test_measured_square_scales_baseline():
    # Printer shrank the board 2%: if you calibrate with the nominal size the
    # baseline comes out 2% wrong; with the measured size it is right.
    s = SPEC.with_measured_square(29.4)
    assert abs(s.square_mm - 29.4) < 1e-9
    assert abs(s.marker_mm - SPEC.marker_mm * 0.98) < 1e-9


def test_sync_offset_accuracy():
    rng = np.random.default_rng(0)
    errs = []
    for trial in range(15):
        off = rng.uniform(-30, 30)
        A = SynthClock(fps=60.0, offset_s=100.0, phase_s=rng.uniform(0, 1 / 60))
        B = SynthClock(fps=59.94, offset_s=100.0 + off, phase_s=rng.uniform(0, 1 / 60))
        start = rng.uniform(0, 300)
        ta, ca = simulate_codes(A, start, 10, seed=trial)
        tb, cb = simulate_codes(B, start + 0.3, 10, seed=trial + 50)
        r = estimate_offset(ta, ca, tb, cb, coarse_offset_s=off + rng.uniform(-10, 10))
        errs.append(abs(r.offset_ms - off * 1000))
    assert max(errs) < 8.4  # within half a frame at 60 fps


def test_unwrap_survives_bad_first_read():
    ts = np.arange(300) / 60.0
    codes = (np.floor(ts / 0.07).astype(int) + CODE_MOD - 10) % CODE_MOD   # wraps past the last code
    codes[0] = 123                                            # garbage first read
    codes[50] = 7                                             # garbage later
    u = unwrap_codes(ts, codes, 0.07)
    assert u[0] == -1 and u[50] == -1
    good = u[u >= 0]
    assert np.all(np.diff(good) >= 0) and good.max() - good.min() > 50
    assert (u >= 0).sum() >= 290          # the wrap itself is followed, not thrown away as misreads


def test_lr_consistency():
    assert lr_consistency([1, 2, 3, -1], [1, 2, 3, 4])["mismatch_rate"] == 0
    assert lr_consistency([1, 2, 3, 4], [2, 3, 4, 5])["mismatch_rate"] == 1


def test_pairing_survives_dropped_frame(tmp_path):
    """Two separately encoded files (production headset): a frame dropped by
    one encoder must not shift every later left/right pair."""
    import cv2
    from duet_calib.io import PairingStats, iter_stereo
    L, R = tmp_path / "L", tmp_path / "R"
    L.mkdir(); R.mkdir()
    period = 1 / 60
    left_t, right_t = [], []
    r_i = 0
    for k in range(20):
        img = np.full((8, 8, 3), k * 10, np.uint8)       # frame number is the pixel value
        cv2.imwrite(str(L / f"{k:03d}.png"), img)
        left_t.append(k * period)
        if k == 7:
            continue                                      # right encoder dropped frame 7
        cv2.imwrite(str(R / f"{r_i:03d}.png"), img)
        right_t.append(k * period + 0.0004)               # 0.4 ms exposure skew
        r_i += 1
    for name, ts in (("L.csv", left_t), ("R.csv", right_t)):
        lines = ["# wall_clock_at_start_ns=1765000000000000000", "frame,t_host_ns"]
        lines += [f"{i},{int(t * 1e9)}" for i, t in enumerate(ts)]
        (tmp_path / name).write_text("\n".join(lines))
    st = PairingStats()
    pairs = list(iter_stereo(left=L, right=R, left_timestamps=tmp_path / "L.csv",
                             right_timestamps=tmp_path / "R.csv", stats=st))
    assert st.paired == 19 and st.left_only == 1 and st.right_only == 0
    assert all(int(a[0, 0, 0]) == int(b[0, 0, 0]) for _, _, a, b in pairs)   # never mismatched
    assert abs(st.to_dict()["lr_skew_median_ms"] - 0.4) < 0.01


def test_coverage_hint_points_at_empty_corner():
    from duet_calib.detect import CoverageTracker, Detection
    cov = CoverageTracker((800, 600))
    # board seen everywhere except the top-left region
    xs, ys = np.meshgrid(np.linspace(5, 795, 40), np.linspace(5, 595, 30))
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    keep = ~((pts[:, 0] < 300) & (pts[:, 1] < 200))
    cov.add(Detection(np.arange(keep.sum()), pts[keep], np.zeros((keep.sum(), 3), np.float32), 1.0))
    assert "top left" in cov.hint()


def test_full_120_degree_lens():
    """The production SC235 lenses are 120 degree; make sure the solve holds up."""
    import cv2
    rig = SynthRig(K_left=np.array([[560.0, 0, 958], [0, 560, 541], [0, 0, 1]]),
                   D_left=np.array([-0.08, 0.006, 0.0003, -0.0002, 0]),
                   K_right=np.array([[562.0, 0, 963], [0, 561.5, 537], [0, 0, 1]]),
                   D_right=np.array([-0.078, 0.0058, -0.0002, 0.0003, 0]))
    det = BoardDetector(SPEC)
    views, size, ml, mr = collect_views(render_calibration_session(SPEC, rig, 32, seed=7), det)
    res = calibrate_stereo(views, size, ml, mr, SPEC)
    assert res.passed, res.reasons
    assert abs(res.data["stereo"]["baseline_mm"] - 60.0) < 0.3
    R = np.array(res.data["stereo"]["R"])
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(R @ rig.R.T)[0])) < 0.03
