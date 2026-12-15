"""Cases the review of the AprilTag change found: a sync a whole code cycle out, re-runs of recordings made
before the change, soft pictures, bystanders' tags, NaN poses, pose clips that can never be scored, and CLI slips."""
import datetime as dt
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from duet_calib.board import BoardSpec
from duet_calib.calibrate import load_calibration
from duet_calib.demo_fleet import _sidecar, _stereo_clip
from duet_calib.fleet import Store, classify, report_id, worker_state
from duet_calib.jobs import ACTIONS, Processor, build_pose_report, build_sync_report
from duet_calib.sync import CODE_MOD, wrap_s
from duet_calib.synth import SynthRig, _R, _T, random_tag_poses, render_tag_session, rig_calibration
from duet_calib.tags import TagDetector, _size_ratio, measure_tags, model_points, tag_pose, write_tag_sheet

DAY = dt.datetime(2026, 12, 1, 8, tzinfo=dt.timezone.utc)
SIZE_MM = 80.0
READY = {"fix": "ok", "code": "ready"}
REPO = Path(__file__).parent.parent


def wide_rig(D=None):
    """The production 120 degree lens (or the same camera with another distortion)."""
    return SynthRig(K_left=np.array([[560.0, 0, 958], [0, 560, 541], [0, 0, 1]]),
                    D_left=np.array([-0.08, 0.006, 0.0003, -0.0002, 0] if D is None else D, float),
                    K_right=np.array([[562.0, 0, 963], [0, 561.5, 537], [0, 0, 1]]),
                    D_right=np.array([-0.078, 0.0058, -0.0002, 0.0003, 0] if D is None else D, float))


def middle_of(rig, size=(960, 540)):
    """The middle of that camera's picture: the same lens and pixel size, a quarter of the pixels to render."""
    def K(k, dx, dy):
        return np.array([[k[0, 0], 0, size[0] / 2 + dx], [0, k[1, 1], size[1] / 2 + dy], [0, 0, 1]])
    return SynthRig(size=size, K_left=K(rig.K_left, 2.0, -2.0), D_left=rig.D_left, K_right=K(rig.K_right, -3.0, 2.0), D_right=rig.D_right)


def truth_cal(rig, tmp_path):
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(rig_calibration(rig)))
    return load_calibration(p)


def proc(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    return inbox, Processor(Store(tmp_path / "data"), inbox)


def calibrated(store, serial, rig, at):
    """Put a passing (ground truth) calibration recorded at ``at`` on file for this headset."""
    cal = rig_calibration(rig, serial)
    cal["_meta"] = {"kind": "calib", "recorded_utc": at, "tag": ""}
    store.save_report(store.headset_dir(serial), "cal_" + at[11:13] + at[14:16], cal)


# --- sync: which cycle of the code --------------------------------------------------------------
def watch(host_minus_real_s, start_s, seconds, fps=30.0):
    """What one headset reads off the sync screen: (its own clock, code) per frame."""
    real = start_s + 0.004 + np.arange(int(seconds * fps)) / fps
    return real + host_minus_real_s, np.floor(real / 0.07).astype(int) % CODE_MOD


def sync_report(look_a, look_b, truth_s=2.5, **kw):
    """HB-0001 looks at the phone for look_a = (real start, seconds), HB-0002 for look_b; B's clock is truth_s ahead."""
    ta, ca = watch(1000.0, *look_a)
    tb, cb = watch(1000.0 + truth_s, *look_b)
    rep = build_sync_report("HB-0001", "HB-0002", ta, ca, tb, cb, **kw)
    rep["_meta"] = {"kind": "sync"}
    return rep


def test_two_looks_one_after_the_other_are_a_redo_when_the_clocks_contradict_the_codes():
    # One worker looks at the phone from 100 to 110 s, the other from 130 to 140 s. They never saw the same code
    # change, but a cycle (30.6 s) later the codes repeat, so exactly one alignment fits: a whole cycle out.
    rep = sync_report((100, 10), (130, 10), coarse=2.5, coarse_known=True)
    assert rep["n_alignments"] == 1 and abs(rep["offset_ms"] - 2500) > 30_000        # what the codes alone say
    assert not rep["passed"] and classify(rep) == "redo" and rep["action"] == ACTIONS["redo"]["sync"]
    assert "did not look at the sync screen at the same moment" in rep["reasons"][0]
    assert worker_state(READY, [], rep, "Sam")["code"] == "redo_sync"
    # The routine done right still passes with wall clocks that are a few seconds out.
    for clock_error in (-10.0, 0.0, 8.0):
        good = sync_report((100, 10), (100.4, 10), coarse=2.5 + clock_error, coarse_known=True)
        assert good["passed"] and abs(good["offset_ms"] - 2500) < 5, clock_error


@pytest.mark.parametrize("look_a,look_b", [
    ((100, 240), (330, 10)),      # A has the screen in view for 4 minutes, B only for the last 10 s
    ((100, 240), (220, 240)),     # two 4-minute clips started 2 minutes apart
    ((100, 600), (100, 10)),      # A for 10 minutes, B only for the first 10 s
])
def test_one_headset_watching_the_screen_minutes_longer_still_gets_the_right_cycle(look_a, look_b):
    truth_s = 4509.7
    rep = sync_report(look_a, look_b, truth_s=truth_s, coarse=truth_s + 0.3, coarse_known=True)
    assert rep["passed"] and abs(rep["offset_ms"] - truth_s * 1000) < 5, (rep["offset_ms"], rep["reasons"])
    assert rep["n_alignments"] > 7                              # every cycle that fits is counted, not 7 around a guess


def test_a_rough_offset_nobody_vouched_for_is_not_trusted_by_default():
    rep = sync_report((100, 45), (100, 45), truth_s=500.0)     # a caller that passes only the codes
    assert not rep["passed"] and rep["n_alignments"] == 3 and "sidecars carry no wall-clock time" in rep["reasons"][0]


def test_a_sync_clip_that_gave_no_frames_is_a_plain_redo_report_without_nan():
    tb, cb = watch(1000.0, 100, 10)
    rep = build_sync_report("A", "B", np.array([]), np.array([], int), tb, cb)   # the video opened but held no pictures
    assert rep["decoded_fraction_a"] == 0.0 and not rep["passed"] and not rep["measured"]
    json.dumps(rep, allow_nan=False)                           # a NaN in a report stops every screen that reads /api/state


def test_cli_sync_takes_the_rough_offset_from_the_sidecars(tmp_path, monkeypatch, capsys):
    from duet_calib import cli
    # Two 40 s clips whose clocks are 500 s apart: three cycles fit, and only the wall clock can pick one.
    looks = {"a.mp4": watch(1000.0, 100.0, 40), "b.mp4": watch(1500.0, 100.0, 40)}
    monkeypatch.setattr(cli, "_mono_codes", lambda video, sbs, ts, fps: looks[Path(video).name])
    out = tmp_path / "sync.json"
    args = ["sync", "--out", str(out)]
    for who in ("a", "b"):
        args += [f"--{who}", str(tmp_path / f"{who}.mp4"), f"--{who}-timestamps", str(tmp_path / f"{who}.ts.csv")]

    def run(anchored, extra=()):
        for name, (ts, _) in looks.items():
            p = tmp_path / (Path(name).stem + ".ts.csv")
            _sidecar(p, DAY, [int(t * 1e9) for t in ts])
            if not anchored:
                p.write_text("\n".join(p.read_text().splitlines()[1:]))
        return cli.main(args + list(extra)), json.loads(out.read_text())

    rc, rep = run(anchored=True)                               # as the README shows it: no --coarse-offset-s
    assert rc == 0 and rep["passed"] and abs(rep["offset_ms"] - 500_000) < 5, rep["reasons"]
    assert rep["coarse_offset_s"] == pytest.approx(500.0, abs=1e-6) and "possible offsets" in " ".join(rep["notes"])
    rc, rep = run(anchored=False)                              # no wall-clock line, no flag: refused, and it says how
    assert rc == 2 and not rep["passed"] and "--coarse-offset-s" in rep["reasons"][0]
    assert "--coarse-offset-s" in capsys.readouterr().out
    rc, rep = run(anchored=False, extra=["--coarse-offset-s", "495"])
    assert rc == 0 and abs(rep["offset_ms"] - 500_000) < 5
    rc, rep = run(anchored=True, extra=["--coarse-offset-s", "30"])   # the flag wins over the sidecars, right or wrong
    assert rc == 2 and rep["coarse_offset_s"] == 30.0 and "more than half a cycle" in rep["reasons"][0]


# --- the detector on a soft picture --------------------------------------------------------------
def test_a_tag_on_a_slightly_soft_picture_at_one_and_a_half_metres_is_still_measured(tmp_path):
    # 1.5 m, picture blurred to sigma 1.44 px in total (the renderer's own 0.8 plus 1.2): soft, but the first pass
    # still reads the tag in every frame. Enlarged four times for the edge fit it is too soft, enlarged less it is not.
    rig = middle_of(wide_rig())
    poses = random_tag_poses(np.random.default_rng(7), 12, z_m=(1.5, 1.5), tilt_deg=20)
    soft = lambda img: cv2.GaussianBlur(img, (0, 0), 1.2)
    frames = [(i, t, soft(L), soft(R)) for i, t, L, R in render_tag_session(51, SIZE_MM / 1000, rig, poses, seed=7)]
    det = TagDetector()
    first_pass = [det.fast.detectMarkers(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY))[1] for _, _, L, _ in frames]
    assert all(ids is not None and 51 in ids for ids in first_pass)
    m = measure_tags(frames, truth_cal(rig, tmp_path), SIZE_MM / 1000)
    obs = m["tags"].get(51, [])
    assert len(obs) >= 11                                      # it used to keep none of them
    err_mm = [np.linalg.norm(np.array(o["t_m"]) - poses[o["frame"]][1].ravel()) * 1000 for o in obs]
    assert np.median(err_mm) < 7.5                             # 0.5% of the distance: the edge fit, not the first-pass corners
    rep = build_pose_report([{"serial": "HB-0041", "sees": "HB-0042", "expected_tag": 51, "measure": m}], SIZE_MM)
    assert rep["passed"], rep["reasons"]
    assert rep["views"]["HB-0041"]["measured_tag_mm"] == pytest.approx(80.0, abs=0.8)   # first-pass corners would read 78 mm


# --- NaN from OpenCV ---------------------------------------------------------------------------
# A square the detector can produce (found by simulation, about 2 in 10 million) for which OpenCV's IPPE
# answers NaN instead of raising: a tag 0.915 m away, tilted 24 degrees.
NAN_QUAD = np.array([[1029.8504638671875, 354.9582214355469], [1075.924560546875, 355.0335998535156],
                     [1074.742919921875, 406.70703125], [1029.594970703125, 408.252685546875]])


def finite_pose(pose):
    return pose is not None and bool(np.isfinite(pose.t).all() and np.isfinite(pose.R).all() and np.isfinite(pose.rms_px))


def test_a_square_opencv_answers_nan_for_never_becomes_a_nan_pose(tmp_path, monkeypatch):
    cal = truth_cal(wide_rig(), tmp_path)
    obj = model_points(SIZE_MM / 1000)
    assert tag_pose(NAN_QUAD, None, SIZE_MM / 1000, cal) is None or finite_pose(tag_pose(NAN_QUAD, None, SIZE_MM / 1000, cal))
    # Where the same tag is in the right camera (pose from the iterative solver, which does not have the problem).
    _, rv, tv = cv2.solvePnP(obj, NAN_QUAD.reshape(-1, 1, 2), cal["left"]["K"], cal["left"]["D"])
    R, T = cal["stereo"]["R"], cal["stereo"]["T_m"]
    right = cv2.projectPoints(obj, cv2.Rodrigues(R @ cv2.Rodrigues(rv)[0])[0], R @ tv + T,
                              cal["right"]["K"], cal["right"]["D"])[0].reshape(-1, 2)
    both = tag_pose(NAN_QUAD, right, SIZE_MM / 1000, cal)
    assert finite_pose(both) and both.range_m == pytest.approx(float(np.linalg.norm(tv)), abs=0.002)   # the right camera's seeds carry it
    assert both.size_ratio is None or np.isfinite(both.size_ratio)
    # Whatever OpenCV build this runs on: make IPPE answer NaN for every square, as it does for the one above.
    nan3 = np.full((3, 1), np.nan)
    monkeypatch.setattr(cv2, "solvePnPGeneric", lambda *a, **k: (2, [nan3, nan3], [nan3, nan3], None))
    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **k: (True, nan3, nan3))
    assert tag_pose(NAN_QUAD, right, SIZE_MM / 1000, cal) is None
    assert _size_ratio(NAN_QUAD, right, obj, cal) is None
    # And so a clip full of such frames is a plain redo, not "OK to record" at NaN metres.
    monkeypatch.setattr(TagDetector, "detect", lambda self, img: {51: NAN_QUAD if img is LEFT else right})
    LEFT, RIGHT = np.zeros((1080, 1920), np.uint8), np.zeros((1080, 1920), np.uint8)
    m = measure_tags([(k, k / 30, LEFT, RIGHT) for k in range(12)], cal, SIZE_MM / 1000)
    rep = build_pose_report([{"serial": "HB-0041", "sees": "HB-0042", "expected_tag": 51, "measure": m}], SIZE_MM)
    assert not rep["passed"] and not rep["measured"]
    json.dumps(rep, allow_nan=False)


def test_tag_size_reads_right_far_off_axis_on_a_strongly_distorted_lens(tmp_path):
    # Exact corners of an 80 mm tag 1 m in front, moved sideways. Undistorting with OpenCV's default 5 rounds
    # read it 81 mm at 50 degrees and 84 mm at 55, past the 3% limit, although tag and cameras are fine.
    rig = wide_rig(D=[-0.33, 0.13, 0, 0, -0.03])
    cal, obj = truth_cal(rig, tmp_path), model_points(SIZE_MM / 1000)
    Rb = cv2.Rodrigues(np.radians([5.0, -8.0, 3.0]).reshape(3, 1))[0]

    def size_mm(deg):
        tb = np.array([[np.tan(np.radians(deg))], [0.0], [1.0]])
        left = cv2.projectPoints(obj, cv2.Rodrigues(Rb)[0], tb, rig.K_left, rig.D_left)[0].reshape(-1, 2)
        right = cv2.projectPoints(obj, cv2.Rodrigues(_R(rig) @ Rb)[0], _R(rig) @ tb + _T(rig), rig.K_right, rig.D_right)[0].reshape(-1, 2)
        ratio = _size_ratio(left, right, obj, cal)
        return None if ratio is None else ratio * SIZE_MM

    for deg in (0, 30, 45, 50, 53):
        assert size_mm(deg) == pytest.approx(80.0, abs=0.1), deg
    assert size_mm(57) is None      # this lens model folds over near 60 degrees and nothing settles there: no size, not a guess


# --- the pose report: other people's tags, short clips, two views under one name ------------------
def tag_obs(n, at=(0.0, 0.0, 1.0)):
    """n frames in which a tag was read at this position in the viewer's left camera (x right, y down, z forward, m)."""
    return [{"frame": k, "t": k / 30, "t_m": list(at), "rvec": [0.0, 0.0, 0.0], "rms_px": 0.1, "edge_px": 40.0,
             "cams": 2, "size_ratio": 1.0, "facing_deg": 0.0} for k in range(n)]


def pose_outcome(frames, tags, owners=None):
    """HB-0041's clip of ``frames`` sampled frames, looking for HB-0042's tag 51."""
    rep = build_pose_report([{"serial": "HB-0041", "sees": "HB-0042", "expected_tag": 51,
                              "measure": {"frames": frames, "tags": tags}}], SIZE_MM, owners=owners)
    rep["_meta"] = {"kind": "pose"}
    return classify(rep), rep


def test_a_bystanders_tag_does_not_turn_a_missed_partner_into_a_wrong_tag():
    owners = {51: "HB-0042", 52: "HB-0047"}
    # HB-0041 never faced HB-0042. HB-0047, from another pair, stood 2.6 m away off to the right, in view for 1 s.
    fix, rep = pose_outcome(50, {52: tag_obs(10, at=(1.2, 0.0, 2.3))}, owners)
    assert fix == "redo" and not rep["measured"] and rep["action"] == ACTIONS["redo"]["pose"]
    assert "did not see HB-0042's tag (id 51)" in rep["reasons"][0]
    assert "tag 52 (assigned to HB-0047) in 10 frames" in rep["reasons"][0]            # names what it did see
    assert worker_state(READY, [], None, "Sam", rep)["code"] == "redo_pose"            # amber "Look at your partner again"
    # In view for the whole clip, but 40 degrees off to one side: still not where a partner stands.
    fix, rep = pose_outcome(50, {52: tag_obs(50, at=(1.7, 0.0, 2.0))}, owners)
    assert fix == "redo" and not rep["measured"]
    # Straight ahead, but for less than half the clip.
    fix, rep = pose_outcome(50, {52: tag_obs(24, at=(0.1, 0.0, 1.0))}, owners)
    assert fix == "redo" and not rep["measured"]
    # Straight ahead for most of the clip and the partner's own tag never seen: that is the wrong tag.
    # No distance limit: workers may stand 2 to 3 m apart.
    for metres in (0.6, 1.0, 2.8):
        fix, rep = pose_outcome(50, {52: tag_obs(30, at=(0.2 * metres, -0.1 * metres, metres))}, owners)
        assert fix == "supervisor" and rep["measured"], metres
        assert "saw tag 52 (assigned to HB-0047) and never HB-0042's tag 51" in rep["reasons"][0]
        assert worker_state(READY, [], None, "Sam", rep)["code"] == "ready"
    # The partner's own tag seen even once keeps it a redo, as before.
    fix, rep = pose_outcome(50, {51: tag_obs(1), 52: tag_obs(49)}, owners)
    assert fix == "redo" and "1 of 50" in rep["reasons"][0]


def test_a_clip_with_too_few_frames_says_so_and_names_the_setting():
    fix, rep = pose_outcome(5, {51: tag_obs(5)})               # the tag was read in every frame there was
    assert fix == "redo" and "only 5 frames" in rep["reasons"][0] and "Use every Nth frame" in rep["reasons"][0]
    assert "did not see" not in rep["reasons"][0]


def test_two_views_under_one_serial_are_refused_instead_of_becoming_one():
    one = {"serial": "HB-A", "sees": "HB-B", "expected_tag": 51, "measure": {"frames": 30, "tags": {51: tag_obs(12)}}}
    with pytest.raises(ValueError, match="same serial"):
        build_pose_report([one, dict(one, expected_tag=50)], SIZE_MM)


def test_progress_counts_the_partners_tag_not_the_most_seen_one(tmp_path, monkeypatch):
    cal, obj = truth_cal(wide_rig(), tmp_path), model_points(SIZE_MM / 1000)
    quad = cv2.projectPoints(obj, np.zeros(3), np.array([0.1, 0.0, 1.0]), cal["left"]["K"], cal["left"]["D"])[0].reshape(-1, 2)
    monkeypatch.setattr(TagDetector, "detect", lambda self, img: {63: quad} if img is LEFT else {})
    LEFT, RIGHT = np.zeros((1080, 1920), np.uint8), np.zeros((1080, 1920), np.uint8)
    frames = [(k, k / 30, LEFT, RIGHT) for k in range(4)]
    said = []
    m = measure_tags(frames, cal, SIZE_MM / 1000, progress=lambda k, n: said.append(n), partner=51)
    assert len(m["tags"][63]) == 4 and said == [0, 0, 0, 0]    # someone else's tag in every frame is not "seen in 4"
    said.clear()
    measure_tags(frames, cal, SIZE_MM / 1000, progress=lambda k, n: said.append(n), partner=63)
    assert said == [1, 2, 3, 4]


def test_small_tag_labels_stay_inside_their_own_cut_lines(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from duet_calib.tags import sheet_layout
    tags = {f"HB-{k:04d}": 50 + k for k in range(41, 45)}
    for size_mm in (30.0, 40.0, 80.0):
        page = pymupdf.open(write_tag_sheet(tags, tmp_path / f"t{size_mm:g}.pdf", size_mm=size_mm, page="A4"))[0]
        lay = sheet_layout(len(tags), size_mm, "A4")
        on_page_1 = [s for s in lay["slots"] if s["page"] == 0]
        for serial, slot in zip(sorted(tags), on_page_1):
            x0, x1 = slot["block_x"] * 72 / 25.4, (slot["block_x"] + lay["block_mm"]) * 72 / 25.4      # the dashed cut lines, in points
            line = next(l for b in page.get_text("dict")["blocks"] for l in b.get("lines", [])
                        if serial in "".join(s["text"] for s in l["spans"]))
            assert x0 <= line["bbox"][0] and line["bbox"][2] <= x1, (size_mm, serial, line["bbox"], x0, x1)
            assert "this edge down" in "".join(s["text"] for s in line["spans"])


# --- jobs: pose clips that can never be scored, and the frame-step setting ---------------------------
def dummy_pose_clips(inbox, tag, at, serials=("HB-0001", "HB-0002")):
    """Pose uploads that are complete as far as the inbox can tell (the videos themselves are never opened)."""
    for serial in serials:
        for cam in ("L", "R"):
            (inbox / f"{serial}_pose_{tag}_{cam}.mp4").write_bytes(b"x")
            _sidecar(inbox / f"{serial}_pose_{tag}_{cam}.ts.csv", at, [int(5e9 + k * 1e9 / 30) for k in range(30)])


def test_a_pose_clip_from_before_a_headsets_first_passing_calibration_is_a_redo_not_an_endless_wait(tmp_path):
    inbox, p = proc(tmp_path)
    dummy_pose_clips(inbox, "s1", DAY + dt.timedelta(hours=1))                # recorded at 09:00
    calibrated(p.store, "HB-0002", SynthRig(), "2026-12-01T07:00:00Z")
    key = "pose:s1:HB-0001+HB-0002"
    waiting = p.run_now(key)                                                  # HB-0001 has no passing calibration at all: wait
    assert waiting["state"] == "waiting" and "HB-0001 has no passing calibration" in waiting["message"]
    assert key not in p.store.ledger()
    calibrated(p.store, "HB-0001", SynthRig(), "2026-12-01T09:40:00Z")        # its first one that passes was recorded after the clip
    job = p.run_now(key)                                                      # (the automatic retry and the Rerun button do this)
    assert job["state"] == "done" and job["passed"] is False and job["fix"] == "redo", job
    rep = json.loads((p.store.root / job["report"]).read_text())
    assert rep["measured"] is False and rep["action"] == ACTIONS["redo"]["pose"]
    assert rep["reasons"] == ["this pose clip was recorded before HB-0001 was calibrated, so it cannot be scored. "
                              "Look at each other's headsets for 5 seconds again"]
    assert rep["_meta"]["calibration_ids"] == {"HB-0002": "cal_0700"}
    assert worker_state(READY, [], None, "Sam", rep)["code"] == "redo_pose"   # the kiosk asks for it, instead of "Ready"
    pair = p.store.pairs()[0]
    assert len(pair["poses"]) == 1 and classify(pair["poses"][0]) == "redo"


def held_pose_clip(inbox, name, rig, tag_id, at, seed):
    """36 frames (1.2 s at 30 fps) of a partner wearing ``tag_id`` 0.9 m away: 3 poses, each held for 12 frames."""
    writers = [cv2.VideoWriter(str(inbox / f"{name}_{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, rig.size) for cam in "LR"]
    poses = random_tag_poses(np.random.default_rng(seed), 3, z_m=(0.9, 0.9))
    for _, _, L, R in render_tag_session(tag_id, SIZE_MM / 1000, rig, poses, seed=seed):
        for _ in range(12):
            writers[0].write(L)
            writers[1].write(R)
    for w in writers:
        w.release()
    ts = [int(5e9 + k * 1e9 / 30) for k in range(36)]
    _sidecar(inbox / f"{name}_L.ts.csv", at, ts)
    _sidecar(inbox / f"{name}_R.ts.csv", at, [t + 300_000 for t in ts])


def test_a_large_use_every_nth_frame_setting_does_not_starve_the_pose_check(tmp_path):
    rig = middle_of(wide_rig())
    inbox, p = proc(tmp_path)
    for serial in ("HB-0001", "HB-0002"):
        calibrated(p.store, serial, rig, "2026-12-01T07:00:00Z")
    p.store.update_settings({"step": 30})                      # set to speed up the 2-minute calibration clips
    at = DAY + dt.timedelta(hours=1)
    held_pose_clip(inbox, "HB-0001_pose_s1", rig, 51, at, seed=1)
    held_pose_clip(inbox, "HB-0002_pose_s1", rig, 50, at, seed=2)
    job = p.run_now("pose:s1:HB-0001+HB-0002")
    assert job["state"] == "done" and job["passed"] is True, job
    rep = json.loads((p.store.root / job["report"]).read_text())
    for serial in ("HB-0001", "HB-0002"):                      # every 3rd frame at most, whatever the setting: 12 of the 36
        assert rep["views"][serial]["frames"] == 12 and rep["views"][serial]["frames_with_tag"] == 12


# --- jobs: re-running a recording made before the move to AprilTag -----------------------------------
OLD_BOARD = BoardSpec.load(REPO / "assets" / "duet_board_aruco5x5.json")


def test_rerunning_an_old_board_calibration_reads_the_board_from_its_own_report(tmp_path):
    inbox, p = proc(tmp_path)
    _stereo_clip(inbox, "HB-0001_calib_c1", OLD_BOARD, middle_of(SynthRig()), 24, 1, DAY, drop_right=False)
    p.store.update_settings({"board_json": str(REPO / "assets" / "duet_board_aruco5x5.json")})
    first = p.run_now("calib:HB-0001:c1")                      # processed while the site was on the old board
    assert first["state"] == "done" and first["passed"] is True, first
    path = p.store.root / first["report"]
    before = json.loads(path.read_text())
    assert before["board"]["dictionary"] == "DICT_5X5_250"
    p.store.update_settings({"board_json": None})              # the site moved to the new AprilTag board
    again = p.run_now("calib:HB-0001:c1")                      # someone presses Rerun on the old row
    assert again["state"] == "done" and again["passed"] is True, again
    after = json.loads(path.read_text())
    assert after["board"] == before["board"] and after["stereo"]["views"] == before["stereo"]["views"]
    assert after["stereo"]["baseline_mm"] == pytest.approx(before["stereo"]["baseline_mm"], abs=1e-6)
    assert p.store.latest_passing_calibration("HB-0001")["_meta"]["id"] == path.stem


def blank_clip(path, frames=30, size=(320, 180)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for _ in range(frames):
        w.write(np.full((size[1], size[0], 3), 90, np.uint8))
    w.release()
    _sidecar(path.with_name(path.stem + ".ts.csv"), DAY, [int(5e9 + k * 1e9 / 30) for k in range(frames)])


def test_a_rerun_that_sees_no_markers_keeps_the_passing_report_and_says_so(tmp_path):
    inbox, p = proc(tmp_path)
    stamp = "2026-12-01T08:00:00Z"                             # DAY, where the sidecars put these recordings
    # Recorded and passed before the change (old sync page, old board). To this version the clips show nothing.
    for serial in ("HB-0001", "HB-0002"):
        blank_clip(inbox / f"{serial}_sync_s1_L.mp4")
    for cam in ("L", "R"):
        blank_clip(inbox / f"HB-0003_calib_c1_{cam}.mp4")
    sync_path = p.store.save_report(p.store.pair_dir("HB-0001", "HB-0002"), report_id("sync", stamp, "s1"),
                                    {"schema": "duet.headset_sync/1", "a": "HB-0001", "b": "HB-0002", "passed": True, "measured": True,
                                     "offset_ms": 2497.6, "_meta": {"kind": "sync", "recorded_utc": stamp, "tag": "s1"}})
    calib_path = p.store.save_report(p.store.headset_dir("HB-0003"), report_id("calib", stamp, "c1"),
                                     {"passed": True, "_meta": {"kind": "calib", "recorded_utc": stamp, "tag": "c1"}})
    kept = {path: path.read_text() for path in (sync_path, calib_path)}
    for key, missing in (("sync:s1:HB-0001+HB-0002", "no sync code was read in either clip"),
                         ("calib:HB-0003:c1", "no board was seen in this clip")):
        job = p.run_now(key)
        assert job["state"] == "error", job                    # not a new verdict on the headsets: the run could not read the clip
        assert missing in job["message"] and "earlier passing report" in job["message"] and "was kept" in job["message"]
        assert p.store.ledger()[key]["state"] == "error"
    assert {path: path.read_text() for path in kept} == kept   # both passing reports are untouched
    assert p.store.pairs()[0]["syncs"][0]["offset_ms"] == 2497.6
    # With no passing report to lose, the same blind run files its failed report as it always did, and can do so again.
    sync_path.unlink()
    for _ in range(2):
        job = p.run_now("sync:s1:HB-0001+HB-0002")
        assert job["state"] == "done" and job["passed"] is False and job["fix"] == "redo"
    assert json.loads(sync_path.read_text())["passed"] is False


# --- command line slips ----------------------------------------------------------------------------
def test_cli_pose_says_what_is_missing_instead_of_a_traceback_or_a_wrong_tag_report(tmp_path, capsys):
    from duet_calib.cli import main
    (tmp_path / "cal.json").write_text(json.dumps(rig_calibration(SynthRig(), "HB-A")))
    base = ["pose", "--a-calib", str(tmp_path / "cal.json"), "--out", str(tmp_path / "pose.json")]
    assert main(base + ["--b-tag", "51", "--a-left", "L.mp4"]) == 2                    # one camera only
    assert "--a-left and --a-right" in capsys.readouterr().out
    assert main(base + ["--b-tag", "51", "--a-right", "R.mp4"]) == 2
    assert "--a-left and --a-right" in capsys.readouterr().out
    for bad in ("7", "500", "-1"):                                                      # 7 is a board id, 500 a sync code
        assert main(base + ["--b-tag", bad, "--a-left", "L.mp4", "--a-right", "R.mp4"]) == 2
        assert "not a headband tag id (50 to 149)" in capsys.readouterr().out
    assert not (tmp_path / "pose.json").exists()


def test_cli_pose_with_one_serial_in_both_calibrations_still_scores_both_clips(tmp_path, monkeypatch, capsys):
    from duet_calib import cli, tags
    for who in ("a", "b"):                                     # two calibration files that both say HB-A
        (tmp_path / f"cal_{who}.json").write_text(json.dumps(rig_calibration(SynthRig(), "HB-A")))
    seen = iter([{"frames": 12, "tags": {51: tag_obs(12, at=(0.0, 0.0, 0.9))}}, {"frames": 12, "tags": {50: tag_obs(12)}}])
    monkeypatch.setattr(tags, "measure_tags", lambda frames, cal, size_m: next(seen))
    out = tmp_path / "pose.json"
    rc = cli.main(["pose", "--out", str(out), "--a-calib", str(tmp_path / "cal_a.json"), "--a-tag", "50", "--a-sbs", "a.mp4",
                   "--b-calib", str(tmp_path / "cal_b.json"), "--b-tag", "51", "--b-sbs", "b.mp4"])
    rep = json.loads(out.read_text())
    assert rc == 0 and sorted(rep["views"]) == ["headset A", "headset B"]              # it used to be one view, and PASS
    assert rep["views"]["headset A"]["range_m"] == pytest.approx(0.9) and rep["views"]["headset B"]["range_m"] == pytest.approx(1.0)
    assert "both calibrations carry the serial HB-A" in capsys.readouterr().out


def test_cli_tags_refuses_a_repeated_serial_and_an_out_file_it_would_overwrite(tmp_path, capsys):
    from duet_calib.cli import main
    assert main(["tags", "--serials", "hb-1", "HB-1", "--out", str(tmp_path / "t.pdf")]) == 2
    assert "repeated: HB-1" in capsys.readouterr().out and not list(tmp_path.iterdir())
    assert main(["tags", "--serials", "HB-1", "HB-2", "--out", str(tmp_path / "tags.json")]) == 2
    assert ".pdf" in capsys.readouterr().out and not list(tmp_path.iterdir())
    assert main(["tags", "--serials", "HB-1", "HB-2", "--out", str(tmp_path / "t.pdf")]) == 0
    assert (tmp_path / "t.pdf").read_bytes()[:5] == b"%PDF-" and json.loads((tmp_path / "t.json").read_text())["tags"] == {"HB-1": 50, "HB-2": 51}


def test_cli_board_too_big_for_its_ids_is_a_message_not_a_traceback(tmp_path, capsys):
    from duet_calib.cli import main
    args = ["board", "--squares-x", "12", "--squares-y", "9", "--square-mm", "25", "--marker-mm", "18", "--out", str(tmp_path / "b.pdf")]
    assert main(args) == 2                                     # 54 markers; ids 50 and up are headband tags
    said = capsys.readouterr().out
    assert "cannot write the board" in said and "DICT_5X5_250" in said and not list(tmp_path.iterdir())
    assert main(args + ["--dictionary", "DICT_5X5_250"]) == 0  # the way out the message names
