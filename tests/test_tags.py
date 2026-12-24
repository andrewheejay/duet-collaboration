"""AprilTag 36h11 everywhere: the id plan, printed headband tags, tag pose against ground truth, the pose check job."""
import datetime as dt
import json
import re
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from duet_calib.board import BoardSpec, board_image
from duet_calib.calibrate import load_calibration
from duet_calib.demo_fleet import _pose_clip, _sidecar
from duet_calib.detect import BoardDetector
from duet_calib.fleet import Store, check_setting, classify, scan_inbox, worker_state
from duet_calib.jobs import ACTIONS, Processor, build_pose_report, build_sync_report
from duet_calib.sync import CODE_MOD, CodeReader, wrap_s
from duet_calib.synth import SynthRig, random_tag_poses, render_tag_session, rig_calibration
from duet_calib.tagplan import BOARD_IDS, HEADBAND_IDS, N_IDS, SYNC_IDS, assign_tags
from duet_calib.tags import TagDetector, measure_tags, sheet_layout, tag_cells, tag_image, write_tag_sheet

DAY = dt.datetime(2026, 12, 1, 8, tzinfo=dt.timezone.utc)
SIZE_MM = 80.0


def wide_rig():
    """The production 120 degree lens."""
    return SynthRig(K_left=np.array([[560.0, 0, 958], [0, 560, 541], [0, 0, 1]]),
                    D_left=np.array([-0.08, 0.006, 0.0003, -0.0002, 0]),
                    K_right=np.array([[562.0, 0, 963], [0, 561.5, 537], [0, 0, 1]]),
                    D_right=np.array([-0.078, 0.0058, -0.0002, 0.0003, 0]))


def truth_cal(rig, tmp_path, name="cal.json"):
    p = tmp_path / name
    p.write_text(json.dumps(rig_calibration(rig)))
    return load_calibration(p)


def pose_error(obs, poses):
    """(position error mm, angle error deg) of one observation against the pose it was rendered at."""
    Rb, tb = poses[obs["frame"]]
    R = cv2.Rodrigues(np.array(obs["rvec"]))[0]
    return (float(np.linalg.norm(np.array(obs["t_m"]) - tb.ravel()) * 1000),
            float(np.degrees(np.linalg.norm(cv2.Rodrigues(R @ Rb.T)[0]))))


# --- the id plan -------------------------------------------------------------------------------
def test_board_headband_and_sync_ids_never_overlap():
    ranges = [set(BOARD_IDS), set(HEADBAND_IDS), set(SYNC_IDS)]
    assert all(r <= set(range(N_IDS)) for r in ranges)
    assert not (ranges[0] & ranges[1]) and not (ranges[1] & ranges[2]) and not (ranges[0] & ranges[2])
    assert set(int(i) for i in BoardSpec().build().getIds().ravel()) <= set(BOARD_IDS)   # the default board fits its range
    assert CODE_MOD == len(SYNC_IDS) and wrap_s() == pytest.approx(30.59, abs=0.01)


def test_a_board_too_big_for_its_id_range_is_refused_and_old_boards_still_work():
    with pytest.raises(ValueError, match="headband"):
        BoardSpec(squares_x=14, squares_y=10).build()
    old = BoardSpec.from_dict({"squares_x": 11, "squares_y": 8, "square_mm": 30.0, "marker_mm": 22.0,
                               "dictionary": "DICT_5X5_250", "legacy_pattern": False})   # a calibration made before the swap
    assert old.dictionary == "DICT_5X5_250"
    assert len(BoardDetector(old).detect(board_image(old, px_per_square=60))) == old.n_corners


# --- printing ----------------------------------------------------------------------------------
@pytest.mark.parametrize("tag_id", [50, 99, 149])
def test_a_printed_tag_reads_back_upright(tag_id):
    img = tag_image(tag_id, cell_px=20, quiet_cells=2)          # black square from pixel 40 to 199
    found = TagDetector().detect(img)
    assert list(found) == [tag_id]
    want = np.array([[39.5, 39.5], [199.5, 39.5], [199.5, 199.5], [39.5, 199.5]])   # top-left, top-right, bottom-right, bottom-left
    assert np.abs(found[tag_id] - want).max() < 0.15           # half a pixel off here is 0.05 degrees of direction


def test_tag_patterns_are_the_published_tag36h11_codes():
    # Nothing above would notice a tag drawn rotated or mirrored, because the same code draws and reads it.
    # These are the first three codes of the published family: 36 bits, row by row from the top left, 1 = white.
    for tag_id, code in ((0, 0xD5D628584), (1, 0xD97F18B49), (2, 0xDD280910E)):
        cells = np.asarray(tag_cells(tag_id))
        assert cells.shape == (8, 8) and not cells[0].any() and not cells[-1].any() and not cells[:, 0].any() and not cells[:, -1].any()
        assert int("".join("1" if c else "0" for c in cells[1:7, 1:7].ravel()), 2) == code


def test_the_sheet_on_paper_shows_each_headsets_own_tag_upright(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")                    # only needed to look at the PDF as a picture
    pdf = write_tag_sheet({"HB-0001": 50, "HB-0002": 51}, tmp_path / "tags.pdf", size_mm=80.0, page="A4")
    page = pymupdf.open(pdf)[0]
    pix = page.get_pixmap(dpi=100, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    found = TagDetector().detect(img)
    assert sorted(found) == [50, 51]
    for tag_id, serial in ((50, "HB-0001"), (51, "HB-0002")):
        c = found[tag_id]                                       # top-left, top-right, bottom-right, bottom-left
        assert c[0][0] < c[1][0] and c[0][1] < c[3][1] and abs(c[0][1] - c[1][1]) < 1.0      # upright on the page
        assert abs(np.linalg.norm(c[1] - c[0]) * 25.4 / 100 - 80.0) < 0.5                    # 80 mm on paper
        label = page.search_for(serial)[0]                      # the label names the headset and sits under its own tag
        assert label.y0 * 100 / 72 > c[3][1] and c[0][0] - 5 < label.x0 * 100 / 72 < c[1][0]


def test_tag_sheet_places_every_tag_at_exact_size(tmp_path):
    pdf = write_tag_sheet({"HB-0041": 50, "HB-0042": 51, "HB-0043": 52}, tmp_path / "tags.pdf", size_mm=SIZE_MM, page="A4")
    raw = pdf.read_bytes().decode("latin-1")
    placed = re.findall(r"([\d.]+) 0 0 ([\d.]+) [\d.]+ [\d.]+ cm\n/FormXob", raw)   # width, height of each image, in points
    assert len(placed) == 3
    for w, h in placed:
        assert float(w) * 25.4 / 72 == pytest.approx(SIZE_MM, abs=0.001) and float(h) == float(w)
    assert raw.count("/Type /Page\n") == 2 and sheet_layout(3, SIZE_MM, "A4")["per_page"] == 2
    for serial in ("HB-0041", "HB-0042", "HB-0043"):
        assert serial in raw
    with pytest.raises(ValueError, match="does not fit"):
        write_tag_sheet({"HB-1": 50}, tmp_path / "x.pdf", size_mm=300, page="A4")
    with pytest.raises(ValueError, match="50 to 149"):
        write_tag_sheet({"HB-1": 7}, tmp_path / "x.pdf")          # 7 is a calibration-board id


# --- pose against ground truth -----------------------------------------------------------------
def test_tag_pose_recovers_truth_at_one_metre(tmp_path):
    rig = wide_rig()
    poses = random_tag_poses(np.random.default_rng(0), 12, z_m=(1.0, 1.0), tilt_deg=25)
    m = measure_tags(render_tag_session(60, SIZE_MM / 1000, rig, poses, seed=3), truth_cal(rig, tmp_path), SIZE_MM / 1000)
    obs = m["tags"][60]
    assert len(obs) == 12 and list(m["tags"]) == [60]
    errs = np.array([pose_error(o, poses) for o in obs])
    assert errs[:, 0].max() < 15.0 and np.median(errs[:, 0]) < 3.0       # mm
    assert np.median(errs[:, 1]) < 2.0                                   # degrees


def test_tag_is_still_read_at_two_metres(tmp_path):
    rig = wide_rig()
    poses = random_tag_poses(np.random.default_rng(1), 8, z_m=(2.0, 2.0), tilt_deg=20)
    m = measure_tags(render_tag_session(60, SIZE_MM / 1000, rig, poses, seed=4), truth_cal(rig, tmp_path), SIZE_MM / 1000)
    obs = m["tags"].get(60, [])
    assert len(obs) >= 6
    assert np.median([pose_error(o, poses)[0] for o in obs]) < 20.0      # mm, at 22 px across


@pytest.fixture(scope="module")
def seen(tmp_path_factory):
    """A headset watching its partner (tag 51, really 80 mm) from 0.9 m, and the same with a tag printed 5% small."""
    rig = wide_rig()
    cal = truth_cal(rig, tmp_path_factory.mktemp("c"))
    poses = random_tag_poses(np.random.default_rng(2), 12, z_m=(0.9, 0.9))
    good = measure_tags(render_tag_session(51, SIZE_MM / 1000, rig, poses, seed=5), cal, SIZE_MM / 1000)
    small = measure_tags(render_tag_session(51, 0.076, rig, poses, seed=5), cal, SIZE_MM / 1000)
    return poses, good, small


def view(measure, expected=51):
    return [{"serial": "HB-0041", "sees": "HB-0042", "expected_tag": expected, "measure": measure}]


def test_pose_report_gives_range_direction_and_measured_tag_size(seen):
    poses, good, _ = seen
    rep = build_pose_report(view(good), SIZE_MM)
    assert rep["passed"] and rep["measured"] and rep["action"] == ACTIONS["ok"], rep["reasons"]
    v = rep["views"]["HB-0041"]
    truth = np.median([t.ravel() for _, t in poses], axis=0)
    assert np.linalg.norm(np.array(v["position_m"]) - truth) < 0.005                    # 5 mm
    assert v["range_m"] == pytest.approx(np.linalg.norm(truth), abs=0.005)
    assert v["right_deg"] == pytest.approx(np.degrees(np.arctan2(truth[0], truth[2])), abs=0.5)
    assert v["measured_tag_mm"] == pytest.approx(80.0, abs=0.8)                          # within 1%
    assert v["frames_with_tag"] == 12 and len(rep["frames"]["HB-0041"]) == 12


def test_tag_printed_at_the_wrong_size_is_caught_and_goes_to_a_supervisor(seen):
    _, _, small = seen
    rep = build_pose_report(view(small), SIZE_MM)
    rep["_meta"] = {"kind": "pose"}
    assert not rep["passed"] and rep["measured"] and classify(rep) == "supervisor"
    assert rep["views"]["HB-0041"]["measured_tag_mm"] == pytest.approx(76.0, abs=0.8)
    assert "Setup says 80 mm" in rep["reasons"][0] and rep["action"] == ACTIONS["supervisor"]


def test_wrong_tag_goes_to_a_supervisor_but_no_tag_is_just_a_redo(seen):
    _, good, _ = seen
    wrong = build_pose_report(view(good, expected=60), SIZE_MM, owners={51: "HB-0099"})
    wrong["_meta"] = {"kind": "pose"}
    assert not wrong["passed"] and wrong["measured"] and classify(wrong) == "supervisor"
    assert "saw tag 51 (assigned to HB-0099)" in wrong["reasons"][0]
    nothing = build_pose_report(view({"frames": 30, "tags": {}}), SIZE_MM)
    nothing["_meta"] = {"kind": "pose"}
    assert not nothing["passed"] and not nothing["measured"] and classify(nothing) == "redo"
    assert nothing["action"] == ACTIONS["redo"]["pose"] and "did not see" in nothing["reasons"][0]
    # The kiosk turns amber only for the redo; a tag problem is the supervisor's, not the worker's.
    ready = {"fix": "ok", "code": "ready"}
    assert worker_state(ready, [], None, "Sam", nothing)["code"] == "redo_pose"
    assert worker_state(ready, [], None, "Sam", wrong)["code"] == "ready"
    assert worker_state(ready, [], None, "Sam")["code"] == "ready"


# --- the sync code shares the family but not the ids -------------------------------------------
def test_sync_reader_ignores_a_headband_tag_even_when_it_is_bigger():
    frame = np.full((480, 800), 255, np.uint8)
    big = tag_image(60, cell_px=30, quiet_cells=1)              # a partner's headband tag, 240 px
    code = tag_image(SYNC_IDS.start + 7, cell_px=12, quiet_cells=1)   # the phone, 96 px
    frame[60:60 + big.shape[0], 40:40 + big.shape[1]] = big
    frame[180:180 + code.shape[0], 500:500 + code.shape[1]] = code
    reader = CodeReader()
    assert reader.read(frame) == 7
    frame[180:180 + code.shape[0], 500:500 + code.shape[1]] = 255     # phone gone, headband tag still there
    assert reader.read(frame) is None


# --- registry ----------------------------------------------------------------------------------
def test_headband_tag_ids_are_assigned_once_and_validated(tmp_path):
    assert assign_tags({}, ["HB-2", "HB-1"]) == {"HB-1": 50, "HB-2": 51}
    assert assign_tags({"HB-1": 51}, ["HB-1", "HB-2"]) == {"HB-1": 51, "HB-2": 50}      # on-file ids never move
    store = Store(tmp_path)
    assert store.tag_ids(["hb-7"]) == {"HB-7": 50}
    assert store.tag_ids(["HB-3", "HB-7"]) == {"HB-7": 50, "HB-3": 51}
    assert Store(tmp_path).settings()["headband_tags"] == {"HB-7": 50, "HB-3": 51}      # saved
    assert check_setting("headband_tags", {"hb-1": 60.0}) == {"HB-1": 60}
    for bad in ({"HB-1": 50, "HB-2": 50}, {"HB-1": 7}, {"HB-1": 150}, {"HB-1": True}, {"HB 1": 50}, [50]):
        with pytest.raises(ValueError):
            check_setting("headband_tags", bad)
    for bad in (float("inf"), float("nan"), 1e999):            # a number JSON can hold but no tag can be
        with pytest.raises(ValueError):
            check_setting("headband_tags", {"HB-1": bad})
    # When the ids run out, the ones that are left are still handed out.
    full = {f"HB-{k:03d}": HEADBAND_IDS.start + k for k in range(95)}
    got = assign_tags(full, [f"NEW-{k}" for k in range(10)])
    assert len(got) == len(HEADBAND_IDS) and sorted(set(got) - set(full)) == [f"NEW-{k}" for k in range(5)]


# --- inbox and job -----------------------------------------------------------------------------
def test_pose_clips_from_two_headsets_group_as_one_pair_session(tmp_path):
    for name in ("HB-1_pose_s1_L", "HB-1_pose_s1_R", "HB-2_pose_s1_L"):
        (tmp_path / f"{name}.mp4").write_bytes(b"x")
    s = [x for x in scan_inbox(tmp_path) if x.kind == "pose"]
    assert len(s) == 1 and s[0].key == "pose:s1:HB-1+HB-2" and not s[0].complete
    assert any("HB-2: waiting for the right camera clip" in p for p in s[0].problems)
    (tmp_path / "HB-2_pose_s1_R.mp4").write_bytes(b"x")
    s = scan_inbox(tmp_path)
    assert len(s) == 1 and s[0].complete and s[0].serials == ["HB-1", "HB-2"]


def setup_pair(tmp_path, rig_a, rig_b):
    """An inbox and a store in which HB-0001 and HB-0002 already have a (ground truth) calibration."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    store = Store(tmp_path / "data")
    for serial, rig in (("HB-0001", rig_a), ("HB-0002", rig_b)):
        cal = rig_calibration(rig, serial)
        cal["_meta"] = {"kind": "calib", "recorded_utc": "2026-12-01T07:00:00Z", "tag": ""}
        store.save_report(store.headset_dir(serial), "cal0", cal)
    return inbox, Processor(store, inbox)


def test_pose_check_runs_through_the_inbox_and_recovers_the_distance(tmp_path):
    rig_a, rig_b = wide_rig(), SynthRig(rot_deg=(-0.2, 0.4, 0.1), baseline_m=0.0605)
    inbox, p = setup_pair(tmp_path, rig_a, rig_b)
    p.store.update_settings({"step": 1})
    at = DAY + dt.timedelta(hours=1)
    _pose_clip(inbox, "HB-0001_pose_s1", rig_a, HEADBAND_IDS.start + 1, 0.9, 6, 1, at)   # sees HB-0002's tag 51
    _pose_clip(inbox, "HB-0002_pose_s1", rig_b, HEADBAND_IDS.start, 1.3, 6, 2, at)       # sees HB-0001's tag 50
    p.scan()
    job = p.run_now("pose:s1:HB-0001+HB-0002")
    assert job["state"] == "done" and job["passed"] is True, job
    rep = json.loads((p.store.root / job["report"]).read_text())
    assert rep["_meta"]["kind"] == "pose" and rep["_meta"]["tag_ids"] == {"HB-0001": 50, "HB-0002": 51}
    assert rep["_meta"]["calibration_ids"] == {"HB-0001": "cal0", "HB-0002": "cal0"}
    for serial, z, seed in (("HB-0001", 0.9, 1), ("HB-0002", 1.3, 2)):
        truth = np.median([t.ravel() for _, t in random_tag_poses(np.random.default_rng(seed), 6, z_m=(z, z))], axis=0)
        v = rep["views"][serial]
        assert np.linalg.norm(np.array(v["position_m"]) - truth) < 0.010, (serial, v["position_m"], truth)   # through mp4
        assert v["measured_tag_mm"] == pytest.approx(80.0, abs=1.2) and v["frames_with_tag"] == 18
    # the two clips were rendered 0.4 m apart on purpose: noted, not failed
    assert rep["range_difference_m"] > 0.3 and any("not recorded at the same moment" in n for n in rep["notes"])
    pair = p.store.pairs()[0]
    assert len(pair["poses"]) == 1 and pair["syncs"] == [] and pair["drift"] == []
    assert p.store.settings()["headband_tags"] == {"HB-0001": 50, "HB-0002": 51}


def blank_stereo(inbox, name, frames=45, size=SynthRig().size):
    """A stereo clip with no tag anywhere in view, at the resolution the headsets were calibrated at."""
    for cam in ("L", "R"):
        w = cv2.VideoWriter(str(inbox / f"{name}_{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
        for _ in range(frames):
            w.write(np.full((size[1], size[0], 3), 90, np.uint8))
        w.release()
        _sidecar(inbox / f"{name}_{cam}.ts.csv", DAY + dt.timedelta(hours=1), [int(5e9 + k * 1e9 / 30) for k in range(frames)])


def test_pose_with_no_tag_in_view_is_a_redo_report_and_without_calibration_it_waits(tmp_path):
    inbox, p = setup_pair(tmp_path, SynthRig(), SynthRig())
    blank_stereo(inbox, "HB-0001_pose_s1")
    blank_stereo(inbox, "HB-0002_pose_s1")
    blank_stereo(inbox, "HB-0002_pose_s2")
    blank_stereo(inbox, "HB-0003_pose_s2")                       # HB-0003 was never calibrated
    p.scan()
    job = p.run_now("pose:s1:HB-0001+HB-0002")
    assert job["state"] == "done" and job["passed"] is False and job["fix"] == "redo"
    rep = json.loads((p.store.root / job["report"]).read_text())
    assert rep["measured"] is False and len(rep["reasons"]) == 2 and rep["action"] == ACTIONS["redo"]["pose"]
    waiting = p.run_now("pose:s2:HB-0002+HB-0003")
    assert waiting["state"] == "waiting" and "HB-0003 has no passing calibration" in waiting["message"]
    assert "pose:s2:HB-0002+HB-0003" not in p.store.ledger()     # nothing recorded: it retries when a calibration lands


# --- server ------------------------------------------------------------------------------------
def test_dashboard_serves_the_tag_sheet_the_registry_and_pose_results(tmp_path):
    from http.server import ThreadingHTTPServer

    from duet_calib.server import App, make_handler
    app = App(tmp_path)
    for serial in ("HB-0001", "HB-0002"):
        cal = rig_calibration(SynthRig(), serial)
        cal["_meta"] = {"kind": "calib", "recorded_utc": "2026-12-01T07:00:00Z", "tag": ""}
        app.store.save_report(app.store.headset_dir(serial), "cal0", cal)
    rep = build_pose_report([{"serial": "HB-0001", "sees": "HB-0002", "expected_tag": 51, "measure": {"frames": 30, "tags": {}}}], SIZE_MM)
    rep["_meta"] = {"kind": "pose", "recorded_utc": "2026-12-01T08:00:00Z", "tag": "s1"}
    rep["frames"] = {"HB-0001": [{"frame": 0}]}
    app.store.save_report(app.store.pair_dir("HB-0001", "HB-0002"), "p1", rep)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        state = json.load(urllib.request.urlopen(base + "/api/state"))
        assert state["settings"]["headband_tags"] == {"HB-0001": 50, "HB-0002": 51}    # assigned on first sight
        assert state["settings"]["headband_tag_mm"] == 80.0
        pair = state["pairs"][0]
        assert len(pair["poses"]) == 1 and pair["poses"][0]["fix"] == "redo" and pair["syncs"] == []
        assert "frames" not in pair["poses"][0]                                        # per-frame data stays out of the UI
        r = urllib.request.urlopen(base + "/api/assets/tags.pdf")
        assert r.status == 200 and r.read()[:5] == b"%PDF-"
        req = urllib.request.Request(base + "/api/settings", json.dumps({"headband_tags": {"HB-0001": 60, "HB-0002": 60}}).encode(),
                                     {"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 400 and "same tag id" in json.load(e.value)["error"]
        js = (__import__("pathlib").Path(__file__).parent.parent / "duet_calib/web/app.js").read_text()
        assert "/api/assets/tags.pdf" in js and "Pose checks" in js and 'pose: "Pair pose check"' in js
    finally:
        httpd.shutdown()


def test_a_broken_tag_list_stops_everything_that_needs_ids_instead_of_inventing_them(tmp_path):
    store, p = Store(tmp_path), tmp_path / "settings.json"
    broken = '{"measured_square_mm": 29.9, "headband_tags": {"HB-1": 50, "HB-2": 50, "HB-7": 57}}'
    p.write_text(broken)
    with pytest.raises(ValueError, match="tag id 50 is given to both HB-1 and HB-2"):
        store.tag_ids(["HB-7"])                        # not {"HB-7": 50}: two callers would make up different ids
    assert p.read_text() == broken                     # and the file is left for a person to fix
    p.write_text("{ not json")
    with pytest.raises(ValueError, match="Setup"):
        store.tag_ids(["HB-3"])
    assert p.read_text() == "{ not json"
    p.write_text(broken)                               # a file that cannot be read is refused, not overwritten (test_review_dash.py)
    store.update_settings({"headband_tags": {"HB-1": 50, "HB-2": 51}})     # saving the list on the Setup page repairs it
    assert store.tag_ids(["HB-3"]) == {"HB-1": 50, "HB-2": 51, "HB-7": 57, "HB-3": 52}


def test_giving_a_new_headset_its_id_leaves_the_rest_of_the_settings_file_alone(tmp_path):
    store, p = Store(tmp_path), tmp_path / "settings.json"
    p.write_text(json.dumps({"check_due_hours": "12h", "my_note": "keep me", "headband_tags": {"HB-1": 50}}))
    store.tag_ids(["HB-2"])
    assert json.loads(p.read_text()) == {"check_due_hours": "12h", "my_note": "keep me",
                                         "headband_tags": {"HB-1": 50, "HB-2": 51}}


def test_saving_the_tag_form_merges_and_never_moves_another_headsets_id(tmp_path):
    store = Store(tmp_path)
    assert store.tag_ids(["HB-1", "HB-2", "HB-3"]) == {"HB-1": 50, "HB-2": 51, "HB-3": 52}
    with pytest.raises(ValueError, match="tag id 52 is given to both HB-1 and HB-3"):
        store.update_settings({"headband_tags": {"HB-1": 52}})             # a form drawn before HB-3 existed
    assert store.tag_ids() == {"HB-1": 50, "HB-2": 51, "HB-3": 52}
    store.update_settings({"headband_tags": {"hb-1": 51, "HB-2": 50}})     # swapping two tags in one save is fine
    store.update_settings({"headband_tags": {"HB-3": None}})               # an emptied field takes it off the list
    assert store.tag_ids() == {"HB-1": 51, "HB-2": 50}


def test_dashboard_stays_up_and_says_so_when_the_tag_list_is_broken_or_full(tmp_path):
    from duet_calib.server import App
    app = App(tmp_path)
    cal = rig_calibration(SynthRig(), "HB-0001")
    cal["_meta"] = {"kind": "calib", "recorded_utc": "2026-12-01T07:00:00Z", "tag": ""}
    app.store.save_report(app.store.headset_dir("HB-0001"), "cal0", cal)
    assert app.state()["tag_problem"] is None
    (tmp_path / "settings.json").write_text('{"headband_tags": {"HB-8": 50, "HB-9": 50}}')
    state = app.state()                                                    # used to be a made-up id; must not be a crash either
    assert "tag id 50 is given to both HB-8 and HB-9" in state["tag_problem"] and state["settings"]["headband_tags"] == {}
    (tmp_path / "settings.json").write_text(json.dumps(
        {"headband_tags": {f"HB-{k:03d}": HEADBAND_IDS.start + k for k in range(len(HEADBAND_IDS))}}))
    assert "Without a tag id: HB-0001" in app.state()["tag_problem"]


# --- outcomes that only show up with other people around, long clips, or the wrong video ---------
def fake_obs(n, ratio=1.0):
    return [{"frame": k, "t": k / 30, "t_m": [0.0, 0.0, 1.0], "rvec": [0.0, 0.0, 0.0], "rms_px": 0.1, "edge_px": 40.0,
             "cams": "LR", "size_ratio": ratio, "facing_deg": 0.0} for k in range(n)]


def outcome(views):
    rep = build_pose_report(views, SIZE_MM)
    rep["_meta"] = {"kind": "pose"}
    return classify(rep), rep


def test_someone_elses_tag_in_the_picture_is_not_a_wrong_tag(seen):
    # The partner's tag was seen, just not for long enough, while a person from another pair stood in view.
    fix, rep = outcome(view({"frames": 30, "tags": {51: fake_obs(9), 63: fake_obs(12)}}))
    assert fix == "redo" and not rep["measured"] and "did not see" in rep["reasons"][0]
    # Only when the partner's own tag never shows at all is a different tag the supervisor's problem,
    # and then only a tag where the partner would be: straight ahead for at least half the clip.
    fix, rep = outcome(view({"frames": 30, "tags": {63: fake_obs(15)}}))
    assert fix == "supervisor" and "never HB-0042's tag 51" in rep["reasons"][0]


def test_a_fault_a_redo_cannot_fix_goes_to_the_supervisor_even_if_the_other_view_saw_nothing():
    a = {"serial": "HB-0041", "sees": "HB-0042", "expected_tag": 51, "measure": {"frames": 30, "tags": {51: fake_obs(12, ratio=0.9)}}}
    b = {"serial": "HB-0042", "sees": "HB-0041", "expected_tag": 50, "measure": {"frames": 30, "tags": {}}}
    fix, rep = outcome([a, b])
    assert fix == "supervisor" and rep["measured"] and len(rep["reasons"]) == 2
    assert "72.0 mm" in rep["reasons"][0] and "run a board check on HB-0041" in rep["reasons"][0]   # size or cameras: says both
    assert "did not see" in rep["reasons"][1]
    fix, rep = outcome([])                                     # no clips at all is not a pass
    assert fix == "redo" and not rep["passed"] and not rep["measured"]
    fix, rep = outcome([dict(a, measure={"frames": 30, "tags": {51: fake_obs(12, ratio=None)}})])
    assert fix == "ok" and "in both cameras in only 0 of 12 frames" in rep["notes"][0]    # the size check was skipped, and says why


def test_a_clip_at_another_resolution_than_the_calibration_is_refused(tmp_path):
    rig = wide_rig()
    cal = truth_cal(rig, tmp_path)
    w, h = cal["image_size"]
    small = np.zeros((h // 2, w // 2), np.uint8)
    with pytest.raises(ValueError, match=f"calibrated at {w} x {h}"):      # it would read every distance wrong and blame the tag
        measure_tags([(0, 0.0, small, small)], cal, SIZE_MM / 1000)


def watch_sync_screen(host_minus_real_s, start_s, seconds, fps=30.0):
    """What one headset reads off the sync screen: (its own clock, code) per frame."""
    real = start_s + 0.004 + np.arange(int(seconds * fps)) / fps
    return real + host_minus_real_s, np.floor(real / 0.07).astype(int) % CODE_MOD


def test_a_sync_clip_longer_than_one_code_cycle_fails_unless_the_clocks_are_known():
    truth_ms = 500_000.0                                       # headset clocks count from power-on, so minutes apart is normal
    def report(seconds, **kw):
        ta, ca = watch_sync_screen(0.0, 100.0, seconds)
        tb, cb = watch_sync_screen(truth_ms / 1000, 100.0, seconds)
        return build_sync_report("A", "B", ta, ca, tb, cb, **kw)
    assert wrap_s() < 45
    blind = report(45, coarse=0.0, coarse_known=False)         # the code repeats inside the clip: a cycle early, right, a cycle late
    assert not blind["passed"] and blind["n_alignments"] == 3 and "whole cycle" in blind["reasons"][0]
    known = report(45, coarse=495.0, coarse_known=True)        # wall-clock anchors say which one
    assert known["passed"] and abs(known["offset_ms"] - truth_ms) < 5 and "possible offsets" in " ".join(known["notes"])
    short = report(12, coarse=0.0, coarse_known=False)         # the 10 s routine needs no clock at all
    assert short["passed"] and short["n_alignments"] == 1 and abs(short["offset_ms"] - truth_ms) < 5
