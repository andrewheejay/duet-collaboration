"""Dashboard regressions from the review of the AprilTag change: the headband tag
list on Setup, what counts as "pending" on the worker screen, the report cache,
and JSON that every browser can read. No video is rendered here, so it is fast."""
import datetime as dt
import json
import logging
import os
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from duet_calib import fleet
from duet_calib.fleet import Session, Store, check_setting, iso, utcnow
from duet_calib.tagplan import HEADBAND_IDS, NO_FREE_ID


def ago(minutes):
    return iso(utcnow() - dt.timedelta(minutes=minutes))


def calib(minutes, rid="cal0"):
    return {"passed": True, "reasons": [],
            "_meta": {"kind": "calib", "id": rid, "recorded_utc": ago(minutes), "measured_square_mm": 29.9}}


def check(minutes, rid):
    return {"passed": True, "reasons": [], "measured": True, "rotation_drift_deg": 0.01,
            "_meta": {"kind": "check", "id": rid, "recorded_utc": ago(minutes), "calibration_id": "cal0"}}


def pair_report(kind, minutes, passed=True, **extra):
    return {"passed": passed, "measured": True, "reasons": [], "a": "HB-0041", "b": "HB-0042", **extra,
            "_meta": {"kind": kind, "recorded_utc": ago(minutes), "tag": "s1"}}


def _app(tmp_path, serials=()):
    from duet_calib.server import App
    app = App(tmp_path)
    for s in serials:                                   # a report folder is what makes a headset "known"
        app.store.headset_dir(s).mkdir(parents=True, exist_ok=True)
    return app


def _serve(app):
    from http.server import ThreadingHTTPServer

    from duet_calib.server import make_handler
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(base, path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req)
        return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def _strict(text):
    """Parse as a browser does: NaN and Infinity are not JSON."""
    def refuse(token):
        raise AssertionError(f"{token} in a JSON response: JSON.parse would throw")
    return json.loads(text, parse_constant=refuse)


# --- 3: a cleared tag id stays cleared ---------------------------------------------------------
def test_clearing_a_tag_id_frees_it_for_good_and_typing_one_brings_the_headset_back(tmp_path):
    app = _app(tmp_path, ["HB-0001", "HB-0002"])
    httpd, base = _serve(app)
    try:
        assert _post(base, "/api/settings", {"headband_tags": {"HB-0001": 60, "HB-0002": 61}})[0] == 200
        assert _post(base, "/api/settings", {"headband_tags": {"HB-0002": None}})[0] == 200   # the emptied row
        for _ in range(3):                                                                    # every screen polls every 2 s
            state = _strict(urllib.request.urlopen(base + "/api/state").read().decode())
            assert state["settings"]["headband_tags"] == {"HB-0001": 60}                       # not back as 50
            assert state["settings"]["headband_tags_cleared"] == ["HB-0002"]
            assert state["tag_problem"] is None                                               # cleared on purpose: not a problem
            assert [h["serial"] for h in state["headsets"]] == ["HB-0001", "HB-0002"]         # still listed, so it can get an id again
        assert json.loads((tmp_path / "settings.json").read_text())["headband_tags"] == {"HB-0001": 60}
        assert app.store.tag_ids(["HB-0001", "HB-0002"]) == {"HB-0001": 60}
        # Typing an id for it assigns it again and it is no longer remembered as cleared.
        assert _post(base, "/api/settings", {"headband_tags": {"HB-0002": 61}})[0] == 200
        state = json.load(urllib.request.urlopen(base + "/api/state"))
        assert state["settings"]["headband_tags"] == {"HB-0001": 60, "HB-0002": 61}
        assert state["settings"]["headband_tags_cleared"] == []
        # A headset that was cleared and never came back to the list is not printed on the tag sheet either.
        assert _post(base, "/api/settings", {"headband_tags": {"hb-0002": ""}})[0] == 200
        assert app.store.tag_ids(app.known_serials()) == {"HB-0001": 60}
    finally:
        httpd.shutdown()


def test_clearing_a_headset_that_is_gone_gets_a_new_headset_out_of_all_ids_in_use(tmp_path):
    n = len(HEADBAND_IDS)
    app = _app(tmp_path, [f"HB-{k:04d}" for k in range(1, n + 1)] + ["HB-0150"])
    state = app.state()
    assert f"{NO_FREE_ID}. Without a tag id: HB-0150." == state["tag_problem"]
    assert state["settings"]["headband_tags"]["HB-0001"] == 50
    app.store.update_settings({"headband_tags": {"HB-0001": None}})     # what the red text says to do
    for _ in range(2):
        state = app.state()
        tags = state["settings"]["headband_tags"]
        assert "HB-0001" not in tags and tags["HB-0150"] == 50 and len(tags) == n
        assert state["tag_problem"] is None


def test_a_cleared_headset_that_still_sends_a_pose_clip_gets_the_no_id_error_not_a_made_up_id(tmp_path):
    from duet_calib.jobs import run_pose
    from duet_calib.synth import SynthRig, rig_calibration

    store = Store(tmp_path)
    for serial in ("HB-0001", "HB-0002"):
        cal = rig_calibration(SynthRig(), serial)
        cal["_meta"] = {"kind": "calib", "recorded_utc": ago(600), "tag": ""}
        store.save_report(store.headset_dir(serial), "cal0", cal)
    assert store.tag_ids(["HB-0001", "HB-0002"]) == {"HB-0001": 50, "HB-0002": 51}
    store.update_settings({"headband_tags": {"HB-0002": None}})
    sess = Session(key="pose:s1:HB-0001+HB-0002", kind="pose", serials=["HB-0001", "HB-0002"], tag="s1", files={},
                   recorded_utc=ago(5), time_source="sidecar", fingerprint="f", complete=True)
    with pytest.raises(ValueError, match="HB-0002 has no headband tag id: it was cleared on the Setup page"):
        run_pose(sess, store, store.settings(), lambda *_: None)   # says why, not "all ids are in use"
    assert store.tag_ids() == {"HB-0001": 50}                            # and still no id for it


# --- 4: a tag list that is not valid is never erased by a save -----------------------------------
BROKEN = {"my_note": "keep me", "pairs": [["HB-1", "HB-2"]], "headband_tags": {"HB-1": 50, "HB-2": 50, "HB-7": 57}}


def test_saving_another_setting_leaves_a_tag_list_that_is_not_valid_on_file(tmp_path):
    app = _app(tmp_path, ["HB-1", "HB-2", "HB-7"])
    p = tmp_path / "settings.json"
    p.write_text(json.dumps(BROKEN))
    assert "tag id 50 is given to both HB-1 and HB-2" in app.state()["tag_problem"]
    httpd, base = _serve(app)
    try:
        # The Settings form posts every one of its fields; none of them is the tag list.
        form = {"measured_square_mm": "", "expected_baseline_mm": "60", "baseline_tol_mm": "2", "check_due_hours": "14",
                "step": "3", "model": "rational", "board_json": "", "supervisor_name": "Sam", "headband_tag_mm": "80",
                "auto_process": True}
        code, out = _post(base, "/api/settings", form)
        assert code == 200 and out["supervisor_name"] == "Sam"
        raw = json.loads(p.read_text())
        assert raw["headband_tags"] == BROKEN["headband_tags"]            # the typed list is still there
        assert raw["my_note"] == "keep me" and raw["pairs"] == [["HB-1", "HB-2"]] and raw["supervisor_name"] == "Sam"
        for _ in range(2):                                                # and no poll renumbers anyone
            state = json.load(urllib.request.urlopen(base + "/api/state"))
            assert "tag id 50 is given to both HB-1 and HB-2" in state["tag_problem"]
            assert json.loads(p.read_text())["headband_tags"] == BROKEN["headband_tags"]
        # A tag save that leaves the list broken is refused whole, with the reason.
        code, out = _post(base, "/api/settings", {"headband_tags": {"HB-7": 58}})
        assert code == 400 and "tag id 50 is given to both HB-1 and HB-2" in out["error"]
        assert json.loads(p.read_text())["headband_tags"] == BROKEN["headband_tags"]
        # Repair: one row is typed, it is merged into the entries on file, HB-7 keeps its printed tag 57.
        assert _post(base, "/api/settings", {"headband_tags": {"HB-2": 51}})[0] == 200
        state = json.load(urllib.request.urlopen(base + "/api/state"))
        assert state["tag_problem"] is None
        assert state["settings"]["headband_tags"] == {"HB-1": 50, "HB-2": 51, "HB-7": 57}
        assert json.loads(p.read_text())["my_note"] == "keep me"
    finally:
        httpd.shutdown()


def test_an_id_typed_in_quotes_by_hand_is_repaired_without_touching_the_other_rows(tmp_path):
    store, p = Store(tmp_path), tmp_path / "settings.json"
    p.write_text(json.dumps({"headband_tags": {"hb-1": 50, "HB-7": "57"}}))
    with pytest.raises(ValueError, match="HB-7 needs a whole tag id"):
        store.tag_ids(["HB-1"])
    store.update_settings({"check_due_hours": 8})
    assert json.loads(p.read_text()) == {"headband_tags": {"hb-1": 50, "HB-7": "57"}, "check_due_hours": 8.0}
    store.update_settings({"headband_tags": {"HB-7": 57}})
    assert store.tag_ids(["HB-1", "HB-7", "HB-9"]) == {"HB-1": 50, "HB-7": 57, "HB-9": 51}


def test_a_settings_file_that_cannot_be_parsed_is_never_overwritten_by_a_save(tmp_path):
    app = _app(tmp_path, ["HB-1", "HB-7"])
    p = tmp_path / "settings.json"
    text = '{"supervisor_name": "Sam", "headband_tags": {"HB-1": 50, "HB-7": 57},}'     # a trailing comma
    p.write_text(text)
    state = app.state()
    assert "settings.json cannot be read" in state["tag_problem"] and "by hand" in state["tag_problem"]
    httpd, base = _serve(app)
    try:
        for body in ({"supervisor_name": "Kim"}, {"headband_tags": {"HB-1": 50}}, {"headband_tags": {"HB-1": None}}):
            code, out = _post(base, "/api/settings", body)
            assert code == 400 and "settings.json cannot be read" in out["error"] and "nothing was saved" in out["error"], body
            assert p.read_text() == text
        assert urllib.request.urlopen(base + "/api/state").status == 200
        assert p.read_text() == text
        p.write_text(text.replace("},}", "}}"))                            # the person takes the comma out
        assert _post(base, "/api/settings", {"supervisor_name": "Kim"})[0] == 200
        state = json.load(urllib.request.urlopen(base + "/api/state"))
        assert state["tag_problem"] is None and state["settings"]["headband_tags"] == {"HB-1": 50, "HB-7": 57}
        assert state["settings"]["supervisor_name"] == "Kim"
    finally:
        httpd.shutdown()


# --- 9: an upload that could not be processed is only replaced by a report of its own kind -----------
def _pair_floor(tmp_path, sessions):
    app = _app(tmp_path)
    for s in ("HB-0041", "HB-0042"):
        app.store.save_report(app.store.headset_dir(s), "cal0", calib(600))
    app.proc.snapshot = lambda: sessions
    return app


def _worker(app):
    state = app.state()
    return [h["worker"]["title"] for h in state["headsets"]]


def pose_session(state, minutes, serials=("HB-0041", "HB-0042"), kind="pose", files=None):
    return {"key": f"{kind}:s1:{'+'.join(serials)}", "kind": kind, "serials": list(serials), "state": state, "tag": "s1",
            "recorded_utc": ago(minutes), "files": files or {}, "problems": [], "warnings": [], "complete": True}


@pytest.mark.parametrize("kind", ["pose", "sync"])
def test_a_pair_upload_that_could_not_be_processed_is_not_hidden_by_the_board_check(tmp_path, kind):
    # The documented order: sync, pose, then the board check 25 to 30 s later. The pose job ends in error.
    app = _pair_floor(tmp_path, [pose_session("error", 10, kind=kind)])
    for s in ("HB-0041", "HB-0042"):
        app.store.save_report(app.store.headset_dir(s), "chk1", check(9, "chk1"))        # recorded after the pose clip
    assert _worker(app) == ["Upload problem", "Upload problem"]                            # was Ready / Ready
    assert [s["kind"] for s in app.headset("HB-0041")["pending"]] == [kind]               # and on the headset page
    # The other pair kind does not replace it either.
    other = "sync" if kind == "pose" else "pose"
    app.store.save_report(app.store.pair_dir("HB-0041", "HB-0042"), "o1", pair_report(other, 8))
    assert _worker(app) == ["Upload problem", "Upload problem"]
    # Nor does a report of the same kind that HB-0041 made with a different partner.
    app.store.save_report(app.store.pair_dir("HB-0041", "HB-0043"), "x1", dict(pair_report(kind, 7), b="HB-0043"))
    assert _worker(app)[:2] == ["Upload problem", "Upload problem"]
    # A later report of the same kind in this pair's folder does: the pair did it again.
    app.store.save_report(app.store.pair_dir("HB-0041", "HB-0042"), "n1", pair_report(kind, 6))
    assert _worker(app)[:2] == ["Ready", "Ready"]
    assert app.headset("HB-0041")["pending"] == []


def test_an_older_report_of_the_same_kind_does_not_hide_a_newer_pose_error(tmp_path):
    app = _pair_floor(tmp_path, [pose_session("error", 10)])
    for s in ("HB-0041", "HB-0042"):
        app.store.save_report(app.store.headset_dir(s), "chk1", check(9, "chk1"))
    app.store.save_report(app.store.pair_dir("HB-0041", "HB-0042"), "old", pair_report("pose", 300))
    assert _worker(app) == ["Upload problem", "Upload problem"]


def test_a_pose_upload_that_never_completed_shows_until_the_pair_does_it_again(tmp_path):
    clip = tmp_path / "HB-0041_pose_s1_L.mp4"
    clip.write_bytes(b"x")
    os.utime(clip, (0, 0))                                                 # untouched for far more than 10 minutes
    half = pose_session("incomplete", 10, serials=("HB-0041",), files={"HB-0041": {"L": str(clip)}})
    app = _pair_floor(tmp_path, [half])
    for s in ("HB-0041", "HB-0042"):
        app.store.save_report(app.store.headset_dir(s), "chk1", check(9, "chk1"))
    assert _worker(app) == ["Upload problem", "Ready"]                      # HB-0042's clips never came: nothing to show there
    assert app.headset("HB-0041")["pending"][0]["state"] == "stalled"
    app.store.save_report(app.store.pair_dir("HB-0041", "HB-0042"), "n1", pair_report("pose", 6))
    assert _worker(app) == ["Ready", "Ready"]


def test_a_check_upload_error_is_still_replaced_by_the_headsets_own_later_report_only(tmp_path):
    err = {"key": "check:HB-0041:d1", "kind": "check", "serials": ["HB-0041"], "state": "error", "recorded_utc": ago(10),
           "files": {}}
    app = _pair_floor(tmp_path, [err])
    app.store.save_report(app.store.pair_dir("HB-0041", "HB-0042"), "n1", pair_report("pose", 6))
    assert _worker(app) == ["Upload problem", "Ready"]                      # a pose report says nothing about the board check
    app.store.save_report(app.store.headset_dir("HB-0041"), "chk1", check(9, "chk1"))
    assert _worker(app) == ["Ready", "Ready"]


# --- 11: an unchanged report file is parsed once ---------------------------------------------------
def _count_parses(monkeypatch):
    calls, real = [], json.loads

    def counting(s, *a, **kw):
        calls.append(1)
        return real(s, *a, **kw)
    monkeypatch.setattr(fleet.json, "loads", counting)
    return calls


def test_unchanged_report_files_are_not_parsed_again_and_the_frame_list_is_not_kept(tmp_path, monkeypatch):
    store = Store(tmp_path)
    pd, hd = store.pair_dir("HB-0041", "HB-0042"), store.headset_dir("HB-0041")
    frames = {"HB-0041": [{"frame": k, "t_m": [0.0, 0.0, 1.0]} for k in range(100)]}
    store.save_report(pd, "p1", pair_report("pose", 30, frames=frames, views={"HB-0041": {"frames": 100, "range_m": 1.0}}))
    store.save_report(pd, "s1", pair_report("sync", 31, offset_ms=2500.0))
    store.save_report(hd, "cal0", dict(calib(600), rectification={"R1": [1.0]}, stereo={"baseline_mm": 60.0}))
    store.save_report(hd, "chk1", dict(check(20, "chk1"), frames=[{"frame": 1, "cross_px": 0.2}]))
    calls = _count_parses(monkeypatch)
    first, reps = store.pairs(), store.reports("HB-0041")
    assert len(calls) == 4
    for _ in range(3):                                   # the next polls and inbox scans
        assert store.pairs() == first and store.reports("HB-0041") == reps
    assert len(calls) == 4                               # nothing was read again
    pose = first[0]["poses"][0]
    assert "frames" not in pose and pose["views"]["HB-0041"] == {"frames": 100, "range_m": 1.0}
    assert "frames" not in reps[1] and reps[0]["rectification"] == {"R1": [1.0]}     # the certificate still gets this
    assert json.loads((pd / "p1.json").read_text())["frames"] == frames              # the file keeps everything
    # What a caller does to a report it was handed stays out of the next answer.
    pose["passed"], pose["_meta"]["id"] = "changed", "changed"
    again = store.pairs()[0]["poses"][0]
    assert again["passed"] is True and again["_meta"]["id"] == "p1"


def test_a_changed_or_deleted_report_file_is_picked_up_and_forgotten(tmp_path, monkeypatch):
    store = Store(tmp_path)
    pd = store.pair_dir("HB-0041", "HB-0042")
    store.save_report(pd, "p1", pair_report("pose", 30, range_difference_m=0.11))
    store.save_report(pd, "s1", pair_report("sync", 31, offset_ms=2500.0))
    before = (pd / "p1.json").stat()
    assert store.pairs()[0]["poses"][0]["range_difference_m"] == 0.11
    # Rewritten with the same length and (on a coarse clock) the same time: still noticed.
    store.save_report(pd, "p1", pair_report("pose", 30, range_difference_m=0.22))
    os.utime(pd / "p1.json", ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (pd / "p1.json").stat().st_size == before.st_size
    assert store.pairs()[0]["poses"][0]["range_difference_m"] == 0.22
    # Damaged on disk, then put right by hand.
    good = (pd / "p1.json").read_text()
    (pd / "p1.json").write_text(good[: len(good) // 2])
    calls = _count_parses(monkeypatch)
    for _ in range(3):
        p = store.pairs()[0]
        assert p["poses"] == [] and len(p["unreadable"]) == 1 and p["unreadable"][0].startswith("p1.json (")
    assert len(calls) == 1                               # a file that cannot be read is not read on every poll either
    (pd / "p1.json").write_text(good)
    assert store.pairs()[0]["unreadable"] == [] and len(store.pairs()[0]["poses"]) == 1
    # Deleted files and folders leave the answer and the memory.
    (pd / "p1.json").unlink()
    p = store.pairs()[0]
    assert p["poses"] == [] and len(p["syncs"]) == 1
    assert store.cached_reports() == 1
    (pd / "s1.json").unlink()
    pd.rmdir()
    assert store.pairs() == [] and store.cached_reports() == 0
    hd = store.headset_dir("HB-0041")
    store.save_report(hd, "cal0", calib(600))
    assert len(store.reports("HB-0041")) == 1 and store.cached_reports() == 1
    (hd / "cal0.json").unlink()
    hd.rmdir()
    assert store.reports("HB-0041") == [] and store.serials() == [] and store.cached_reports() == 0


# --- 10 (writer side): NaN never reaches a report file or a browser -----------------------------------
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), np.float64("nan"), np.float32("-inf"), np.array([1.0, np.nan])])
def test_a_report_with_a_number_that_is_not_finite_is_refused_not_saved(tmp_path, bad):
    store = Store(tmp_path)
    d = store.pair_dir("HB-0041", "HB-0042")
    rep = pair_report("pose", 5, views={"HB-0041": {"range_m": bad, "frames": 12}})
    with pytest.raises(ValueError, match=r"views\.HB-0041\.range_m") as e:
        store.save_report(d, "p1", rep)
    assert "no report was saved" in str(e.value)
    assert not d.exists() or list(d.iterdir()) == []                       # no file and no half-written one
    store.save_report(d, "p1", pair_report("pose", 5, views={"HB-0041": {"range_m": np.float64(0.9), "t": np.array([1.0, 2.0])}}))
    assert json.loads((d / "p1.json").read_text())["views"]["HB-0041"] == {"range_m": 0.9, "t": [1.0, 2.0]}


def test_a_job_whose_result_is_not_a_number_ends_in_a_clear_error_and_files_nothing(tmp_path, monkeypatch):
    from duet_calib import jobs

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for serial in ("HB-0041", "HB-0042"):
        (inbox / f"{serial}_sync_s1_L.mp4").write_bytes(b"x")

    def nan_sync(session, store, settings, progress):
        a, b = session.serials
        rep = {"passed": False, "measured": False, "reasons": ["x"], "a": a, "b": b, "decoded_fraction_a": float("nan"),
               "_meta": {"kind": "sync", "recorded_utc": session.recorded_utc, "tag": session.tag}}
        return jobs._file_report(store.pair_dir(a, b), "r1", rep, store)
    monkeypatch.setitem(jobs.RUNNERS, "sync", nan_sync)
    p = jobs.Processor(Store(tmp_path / "data"), inbox)
    job = p.run_now("sync:s1:HB-0041+HB-0042")
    assert job["state"] == "error" and "decoded_fraction_a" in job["message"] and "not a number" in job["message"]
    assert p.store.pairs() == [] or p.store.pairs()[0]["syncs"] == []
    assert p.store.ledger()["sync:s1:HB-0041+HB-0042"]["state"] == "error"


def test_a_nan_already_in_a_saved_report_reaches_every_screen_as_null(tmp_path):
    app = _app(tmp_path)
    pd, hd = app.store.pair_dir("HB-0041", "HB-0042"), app.store.headset_dir("HB-0041")
    pd.mkdir(parents=True)
    hd.mkdir(parents=True)
    (pd / "p1.json").write_text('{"passed": true, "measured": true, "_meta": {"kind": "pose", "recorded_utc": "%s"}, '
                                '"views": {"HB-0041": {"range_m": NaN, "position_m": [NaN, Infinity, -Infinity]}}}' % ago(5))
    (pd / "s1.json").write_text('{"passed": false, "measured": false, "decoded_fraction_a": NaN, '
                                '"_meta": {"kind": "sync", "recorded_utc": "%s"}}' % ago(6))
    app.store.save_report(hd, "cal0", calib(600))
    (hd / "chk1.json").write_text(json.dumps(check(9, "chk1")).replace("0.01", "NaN"))
    httpd, base = _serve(app)
    try:
        state = _strict(urllib.request.urlopen(base + "/api/state").read().decode())
        pair = state["pairs"][0]
        assert pair["poses"][0]["views"]["HB-0041"] == {"range_m": None, "position_m": [None, None, None]}
        assert pair["syncs"][0]["decoded_fraction_a"] is None
        assert [h["serial"] for h in state["headsets"]] == ["HB-0041"]
        detail = _strict(urllib.request.urlopen(base + "/api/headsets/HB-0041").read().decode())
        assert [r["rotation_drift_deg"] for r in detail["reports"] if r["_meta"]["kind"] == "check"] == [None]
        _strict(urllib.request.urlopen(base + "/api/headsets/HB-0041/certificate").read().decode())
    finally:
        httpd.shutdown()


# --- small ones --------------------------------------------------------------------------------------
def test_a_huge_number_is_refused_like_any_other_bad_value(tmp_path):
    huge = 10 ** 400
    with pytest.raises(ValueError, match="needs a whole tag id from 50 to 149"):
        check_setting("headband_tags", {"HB-1": huge})
    for key in ("step", "check_due_hours", "headband_tag_mm"):
        with pytest.raises(ValueError, match="must be"):
            check_setting(key, huge)
    assert check_setting("headband_tags", {"HB-1": 60.0, "HB-2": 61}) == {"HB-1": 60, "HB-2": 61}
    for bad in (60.5, float("inf"), float("nan"), 1e300, -huge, "60", None, True):
        with pytest.raises(ValueError):
            check_setting("headband_tags", {"HB-1": bad})
    # Hand-edited into the file, it is one bad entry, not a dashboard that answers 500.
    app = _app(tmp_path, ["HB-1"])
    (tmp_path / "settings.json").write_text('{"headband_tags": {"HB-1": 1%s}, "step": 1%s}' % ("0" * 400, "0" * 400))
    state = app.state()
    assert "needs a whole tag id" in state["tag_problem"] and state["settings"]["step"] == 3


def test_a_serial_cannot_end_in_a_newline(tmp_path):
    with pytest.raises(ValueError, match="not a headset serial"):
        check_setting("headband_tags", {"HB-1\n": 60})
    with pytest.raises(ValueError):
        check_setting("pairs", [["HB-1\n", "HB-2"]])
    with pytest.raises(ValueError):
        check_setting("headband_tags_cleared", ["HB-1\n"])
    with pytest.raises(ValueError, match="bad serial"):
        Store(tmp_path).headset_dir("HB-1\n")
    assert check_setting("headband_tags", {"hb-0042": 60}) == {"HB-0042": 60}


def test_a_problem_that_repeats_on_every_poll_is_logged_once(tmp_path, caplog):
    app = _app(tmp_path, ["HB-1", "HB-2", "HB-3"])
    (tmp_path / "settings.json").write_text(json.dumps({"step": "abc", "headband_tags": {"HB-1": 60, "HB-2": 60}}))
    (tmp_path / "pairs").mkdir()
    (tmp_path / "pairs" / ".DS_Store").write_text("x")
    pd = app.store.pair_dir("HB-1", "HB-2")
    pd.mkdir()
    (pd / "broken.json").write_text("{nope")
    with caplog.at_level(logging.WARNING, logger="duet_calib.fleet"):
        for _ in range(4):
            app.state()
        said = [r.getMessage() for r in caplog.records]
        assert len([m for m in said if "step must be a number" in m]) == 1
        assert len([m for m in said if "tag id 60 is given to both" in m]) == 1
        assert len([m for m in said if ".DS_Store" in m]) == 1
        assert len([m for m in said if "broken.json" in m]) == 1
        # Put right and broken again: that is news, so it is said again.
        (tmp_path / "settings.json").write_text(json.dumps({"step": 4}))
        app.state()
        (tmp_path / "settings.json").write_text(json.dumps({"step": "abc"}))
        app.state()
        assert len([r for r in caplog.records if "step must be a number" in r.getMessage()]) == 2
