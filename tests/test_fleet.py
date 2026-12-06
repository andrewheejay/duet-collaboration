"""Dashboard layer: inbox parsing, purchasability windows, and one end-to-end run."""
import datetime as dt
import json
import threading
import urllib.request

import pytest

from duet_calib.fleet import (certificate, classify, headset_status, pair_drift, scan_inbox, windows,
                              worker_state)

T0 = dt.datetime(2026, 12, 1, 8, tzinfo=dt.timezone.utc)


def at(h):
    return (T0 + dt.timedelta(hours=h)).isoformat().replace("+00:00", "Z")


def calib(h, passed=True, rid=None):
    return {"passed": passed, "reasons": [] if passed else ["bad"],
            "_meta": {"kind": "calib", "id": rid or f"cal{h}", "recorded_utc": at(h), "measured_square_mm": 29.9}}


def check(h, passed=True, cal="cal0"):
    return {"passed": passed, "reasons": [] if passed else ["cameras rotated 0.2 deg"],
            "_meta": {"kind": "check", "id": f"chk{h}", "recorded_utc": at(h), "calibration_id": cal}}


NOW = T0 + dt.timedelta(hours=40)


def statuses(reps):
    return [w["status"] for w in windows(reps, NOW)]


def test_passing_checks_certify_the_hours_between():
    assert statuses([calib(0), check(1), check(9), check(25)]) == ["certified", "certified", "certified", "open"]


def test_failed_end_check_marks_the_whole_window_affected():
    ws = windows([calib(0), check(1), measured_fail(9)], NOW)
    assert [w["status"] for w in ws] == ["certified", "affected", "affected"]
    assert "rotated" in ws[1]["reason"]
    assert ws[2]["calibration_id"] is None  # nothing valid to hand a buyer after a failed check


def test_recalibrating_without_a_check_leaves_hours_unverified():
    assert statuses([calib(0), check(1), calib(9, rid="cal9")]) == ["certified", "unverified", "open"]


def test_check_against_a_different_calibration_is_not_certified():
    reps = [calib(0), check(1), check(9, cal="cal-other")]
    assert statuses(reps)[1] == "unverified"


def test_no_calibration_means_uncalibrated():
    assert statuses([check(1, cal=None)]) == ["uncalibrated"]


def blind_check(h):
    """A check where the board was barely seen: nothing was measured."""
    return {"passed": False, "reasons": ["board seen clearly in only 2 frames; need 5"],
            "_meta": {"kind": "check", "id": f"blind{h}", "recorded_utc": at(h), "calibration_id": "cal0"}}


def measured_fail(h):
    r = check(h, passed=False)
    r["rotation_drift_deg"] = 0.2
    return r


def test_classify_separates_bad_capture_from_moved_cameras():
    assert classify(check(1)) == "ok"
    assert classify(blind_check(1)) == "redo"
    assert classify(measured_fail(1)) == "swap"
    assert classify(calib(0, passed=False)) == "supervisor"


def test_bad_capture_does_not_cost_the_hours():
    # The blind check measured nothing, so the window stays open (not affected).
    assert statuses([calib(0), check(1), blind_check(9)]) == ["certified", "open"]
    # And a good retry right after closes it as certified.
    assert statuses([calib(0), check(1), blind_check(9), check(9.2)]) == ["certified", "certified", "open"]
    # A real measured failure still marks the window affected.
    assert statuses([calib(0), check(1), measured_fail(9)])[1] == "affected"


def test_redo_escalates_to_supervisor_after_two_tries():
    one = headset_status([calib(0), check(1), blind_check(39)], 14, NOW)
    assert (one["code"], one["fix"]) == ("redo", "redo")
    two = headset_status([calib(0), check(1), blind_check(38), blind_check(39)], 14, NOW)
    assert (two["code"], two["fix"]) == ("redo", "supervisor")
    moved = headset_status([calib(0), check(1), measured_fail(39)], 14, NOW)
    assert (moved["code"], moved["fix"]) == ("recalibrate", "swap")


def test_worker_screen_says_one_thing():
    st = lambda reps: headset_status(reps, 14, NOW)
    assert worker_state(st([calib(0), check(39)]), [], None, "Sam")["code"] == "ready"
    assert worker_state(st([calib(0), check(1), blind_check(39)]), [], None, "Sam")["code"] == "redo"
    w = worker_state(st([calib(0), check(1), measured_fail(39)]), [], None, "Sam")
    assert w["code"] == "swap" and "Sam" in w["line"] and w["tone"] == "stop"
    assert worker_state(st([]), [], None, "")["code"] == "get_supervisor"
    busy = worker_state(st([calib(0), check(39)]), [{"state": "running"}], None, "Sam")
    assert busy["code"] == "checking"
    failed_sync = {"passed": False, "_meta": {"recorded_utc": at(39)}}
    assert worker_state(st([calib(0), check(39)]), [], failed_sync, "Sam")["code"] == "redo_sync"
    # Worker text never shows engine numbers or jargon.
    for reps in ([calib(0), check(1), measured_fail(39)], [calib(0), check(1), blind_check(39)]):
        line = worker_state(st(reps), [], None, "Sam")["line"]
        assert "deg" not in line and "px" not in line


def test_headset_status_headlines():
    due = 14
    assert headset_status([], due, NOW)["code"] == "uncalibrated"
    assert headset_status([calib(0, passed=False)], due, NOW)["code"] == "recalibrate"
    assert headset_status([calib(0), check(39)], due, NOW)["code"] == "ready"
    assert headset_status([calib(0), check(20)], due, NOW)["code"] == "due"
    assert headset_status([calib(0), measured_fail(39)], due, NOW)["code"] == "recalibrate"
    # Nominal square size is a warning a buyer would care about.
    c = calib(0)
    c["_meta"]["measured_square_mm"] = None
    assert any("calipers" in w for w in headset_status([c, check(39)], due, NOW)["warnings"])


def test_certificate_names_the_calibration_for_certified_hours():
    reps = [dict(calib(0), stereo={"baseline_mm": 60.0}), check(1), check(9)]
    cert = certificate("HB-1", reps, NOW)
    assert cert["summary_hours"]["certified"] == 9.0
    assert list(cert["calibrations"]) == ["cal0"]


def test_pair_drift_from_two_syncs():
    s0 = {"passed": True, "offset_ms": 2500.0, "_meta": {"id": "a", "recorded_utc": at(0)}}
    s1 = {"passed": True, "offset_ms": 2500.0 + 0.020 * 3600 * 24, "_meta": {"id": "b", "recorded_utc": at(24)}}
    assert pair_drift([s0, s1])[0]["drift_ppm"] == pytest.approx(20.0)


def test_inbox_grouping(tmp_path):
    for n in ["HB-1_calib_L.mp4", "HB-1_calib_R.mp4", "HB-1_check_d1_L.mp4",
              "HB-1_sync_d1_L.mp4", "HB-2_sync_d1_L.mp4", "notes.txt", "bad name.mp4"]:
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "HB-1_calib_L.ts.csv").write_text("# wall_clock_at_start_ns=1796500000000000000\nframe,t_host_ns\n0,5\n")
    s = {x.key: x for x in scan_inbox(tmp_path)}
    assert set(s) == {"calib:HB-1:", "check:HB-1:d1", "sync:d1:HB-1+HB-2"}
    assert s["calib:HB-1:"].complete and s["calib:HB-1:"].time_source == "sidecar"
    assert any("sidecars" in w for w in s["calib:HB-1:"].warnings)  # right sidecar missing
    assert not s["check:HB-1:d1"].complete  # right clip not uploaded yet
    assert s["sync:d1:HB-1+HB-2"].complete


def test_dashboard_end_to_end(tmp_path):
    """Quick synthetic fleet through the real engine and the HTTP API."""
    from http.server import ThreadingHTTPServer

    from duet_calib.demo_fleet import make_demo_fleet
    from duet_calib.server import App, make_handler

    make_demo_fleet(tmp_path / "inbox", quick=True, log=lambda *_: None)
    app = App(tmp_path)
    for sess in app.proc.scan():
        job = app.proc.run_now(sess.key)
        assert job["state"] == "done", job

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        state = json.load(urllib.request.urlopen(base + "/api/state"))
        hs = {h["serial"]: h for h in state["headsets"]}
        assert hs["HB-0041"]["status"]["code"] == "recalibrate"   # bumped 0.2 deg on day 2
        assert abs(hs["HB-0041"]["baseline_mm"] - 60.0) < 0.3
        assert abs(hs["HB-0042"]["baseline_mm"] - 60.5) < 0.3
        d = json.load(urllib.request.urlopen(base + "/api/headsets/HB-0041"))
        assert [w["status"] for w in d["windows"]][-2:] == ["affected", "affected"]
        assert any(w["status"] == "certified" for w in d["windows"])
        pair = state["pairs"][0]
        assert pair["drift"][0]["drift_ppm"] == pytest.approx(20.0, abs=2.0)
        assert "<title>" in urllib.request.urlopen(base + "/").read().decode()
        assert "Screen not connected" in urllib.request.urlopen(base + "/kiosk").read().decode()
        assert hs["HB-0041"]["worker"]["code"] == "swap"
        assert hs["HB-0042"]["worker"]["tone"] in ("go", "redo")
    finally:
        httpd.shutdown()
