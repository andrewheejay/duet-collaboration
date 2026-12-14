"""Dashboard layer: inbox parsing, purchasability windows, and one end-to-end run."""
import datetime as dt
import json
import threading
import urllib.error
import urllib.request

import pytest

from duet_calib.fleet import (Store, certificate, classify, headset_status, pair_drift, scan_inbox, windows,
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


def sync(h, offset_ms, boot_a=-1000.0, boot_b=-1002.5):
    return {"passed": True, "a": "HB-1", "b": "HB-2", "offset_ms": offset_ms,
            "_meta": {"id": f"s{h}", "recorded_utc": at(h), "host_minus_wall_s": {"HB-1": boot_a, "HB-2": boot_b}}}


def test_pair_drift_from_two_syncs():
    s0, s1 = sync(0, 2500.0), sync(24, 2500.0 + 0.020 * 3600 * 24)
    assert pair_drift([s0, s1])[0]["drift_ppm"] == pytest.approx(20.0)


def test_pair_drift_refuses_to_compare_across_a_reboot():
    day1, day2 = sync(0, 2500.0), sync(24, 2500.0 + 0.020 * 3600 * 24)
    rebooted = sync(48, 987654.0, boot_a=-1000.0 - 40000, boot_b=-1002.5)  # HB-1 restarted
    d = pair_drift([day1, day2, rebooted, sync(72, 987654.0 + 0.020 * 3600 * 24, boot_a=-41000.0)])
    assert [r["drift_ppm"] is None for r in d] == [False, True, False]
    assert d[0]["drift_ppm"] == pytest.approx(20.0)
    assert "restarted" in d[1]["reason"]
    assert d[2]["drift_ppm"] == pytest.approx(20.0)  # same boot again after the restart
    # Reports from before boot tracking cannot be proven comparable.
    old = {"passed": True, "a": "HB-1", "b": "HB-2", "offset_ms": 1.0, "_meta": {"id": "o", "recorded_utc": at(1)}}
    assert pair_drift([old, sync(2, 2.0)])[0]["drift_ppm"] is None


def test_sidecar_units_give_one_anchor(tmp_path):
    """read_sidecar_anchor and load_timestamps share one parser, so ns, us, ms and s sidecars agree."""
    from duet_calib.fleet import read_sidecar_anchor
    from duet_calib.io import load_timestamps

    wall = "# wall_clock_at_start_ns=1796500000000000000\n"
    variants = {"ns": ("frame,t_host_ns", 5_000_000_000), "us": ("frame,t_host_us", 5_000_000),
                "ms": ("frame,t_ms", 5_000), "s": ("frame,t_s", 5)}
    for unit, (header, first) in variants.items():
        p = tmp_path / f"{unit}.ts.csv"
        p.write_text(f"{wall}{header}\n0,{first}\n1,{first + (16_666_667 if unit == 'ns' else 0)}\n")
        assert read_sidecar_anchor(p) == (1796500000000000000, 5_000_000_000), unit
        assert load_timestamps(p)[0] == pytest.approx(5.0)
    bare = tmp_path / "bare.ts.csv"
    bare.write_text(wall + "5.0\n5.1\n")
    assert read_sidecar_anchor(bare) == (1796500000000000000, 5_000_000_000)


def _sync_clips(d, serial, tag, wall_s, host_s=5.0):
    (d / f"{serial}_sync_{tag}_L.mp4").write_bytes(b"x")
    (d / f"{serial}_sync_{tag}_L.ts.csv").write_text(
        f"# wall_clock_at_start_ns={int(wall_s * 1e9)}\nframe,t_host_ns\n0,{int(host_s * 1e9)}\n")


def test_two_pairs_can_share_a_sync_tag(tmp_path):
    w = T0.timestamp()
    for serial, t in (("HB-1", w), ("HB-2", w + 5), ("HB-3", w + 3600), ("HB-4", w + 3605)):
        _sync_clips(tmp_path, serial, "d2start", t)
    # Known pairs split them.
    s = {x.key: x for x in scan_inbox(tmp_path, known_pairs=[("HB-1", "HB-4"), ("HB-2", "HB-3")])}
    assert set(s) == {"sync:d2start:HB-1+HB-4", "sync:d2start:HB-2+HB-3"} and all(x.complete for x in s.values())
    # With one known pair, the two left over are a pair.
    s = {x.key: x for x in scan_inbox(tmp_path, known_pairs=[("HB-1", "HB-2")])}
    assert set(s) == {"sync:d2start:HB-1+HB-2", "sync:d2start:HB-3+HB-4"}
    # With nothing known, two separate recording bursts still pair up.
    s = {x.key: x for x in scan_inbox(tmp_path)}
    assert set(s) == {"sync:d2start:HB-1+HB-2", "sync:d2start:HB-3+HB-4"} and all(x.complete for x in s.values())


def test_ambiguous_shared_tag_says_what_to_rename(tmp_path):
    w = T0.timestamp()
    for i, serial in enumerate(["HB-1", "HB-2", "HB-3", "HB-4"]):
        _sync_clips(tmp_path, serial, "d2start", w + i * 10)  # evenly spaced: no clear pairing
    (x,) = scan_inbox(tmp_path)
    assert not x.complete and "own tag" in x.problems[0] and "HB-4" in x.problems[0]


def test_processor_passes_known_pairs_to_the_scan(tmp_path):
    from duet_calib.jobs import Processor

    store = Store(tmp_path / "data")
    store.update_settings({"pairs": [["HB-1", "HB-4"], ["HB-2", "HB-3"]]})
    w = T0.timestamp()
    (tmp_path / "inbox").mkdir()
    for i, serial in enumerate(["HB-1", "HB-2", "HB-3", "HB-4"]):
        _sync_clips(tmp_path / "inbox", serial, "d2start", w + i * 10)
    assert all(x.complete for x in Processor(store, tmp_path / "inbox").scan())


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
        poses = pair["poses"]                                     # headband tags: 0.90 m apart on day 1, 1.10 m on day 2
        assert [x["passed"] for x in poses] == [True, True]
        for x, dist in zip(poses, (0.90, 1.10)):
            assert len(x["views"]) == 2 and all(abs(v["range_m"] - dist) < 0.02 for v in x["views"].values())
        assert state["settings"]["headband_tags"]["HB-0041"] == 50 and state["settings"]["headband_tags"]["HB-0042"] == 51
        assert "<title>" in urllib.request.urlopen(base + "/").read().decode()
        assert "Screen not connected" in urllib.request.urlopen(base + "/kiosk").read().decode()
        assert hs["HB-0041"]["worker"]["code"] == "swap"
        assert hs["HB-0042"]["worker"]["tone"] in ("go", "redo")
    finally:
        httpd.shutdown()


# --- robustness: precedence, settings schema, stray files, one definition of pending -------------
def _serve(tmp_path):
    from http.server import ThreadingHTTPServer

    from duet_calib.server import App, make_handler
    app = App(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return app, httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(base, path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req)
        return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_measured_stop_outranks_busy_and_stalled_uploads_are_not_a_spinner():
    st = headset_status([calib(0), check(1), measured_fail(39)], 14, NOW)
    for state in ("queued", "running", "new", "incomplete", "stalled", "error"):
        assert worker_state(st, [{"state": state}], None, "Sam")["code"] == "swap", state
    ok = headset_status([calib(0), check(39)], 14, NOW)
    assert worker_state(ok, [{"state": "incomplete"}], None, "Sam")["code"] == "checking"   # fresh upload
    stalled = worker_state(ok, [{"state": "stalled"}], None, "Sam")
    assert stalled["tone"] == "stop" and stalled["title"] == "Upload problem"


def test_stale_incomplete_session_is_stalled_not_pending_forever(tmp_path):
    import os

    from duet_calib.server import App
    app = App(tmp_path)
    clip = tmp_path / "HB-1_check_L.mp4"
    clip.write_bytes(b"x")
    sess = lambda rec: {"serials": ["HB-1"], "state": "incomplete", "recorded_utc": rec,
                        "files": {"HB-1": {"L": str(clip)}}}
    settings = app.store.settings()
    assert app.pending_for("HB-1", [sess(at(0))], "", settings)[0]["state"] == "incomplete"
    # Recently touched: in flight even though a newer report exists (waiting on the partner's clip).
    assert app.pending_for("HB-1", [sess(at(0))], at(5), settings)[0]["state"] == "incomplete"
    os.utime(clip, (0, 0))                                     # untouched for decades
    assert app.pending_for("HB-1", [sess(at(9))], at(5), settings)[0]["state"] == "stalled"   # newer than last report
    assert app.pending_for("HB-1", [sess(at(0))], "", settings)[0]["state"] == "stalled"
    assert app.pending_for("HB-1", [sess(at(0))], at(5), settings) == []                      # abandoned + superseded


def test_settings_schema_rejects_bad_values_and_server_keeps_serving(tmp_path):
    app, httpd, base = _serve(tmp_path)
    try:
        for body in ({"check_due_hours": None}, {"check_due_hours": ""}, {"step": None}, {"step": 0},
                     {"check_due_hours": "abc"}, {"check_due_hours": 1e999}, {"model": "x"},
                     {"auto_process": "yes"}, {"nonsense": 1}):
            code, out = _post(base, "/api/settings", body)
            assert code == 400 and out["error"], body
        assert _post(base, "/api/settings", {"check_due_hours": "8", "measured_square_mm": ""})[0] == 200
        assert app.store.settings()["check_due_hours"] == 8.0 and app.store.settings()["measured_square_mm"] is None
        assert json.load(urllib.request.urlopen(base + "/api/state"))["settings"]["check_due_hours"] == 8.0
    finally:
        httpd.shutdown()


def test_corrupt_settings_file_falls_back_to_defaults_and_still_serves(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"check_due_hours": None, "step": "x", "supervisor_name": "Sam"}))
    app, httpd, base = _serve(tmp_path)
    try:
        s = json.load(urllib.request.urlopen(base + "/api/state"))["settings"]
        assert s["check_due_hours"] == 14.0 and s["step"] == 3 and s["supervisor_name"] == "Sam"
        (tmp_path / "settings.json").write_text("{not json")
        assert app.store.settings()["step"] == 3
        assert urllib.request.urlopen(base + "/api/state").status == 200
    finally:
        httpd.shutdown()


def test_unexpected_exception_is_a_500_json_not_a_dropped_connection(tmp_path):
    app, httpd, base = _serve(tmp_path)
    app.state = lambda: 1 / 0
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/state")
        assert e.value.code == 500 and "ZeroDivisionError" in json.load(e.value)["error"]
    finally:
        httpd.shutdown()


def test_stray_files_in_store_folders_are_skipped(tmp_path):
    app, httpd, base = _serve(tmp_path)
    try:
        store = app.store
        pd = store.pair_dir("HB-1", "HB-2")
        pd.mkdir(parents=True)
        store.save_report(pd, "s1", {"_meta": {"kind": "sync", "recorded_utc": at(1)}, "passed": True})
        (pd / "broken.json").write_text("{nope")
        hd = store.headset_dir("HB-1")
        hd.mkdir(parents=True)
        store.save_report(hd, "c1", calib(0))
        (hd / "junk.json").write_text("[]")
        (tmp_path / "pairs" / ".DS_Store").write_text("x")
        (tmp_path / "pairs" / "not_a_pair").mkdir()
        (tmp_path / "headsets" / ".DS_Store").write_text("x")
        (tmp_path / "headsets" / "bad name").mkdir()
        assert store.serials() == ["HB-1"]
        # Non-reports are ignored, but unreadable *.json files are kept as fail-closed placeholders.
        assert [r["_meta"]["id"] for r in store.reports("HB-1") if r["_meta"]["kind"] != "unreadable"] == ["c1"]
        assert [r["_meta"]["id"] for r in store.reports("HB-1") if r["_meta"]["kind"] == "unreadable"] == ["junk"]
        assert store.pairs()[0]["unreadable"] and "broken.json" in store.pairs()[0]["unreadable"][0]
        assert [(p["a"], p["b"], len(p["syncs"])) for p in store.pairs()] == [("HB-1", "HB-2", 1)]
        state = json.load(urllib.request.urlopen(base + "/api/state"))
        assert [h["serial"] for h in state["headsets"]] == ["HB-1"]
    finally:
        httpd.shutdown()


def test_detail_page_and_kiosk_agree_on_pending(tmp_path):
    app, httpd, base = _serve(tmp_path)
    try:
        hd = app.store.headset_dir("HB-1")
        hd.mkdir(parents=True)
        app.store.save_report(hd, "c1", calib(5))
        old_err = {"key": "k1", "kind": "check", "serials": ["HB-1"], "state": "error", "recorded_utc": at(1), "files": {}}
        new = {"key": "k2", "kind": "check", "serials": ["HB-1"], "state": "new", "recorded_utc": at(6), "files": {}}
        app.proc.snapshot = lambda: [old_err, new]
        for auto in (True, False):
            app.store.update_settings({"auto_process": auto})
            detail = json.load(urllib.request.urlopen(base + "/api/headsets/HB-1"))
            summary = app.headset_summary("HB-1")
            assert [s["key"] for s in detail["pending"]] == (["k2"] if auto else [])
            assert (summary["worker"]["code"] == "checking") == bool(detail["pending"])
    finally:
        httpd.shutdown()


def test_state_survives_a_headset_with_uploads_but_no_reports(tmp_path):
    """A brand-new headset docks before anyone calibrates it: /api/state must
    still render, and the kiosk must say don't use (not crash, not spin)."""
    from duet_calib.server import App

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "HB-9_check_d1_L.mp4").write_bytes(b"x")   # right clip never arrives
    app = App(tmp_path)
    app.proc.scan()
    hs = {h["serial"]: h for h in app.state()["headsets"]}
    assert hs["HB-9"]["baseline_mm"] is None
    assert hs["HB-9"]["status"]["code"] == "uncalibrated"
    assert hs["HB-9"]["worker"]["tone"] in ("busy", "stop")


# ---- review-fix regressions ------------------------------------------------
def test_unreadable_report_fails_closed_never_certifies(tmp_path):
    store = Store(tmp_path)
    d = store.headset_dir("HB-1")
    for r in (calib(0), check(1), check(9)):
        store.save_report(d, r["_meta"]["id"], r)
    assert [w["status"] for w in windows(store.reports("HB-1"), NOW)][:2] == ["certified", "certified"]
    (d / "20261201_check_bad.json").write_text("{not json")
    (d / ".DS_Store").write_text("junk")
    (d / "._shadow.json").write_text("junk")
    (d / "notes.txt").write_text("hi")
    reps = store.reports("HB-1")
    ws = windows(reps, NOW)
    assert "certified" not in [w["status"] for w in ws]
    assert any("20261201_check_bad.json" in w["reason"] for w in ws if w["status"] == "unverified")
    assert certificate("HB-1", reps, NOW)["summary_hours"]["certified"] == 0
    st = headset_status(reps, 14, NOW)
    assert any("20261201_check_bad.json" in x for x in st["warnings"])
    # The floor fails closed too: the unreadable file may be the check that failed.
    assert st["fix"] == "supervisor"
    assert worker_state(st, [], None, "Sam")["tone"] == "stop"
    # An unreadable sync is not window evidence: flagged on the pair, hours untouched.
    (d / "20261201_check_bad.json").unlink()
    pd = store.pair_dir("HB-1", "HB-2")
    pd.mkdir(parents=True)
    (pd / "20261201_sync_x.json").write_text("[1]")
    assert windows(store.reports("HB-1"), NOW)[0]["status"] == "certified"
    assert store.pairs()[0]["unreadable"]


def test_known_pairs_come_only_from_passing_syncs_and_settings(tmp_path):
    from duet_calib.fleet import known_pairs
    store = Store(tmp_path)
    bad, good = sync(0, 1.0), sync(1, 2.0)
    bad["passed"] = False
    store.save_report(store.pair_dir("HB-1", "HB-3"), "s0", dict(bad, a="HB-1", b="HB-3"))
    store.save_report(store.pair_dir("HB-1", "HB-2"), "s1", good)
    assert known_pairs(store) == {("HB-1", "HB-2")}
    store.update_settings({"pairs": [["HB-5", "HB-6"]]})
    assert known_pairs(store) == {("HB-1", "HB-2"), ("HB-5", "HB-6")}


def test_burst_grouping_is_not_trusted_when_time_sources_mix(tmp_path):
    w = T0.timestamp()
    _sync_clips(tmp_path, "HB-1", "t", w)
    _sync_clips(tmp_path, "HB-2", "t", w + 5)
    for serial in ("HB-3", "HB-4"):             # no sidecar: file mtime, a different clock domain
        (tmp_path / f"{serial}_sync_t_L.mp4").write_bytes(b"x")
    (x,) = scan_inbox(tmp_path)
    assert not x.complete and "own tag" in x.problems[0]


def test_ambiguous_hint_with_no_tag_is_not_dash_one(tmp_path):
    w = T0.timestamp()
    for i, serial in enumerate(["HB-1", "HB-2", "HB-3", "HB-4"]):
        (tmp_path / f"{serial}_sync_L.mp4").write_bytes(b"x")
        (tmp_path / f"{serial}_sync_L.ts.csv").write_text(
            f"# wall_clock_at_start_ns={int((w + i * 10) * 1e9)}\nframe,t_host_ns\n0,5000000000\n")
    (x,) = scan_inbox(tmp_path)
    assert "'-1'" not in x.problems[0] and "'pair-1'" in x.problems[0]


def test_every_session_state_has_a_pill_and_the_server_sends_the_table():
    from duet_calib.fleet import SESSION_STATES
    assert {"new", "incomplete", "queued", "running", "waiting", "error", "stalled"} <= set(SESSION_STATES)
    js = (__import__("pathlib").Path(__file__).parent.parent / "duet_calib/web/app.js").read_text()
    assert "session_states" in js and 'state === "done"' in js


def test_cli_drift_reuses_dashboard_logic_and_refuses_bad_reports(tmp_path, capsys):
    from types import SimpleNamespace

    from duet_calib import cli
    from duet_calib.jobs import build_sync_report
    import numpy as np

    def write(name, rep):
        (tmp_path / name).write_text(json.dumps(rep))
        return tmp_path / name

    def args(a, b, dt_s=86400.0):
        return SimpleNamespace(start=a, end=b, start_time_a_s=0.0, end_time_a_s=dt_s, out=tmp_path / "o.json")

    s0, s1 = sync(0, 2500.0), sync(24, 2500.0 + 0.020 * 3600 * 24)
    assert cli.cmd_drift(args(write("a.json", s0), write("b.json", s1))) == 0
    assert json.loads((tmp_path / "o.json").read_text())["drift_ppm"] == pytest.approx(20.0)
    failed = build_sync_report("a", "b", np.arange(10.0), -np.ones(10, int), np.arange(10.0), -np.ones(10, int))
    assert cli.cmd_drift(args(write("f.json", failed), write("b.json", s1))) == 2
    assert "cannot compute drift" in capsys.readouterr().out
    rebooted = sync(48, 9.0, boot_a=-99999.0)
    assert cli.cmd_drift(args(write("a.json", s0), write("r.json", rebooted))) == 2
    assert "restarted" in capsys.readouterr().out
