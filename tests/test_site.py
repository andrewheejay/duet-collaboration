"""What goes wrong in a factory: power cuts, wrong clocks, slow copies, full disks, two programs at once."""
import datetime as dt
import http.client
import json
import os
import shutil
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from duet_calib import site, sync
from duet_calib.fleet import iso, read_sidecar_anchor, scan_inbox, utcnow
from duet_calib.jobs import build_sync_report
from duet_calib.server import App, make_handler
from duet_calib.synth import SynthClock, simulate_codes


def touch(inbox, name, wall=None, body=b"x"):
    (inbox / f"{name}.mp4").write_bytes(body)
    if wall is not None:
        (inbox / f"{name}.ts.csv").write_text(f"# wall_clock_at_start_ns={int(wall.timestamp() * 1e9)}\nframe,t_host_ns\n0,1000\n1,2000\n")


def box(name, n):
    return (n + 8).to_bytes(4, "big") + name + bytes(n)


WHOLE = box(b"ftyp", 16) + box(b"mdat", 100) + box(b"moov", 40)


# ------------------------------------------------------------- power cuts
@pytest.mark.parametrize("left", ["", "{\"a\": ", "\x00" * 40, "[]", "{\"a\": 3}"])
def test_a_damaged_ledger_is_rebuilt_from_the_reports(tmp_path, left):
    app = App(tmp_path)
    d = app.store.headset_dir("HB-0001")
    app.store.save_report(d, "calib-1", {"passed": True, "_meta": {"kind": "calib", "session_key": "calib:HB-0001:", "fingerprint": "abc",
                                                                    "recorded_utc": iso(utcnow()), "processed_utc": iso(utcnow())}})
    (tmp_path / "ledger.json").write_text(left)
    st = app.state()                                       # was a crash: every screen went down
    assert any(i["code"] == "ledger" for i in st["health"])
    e = app.store.ledger()["calib:HB-0001:"]
    assert (e["fingerprint"], e["state"], e["passed"]) == ("abc", "done", True)
    assert (tmp_path / e["report"]).exists()
    assert list(tmp_path.glob("ledger.damaged-*.json"))    # kept, never thrown away


# ------------------------------------------------------------- clocks
@pytest.mark.parametrize("wall", [dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc), "ahead"])
def test_a_wrong_headset_clock_stops_the_worker_screen_until_a_new_clip_arrives(tmp_path, wall):
    app = App(tmp_path)
    now = utcnow()
    wall = now + dt.timedelta(days=2) if wall == "ahead" else wall
    old = iso(now - dt.timedelta(hours=1))
    for kind in ("calib", "check"):
        app.store.save_report(app.store.headset_dir("HB-0001"), f"{kind}-1", {
            "passed": True, "measured": True, "_meta": {"kind": kind, "recorded_utc": old, "processed_utc": old}})
    worker = lambda: app.headset_summary("HB-0001")["worker"]["code"]
    assert worker() == "ready"
    for cam in "LR":
        touch(app.inbox, f"HB-0001_check_s2_{cam}", wall, WHOLE)
    (s,) = app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "clock" and "Set the headset's clock" in s.problems[0]
    assert worker() == "clock"
    app.proc._auto_tick(), app.proc._auto_tick()
    assert app.proc.q.empty()                              # never scored and filed under the wrong date
    later = iso(now + dt.timedelta(seconds=30))
    app.store.save_report(app.store.headset_dir("HB-0001"), "check-2", {
        "passed": True, "measured": True, "_meta": {"kind": "check", "recorded_utc": iso(now), "processed_utc": later}})
    assert worker() == "ready"


def test_a_fast_clock_does_not_become_right_by_waiting(tmp_path, monkeypatch):
    app = App(tmp_path)
    real = time.time()
    for cam in "LR":
        touch(app.inbox, f"HB-0001_check_a_{cam}", utcnow() + dt.timedelta(minutes=60), WHOLE)
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "clock"
    monkeypatch.setattr("duet_calib.fleet.utcnow", lambda: dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=2))
    from duet_calib import jobs
    steady = jobs._steady()
    monkeypatch.setattr(jobs, "_steady", lambda: steady + 7200)      # two hours really go by
    monkeypatch.setattr("duet_calib.jobs.time.time", lambda: real + 7200)
    for a in (app, App(tmp_path)):                          # also after a restart
        a.proc.scan()
        assert a.proc.snapshot()[0]["state"] == "clock"


def test_a_reset_clock_shows_even_when_the_copy_keeps_the_old_file_date(tmp_path):
    app = App(tmp_path)
    t = iso(utcnow() - dt.timedelta(hours=1))
    for s in ("HB-0001", "HB-0002"):
        for kind in ("calib", "check"):
            app.store.save_report(app.store.headset_dir(s), f"{kind}-1", {
                "passed": True, "measured": True, "_meta": {"kind": kind, "recorded_utc": t, "processed_utc": t}})
    old = dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)
    touch(app.inbox, "HB-0001_sync_a_L", old, WHOLE)
    touch(app.inbox, "HB-0002_sync_a_L", utcnow(), WHOLE)
    for f in app.inbox.glob("HB-0001*"):
        os.utime(f, (old.timestamp(),) * 2)
    app.proc.scan()
    worker = lambda s: app.headset_summary(s)["worker"]["code"]
    assert worker("HB-0001") == "clock"
    assert worker("HB-0002") == "ready"                     # the partner's clock is fine


# ------------------------------------------------------------- order
def test_a_check_waits_for_the_new_calibration_docked_with_it(tmp_path, monkeypatch):
    app = App(tmp_path)
    now = utcnow()
    app.store.save_report(app.store.headset_dir("HB-0001"), "calib-old", {
        "passed": True, "_meta": {"kind": "calib", "recorded_utc": iso(now - dt.timedelta(days=1))}})
    for cam in "LR":
        touch(app.inbox, f"HB-0001_calib_new_{cam}", now - dt.timedelta(minutes=10), WHOLE)
        touch(app.inbox, f"HB-0001_check_a_{cam}", now - dt.timedelta(minutes=5), WHOLE)
    used = []

    def calib(s, store, settings, progress):
        return store.save_report(store.headset_dir("HB-0001"), "calib-new", {
            "passed": passes, "_meta": {"kind": "calib", "recorded_utc": s.recorded_utc}})

    def check(s, store, settings, progress):
        used.append(store.latest_passing_calibration("HB-0001", before_utc=s.recorded_utc)["_meta"]["id"])
        return store.save_report(store.headset_dir("HB-0001"), "check-a", {"passed": True, "measured": True, "_meta": {"kind": "check", "recorded_utc": s.recorded_utc}})
    monkeypatch.setattr("duet_calib.jobs.RUNNERS", {"calib": calib, "check": check})
    passes = True
    assert app.proc.run_now("check:HB-0001:a")["state"] == "waiting" and used == []
    app.proc.run_now("calib:HB-0001:new")
    assert used == ["calib-new"] and app.proc.jobs["check:HB-0001:a"]["state"] == "done"
    # A failed calibration must not leave the check waiting for ever.
    used.clear()
    passes = False
    (tmp_path / "ledger.json").unlink()
    app.proc.jobs.clear()
    assert app.proc.run_now("check:HB-0001:a")["state"] == "waiting"
    app.proc.run_now("calib:HB-0001:new")
    assert used == ["calib-old"]


def test_an_old_boards_calibration_keeps_its_own_square_size(tmp_path, monkeypatch):
    from duet_calib import jobs
    from duet_calib.board import BoardSpec
    app = App(tmp_path)
    wall = utcnow() - dt.timedelta(hours=1)
    for cam in "LR":
        touch(app.inbox, f"HB-0001_calib_{cam}", wall, WHOLE)
    (s,) = app.proc.scan()
    seen = []
    monkeypatch.setattr(jobs, "BoardDetector", lambda spec: seen.append(spec.square_mm))
    monkeypatch.setattr(jobs, "collect_views", lambda *a, **k: (_ for _ in ()).throw(InterruptedError))
    rid = jobs.report_id("calib", s.recorded_utc, s.tag)
    for old, want in ((BoardSpec(dictionary="DICT_5X5_250").with_measured_square(29.4), 29.4), (BoardSpec().with_measured_square(29.4), 30.1)):
        app.store.save_report(app.store.headset_dir("HB-0001"), rid, {
            "passed": True, "board": old.to_dict(), "_meta": {"kind": "calib", "recorded_utc": s.recorded_utc}})
        with pytest.raises(InterruptedError):
            jobs.run_calibration(s, app.store, {**app.store.settings(), "measured_square_mm": 30.1}, lambda *a: None)
        assert seen.pop() == pytest.approx(want)


# ------------------------------------------------------------- copying
def test_a_video_still_being_copied_is_not_processed(tmp_path):
    app = App(tmp_path)
    wall = utcnow() - dt.timedelta(minutes=5)
    for cam in "LR":
        touch(app.inbox, f"HB-0001_calib_{cam}", wall, WHOLE)
    f = app.inbox / "HB-0001_calib_R.mp4"
    f.write_bytes(WHOLE[:60] + bytes(len(WHOLE) - 60))     # its space is reserved: the size is already final
    st = f.stat()
    for _ in range(3):
        app.proc._auto_tick()
    assert app.proc.q.empty()
    s = app.proc.snapshot()[0]
    assert s["state"] == "incomplete" and "still being copied" in s["problems"][-1]
    f.write_bytes(WHOLE)
    os.utime(f, ns=(st.st_mtime_ns, st.st_mtime_ns))       # some copy tools set the date first, so nothing else changes
    app.proc._auto_tick()
    assert app.proc.q.qsize() == 1


def test_a_late_timestamp_file_is_waited_for(tmp_path, monkeypatch):
    app = App(tmp_path)
    for cam in "LR":
        touch(app.inbox, f"HB-0001_calib_{cam}", None, WHOLE)
    for _ in range(3):
        app.proc._auto_tick()
    assert app.proc.q.empty()
    monkeypatch.setattr("duet_calib.jobs.SIDECAR_WAIT_S", 0)
    app.proc._auto_tick()
    assert app.proc.q.qsize() == 1                         # it never came: scored without, as before


def test_only_the_top_of_a_long_timestamp_file_is_read(tmp_path):
    p = tmp_path / "a.ts.csv"
    p.write_text("# wall_clock_at_start_ns=1796500000000000000\nframe,t_host_ns\n" + "\n".join(f"{k},{7_000_000_000 + k * 33_333_333}" for k in range(54_000)))
    t = time.perf_counter()
    assert read_sidecar_anchor(p) == (1796500000000000000, 7_000_000_000)
    assert time.perf_counter() - t < 0.05
    p.write_text("# wall_clock_at_start_ns=1796500000000000000\n" + "# note\n" * 2000 + "frame,t_host_ns\n0,5000000000\n")
    assert read_sidecar_anchor(p) == (1796500000000000000, 5_000_000_000)      # long header: falls back to the whole file


# ------------------------------------------------------------- disk, folders, backup
def test_disk_and_folder_problems_are_said(tmp_path, monkeypatch):
    use = lambda free: monkeypatch.setattr(site.shutil, "disk_usage", lambda d: shutil._ntuple_diskusage(int(1e12), 0, int(free * 1e9)))
    use(5)
    assert site.disk_problems({"inbox": tmp_path, "data": tmp_path})[0]["level"] == "stop"
    use(50)
    assert [i["level"] for i in site.disk_problems({"inbox": tmp_path, "data": tmp_path})] == ["warn"]
    use(900)
    assert site.disk_problems({"inbox": tmp_path}) == []
    assert site.disk_problems({"inbox": tmp_path / "gone"})[0]["code"] == "folder"


def test_backup_reads_every_copy_back_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(site, "_same_disk", lambda a, b: False)
    app = App(tmp_path / "d")
    app.store.update_settings({"supervisor_name": "Sam"})
    touch(app.inbox, "HB-0001_calib_L", utcnow(), WHOLE)
    touch(app.inbox, "HB-0001_calib_R", None, WHOLE[:50])                    # still copying
    to = tmp_path / "usb"
    r = site.backup(app.store.root, app.inbox, to, log=lambda *_: None, settle_s=0)
    assert r["copied"] == 2 and len(r["skipped"]) == 1 and not r["failed"]
    f = app.inbox / "HB-0001_calib_L.mp4"
    assert (to / "clips" / f.name).read_bytes() == WHOLE
    assert site.is_backed_up(site.backup_list(app.store.root)[f.name], f)
    r = site.backup(app.store.root, app.inbox, to, log=lambda *_: None, settle_s=0)
    assert r["copied"] == 0 and r["already"] == 2
    f.write_bytes(WHOLE + box(b"free", 4))                                   # recorded again under the same name
    assert not site.is_backed_up(site.backup_list(app.store.root)[f.name], f)
    r = site.backup(app.store.root, app.inbox, to, log=lambda *_: None, settle_s=0)
    assert r["copied"] == 1 and not r["failed"] and site.is_backed_up(site.backup_list(app.store.root)[f.name], f)
    assert (to / "clips" / f.name).read_bytes() == f.read_bytes()
    (kept,) = (to / "clips").glob("*.earlier-*")
    assert kept.read_bytes() == WHOLE                                        # the earlier copy is still there
    (to / "clips" / f.name).write_bytes(b"someone else's")                   # not put there by the backup: left alone
    f.write_bytes(WHOLE)
    r = site.backup(app.store.root, app.inbox, to, log=lambda *_: None, settle_s=0)
    assert len(r["failed"]) == 1 and (to / "clips" / f.name).read_bytes() == b"someone else's"


def test_a_copy_on_the_same_disk_is_not_a_backup(tmp_path):
    app = App(tmp_path / "d")
    touch(app.inbox, "HB-0001_calib_L", utcnow(), WHOLE)
    site.backup(app.store.root, app.inbox, tmp_path / "copy", log=lambda *_: None, settle_s=0)
    f = app.inbox / "HB-0001_calib_L.mp4"
    assert not site.is_backed_up(site.backup_list(app.store.root)[f.name], f)


def test_two_backup_disks_can_take_turns_under_one_name(tmp_path, monkeypatch):
    monkeypatch.setattr(site, "_same_disk", lambda a, b: False)
    app, to, away = App(tmp_path / "d"), tmp_path / "E", tmp_path / "away"
    run = lambda: site.backup(app.store.root, app.inbox, to, log=lambda *_: None, settle_s=0)
    touch(app.inbox, "HB-0001_calib_L", None, WHOLE)
    f = app.inbox / "HB-0001_calib_L.mp4"
    run()
    shutil.move(to, away)                                   # disk A out, disk B in
    run()
    f.write_bytes(WHOLE[:40] + b"\1" + WHOLE[41:])          # same size, new content
    os.utime(f, (time.time() + 5,) * 2)
    run()
    shutil.move(to, tmp_path / "B"), shutil.move(away, to)  # disk A again, still holding the first version
    r = run()
    assert r["copied"] == 1 and (to / "clips" / f.name).read_bytes() == f.read_bytes()


def test_a_cut_short_copy_never_counts_and_is_replaced_once_the_video_is_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(site, "_same_disk", lambda a, b: False)
    app, to = App(tmp_path / "d"), tmp_path / "usb"
    f = app.inbox / "HB-0001_work_a_L.mp4"
    f.write_bytes(WHOLE[:60] + bytes(len(WHOLE) - 60))
    os.utime(f, (time.time() - 5000,) * 2)
    st = f.stat()
    run = lambda: site.backup(app.store.root, app.inbox, to, log=lambda *_: None, settle_s=0)
    assert run()["copied"] == 1 and not site.is_backed_up(site.backup_list(app.store.root)[f.name], f)
    f.write_bytes(WHOLE)
    os.utime(f, ns=(st.st_mtime_ns, st.st_mtime_ns))
    assert run()["copied"] == 1 and site.is_backed_up(site.backup_list(app.store.root)[f.name], f)
    assert (to / "clips" / f.name).read_bytes() == WHOLE


def test_a_file_that_goes_away_does_not_stop_the_backup(tmp_path):
    app = App(tmp_path / "d")
    for n in "ab":
        touch(app.inbox, f"HB-0001_work_{n}_L", None, WHOLE)
    gone = app.inbox / "HB-0001_work_a_L.mp4"
    r = site.backup(app.store.root, app.inbox, tmp_path / "usb", settle_s=0.5,
                    log=lambda *_: gone.exists() and gone.unlink())      # the same-disk warning comes first
    assert r["copied"] == 1 and r["reports"]


def test_a_full_disk_does_not_stop_the_dashboard(tmp_path, monkeypatch):
    app = App(tmp_path)
    touch(app.inbox, "HB-0001_calib_L", utcnow(), WHOLE)

    def full(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr("duet_calib.jobs.write_json", full)
    app.proc.start()
    try:
        assert app.state()["sessions"]
    finally:
        app.proc.stop()


def test_clips_docked_while_this_computers_clock_was_wrong_recover(tmp_path, monkeypatch):
    real, slow = time.time, [7200]
    monkeypatch.setattr("duet_calib.jobs.time.time", lambda: real() - slow[0])
    app = App(tmp_path)
    for cam in "LR":
        touch(app.inbox, f"HB-0001_check_a_{cam}", utcnow(), WHOLE)
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "clock"
    slow[0] = 0                                             # someone sets the computer's clock right
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "new"
    # Set right while the program was off: a person presses Check again.
    slow[0] = 7200
    (tmp_path / "arrivals.json").unlink()
    App(tmp_path).proc.scan()
    slow[0] = 0
    app = App(tmp_path)
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "clock"
    app.proc.arrived_now("check:HB-0001:a")
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "new"


def test_a_failed_second_look_at_a_cut_short_clip_is_not_repeated_for_ever(tmp_path, monkeypatch):
    app = App(tmp_path)
    touch(app.inbox, "HB-0001_work_a_L", utcnow() - dt.timedelta(hours=1), WHOLE)
    touch(app.inbox, "HB-0001_work_a_R", utcnow() - dt.timedelta(hours=1), WHOLE)
    (s,) = app.proc.scan()
    app.store.mark(s.key, fingerprint=s.fingerprint, state="done", passed=False, unfinished=True)
    monkeypatch.setattr("duet_calib.jobs.RUNNERS", {"work": lambda *a: 1 / 0})
    assert app.proc.snapshot()[0]["state"] == "new"
    app.proc.run_now(s.key)
    app.proc.jobs.clear()
    assert app.proc.snapshot()[0]["state"] == "error"


def test_backup_leaves_a_file_that_is_still_growing(tmp_path):
    app = App(tmp_path / "d")
    f = app.inbox / "HB-0001_work_a.imu.csv"
    f.write_text("t_host_ns\n1\n")
    t = threading.Timer(0.3, lambda: f.write_text("t_host_ns\n1\n2\n"))
    t.start()
    r = site.backup(app.store.root, app.inbox, tmp_path / "usb", log=lambda *_: None, settle_s=0.8)
    assert r["copied"] == 0 and len(r["skipped"]) == 1 and not list((tmp_path / "usb" / "clips").iterdir())


def test_a_bad_copy_is_caught(tmp_path, monkeypatch):
    src = tmp_path / "a.mp4"
    src.write_bytes(WHOLE)
    monkeypatch.setattr("duet_calib.footage.sha256", lambda p: "different")
    with pytest.raises(OSError, match="does not match"):
        site._copy_checked(src, tmp_path / "b.mp4")
    assert not (tmp_path / "b.mp4").exists()


def test_only_one_dashboard_per_data_folder(tmp_path):
    first = site.lock(tmp_path)
    with pytest.raises(RuntimeError, match="already running"):
        site.lock(tmp_path)
    first.close()
    site.lock(tmp_path).close()


def test_other_computers_can_look_but_not_change(tmp_path):
    app = App(tmp_path)
    handler = make_handler(app)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def ask(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        c.request(method, path, body)
        r = c.getresponse()
        return r.status, r.read()
    try:
        assert ask("POST", "/api/settings", json.dumps({"supervisor_name": "Sam"}))[0] == 200
        setup, caller = handler.setup, ["192.168.1.20"]
        def from_tablet(self):
            setup(self)
            self.client_address = (caller[0], 5000)
        handler.setup = from_tablet
        assert ask("POST", "/api/settings", json.dumps({"supervisor_name": "Eve"}))[0] == 403
        assert ask("GET", "/api/state")[0] == 200
        code, page = ask("GET", "/sync")
        assert code == 200 and b"<canvas" in page
        assert ask("GET", "/api/footage")[0] == 200
        assert app.store.settings()["supervisor_name"] == "Sam"
        # Opened with --host <this PC's own address>, its browser comes from that address, not from localhost.
        def from_its_own_address(self):
            from_tablet(self)
            self.connection = type("C", (), {"getsockname": lambda _: ("192.168.1.20", 1)})()
        handler.setup = from_its_own_address
        assert ask("POST", "/api/settings", json.dumps({"supervisor_name": "Ann"}))[0] == 200
    finally:
        srv.shutdown()


def test_doctor_says_ready_on_a_working_computer(tmp_path, monkeypatch):
    monkeypatch.setattr(site.shutil, "disk_usage", lambda d: shutil._ntuple_diskusage(int(1e12), 0, int(9e11)))
    rows = site.doctor(tmp_path)
    assert not [r for r in rows if r["ok"] is False]
    assert next(r for r in rows if r["name"] == "Board reader")["ok"] is True


def test_a_check_left_waiting_starts_once_its_calibration_is_there(tmp_path):
    app = App(tmp_path)
    wall = utcnow() - dt.timedelta(minutes=5)
    for cam in "LR":
        touch(app.inbox, f"HB-0001_check_a_{cam}", wall, WHOLE)
    (s,) = app.proc.scan()
    app.proc.jobs[s.key] = {"key": s.key, "state": "waiting", "fingerprint": s.fingerprint, "serials": s.serials}
    app.proc._auto_tick(), app.proc._auto_tick()
    assert app.proc.q.empty()
    t = iso(wall - dt.timedelta(hours=1))
    app.store.save_report(app.store.headset_dir("HB-0001"), "calib-1", {"passed": True, "_meta": {"kind": "calib", "recorded_utc": t}})
    app.proc._auto_tick()
    assert app.proc.q.qsize() == 1


# ------------------------------------------------------------- sync at equal frame rates
def _syncs(fps, n=60):
    rng = np.random.default_rng(5)
    for k in range(n):
        off = rng.uniform(-10, 10)
        fa, fb = fps * (1 + rng.normal(0, 2e-5, 2))
        a = SynthClock(fps=fa, offset_s=100.0, phase_s=rng.uniform(0, 1 / fps))
        b = SynthClock(fps=fb, offset_s=100.0 + off, phase_s=rng.uniform(0, 1 / fps))
        t0 = rng.uniform(0, 300)
        (ta, ca), (tb, cb) = simulate_codes(a, t0, 10, seed=k), simulate_codes(b, t0 + 0.3, 10, seed=k + 999)
        yield off * 1000, build_sync_report("A", "B", ta, ca, tb, cb, coarse=off, coarse_known=True)


def test_two_headsets_at_the_same_frame_rate_keep_both_sides_of_the_reading():
    err = [abs(r["offset_ms"] - off) for off, r in _syncs(30)]
    assert np.percentile(err, 95) < 8.5         # was about 13: one side of the readings was thrown away as outliers


def test_a_sync_says_when_it_cannot_reach_the_target():
    reps = [r for _, r in _syncs(30, 5)]
    assert all(r["passed"] and not r["within_target"] and r["expected_error_ms"] > 5 for r in reps)
    assert "29 or 59 fps" in reps[0]["notes"][-1]
    out = list(_syncs(29))
    assert all(r["within_target"] for _, r in out)
    assert np.percentile([abs(r["offset_ms"] - off) for off, r in out], 95) < 5
