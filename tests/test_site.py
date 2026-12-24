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


def test_backup_reads_every_copy_back_and_never_overwrites(tmp_path):
    app = App(tmp_path / "d")
    app.store.update_settings({"supervisor_name": "Sam"})
    touch(app.inbox, "HB-0001_calib_L", utcnow(), WHOLE)
    touch(app.inbox, "HB-0001_calib_R", None, WHOLE[:50])                    # still copying
    to = tmp_path / "usb"
    r = site.backup(app.store.root, app.inbox, to, log=lambda *_: None)
    assert r["copied"] == 2 and len(r["skipped"]) == 1 and not r["failed"]
    f = app.inbox / "HB-0001_calib_L.mp4"
    assert (to / "clips" / f.name).read_bytes() == WHOLE
    assert site.is_backed_up(site.backup_list(app.store.root)[f.name], f)
    r = site.backup(app.store.root, app.inbox, to, log=lambda *_: None)
    assert r["copied"] == 0 and r["already"] == 2
    f.write_bytes(WHOLE + box(b"free", 4))                                   # recorded again under the same name
    assert not site.is_backed_up(site.backup_list(app.store.root)[f.name], f)
    r = site.backup(app.store.root, app.inbox, to, log=lambda *_: None)
    assert len(r["failed"]) == 1 and (to / "clips" / f.name).read_bytes() == WHOLE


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
        setup = handler.setup
        def from_tablet(self):
            setup(self)
            self.client_address = ("192.168.1.20", 5000)
        handler.setup = from_tablet
        assert ask("POST", "/api/settings", json.dumps({"supervisor_name": "Eve"}))[0] == 403
        assert ask("GET", "/api/state")[0] == 200
        code, page = ask("GET", "/sync")
        assert code == 200 and b"<canvas" in page
        assert ask("GET", "/api/footage")[0] == 200
        assert app.store.settings()["supervisor_name"] == "Sam"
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
