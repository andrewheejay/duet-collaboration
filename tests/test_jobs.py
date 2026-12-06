"""Job outcomes: a bad capture is a report, a missing prerequisite waits, only real breakage is an error."""
import datetime as dt
import json
import time

import cv2
import numpy as np
import pytest

from duet_calib.board import BoardSpec
from duet_calib.demo_fleet import _sidecar, _stereo_clip
from duet_calib.fleet import Store, classify, headset_status, worker_state
from duet_calib.jobs import ACTIONS, Processor, _file_report
from duet_calib.synth import SynthRig

DAY = dt.datetime(2026, 12, 1, 8, tzinfo=dt.timezone.utc)


def clip(inbox, name, n, seed, hours):
    _stereo_clip(inbox, name, BoardSpec(), SynthRig(), n, seed, DAY + dt.timedelta(hours=hours), drop_right=False)


def proc(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    return inbox, Processor(Store(tmp_path / "data"), inbox)


def blank_sync(inbox, serial):
    """A recording in which the sync screen is never in view."""
    p = inbox / f"{serial}_sync_s1_L.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for _ in range(60):
        w.write(np.full((180, 320, 3), 90, np.uint8))
    w.release()
    _sidecar(inbox / f"{serial}_sync_s1_L.ts.csv", DAY, [int(5e9 + k * 1e9 / 30) for k in range(60)])


def test_sync_without_the_screen_is_a_redo_report_not_an_error(tmp_path):
    inbox, p = proc(tmp_path)
    blank_sync(inbox, "HB-0001")
    blank_sync(inbox, "HB-0002")
    p.scan()
    job = p.run_now("sync:s1:HB-0001+HB-0002")
    assert job["state"] == "done" and job["passed"] is False
    rep = json.loads((p.store.root / job["report"]).read_text())
    assert rep["n_transitions"] == 0 and rep["reasons"] and classify(rep) == "redo"
    assert rep["action"] == ACTIONS["redo"]["sync"]
    # The kiosk shows the redo path ("Do the sync again"), not "Upload problem".
    st = headset_status([], 14)
    assert worker_state(st, [], rep, "Sam")["code"] in ("redo_sync", "get_supervisor")


def test_check_before_its_calibration_waits_then_runs_when_calibration_lands(tmp_path):
    inbox, p = proc(tmp_path)
    clip(inbox, "HB-0001_calib_c1", 24, 1, 0.0)
    clip(inbox, "HB-0001_check_k1", 8, 2, 1.0)
    p.scan()
    job = p.run_now("check:HB-0001:k1")
    assert job["state"] == "waiting"
    assert "check:HB-0001:k1" not in p.store.ledger()          # not a terminal outcome
    check = next(s for s in p.scan() if s.kind == "check")
    assert p.state_of(check, p.store.ledger()) == "waiting"
    p.run_now("calib:HB-0001:c1")                                # finishing the calibration retries the check
    assert p.jobs["check:HB-0001:k1"]["state"] == "done"
    assert p.store.ledger()["check:HB-0001:k1"]["state"] == "done"


def test_check_that_could_not_see_the_board_says_do_it_again(tmp_path):
    inbox, p = proc(tmp_path)
    clip(inbox, "HB-0001_calib_c1", 24, 1, 0.0)
    clip(inbox, "HB-0001_check_k1", 3, 2, 1.0)
    p.scan()
    p.run_now("calib:HB-0001:c1")
    job = p.run_now("check:HB-0001:k1")
    rep = json.loads((p.store.root / job["report"]).read_text())
    assert classify(rep) == "redo"
    assert rep["action"] == "Do the 20-second board check again"
    # The inbox reads the ledger, so the classification must be recorded there too.
    assert p.store.ledger()["check:HB-0001:k1"]["fix"] == "redo"


@pytest.mark.parametrize("kind,passed,measured,expect", [
    ("check", True, False, "ok"), ("check", False, False, "redo"), ("check", False, True, "swap"),
    ("sync", False, False, "redo"), ("calib", False, False, "supervisor")])
def test_report_action_always_follows_classify(kind, passed, measured, expect):
    class S:
        def save_report(self, d, rid, rep):
            self.rep = rep

    rep = {"passed": passed, "_meta": {"kind": kind}}
    if measured:
        rep["rotation_drift_deg"] = 0.3
    s = S()
    _file_report(None, "x", rep, s)
    assert classify(s.rep) == expect
    a = ACTIONS[expect]
    assert s.rep["action"] == (a[kind] if isinstance(a, dict) else a)


# --- one report path for dashboard and CLI ---------------------------------------------
def test_classify_uses_explicit_measured_flag_and_falls_back_for_old_reports():
    base = {"passed": False, "_meta": {"kind": "check"}}
    # New reports: the flag decides, whatever other keys exist.
    assert classify({**base, "measured": True}) == "swap"
    assert classify({**base, "measured": False, "rotation_drift_deg": 0.3}) == "redo"
    # Reports already on disk have no flag: the old key test still applies.
    assert classify({**base, "rotation_drift_deg": 0.3}) == "swap"
    assert classify(base) == "redo"


def test_quick_check_sets_measured_explicitly(tmp_path):
    inbox, p = proc(tmp_path)
    clip(inbox, "HB-0001_calib_c1", 24, 1, 0.0)
    clip(inbox, "HB-0001_check_k1", 8, 2, 1.0)
    clip(inbox, "HB-0001_check_k2", 3, 3, 2.0)
    p.scan()
    p.run_now("calib:HB-0001:c1")
    good = json.loads((p.store.root / p.run_now("check:HB-0001:k1")["report"]).read_text())
    blind = json.loads((p.store.root / p.run_now("check:HB-0001:k2")["report"]).read_text())
    assert good["measured"] is True and blind["measured"] is False
    assert "rotation_drift_deg" not in blind


def test_cli_sync_without_the_screen_is_a_failed_redo_report(tmp_path, capsys):
    from duet_calib.cli import main
    inbox, _ = proc(tmp_path)
    blank_sync(inbox, "HB-0001")
    blank_sync(inbox, "HB-0002")
    out = tmp_path / "sync.json"
    rc = main(["sync", "--a", str(inbox / "HB-0001_sync_s1_L.mp4"), "--a-timestamps", str(inbox / "HB-0001_sync_s1_L.ts.csv"),
               "--b", str(inbox / "HB-0002_sync_s1_L.mp4"), "--b-timestamps", str(inbox / "HB-0002_sync_s1_L.ts.csv"),
               "--out", str(out)])
    rep = json.loads(out.read_text())
    assert rc == 2 and rep["passed"] is False and rep["measured"] is False
    assert rep["action"] == ACTIONS["redo"]["sync"]
    assert "FAIL" in capsys.readouterr().out


def test_cli_check_action_comes_from_the_shared_path(tmp_path):
    from duet_calib.cli import main
    inbox, p = proc(tmp_path)
    clip(inbox, "HB-0001_calib_c1", 24, 1, 0.0)
    p.scan()
    job = p.run_now("calib:HB-0001:c1")
    calib = p.store.root / job["report"]
    for name, n, seed in (("k1", 3, 2), ("k2", 8, 3)):
        clip(inbox, f"HB-0001_check_{name}", n, seed, 1.0)
        ls = sorted(inbox.glob(f"HB-0001_check_{name}_L.*"))
        rs = sorted(inbox.glob(f"HB-0001_check_{name}_R.*"))
        out = tmp_path / f"{name}.json"
        args = ["check", "--calib", str(calib), "--out", str(out)]
        for flag, files in (("--left", ls), ("--right", rs)):
            args += [flag, str(next(x for x in files if x.suffix == ".mp4"))]
            args += [flag + "-timestamps", str(next(x for x in files if x.suffix == ".csv"))]
        main(args)
        rep = json.loads(out.read_text())
        if n == 3:
            assert rep["measured"] is False and rep["action"] == ACTIONS["redo"]["check"]
        else:
            assert rep["measured"] is True


def test_worker_survives_a_waiting_job_whose_files_left(tmp_path):
    inbox, p = proc(tmp_path)
    clip(inbox, "HB-0001_calib_c1", 24, 1, 0.0)
    clip(inbox, "HB-0001_check_k1", 8, 2, 1.0)
    clip(inbox, "HB-0002_calib_c2", 24, 3, 0.0)
    p.scan()
    assert p.run_now("check:HB-0001:k1")["state"] == "waiting"
    for f in inbox.glob("HB-0001_check_k1*"):
        f.unlink()
    p.scan()
    p.enqueue("calib:HB-0001:c1")
    p.enqueue("calib:HB-0002:c2")
    p.start()
    try:
        deadline = time.time() + 120
        while time.time() < deadline and not all(
                p.jobs[k]["state"] in ("done", "error") for k in ("calib:HB-0001:c1", "calib:HB-0002:c2")):
            time.sleep(0.2)
        # The calibration that unblocked the vanished check still finished, the stale check is an
        # error (not a hang), and the worker went on to the next job.
        assert p.jobs["calib:HB-0001:c1"]["state"] == "done"
        assert p.jobs["check:HB-0001:k1"]["state"] == "error"
        assert p.jobs["calib:HB-0002:c2"]["state"] == "done"
    finally:
        p.stop()


def test_worker_loop_survives_an_exploding_job(tmp_path):
    inbox, p = proc(tmp_path)
    p.jobs["x"] = {"key": "x", "state": "queued", "serials": []}
    p.sessions["x"] = object()          # _run will raise AttributeError
    p._run_safely("x")
    assert p.jobs["x"]["state"] == "error"
    p._run_safely("not-a-job")          # KeyError inside _run must not escape either
