"""Job outcomes: a bad capture is a report, a missing prerequisite waits, only real breakage is an error."""
import datetime as dt
import json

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
