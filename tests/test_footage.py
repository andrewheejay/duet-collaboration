"""Work footage: known faults put into small synthetic clips, and the hour counts of a pair."""
import datetime as dt
import os
import shutil
import time

import cv2
import numpy as np
import pytest

from duet_calib.footage import FootageThresholds, check_footage, intersect, pair_days, subtract, video_finished
from duet_calib.server import App

FPS, W, H = 10, 320, 180
RNG = np.random.default_rng(0)
SCENE = cv2.resize(RNG.integers(30, 220, (60, 100, 3), np.uint8), (W + 80, H + 60), interpolation=cv2.INTER_CUBIC)


def clip(folder, name, secs=100, wall=None, faults=(), drop=(), gap=None, imu=True, sidecar=True, cams="LR", host0=5_000_000_000):
    """One recorded part. ``faults``: (camera, from s, to s, "dark" | "covered" | "still")."""
    wall = wall or dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)
    for cam in cams:
        out = cv2.VideoWriter(str(folder / f"{name}_{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        rows = [f"# wall_clock_at_start_ns={int(wall.timestamp() * 1e9)}", "frame,t_host_ns"]
        n, last = 0, None
        for k in range(int(secs * FPS)):
            t = k / FPS
            if (cam, k) in drop or (gap and gap[0] <= t < gap[1]):
                continue
            kind = next((f[3] for f in faults if f[0] == cam and f[1] <= t < f[2]), None)
            if kind == "dark":
                img = np.full((H, W, 3), 4, np.uint8)
            elif kind == "covered":
                img = np.full((H, W, 3), 120, np.uint8)
            elif kind == "still" and last is not None:
                img = last
            else:
                x, y = int(40 + 39 * np.sin(k / 7)), int(30 + 29 * np.cos(k / 11))
                img = SCENE[y:y + H, x:x + W]
            last = img
            out.write(img)
            rows.append(f"{n},{host0 + k * 10**9 // FPS + (200_000 if cam == 'R' else 0)}")
            n += 1
        out.release()
        if sidecar:
            (folder / f"{name}_{cam}.ts.csv").write_text("\n".join(rows) + "\n")
    if imu:
        t = np.arange(0, secs, 0.01)
        (folder / f"{name}.imu.csv").write_text("t_host_ns,ax,ay,az\n" + "\n".join(f"{host0 + int(x * 1e9)},0,0,1" for x in t) + "\n")
    return files_of(folder, name)


def files_of(folder, name):
    f = {k: folder / f"{name}_{k[0]}{'.ts.csv' if k.endswith('_ts') else '.mp4'}" for k in ("L", "R", "L_ts", "R_ts")}
    f["imu"] = folder / f"{name}.imu.csv"
    return {k: str(p) for k, p in f.items() if p.exists()}


def test_a_good_clip_passes_with_every_second_usable(tmp_path):
    r = check_footage(clip(tmp_path, "a"))
    assert (r["verdict"], r["reasons"], r["notes"]) == ("good", [], [])
    assert r["usable_s"] == pytest.approx(100, abs=0.2)
    assert r["imu"]["coverage"] > 0.99 and r["pairing"]["frames_paired"] == 1.0
    assert len(r["sha256"]) == 5


@pytest.mark.parametrize("kind", ["dark", "covered"])
def test_one_blocked_lens_is_cut_out_of_the_usable_time(tmp_path, kind):
    r = check_footage(clip(tmp_path, "a", faults=[("R", 20, 50, kind)]))
    assert r["cameras"]["R"]["seconds"][kind] == pytest.approx(30, abs=5)
    assert r["cameras"]["L"]["seconds"][kind] == 0
    assert r["usable_s"] == pytest.approx(70, abs=5)
    assert r["verdict"] == "warn" and any("right camera" in n for n in r["notes"])


def test_a_headset_left_on_a_bench_is_not_counted_and_a_short_pause_is(tmp_path):
    r = check_footage(clip(tmp_path, "a", secs=150, faults=[(c, 20, 100, "still") for c in "LR"]))
    assert r["usable_s"] == pytest.approx(70, abs=6) and any("not being worn" in n for n in r["notes"])
    r = check_footage(clip(tmp_path, "b", faults=[(c, 20, 60, "still") for c in "LR"]))
    assert r["usable_s"] == pytest.approx(100, abs=0.2) and r["verdict"] == "good"


def test_dropped_frames_and_holes(tmp_path):
    r = check_footage(clip(tmp_path, "a", drop={("L", k) for k in range(5, 1000, 10)}))
    assert r["cameras"]["L"]["dropped"] == pytest.approx(0.1, abs=0.005) and not r["passed"]
    r = check_footage(clip(tmp_path, "b", gap=(30, 33)))
    assert r["passed"] and r["usable_s"] == pytest.approx(97, abs=0.3)      # the hole is taken out, the rest is kept


def test_a_cut_short_file_fails_and_says_which_camera(tmp_path):
    f = clip(tmp_path, "a")
    whole = open(f["R"], "rb").read()
    assert video_finished(f["R"])
    for cut in (whole[: len(whole) // 2], whole[: len(whole) // 2] + bytes(len(whole) - len(whole) // 2)):   # half copied; space reserved first
        open(f["R"], "wb").write(cut)
        assert not video_finished(f["R"])
        r = check_footage(f)
        assert not r["passed"] and r["usable_s"] == 0 and "right camera file is damaged" in r["reasons"][0]


def test_missing_timestamps_and_motion_sensor_are_said_not_hidden(tmp_path):
    r = check_footage(clip(tmp_path, "a", sidecar=False, imu=False))
    assert r["passed"] and r["verdict"] == "warn"
    assert any("no per-frame timestamps" in n for n in r["notes"]) and any("no motion-sensor" in n for n in r["notes"])
    assert r["hands"]["measured"] is False and r["hands"]["why"]


def test_half_a_motion_sensor_file_fails(tmp_path):
    f = clip(tmp_path, "a")
    rows = open(f["imu"]).read().splitlines()
    open(f["imu"], "w").write("\n".join(rows[: len(rows) // 2]) + "\n")
    r = check_footage(f)
    assert r["imu"]["coverage"] == pytest.approx(0.5, abs=0.01) and not r["passed"]


def test_span_arithmetic():
    assert subtract((0, 10), [[2, 4], [3, 5], [9, 20]]) == [[0, 2], [5, 9]]
    assert intersect([[0, 5], [8, 10]], [[4, 9]]) == [[4, 5], [8, 9]]


def test_footage_goes_through_the_inbox_without_touching_the_worker_screen(tmp_path):
    app = App(tmp_path / "d")
    wall = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)
    clip(app.inbox, "HB-0041_work_d1-01", secs=30, wall=wall)
    clip(app.inbox, "HB-0042_work_d1-01", secs=30, wall=wall + dt.timedelta(seconds=10), host0=9_000_000_000)
    app.store.update_settings({"pairs": [["HB-0041", "HB-0042"]]})
    assert {s.kind for s in app.proc.scan()} == {"work"}
    assert app.pending_for("HB-0041", app.proc.snapshot(), "", app.store.settings()) == []
    for s in ("HB-0041", "HB-0042"):
        assert app.proc.run_now(f"work:{s}:d1-01")["state"] == "done"
    assert app.store.reports("HB-0041") == []            # nothing reaches the calibration reports
    f = app.footage()
    assert len(f["parts"]) == 2 and not f["parts"][0]["backed_up"]
    (day,) = f["days"]
    assert day["both_h"] == pytest.approx(20 / 3600, abs=2e-3) and day["usable_h"] == day["both_h"]
    assert day["calibrated_h"] == 0 and day["synced_h"] == 0          # no board check around it


def _rep(start, hours, usable=None, passed=True, **meta):
    return {"passed": passed, "duration_s": hours * 3600, "usable_spans": usable if usable is not None else [[0, hours * 3600]],
            "_meta": {"kind": "work", "recorded_utc": start, "time_source": "sidecar", "host_minus_wall_s": 0.0, **meta}}


def _sync(t, a=0.0, b=0.0, within=True):
    return {"passed": True, "within_target": within, "_meta": {"recorded_utc": t, "host_minus_wall_s": {"A": a, "B": b}}}


def test_pair_day_counts_only_what_both_headsets_have():
    utc = dt.timezone.utc
    foot = {"A": [_rep("2026-12-20T08:00:00Z", 4)], "B": [_rep("2026-12-20T09:00:00Z", 4, usable=[[0, 7200]])]}
    ev = lambda kind, t: {"passed": True, "measured": True, "_meta": {"kind": kind, "id": f"{kind}{t}", "recorded_utc": t, "calibration_id": "calib2026-12-20T07:00:00Z"}}
    reps = [ev("calib", "2026-12-20T07:00:00Z"), ev("check", "2026-12-20T07:30:00Z"), ev("check", "2026-12-20T10:00:00Z")]
    sync = [_sync("2026-12-20T07:40:00Z"), _sync("2026-12-20T13:10:00Z")]
    (d,) = pair_days(foot, [("B", "A")], lambda s: reps, lambda a, b: sync, tz=utc)
    assert (d["both_h"], d["usable_h"], d["calibrated_h"], d["synced_h"]) == (3, 2, 1, 1)
    (d,) = pair_days(foot, [("A", "B")], lambda s: reps, lambda a, b: [], tz=utc)
    assert d["synced_h"] == 0
    # A clip whose time is only a guess is never matched to the partner's.
    foot["B"][0]["_meta"]["time_source"] = "file time"
    (d,) = pair_days(foot, [("A", "B")], lambda s: reps, lambda a, b: sync, tz=utc)
    assert d["both_h"] == 0


def test_footage_with_a_reset_clock_is_checked_but_fails(tmp_path):
    app = App(tmp_path / "d")
    clip(app.inbox, "HB-0041_work_x", secs=12, wall=dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc))
    app.proc.scan()
    app.proc.run_now("work:HB-0041:x")
    (p,) = app.footage()["parts"]
    assert p["verdict"] == "fail" and "clock was wrong" in p["reasons"][0]


def test_cut_short_footage_is_judged_after_a_while_not_left_waiting(tmp_path, monkeypatch):
    app = App(tmp_path / "d")
    f = clip(app.inbox, "HB-0041_work_x", secs=12)
    b = open(f["L"], "rb").read()
    open(f["L"], "wb").write(b[: len(b) // 2])
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "incomplete"
    os.utime(f["L"], (time.time() - 7000,) * 2)            # an old file date says nothing: copy tools keep it
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "incomplete"
    monkeypatch.setattr("duet_calib.jobs.CUT_SHORT_AFTER_S", 0)
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "new"
    # Judged too early after all: the copy completes with the same size and date, and is looked at again.
    st = os.stat(f["L"])
    assert app.proc.run_now("work:HB-0041:x")["passed"] is False
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "done"
    open(f["L"], "wb").write(b)
    os.utime(f["L"], ns=(st.st_mtime_ns, st.st_mtime_ns))
    app.proc.scan()
    assert app.proc.snapshot()[0]["state"] == "new"


def test_thresholds_travel_with_the_report(tmp_path):
    r = check_footage(clip(tmp_path, "a", secs=12), FootageThresholds(max_skew_ms=0.1), checksums=False)
    assert r["thresholds"]["max_skew_ms"] == 0.1 and any("fire 0.2 ms apart" in n for n in r["notes"]) and "sha256" not in r
    shutil.rmtree(tmp_path)


def test_a_broken_hand_model_does_not_stop_the_check(tmp_path):
    (tmp_path / "m.onnx").write_bytes(b"not a model")
    r = check_footage(clip(tmp_path, "a", secs=12), hand_model=tmp_path / "m.onnx")
    assert r["passed"] and not r["hands"]["measured"] and "did not start" in r["hands"]["why"]


def test_a_sync_counts_only_on_both_sides_and_within_one_boot():
    utc = dt.timezone.utc
    ev = lambda kind, t: {"passed": True, "measured": True, "_meta": {"kind": kind, "id": kind + t, "recorded_utc": t, "calibration_id": "calib2026-12-20T07:00:00Z"}}
    reps = [ev("calib", "2026-12-20T07:00:00Z"), ev("check", "2026-12-20T07:30:00Z"), ev("check", "2026-12-20T18:00:00Z")]
    # B restarts at noon: its host clock starts again.
    foot = {"A": [_rep("2026-12-20T08:00:00Z", 4), _rep("2026-12-20T13:00:00Z", 4)],
            "B": [_rep("2026-12-20T08:00:00Z", 4), _rep("2026-12-20T13:00:00Z", 4, host_minus_wall_s=-18000.0)]}
    hours = lambda syncs: pair_days(foot, [("A", "B")], lambda s: reps, lambda a, b: syncs, tz=utc)[0]
    assert hours([_sync("2026-12-20T07:40:00Z")])["synced_h"] == 0                              # one side only: the clocks drift
    assert hours([_sync("2026-12-20T07:40:00Z"), _sync("2026-12-20T17:30:00Z", b=-18000.0)])["synced_h"] == 0   # the restart is in between
    d = hours([_sync("2026-12-20T07:40:00Z"), _sync("2026-12-20T12:05:00Z", within=False), _sync("2026-12-20T17:30:00Z", b=-18000.0)])
    assert d["calibrated_h"] == 8 and d["synced_h"] == 4 and not d["sync_within_target"]


def test_a_night_shift_adds_up_across_midnight():
    utc = dt.timezone.utc
    foot = {"A": [_rep("2026-12-20T23:30:00Z", 0.5), _rep("2026-12-21T00:00:00Z", 0.5)],
            "B": [_rep("2026-12-20T23:40:00Z", 0.5), _rep("2026-12-21T00:10:00Z", 0.5)]}
    days = pair_days(foot, [("A", "B")], lambda s: [], lambda a, b: [], tz=utc)
    assert [d["day"] for d in days] == ["2026-12-21", "2026-12-20"]
    assert sum(d["both_h"] for d in days) == pytest.approx(50 / 60, abs=0.002)
    assert [d["parts"] for d in days] == [2, 2]


def test_a_headset_with_no_partner_is_listed_day_by_day():
    foot = {"A": [_rep(f"2026-12-{d}T08:00:00Z", 8) for d in (18, 19, 20)]}
    days = pair_days(foot, [], lambda s: [], lambda a, b: [], tz=dt.timezone.utc)
    assert [(d["day"], d["recorded_h"]["A"], d["parts"]) for d in days] == [(f"2026-12-{d}", 8, 1) for d in (20, 19, 18)]


def test_a_camera_that_starts_late_loses_the_start_not_the_end(tmp_path):
    f = clip(tmp_path, "a", drop={("R", k) for k in range(0, 40)} | {("R", k) for k in range(600, 620)})
    r = check_footage(f)
    assert r["cameras"]["R"]["starts_s"] == pytest.approx(4, abs=0.01)
    (a, b), (c, d) = r["usable_spans"]
    assert (a, b, c, d) == pytest.approx((4, 59.9, 62, 100), abs=0.15)      # the hole is where it was, not 4 s early
