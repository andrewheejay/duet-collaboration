"""Command line: ``python -m duet_calib <command>`` (or ``duetcal`` once installed).

Every command prints a short human summary and writes a JSON report, so a UI
can shell out to it or import the same functions directly. Exit code is 0
on pass and 2 on fail.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .board import BoardSpec, write_printable
from .calibrate import Thresholds, calibrate_stereo, collect_views, load_calibration
from .detect import BoardDetector
from .jobs import build_check_report, build_pose_report, build_sync_report
from .io import PairingStats, iter_frames, iter_stereo
from .sync import DEFAULT_PERIOD_MS, estimate_offset, lr_consistency, read_codes, wrap_s, write_sync_page
from .tagplan import DEFAULT_TAG_MM, FAMILY, FAMILY_NAME, HEADBAND_IDS, assign_tags


def _spec(args) -> BoardSpec:
    spec = BoardSpec.load(args.board) if getattr(args, "board", None) else BoardSpec()
    if getattr(args, "measured_square_mm", None):
        spec = spec.with_measured_square(args.measured_square_mm)
    return spec


def _stereo_src(args, stats=None):
    g = lambda k: getattr(args, k, None)
    return dict(left=g("left"), right=g("right"), sbs=g("sbs"), timestamps=g("timestamps"), fps=g("fps"),
                left_timestamps=g("left_timestamps"), right_timestamps=g("right_timestamps"), stats=stats)


def _pairing_note(stats):
    d = stats.to_dict()
    dropped = d["left_frames_without_partner"] + d["right_frames_without_partner"]
    if dropped and d["paired_by"] == "timestamp":
        print(f"note: {dropped} frames had no partner in the other camera and were skipped "
              f"(left {d['left_frames_without_partner']}, right {d['right_frames_without_partner']})")
    elif dropped:
        print(f"WARNING: the left and right files differ by {dropped} frames, so a frame was probably dropped and every "
              "pair after it is mismatched. Pass --left-timestamps and --right-timestamps to pair by time.")
    if d["lr_skew_max_ms"] is not None and d["lr_skew_max_ms"] > 1.0:
        print(f"warning: left/right timestamps differ by up to {d['lr_skew_max_ms']:.2f} ms (hardware spec is 1 ms)")
    return d


def _add_stereo_args(p):
    p.add_argument("--sbs", help="one video, left|right side by side")
    p.add_argument("--left", help="left camera video or image folder")
    p.add_argument("--right", help="right camera video or image folder")
    p.add_argument("--timestamps", help="per-frame timestamp CSV (side-by-side video)")
    p.add_argument("--left-timestamps", help="left camera timestamp sidecar; pairs frames by time")
    p.add_argument("--right-timestamps", help="right camera timestamp sidecar; pairs frames by time")
    p.add_argument("--fps", type=float)
    p.add_argument("--step", type=int, default=3, help="use every Nth frame (default 3)")


def _write(out, data):
    if out:
        Path(out).write_text(json.dumps(data, indent=2, default=float))
        print(f"wrote {out}")


def cmd_board(a):
    spec = BoardSpec(a.squares_x, a.squares_y, a.square_mm, a.marker_mm, a.dictionary)
    try:
        pdf = write_printable(spec, a.out, page=a.page)
    except ValueError as err:
        print(f"cannot write the board: {err}")
        return 2
    spec.save(Path(a.out).with_suffix(".json"))
    print(f"wrote {pdf} and {Path(a.out).with_suffix('.json')}")
    print("Print at 100% / Actual size, check the 100 mm line, mount flat on foam board.")
    return 0


def cmd_sync_page(a):
    print(f"wrote {write_sync_page(a.out, a.period_ms)}  (open on a phone, max brightness)")
    return 0


def cmd_calibrate(a):
    spec = _spec(a)
    det = BoardDetector(spec)
    stats = PairingStats()
    frames = iter_stereo(**_stereo_src(a, stats), step=a.step)
    views, size, ml, mr = collect_views(frames, det)
    pairing = _pairing_note(stats)
    th = Thresholds()
    if a.expected_baseline_mm:
        th.baseline_mm = (a.expected_baseline_mm, a.baseline_tol_mm)
    res = calibrate_stereo(views, size, ml, mr, spec, model=a.model, thresholds=th, serial=a.serial)
    d = res.data
    d["pairing"] = pairing
    if "stereo" in d:
        print(f"stereo views {d['stereo']['views']}, baseline {d['stereo']['baseline_mm']:.2f} mm, "
              f"error L {d['left']['rms_px']:.2f} / R {d['right']['rms_px']:.2f} / stereo {d['stereo']['rms_px']:.2f} px, "
              f"rows off {d['stereo']['epipolar_median_px']:.2f} px, coverage {min(d['left']['coverage'], d['right']['coverage']):.0%}")
    print("PASS" if res.passed else "FAIL: " + "; ".join(res.reasons))
    res.save(a.out)
    print(f"wrote {a.out}")
    return 0 if res.passed else 2


def cmd_check(a):
    cal = load_calibration(a.calib)
    spec = BoardSpec.from_dict(cal["board"])
    det = BoardDetector(spec)
    stats = PairingStats()
    views, size, _, _ = collect_views(iter_stereo(**_stereo_src(a, stats), step=a.step), det)
    _pairing_note(stats)
    rep = build_check_report(cal, views, size, stats, serial=cal.get("serial"))
    if rep.get("measured"):
        print(f"rotation drift {rep['rotation_drift_deg']:.3f} deg, baseline {rep['baseline_mm_saved']:.2f} -> "
              f"{rep['baseline_mm_now']:.2f} mm, cross error {rep['cross_err_median_px']:.2f} px")
    print(("PASS. " if rep["passed"] else "FAIL. ") + rep.get("action", "") + (" " + "; ".join(rep["reasons"]) if rep["reasons"] else ""))
    _write(a.out, rep)
    return 0 if rep["passed"] else 2


def _mono_codes(video, sbs_flag, ts, fps):
    def frames():
        for i, t, img in iter_frames(video, ts, fps):
            yield i, t, (img[:, : img.shape[1] // 2] if sbs_flag else img)
    return read_codes(frames())


def cmd_sync(a):
    from .fleet import boot_offset_s, read_sidecar_anchor
    ta, ca = _mono_codes(a.a, a.a_sbs, a.a_timestamps, a.a_fps)
    tb, cb = _mono_codes(a.b, a.b_sbs, a.b_timestamps, a.b_fps)
    # Which cycle of the code is the right one? --coarse-offset-s says, else the wall-clock anchors in the two
    # sidecars (as the dashboard does). With neither, clips that leave it open fail closed.
    anchors = [read_sidecar_anchor(Path(t)) if t else None for t in (a.a_timestamps, a.b_timestamps)]
    coarse = a.coarse_offset_s
    if coarse is None and all(anchors):
        coarse = boot_offset_s(anchors[1]) - boot_offset_s(anchors[0])
    rep = build_sync_report(str(a.a), str(a.b), ta, ca, tb, cb, coarse=coarse or 0.0, period_ms=a.period_ms,
                            coarse_known=coarse is not None,
                            no_clock="there is no wall-clock time in both sidecars and no --coarse-offset-s")
    rep["_meta"] = {"host_minus_wall_s": {rep["a"]: boot_offset_s(anchors[0]), rep["b"]: boot_offset_s(anchors[1])}}
    if rep["measured"]:
        print(f"headset B clock = headset A clock {rep['offset_ms']:+.1f} ms  (+/- {rep['std_err_ms']:.1f} ms, "
              f"worst case {rep['bound_ms']:.1f} ms); {rep['n_transitions']} transitions over {rep['span_s']:.1f} s")
    for n in rep.get("notes", []):
        print("note:", n)
    if not rep["passed"]:
        print("FAIL. " + rep["action"] + " " + "; ".join(rep["reasons"]))
    _write(a.out, rep)
    return 0 if rep["passed"] else 2


def cmd_tags(a):
    from .tags import write_tag_sheet
    serials = [s.upper() for s in a.serials]
    if Path(a.out).suffix.lower() == ".json":
        print(f"--out is the PDF sheet; the tag list is written next to it as {Path(a.out).name}, which would "
              "overwrite it. Give --out a name ending in .pdf")
        return 2
    repeated = sorted({s for s in serials if serials.count(s) > 1})
    if repeated:
        print(f"each headset is listed once; repeated: {', '.join(repeated)}")
        return 2
    if a.ids:
        if len(a.ids) != len(serials):
            print("give one --ids value per serial")
            return 2
        tags = dict(zip(serials, a.ids))
        bad = sorted(i for i in set(a.ids) if i not in HEADBAND_IDS)
        if bad or len(set(a.ids)) != len(a.ids) or len(set(serials)) != len(serials):
            print(f"each serial needs its own tag id from {HEADBAND_IDS.start} to {HEADBAND_IDS.stop - 1}"
                  + (f" (not {', '.join(map(str, bad))})" if bad else " (a serial or an id is repeated)"))
            return 2
    else:
        tags = assign_tags({}, serials)
        if len(tags) < len(set(serials)):
            print(f"only {len(HEADBAND_IDS)} headband tag ids exist; {len(set(serials)) - len(tags)} serials got none")
            return 2
    try:
        pdf = write_tag_sheet(tags, a.out, size_mm=a.size_mm, page=a.page)
    except ValueError as err:
        print(f"cannot write the tag sheet: {err}")
        return 2
    reg = Path(a.out).with_suffix(".json")
    reg.write_text(json.dumps({"family": FAMILY_NAME, "size_mm": a.size_mm, "tags": tags}, indent=2))
    print(f"wrote {pdf} and {reg}")
    for s, i in sorted(tags.items()):
        print(f"  {s}: tag id {i}")
    print("Print at 100% / Actual size, check the 100 mm line, glue each tag flat on its headband with the label at "
          "the bottom, and measure the black square with calipers.")
    return 0


def cmd_pose(a):
    from .tags import measure_tags
    views = []
    for me, other in (("a", "b"), ("b", "a")):
        g = lambda k: getattr(a, f"{me}_{k}", None)
        if not (g("left") or g("right") or g("sbs")):
            continue
        want = getattr(a, f"{other}_tag")
        if not g("calib") or want is None:
            print(f"headset {me.upper()}'s clip needs --{me}-calib and --{other}-tag (the tag its partner wears)")
            return 2
        if not (g("sbs") or (g("left") and g("right"))):
            print(f"headset {me.upper()}'s clip needs both cameras: --{me}-left and --{me}-right, or --{me}-sbs")
            return 2
        if want not in HEADBAND_IDS:
            print(f"--{other}-tag {want} is not a headband tag id ({HEADBAND_IDS.start} to {HEADBAND_IDS.stop - 1})")
            return 2
        cal = load_calibration(g("calib"))
        stats = PairingStats()
        frames = iter_stereo(left=g("left"), right=g("right"), sbs=g("sbs"), timestamps=g("timestamps"), fps=g("fps"),
                             left_timestamps=g("left_timestamps"), right_timestamps=g("right_timestamps"),
                             step=a.step, stats=stats)
        m = measure_tags(frames, cal, a.tag_size_mm / 1000.0)
        views.append({"serial": cal.get("serial") or f"headset {me.upper()}", "sees": f"headset {other.upper()}",
                      "expected_tag": want, "measure": m, "pairing": _pairing_note(stats)})
    if not views:
        print("give at least headset A's clip: --a-calib, --a-left and --a-right (or --a-sbs), and --b-tag")
        return 2
    if len(views) == 2 and views[0]["serial"] == views[1]["serial"]:
        # One name for both would file the two clips as one view. Score both, under names that differ.
        print(f"note: both calibrations carry the serial {views[0]['serial']}, so the two headsets are called "
              "headset A and headset B here. Check that --a-calib and --b-calib are the right files.")
        views[0]["serial"], views[1]["serial"] = "headset A", "headset B"
    if len(views) == 2:   # name each partner by the other clip's serial
        views[0]["sees"], views[1]["sees"] = views[1]["serial"], views[0]["serial"]
    rep = build_pose_report(views, a.tag_size_mm)
    for me, v in rep["views"].items():
        if "range_m" in v:
            size = f", tag measures {v['measured_tag_mm']:.1f} mm" if v["measured_tag_mm"] else ""
            print(f"{me} sees tag {v['expected_tag']} at {v['range_m']:.3f} m ({abs(v['right_deg']):.1f} deg "
                  f"{'right' if v['right_deg'] >= 0 else 'left'}, {abs(v['up_deg']):.1f} deg {'up' if v['up_deg'] >= 0 else 'down'}) "
                  f"in {v['frames_with_tag']} of {v['frames']} frames, fit {v['reproj_px']:.2f} px{size}")
    for n in rep["notes"]:
        print("note:", n)
    print("PASS" if rep["passed"] else "FAIL. " + rep["action"] + ". " + "; ".join(rep["reasons"]))
    _write(a.out, rep)
    return 0 if rep["passed"] else 2


def cmd_drift(a):
    from .fleet import drift_between
    s = json.loads(Path(a.start).read_text())
    e = json.loads(Path(a.end).read_text())
    try:
        out = drift_between(s, e, a.end_time_a_s - a.start_time_a_s)   # the dashboard's own function
    except (ValueError, TypeError) as err:
        print(f"cannot compute drift: {err}")
        return 2
    if out["drift_ppm"] is None:
        print(f"cannot compute drift: {out['reason']}")
        return 2
    out.update(start_time_a_s=a.start_time_a_s, offset_ms_per_s=out["drift_ppm"] / 1000.0)
    print(f"clock drift {out['drift_ppm']:+.1f} ppm")
    _write(a.out, out)
    return 0


def cmd_lr_sync(a):
    cl, cr = [], []
    from .sync import CodeReader
    reader = CodeReader()
    stats = PairingStats()
    for _, _, L, R in iter_stereo(**_stereo_src(a, stats), step=1):
        a_ = reader.read(L)
        b_ = reader.read(R)
        cl.append(-1 if a_ is None else a_)
        cr.append(-1 if b_ is None else b_)
    rep = lr_consistency(cl, cr)
    rep["pairing"] = _pairing_note(stats)
    ok = rep["mismatch_rate"] is not None and rep["mismatch_rate"] < 0.05
    if rep["pairing"]["lr_skew_max_ms"] is not None:
        print(f"left/right timestamp skew median {rep['pairing']['lr_skew_median_ms']:.2f} ms, max {rep['pairing']['lr_skew_max_ms']:.2f} ms")
    print(f"left/right read different codes on {rep['mismatch_rate']:.1%} of {rep['frames_both_decoded']} frames"
          if rep["mismatch_rate"] is not None else "sync screen not seen by both cameras")
    print("PASS" if ok else "FAIL: left and right cameras may not be triggered together")
    rep["passed"] = ok
    _write(a.out, rep)
    return 0 if ok else 2


def cmd_demo(a):
    """Write synthetic recordings in the production headset's format.

    Calibration comes as two separately encoded files (left, right) with a
    timestamp sidecar each, and the right encoder drops one frame, exactly
    the case the timestamp pairing exists for.
    """
    import cv2
    from .synth import (SynthClock, SynthRig, random_tag_poses, render_calibration_session, render_sync_video,
                        render_tag_session)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = BoardSpec()
    spec.save(out / "board.json")
    rig = SynthRig()
    serial = "HB-DEMO"
    wl = cv2.VideoWriter(str(out / f"{serial}_calib_L.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 60, rig.size)
    wr = cv2.VideoWriter(str(out / f"{serial}_calib_R.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 60, rig.size)
    tl, tr = [], []
    t0 = 1_000_000_000  # host clock ns at the first frame
    for i, _, L, R in render_calibration_session(spec, rig, a.views, seed=1):
        t = t0 + int(i * 1e9 / 60)
        wl.write(L); tl.append(t)
        if i == a.views // 2:
            continue  # right encoder drops a frame
        wr.write(R); tr.append(t + 300_000)  # 0.3 ms exposure skew, within the 1 ms spec
    wl.release(); wr.release()
    for name, ts in (("L", tl), ("R", tr)):
        rows = ["# wall_clock_at_start_ns=1796500000000000000", "frame,t_host_ns"] + [f"{k},{t}" for k, t in enumerate(ts)]
        (out / f"{serial}_calib_{name}.ts.csv").write_text("\n".join(rows))
    A = SynthClock(fps=60.0, offset_s=1000.0, phase_s=0.004)
    B = SynthClock(fps=59.94, offset_s=1000.0 + 2.5, phase_s=0.011)
    for name, clk, start in (("HB-A", A, 50.0), ("HB-B", B, 50.4)):
        ts = render_sync_video(out / f"{name}_sync_L.mp4", clk, start, 10)
        rows = ["frame,t_host_ns"] + [f"{k},{int(t * 1e9)}" for k, t in enumerate(ts)]
        (out / f"{name}_sync_L.ts.csv").write_text("\n".join(rows))
    # The same headset looking at a partner who wears headband tag 51, about 0.9 m away.
    partner_tag = HEADBAND_IDS.start + 1
    poses = random_tag_poses(np.random.default_rng(4), 30, z_m=(0.9, 0.9))
    wl = cv2.VideoWriter(str(out / f"{serial}_pose_L.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 60, rig.size)
    wr = cv2.VideoWriter(str(out / f"{serial}_pose_R.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 60, rig.size)
    for _, _, L, R in render_tag_session(partner_tag, DEFAULT_TAG_MM / 1000, rig, poses, seed=4):
        wl.write(L); wr.write(R)
    wl.release(); wr.release()
    rows = ["frame,t_host_ns"] + [f"{k},{t0 + int(k * 1e9 / 60)}" for k in range(len(poses))]
    for name in ("L", "R"):
        (out / f"{serial}_pose_{name}.ts.csv").write_text("\n".join(rows))
    print(f"wrote demo data to {out}. Truth: baseline 60.0 mm, one dropped right frame, headset B clock = A + 2500.0 ms, "
          f"partner's tag {partner_tag} ({DEFAULT_TAG_MM:g} mm) at 0.900 m")
    print(f"  duetcal calibrate --board {out}/board.json --serial {serial} --step 1 "
          f"--left {out}/{serial}_calib_L.mp4 --left-timestamps {out}/{serial}_calib_L.ts.csv "
          f"--right {out}/{serial}_calib_R.mp4 --right-timestamps {out}/{serial}_calib_R.ts.csv --out {out}/calib.json")
    print(f"  duetcal sync --a {out}/HB-A_sync_L.mp4 --a-timestamps {out}/HB-A_sync_L.ts.csv "
          f"--b {out}/HB-B_sync_L.mp4 --b-timestamps {out}/HB-B_sync_L.ts.csv --coarse-offset-s 2 --out {out}/sync.json")
    print(f"  duetcal pose --a-calib {out}/calib.json --b-tag {partner_tag} --step 1 "
          f"--a-left {out}/{serial}_pose_L.mp4 --a-left-timestamps {out}/{serial}_pose_L.ts.csv "
          f"--a-right {out}/{serial}_pose_R.mp4 --a-right-timestamps {out}/{serial}_pose_R.ts.csv --out {out}/pose.json")
    return 0


def cmd_serve(a):
    from .server import serve
    try:
        serve(a.data, a.inbox, a.host, a.port)
    except RuntimeError as e:
        raise SystemExit(str(e)) from None


def cmd_doctor(a):
    from .site import doctor
    rows = doctor(Path(a.data), Path(a.inbox) if a.inbox else None)
    for r in rows:
        print(f"  {'ok ' if r['ok'] else 'FIX' if r['ok'] is False else ' - '}  {r['name']}: {r['text']}")
    bad = sum(r["ok"] is False for r in rows)
    print("Ready." if not bad else f"{bad} thing{'s' if bad > 1 else ''} to fix before the site opens.")
    raise SystemExit(1 if bad else 0)


def cmd_footage(a):
    from .footage import check_footage
    files = {"SBS": a.sbs, "SBS_ts": a.timestamps} if a.sbs else {
        "L": a.left, "R": a.right, "L_ts": a.left_timestamps, "R_ts": a.right_timestamps}
    if not a.sbs and not (a.left and a.right):
        raise SystemExit("give --left and --right, or --sbs")
    files["imu"] = a.imu
    rep = check_footage({k: v for k, v in files.items() if v}, hand_model=a.hand_model)
    print(f"{rep['verdict'].upper()}: {rep['usable_s'] / 60:.1f} of {rep['duration_s'] / 60:.1f} min usable")
    for line in rep["reasons"] + rep["notes"]:
        print("  -", line)
    if a.out:
        _write(a.out, rep)
    raise SystemExit(0 if rep["passed"] else 1)


def cmd_backup(a):
    from .site import backup
    data = Path(a.data)
    r = backup(data, Path(a.inbox) if a.inbox else data / "inbox", Path(a.to))
    print(f"{r['copied']} files copied and read back, {r['already']} were already there. Reports: {r['reports']}")
    for line in r["skipped"]:
        print("  skipped", line)
    if r["failed"]:
        raise SystemExit(f"{len(r['failed'])} files were NOT backed up. Do not wipe any card or delete any clip yet")


def cmd_uploader(a):
    from .uploader import run
    return run(a.data, a.inbox, a.port, not a.no_window, a.demo, a.only_unfinished, a.send_drive_again)


def cmd_uploader_setup(a):
    import getpass
    from .cloud import Blocked, Offline, S3Cloud
    from .uploader import config, save_setup
    print("The key for this site. It is not shown while you type. Leave it empty to keep the one that is already here.")
    key_id = getpass.getpass("Access key ID: ").strip()
    save_setup(Path(a.data), a.bucket, a.region, a.site, a.prefix, key_id, getpass.getpass("Secret access key: ").strip() if key_id else "")
    try:
        rate = S3Cloud(config(Path(a.data))).speed()
    except Offline as e:
        raise SystemExit(f"Saved, but there is no connection to the store yet: {e}")
    except Blocked as e:
        raise SystemExit(f"Saved, but the store refused it ({e.code}): {e.detail}")
    print(f"It works. This laptop uploads at about {rate * 8 / 1e6:.0f} Mbps, so one pair's shift (100 GB) takes about {100e9 / rate / 3600:.0f} hours.")


def cmd_uploader_pairs(a):
    from .uploader import save_pairs
    try:
        made = save_pairs(Path(a.data), a.pairs)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"Saved {len(made)} pairs. Close the upload app and open it again." if made else "Saved: no pairs. Close the upload app and open it again.")


def cmd_site_kit(a):
    from .site import site_kit
    out = site_kit(Path(a.out), a.platform, a.python)
    print(f"wrote {out}. Copy the whole folder to a USB stick. At the site, run install.{'bat' if a.platform == 'windows' else 'sh'}")
    return 0


def cmd_demo_fleet(a):
    from .demo_fleet import make_demo_fleet
    make_demo_fleet(a.inbox, quick=a.quick)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="duetcal", description="Duet headset calibration and sync")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("board", help="write a printable ChArUco board PDF + spec JSON (AprilTag 36h11 markers)")
    b.add_argument("--out", default="duet_board.pdf")
    b.add_argument("--page", default="A3")
    b.add_argument("--squares-x", type=int, default=11)
    b.add_argument("--squares-y", type=int, default=8)
    b.add_argument("--square-mm", type=float, default=30.0)
    b.add_argument("--marker-mm", type=float, default=22.0)
    b.add_argument("--dictionary", default=FAMILY, help="marker family (default AprilTag 36h11, ids 0 to 43)")
    b.set_defaults(fn=cmd_board)

    s = sub.add_parser("sync-page", help="write the HTML sync display for a phone")
    s.add_argument("--out", default="duet_sync.html")
    s.add_argument("--period-ms", type=float, default=DEFAULT_PERIOD_MS)
    s.set_defaults(fn=cmd_sync_page)

    c = sub.add_parser("calibrate", help="full stereo calibration from a recording of the board")
    c.add_argument("--board", help="board spec JSON from the board command")
    c.add_argument("--measured-square-mm", type=float, help="caliper-measured square size on the print")
    _add_stereo_args(c)
    c.add_argument("--model", choices=["standard", "rational"], default="rational")
    c.add_argument("--serial")
    c.add_argument("--expected-baseline-mm", type=float)
    c.add_argument("--baseline-tol-mm", type=float, default=2.0)
    c.add_argument("--out", default="calibration.json")
    c.set_defaults(fn=cmd_calibrate)

    k = sub.add_parser("check", help="quick drift check against a saved calibration")
    k.add_argument("--calib", required=True)
    _add_stereo_args(k)
    k.add_argument("--out", default="check.json")
    k.set_defaults(fn=cmd_check)

    y = sub.add_parser("sync", help="clock offset between two headsets from the sync screen")
    for who in ("a", "b"):
        y.add_argument(f"--{who}", required=True, help=f"headset {who.upper()} video (left camera or side by side)")
        y.add_argument(f"--{who}-sbs", action="store_true", help="video is side by side; use the left half")
        y.add_argument(f"--{who}-timestamps")
        y.add_argument(f"--{who}-fps", type=float)
    y.add_argument("--period-ms", type=float, default=DEFAULT_PERIOD_MS)
    y.add_argument("--coarse-offset-s", type=float, default=None,
                   help=f"rough t_B - t_A from device clocks (within +/-{wrap_s() / 2:.0f} s). Default: from the "
                        "wall-clock lines of the two timestamp sidecars, when both have one. With neither, the sync "
                        "is refused unless the two looks at the screen together fit in one cycle of the code "
                        f"({wrap_s():.0f} s), and looks that did not overlap cannot be caught")
    y.add_argument("--out", default="sync.json")
    y.set_defaults(fn=cmd_sync)

    t = sub.add_parser("tags", help="write a printable sheet of headband AprilTags, one per headset")
    t.add_argument("--serials", nargs="+", required=True, help="headset serials, e.g. HB-0041 HB-0042")
    t.add_argument("--ids", nargs="+", type=int, help=f"tag id per serial ({HEADBAND_IDS.start} to {HEADBAND_IDS.stop - 1}); "
                                                      f"default: {HEADBAND_IDS.start}, {HEADBAND_IDS.start + 1}, ... in serial order")
    t.add_argument("--size-mm", type=float, default=DEFAULT_TAG_MM, help="edge of the black square (default 80)")
    t.add_argument("--page", default="A4", help="A4, LETTER or A3")
    t.add_argument("--out", default="duet_tags.pdf")
    t.set_defaults(fn=cmd_tags)

    o = sub.add_parser("pose", help="where the partner's headband tag is, seen from a calibrated headset (one or both ways)")
    for who, other in (("a", "b"), ("b", "a")):
        W = who.upper()
        o.add_argument(f"--{who}-calib", help=f"headset {W}'s calibration JSON")
        o.add_argument(f"--{who}-left", help=f"headset {W} left camera video or image folder")
        o.add_argument(f"--{who}-right", help=f"headset {W} right camera video or image folder")
        o.add_argument(f"--{who}-sbs", help=f"headset {W} side-by-side video")
        o.add_argument(f"--{who}-left-timestamps")
        o.add_argument(f"--{who}-right-timestamps")
        o.add_argument(f"--{who}-timestamps")
        o.add_argument(f"--{who}-fps", type=float)
        o.add_argument(f"--{who}-tag", type=int, help=f"the tag id headset {W} wears (looked for in headset {other.upper()}'s clip)")
    o.add_argument("--tag-size-mm", type=float, default=DEFAULT_TAG_MM, help="measured edge of the black square")
    o.add_argument("--step", type=int, default=3, help="use every Nth frame (default 3)")
    o.add_argument("--out", default="pose.json")
    o.set_defaults(fn=cmd_pose)

    d = sub.add_parser("drift", help="clock drift from a start-of-shift and end-of-shift sync")
    d.add_argument("--start", required=True)
    d.add_argument("--end", required=True)
    d.add_argument("--start-time-a-s", type=float, required=True)
    d.add_argument("--end-time-a-s", type=float, required=True)
    d.add_argument("--out")
    d.set_defaults(fn=cmd_drift)

    l = sub.add_parser("lr-sync", help="check left/right cameras in one headset fire together")
    _add_stereo_args(l)
    l.add_argument("--out")
    l.set_defaults(fn=cmd_lr_sync)

    m = sub.add_parser("demo", help="write synthetic test recordings with known answers")
    m.add_argument("--out", default="demo_data")
    m.add_argument("--views", type=int, default=40)
    m.set_defaults(fn=cmd_demo)

    v = sub.add_parser("serve", help="run the calibration dashboard (web UI) for the dock PC")
    v.add_argument("--data", default="duet_data", help="folder for reports, settings and the ledger")
    v.add_argument("--inbox", help="folder the dock uploads clips into (default: <data>/inbox)")
    v.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open it to the local network")
    v.add_argument("--port", type=int, default=8765)
    v.set_defaults(fn=cmd_serve)

    r = sub.add_parser("doctor", help="check a dock PC before a site opens")
    r.add_argument("--data", default="duet_data")
    r.add_argument("--inbox", help="folder the dock uploads to (default: <data>/inbox)")
    r.set_defaults(fn=cmd_doctor)

    w = sub.add_parser("footage", help="check one recorded part of work footage")
    for flag in ("--left", "--right", "--sbs", "--timestamps", "--left-timestamps", "--right-timestamps", "--imu", "--hand-model", "--out"):
        w.add_argument(flag)
    w.set_defaults(fn=cmd_footage)

    u = sub.add_parser("backup", help="copy clips and reports to another disk and read every copy back")
    u.add_argument("--data", default="duet_data")
    u.add_argument("--inbox", help="folder the dock uploads to (default: <data>/inbox)")
    u.add_argument("--to", required=True, help="folder on the other disk")
    u.set_defaults(fn=cmd_backup)

    t = sub.add_parser("uploader", help="open the upload app: send footage to Duet, or copy it to a drive")
    t.add_argument("--data", default="duet_data")
    t.add_argument("--inbox", help="folder the dock uploads to (default: <data>/inbox)")
    t.add_argument("--port", type=int, default=8766)
    t.add_argument("--no-window", action="store_true", help="do not open a window")
    t.add_argument("--only-unfinished", action="store_true", help="start only if an upload was cut off (used when the computer starts)")
    t.add_argument("--send-drive-again", action="store_true", help="a drive got lost: send what was on it again")
    t.add_argument("--demo", nargs="?", const="normal", choices=["normal", "slow", "missing", "offline"], help="made-up headsets; nothing is sent")
    t.set_defaults(fn=cmd_uploader)

    t = sub.add_parser("uploader-setup", help="tell this laptop where to upload, and test it")
    t.add_argument("--data", default="duet_data")
    t.add_argument("--bucket", required=True)
    t.add_argument("--region", required=True, help="for example ap-south-1")
    t.add_argument("--site", required=True, help="short name of this site: letters, numbers and dashes")
    t.add_argument("--prefix", default="", help="folder inside the bucket")
    t.set_defaults(fn=cmd_uploader_setup)

    t = sub.add_parser("uploader-pairs", help="say which headsets work together, so the upload app can name a missing one")
    t.add_argument("--data", default="duet_data")
    t.add_argument("pairs", nargs="*", metavar="A+B", help="two headset names with a plus between them. All pairs at once; none clears the list")
    t.set_defaults(fn=cmd_uploader_pairs)

    q = sub.add_parser("site-kit", help="pack an installer that needs no internet at the site")
    q.add_argument("--out", required=True)
    q.add_argument("--platform", choices=["windows", "linux", "mac"], required=True)
    q.add_argument("--python", default="3.12", help="Python version on the dock PC")
    q.set_defaults(fn=cmd_site_kit)

    f = sub.add_parser("demo-fleet", help="fill an inbox with two days of synthetic uploads from three headsets")
    f.add_argument("--inbox", default="duet_data/inbox")
    f.add_argument("--quick", action="store_true", help="fewer clips and poses, for a fast look")
    f.set_defaults(fn=cmd_demo_fleet)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
