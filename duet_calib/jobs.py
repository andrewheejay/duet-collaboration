"""Run inbox sessions through the engine and file the reports.

A few worker threads take the short start and end clips (a 20 s board check
takes about 10 s, and at shift start every headset is docked at once). Work
footage has a queue and a thread of its own, so a worker waiting at the dock is
never stuck behind half-hour clips. A watcher thread rescans the inbox and queues
finished uploads when auto-processing is on.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import traceback
from pathlib import Path

import cv2

from .board import BoardSpec
from .calibrate import Thresholds, calibrate_stereo, collect_views, load_calibration
from .check import CheckThresholds, quick_check
from .detect import BoardDetector
from .footage import check_footage, video_finished
from .fleet import (Session, Store, boot_offset_s, classify, iso, known_pairs, read_sidecar_anchor, report_id,
                    scan_inbox, utcnow, write_json)
from .io import PairingStats, iter_frames, iter_stereo
from .sync import estimate_offset, read_codes, wrap_s
from .tagplan import NO_FREE_ID
from .tags import PoseThresholds, measure_tags, pose_report

log = logging.getLogger(__name__)

# What can happen to a session. Every runner must end in exactly one of these:
#
#   report, engine measured, passed or failed -> a report (classify() says who acts)
#   report, capture had too little to measure -> a failed report with measured=False (classify() says "redo");
#                                                never an exception, the worker must see "do it again"
#   NotReady   a prerequisite is missing      -> job "waiting", nothing written to the ledger,
#                                                retried when the prerequisite arrives
#   JobError / any other exception            -> job "error": the files or the code are broken
class JobError(Exception):
    """A genuine processing error (bad file, bad setup) with a message an ops person can act on."""


class NotReady(Exception):
    """A prerequisite is not there yet (e.g. no calibration). Not an error: wait and retry."""


SYNC_TARGET_MS = 5.0     # the two headsets' clocks must be matched at least this well, for 95% of syncs

# The one place report text for "what now" comes from, so it cannot disagree with classify().
ACTIONS = {
    "ok": "OK to record",
    "redo": {"check": "Do the 20-second board check again", "sync": "Do the sync again",
             "pose": "Look at each other's headsets for 5 seconds again"},
    "swap": "Recalibrate this headset before recording",
    "supervisor": "Ask a supervisor or technician",
}
WORK_ACTIONS = {"good": "Keep", "warn": "Keep, and look at the notes", "fail": "Tell a supervisor before the card is wiped"}


def stamp_action(rep: dict, kind: str) -> dict:
    """Set rep["action"] from classify(). The only place action text is chosen,
    for the dashboard and the CLI alike. ``kind`` is used when the report has no _meta yet."""
    c = classify({**rep, "_meta": {**rep.get("_meta", {}), "kind": kind}})
    a = ACTIONS[c]
    rep["action"] = a[kind] if isinstance(a, dict) else a
    return rep


def _earlier_pass(path_dir: Path, rid: str) -> dict | None:
    """The report already on file under this id, if it passed. A session keeps its id when
    it is processed again (Rerun, or the inbox was copied and looks new), so this is what
    a re-run is about to replace."""
    try:
        old = json.loads((path_dir / f"{rid}.json").read_text())
    except (OSError, ValueError):
        return None
    return old if isinstance(old, dict) and old.get("passed") else None


def _file_report(path_dir: Path, rid: str, rep: dict, store: Store, saw_nothing: str | None = None) -> Path:
    """Stamp the action from classify() and save. Every runner saves through here.

    ``saw_nothing``: set by the runner when the clip showed no marker at all, to what was
    missing ("no board was seen ..."). On a first run that is an ordinary failed report.
    On a re-run of a session that passed before it says nothing about the headsets, only
    that this run could not read the clip (it was recorded with the markers in use before
    the move to AprilTag, or a setting changed), so the passing report is kept and the job
    ends as an error that says so."""
    stamp_action(rep, rep["_meta"]["kind"])
    if saw_nothing and _earlier_pass(path_dir, rid) is not None:
        raise JobError(f"{saw_nothing}, but this same recording passed when it was processed before, so the earlier "
                       f"passing report ({rid}) was kept and nothing was changed. The clip most likely shows markers "
                       "this run does not read: the sync page or the board from before the move to AprilTag")
    return store.save_report(path_dir, rid, rep)


def build_check_report(cal: dict, views, size, stats: PairingStats, serial=None) -> dict:
    """The check report from detected views. Pure: no Session or Store, so the
    dashboard and the CLI produce identical reports."""
    th = CheckThresholds()
    rep = quick_check(cal, views, size, th)
    rep["thresholds"] = dict(th.__dict__)
    if serial is not None:
        rep["serial"] = serial
    rep["pairing"] = _pairing(stats)
    return stamp_action(rep, "check")


def _decoded_fraction(codes) -> float:
    """Share of frames with a sync code read. A clip that gave no frames at all is 0, not NaN."""
    return float((codes >= 0).mean()) if len(codes) else 0.0


def build_sync_report(a: str, b: str, ta, ca, tb, cb, coarse: float = 0.0, notes: list | None = None,
                      period_ms: float | None = None, coarse_known: bool = False,
                      no_clock: str = "the sidecars carry no wall-clock time") -> dict:
    """The sync report from decoded sync codes. Pure, shared by the dashboard and the CLI.
    Recordings with no usable codes give a failed report ("redo"), never an exception.

    ``coarse_known``: is ``coarse`` a real measurement of the clock difference
    (wall-clock anchors, or typed by a person)? The code repeats every cycle, so
    an offset can be wrong by a whole cycle, and only a real ``coarse`` can tell:

    - not known, and the two looks at the screen together cover more than one
      cycle: several offsets fit and nothing says which, so the report fails
      (``no_clock`` words the missing clock for whoever reads the reason);
    - known, and the measured offset is more than half a cycle away from it:
      the two looks did not overlap (one worker looked after the other) and
      only a wrong cycle fitted, so the report fails.

    Not known, with looks that do not overlap, cannot be told from a good sync."""
    notes = list(notes or [])
    rep = {"schema": "duet.headset_sync/1", "a": a, "b": b, "coarse_offset_s": coarse,
           "decoded_fraction_a": _decoded_fraction(ca), "decoded_fraction_b": _decoded_fraction(cb),
           "how_to_use": "t_B = t_A + offset_ms / 1000 (host clocks)"}
    kw = {} if period_ms is None else {"period_ms": period_ms}
    try:
        r = estimate_offset(ta, ca, tb, cb, coarse_offset_s=coarse, **kw)
    except ValueError as e:
        # estimate_offset only raises this when the recordings hold no usable sync codes
        # (the screen was never in view). That is a bad capture, not a processing error.
        rep.update(passed=False, measured=False, n_transitions=0, notes=notes,
                   reasons=["the sync screen was not seen clearly in one or both recordings: " + str(e)])
    else:
        rep.update(r.to_dict())
        rep["notes"] = list(rep.get("notes", [])) + notes
        rep["measured"] = True
        cycle = wrap_s(**kw)
        offset_s = r.offset_ms / 1000.0
        if r.n_alignments > 1 and not coarse_known:
            rep["passed"] = False
            rep["reasons"] = [f"the two sync clips together cover more than one cycle of the code ({cycle:.0f} s) and "
                              f"{no_clock}, so this offset could be wrong by a whole cycle ({cycle:.1f} s): "
                              f"{r.n_alignments} offsets fit. Record a short sync: look at the sync screen together "
                              "for 10 s, then stop"]
        elif coarse_known and abs(offset_s - coarse) > cycle / 2:
            # Every offset the codes allow was tried and the nearest is still not near the clocks:
            # the true one was not among them, so the two headsets never saw the same code change.
            rep["passed"] = False
            rep["reasons"] = [f"the sync codes put headset B's clock {offset_s:+.1f} s from headset A's, but the clocks "
                              f"themselves say about {coarse:+.1f} s, more than half a cycle of the code ({cycle / 2:.0f} s) "
                              "away. The two of you did not look at the sync screen at the same moment, or one headset's "
                              f"wall clock is more than {cycle / 2:.0f} s wrong. Look at the sync screen together for 10 s"]
        else:
            if r.n_alignments > 1:
                rep["notes"].append(f"the two clips together cover more than one cycle of the code ({cycle:.0f} s); the "
                                    f"wall-clock times chose between {r.n_alignments} possible offsets {cycle:.1f} s apart")
            rep["passed"] = r.n_transitions >= 30 and r.span_s >= 5
            rep["reasons"] = [] if rep["passed"] else ["too few clean code changes; look at the sync screen together for 10 s"]
        # The workers cannot fix a camera frame rate by looking again, so this never fails the sync.
        # It says on the record how far this offset can be trusted, and tells the supervisor why.
        rep["target_ms"] = SYNC_TARGET_MS
        rep["within_target"] = bool(rep["passed"] and r.expected_error_ms <= SYNC_TARGET_MS)
        if rep["passed"] and not rep["within_target"]:
            rep["notes"].append(f"this offset can be up to about {r.expected_error_ms:.0f} ms off (the goal is "
                                f"{SYNC_TARGET_MS:.0f} ms): cameras at {r.fps_a:.4g} and {r.fps_b:.4g} fps keep step with the "
                                "phone screen. Record sync clips at 29 or 59 fps instead of 30 or 60 to fix it")
    return stamp_action(rep, "sync")


def build_pose_report(views: list[dict], size_mm: float, owners: dict | None = None) -> dict:
    """The pair pose report from located headband tags (see ``tags.pose_report``).
    Pure, shared by the dashboard and the CLI. A partner's tag that was never in
    view gives a failed report ("redo"), never an exception."""
    return stamp_action(pose_report(views, size_mm, PoseThresholds(), owners), "pose")


def _frame_count(path: str) -> int:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return n


def _stereo_kwargs(f: dict) -> dict:
    if "SBS" in f:
        return dict(sbs=f["SBS"], timestamps=f.get("SBS_ts"))
    return dict(left=f["L"], right=f["R"], left_timestamps=f.get("L_ts"), right_timestamps=f.get("R_ts"))


def _pairing(stats: PairingStats) -> dict:
    return stats.to_dict()


def _no_board(views) -> str | None:
    """For ``_file_report``: what to say when the board was in no stereo view at all."""
    return None if views else "no board was seen in this clip"


def _meta(session: Session, **extra) -> dict:
    return {"kind": session.kind, "session_key": session.key, "tag": session.tag,
            "recorded_utc": session.recorded_utc, "time_source": session.time_source,
            "files": session.files, "fingerprint": session.fingerprint,
            "processed_utc": iso(utcnow()), "arrived": session.arrived, "warnings": session.warnings, **extra}


def run_calibration(session: Session, store: Store, settings: dict, progress) -> Path:
    serial = session.serials[0]
    f = session.files[serial]
    rid = report_id("calib", session.recorded_utc, session.tag)
    earlier = _earlier_pass(store.headset_dir(serial), rid)
    if earlier and earlier.get("board"):
        # A re-run of a recording that passed: the board in its report is the board in the clip,
        # whatever "Board spec file" says today (the site may have moved to a new board since).
        spec = BoardSpec.from_dict(earlier["board"])
    else:
        spec = None
    in_use = BoardSpec.load(settings["board_json"]) if settings.get("board_json") else BoardSpec()
    layout = lambda b: (b.dictionary, b.squares_x, b.squares_y)
    # The measured square in Setup is the board in use today. It corrects a re-run on that same
    # board, but says nothing about an older one, which keeps the size it was measured at.
    same_board = spec is None or layout(spec) == layout(in_use)
    spec = spec or in_use
    if settings.get("measured_square_mm") and same_board:
        spec = spec.with_measured_square(float(settings["measured_square_mm"]))
    step = int(settings.get("step") or 3)
    total = max(_frame_count(f.get("L") or f["SBS"]) // step, 1)
    stats = PairingStats()
    frames = iter_stereo(**_stereo_kwargs(f), step=step, stats=stats)
    views, size, ml, mr = collect_views(frames, BoardDetector(spec),
                                        progress=lambda k, n: progress(f"finding the board: frame {k + 1} of ~{total}, "
                                                                       f"{n} usable views", (k + 1) / total * 0.8))
    progress("solving the lens and stereo model", 0.85)
    th = Thresholds()
    if settings.get("expected_baseline_mm"):
        th.baseline_mm = (float(settings["expected_baseline_mm"]), float(settings.get("baseline_tol_mm") or 2.0))
    res = calibrate_stereo(views, size, ml, mr, spec, model=settings.get("model") or "rational",
                           thresholds=th, serial=serial)
    data = res.data
    data.setdefault("passed", res.passed)
    data.setdefault("reasons", res.reasons)
    data["pairing"] = _pairing(stats)
    data["_meta"] = _meta(session, measured_square_mm=(settings.get("measured_square_mm") if same_board
                                                       else earlier["_meta"].get("measured_square_mm")))
    return _file_report(store.headset_dir(serial), rid, data, store, saw_nothing=_no_board(views))


def run_check(session: Session, store: Store, settings: dict, progress) -> Path:
    serial = session.serials[0]
    cal_report = store.latest_passing_calibration(serial, before_utc=session.recorded_utc)
    if cal_report is None:
        raise NotReady(f"{serial} has no passing calibration from before this check yet. "
                       "It runs by itself once the calibration is processed.")
    cal_id = cal_report["_meta"]["id"]
    cal = load_calibration(store.report_path(serial, cal_id))
    spec = BoardSpec.from_dict(cal["board"])
    f = session.files[serial]
    step = int(settings.get("step") or 3)
    total = max(_frame_count(f.get("L") or f["SBS"]) // step, 1)
    stats = PairingStats()
    views, size, _, _ = collect_views(iter_stereo(**_stereo_kwargs(f), step=step, stats=stats), BoardDetector(spec),
                                      progress=lambda k, n: progress(f"finding the board: frame {k + 1} of ~{total}, "
                                                                     f"{n} usable views", (k + 1) / total * 0.9))
    progress("comparing against the saved calibration", 0.95)
    rep = build_check_report(cal, views, size, stats, serial=serial)
    rep["_meta"] = _meta(session, calibration_id=cal_id)
    return _file_report(store.headset_dir(serial), report_id("check", session.recorded_utc, session.tag), rep, store,
                        saw_nothing=_no_board(views))


def _codes(f: dict, progress, label: str, frac0: float):
    video = f.get("L") or f["SBS"]
    ts = f.get("L_ts") if "L" in f else f.get("SBS_ts")
    sbs = "L" not in f
    total = max(_frame_count(video), 1)

    def frames():
        for k, (i, t, img) in enumerate(iter_frames(video, ts)):
            if k % 30 == 0:
                progress(f"reading sync codes from {label}: frame {k + 1} of ~{total}", frac0 + 0.45 * k / total)
            yield i, t, (img[:, : img.shape[1] // 2] if sbs else img)

    return read_codes(frames()), ts


def run_sync(session: Session, store: Store, settings: dict, progress) -> Path:
    a, b = session.serials
    (ta, ca), tsa = _codes(session.files[a], progress, a, 0.0)
    (tb, cb), tsb = _codes(session.files[b], progress, b, 0.45)
    notes = []
    # Device clocks are usually boot-relative, so turn the wall-clock anchors
    # into a rough host-clock offset; the sync code only resolves half its wrap (+/-15 s).
    coarse = 0.0
    anc_a = read_sidecar_anchor(Path(tsa)) if tsa else None
    anc_b = read_sidecar_anchor(Path(tsb)) if tsb else None
    if anc_a and anc_b:
        coarse = ((anc_b[1] - anc_b[0]) - (anc_a[1] - anc_a[0])) / 1e9
    else:
        notes.append("no wall-clock anchors in the sidecars: this offset is only right if the two of you looked at the "
                     "sync screen at the same time, both looks together inside one cycle of the code "
                     f"({wrap_s():.0f} s)")
    progress("matching code changes between the two headsets", 0.95)
    rep = build_sync_report(a, b, ta, ca, tb, cb, coarse=coarse, notes=notes, coarse_known=bool(anc_a and anc_b))
    rep["_meta"] = _meta(session, host_minus_wall_s={a: boot_offset_s(anc_a), b: boot_offset_s(anc_b)})
    blind = not (ca >= 0).any() and not (cb >= 0).any()
    return _file_report(store.pair_dir(a, b), report_id("sync", session.recorded_utc, session.tag), rep, store,
                        saw_nothing="no sync code was read in either clip" if blind else None)


POSE_MAX_STEP = 3   # a pose clip is 5 s long: thinned more than this, too few frames are left for the check


def run_pose(session: Session, store: Store, settings: dict, progress) -> Path:
    """Where is each worker's head, seen from the partner's headset? Each headset's
    clip is searched for the partner's headband tag, using that headset's calibration."""
    a, b = session.serials
    size_mm = float(settings["headband_tag_mm"])
    rid = report_id("pose", session.recorded_utc, session.tag)
    cals, too_early = {}, []
    for s in (a, b):
        cal_report = store.latest_passing_calibration(s, before_utc=session.recorded_utc)
        if cal_report is not None:
            cals[s] = (cal_report["_meta"]["id"], load_calibration(store.report_path(s, cal_report["_meta"]["id"])))
        elif store.latest_passing_calibration(s) is None:
            raise NotReady(f"{s} has no passing calibration from before this pose check yet. "
                           "It runs by itself once the calibration is processed.")
        else:
            too_early.append(s)
    if too_early:
        # Calibrated, but only after this clip was recorded: no calibration will ever be "from before" it,
        # so waiting would last for ever. Nothing can be measured, which is a redo: the workers do it again.
        rep = build_pose_report([], size_mm)
        rep["reasons"] = [f"this pose clip was recorded before {s} was calibrated, so it cannot be scored. "
                          "Look at each other's headsets for 5 seconds again" for s in too_early]
        rep.update(a=a, b=b)
        rep["_meta"] = _meta(session, calibration_ids={s: c[0] for s, c in cals.items()})
        return _file_report(store.pair_dir(a, b), rid, rep, store)
    tag_ids = store.tag_ids([a, b])
    without = [s for s in (a, b) if s not in tag_ids]
    if without:
        was_cleared = set(store.settings().get("headband_tags_cleared", []))
        cleared = [s for s in without if s.upper() in was_cleared]
        if cleared:   # no id on purpose, which is not the same as no id being free
            raise ValueError(f"{' and '.join(cleared)} has no headband tag id: it was cleared on the Setup page. "
                             "Type the id of the tag it wears there, then press Rerun.")
        raise ValueError(NO_FREE_ID + ", then press Rerun.")
    # "Use every Nth frame" is sized for the 2-minute calibration clip, so it is capped here.
    step = min(int(settings.get("step") or 3), POSE_MAX_STEP)
    views = []
    for k, (me, other) in enumerate(((a, b), (b, a))):
        f = session.files[me]
        total = max(_frame_count(f.get("L") or f["SBS"]) // step, 1)
        stats = PairingStats()
        m = measure_tags(iter_stereo(**_stereo_kwargs(f), step=step, stats=stats), cals[me][1], size_mm / 1000.0,
                         partner=tag_ids[other],
                         progress=lambda j, n, me=me, other=other, k=k, total=total: progress(
                             f"{me} looking for {other}'s tag: frame {j + 1} of ~{total}, seen in {n}",
                             (k + min((j + 1) / total, 1.0)) * 0.48))
        views.append({"serial": me, "sees": other, "expected_tag": tag_ids[other], "measure": m, "pairing": _pairing(stats)})
    progress("scoring the pose check", 0.97)
    rep = build_pose_report(views, size_mm, owners={i: s for s, i in tag_ids.items()})
    rep.update(a=a, b=b)
    rep["_meta"] = _meta(session, calibration_ids={s: cals[s][0] for s in (a, b)}, tag_ids={s: tag_ids[s] for s in (a, b)})
    return _file_report(store.pair_dir(a, b), rid, rep, store)


def run_work(session: Session, store: Store, settings: dict, progress) -> Path:
    """One recorded part of a shift: is it readable, complete, lit, worn and timed?"""
    serial = session.serials[0]
    rep = check_footage(session.files[serial], hand_model=store.root / "models" / "palm_detection.onnx", progress=progress)
    if session.clock:
        rep["reasons"].insert(0, f"{session.clock.split('. ')[0]}, so this footage cannot be matched to the partner's")
        rep.update(passed=False, verdict="fail")
    elif session.time_source != "sidecar":
        rep["notes"].insert(0, "the headset gave no recording time, so this footage cannot be matched to the partner's")
        rep["verdict"] = "warn" if rep["passed"] else "fail"
    rep["serial"], rep["action"] = serial, WORK_ACTIONS[rep["verdict"]]
    f = session.files[serial]
    ts = f.get("L_ts") or f.get("SBS_ts")
    # Which boot of the headset this is: a sync only holds for footage from the same one.
    rep["_meta"] = _meta(session, clock=session.clock, host_minus_wall_s=boot_offset_s(read_sidecar_anchor(Path(ts))) if ts else None)
    # Not through _file_report: what to do with footage has its own words, and a redo is not possible.
    return store.save_report(store.footage_dir(serial), report_id("work", session.recorded_utc, session.tag), rep)


RUNNERS = {"calib": run_calibration, "check": run_check, "sync": run_sync, "pose": run_pose, "work": run_work}


# --------------------------------------------------------------------------
def _steady() -> float:
    """Seconds that nobody can set, and that keep counting while the computer sleeps."""
    return time.clock_gettime(time.CLOCK_BOOTTIME) if hasattr(time, "CLOCK_BOOTTIME") else time.monotonic()


CUT_SHORT_AFTER_S = 600    # work footage that is still not whole this long after its last change was cut short
SIDECAR_WAIT_S = 60        # how long a video waits for its timestamp file before it is scored without


class Processor:
    """Job queue + worker + inbox watcher. All state is visible via ``snapshot``."""

    def __init__(self, store: Store, inbox: Path, scan_every_s: float = 5.0, workers: int | None = None):
        self.store, self.inbox, self.scan_every_s = store, Path(inbox), scan_every_s
        self.workers = workers or max(1, min(4, (os.cpu_count() or 2) - 1))
        self.q: queue.Queue[str] = queue.Queue()
        self.footage_q: queue.Queue[str] = queue.Queue()
        self.last_scan: float | None = None    # when the inbox was last looked through (health)
        self.scan_error: str | None = None
        self._first_seen: dict[str, tuple[str, float]] = {}   # key -> (fingerprint, when this version of the files first showed up)
        self.copying: dict[str, str] = {}      # session key -> the video that is not all there yet
        self.unfinished: set[str] = set()      # the same, plus footage given up on and judged as it is
        self._arrivals: dict[str, dict] | None = None   # file name -> {"sig": size and date, "at": when it came}
        self._arrivals_saved: dict | None = None
        self._noted_now: set[str] = set()      # files whose arrival was noted by this process, so on this process's clock
        self._clock_offset: float | None = None
        self._scan_lock = threading.Lock()
        self._finished: dict[str, bool] = {}   # video path + size + time -> is it all there
        self.jobs: dict[str, dict] = {}        # session key -> live job state
        self.sessions: dict[str, Session] = {}
        self._sizes: dict[str, str] = {}       # key -> fingerprint seen on the previous scan
        self._lock = threading.Lock()
        self._stop = threading.Event()

    # scanning -----------------------------------------------------------
    def scan(self) -> list[Session]:
        with self._scan_lock:
            found = scan_inbox(self.inbox, known_pairs(self.store), self._note_arrivals())
            unfinished = {s.key: why for s in found if s.complete and (why := self._unfinished_video(s))}
        # Footage cut by a power loss never gets finished. After a while it is judged as it is.
        given_up = {s.key for s in found if s.kind == "work" and s.arrived and time.time() - s.arrived > CUT_SHORT_AFTER_S}
        with self._lock:
            self.unfinished = set(unfinished)
            self.copying = {k: why for k, why in unfinished.items() if k not in given_up}
            self.sessions = {s.key: s for s in found}
        return found

    def _note_arrivals(self) -> dict[str, float]:
        """When each file reached the inbox, by name. Kept on disk, because nothing else knows: a
        file's own date can be the headset's (copy tools keep it), and the headset's clock is what is in doubt."""
        path = self.store.root / "arrivals.json"
        if self._arrivals is None:
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
                self._arrivals = {k: v for k, v in old.items() if isinstance(v, dict) and "sig" in v and isinstance(v.get("at"), (int, float))}
            except (OSError, ValueError, AttributeError):
                self._arrivals = {}
        # The dock PC's own clock can be set right while this runs. What was noted on the old clock moves with it,
        # or good clips would stay "from the future" for ever.
        now, seen = time.time(), {}
        offset = now - _steady()
        jump = offset - self._clock_offset if self._clock_offset is not None else 0.0
        self._clock_offset = offset
        if abs(jump) > 60:
            for name in self._noted_now & set(self._arrivals):
                self._arrivals[name] = {**self._arrivals[name], "at": self._arrivals[name]["at"] + jump}
        for p in self.inbox.iterdir() if self.inbox.exists() else []:
            try:
                st = p.stat()
            except OSError:
                continue
            sig = [st.st_size, st.st_mtime_ns]
            old = self._arrivals.get(p.name)
            if old and old["sig"] == sig:
                seen[p.name] = old
            else:
                seen[p.name] = {"sig": sig, "at": now}
                self._noted_now.add(p.name)
        self._arrivals = seen
        if seen != self._arrivals_saved:
            try:
                write_json(path, seen)
                self._arrivals_saved = dict(seen)
            except OSError as e:    # a full disk must not stop the screens that say the disk is full; tried again next scan
                log.warning("could not save %s: %s", path.name, e)
        return {k: v["at"] for k, v in seen.items()}

    def arrived_now(self, key: str) -> None:
        """Judge a clip's recording time afresh: a person says this computer's own clock was wrong when it came in."""
        with self._lock:
            s = self.sessions.get(key)
        if s is None or not s.clock:
            return
        with self._scan_lock:
            for cams in s.files.values():
                for f in cams.values():
                    (self._arrivals or {}).pop(Path(f).name, None)

    def _unfinished_video(self, s: Session) -> str | None:
        """Which video of a session is not all there yet, or None. It holds back automatic processing
        only; a person can still press Process. A size that stopped changing is no proof: some
        copy tools reserve the whole file first, and a slow card can stall for a while."""
        for cams in s.files.values():
            for cam, f in cams.items():
                if cam not in ("L", "R", "SBS"):
                    continue
                try:
                    st = os.stat(f)
                except OSError:
                    continue
                key = f"{f}|{st.st_size}|{st.st_mtime_ns}"
                if not self._finished.get(key):         # a "no" is asked again: the file may be filled in without its size changing
                    if len(self._finished) > 100_000:
                        self._finished.clear()
                    self._finished[key] = video_finished(f)
                if not self._finished[key]:
                    return f"{Path(f).name} is still being copied, or was cut short"
        return None

    def _calibration_first(self, s: Session) -> str | None:
        """The headset whose newer calibration is still on its way through, or None. Clips docked
        together run side by side, and a check scored before its calibration is filed would be
        held against the old one: a good, freshly calibrated headset would read "cameras moved"."""
        if s.kind not in ("check", "pose"):
            return None
        settings, ledger = self.store.settings(), self.store.ledger()
        with self._lock:
            calibs = [c for c in self.sessions.values() if c.kind == "calib" and c.serials[0] in s.serials and c.recorded_utc <= s.recorded_utc]
        for c in calibs:
            state = self.state_of(c, ledger)
            uploading = state == "incomplete" and c.arrived and time.time() - c.arrived < CUT_SHORT_AFTER_S
            if state in ("queued", "running") or uploading or (state == "new" and settings.get("auto_process")):
                return c.serials[0]
        return None

    def state_of(self, s: Session, ledger: dict) -> str:
        job = self.jobs.get(s.key)
        if job and (job["state"] in ("queued", "running")
                    or (job["state"] == "waiting" and job.get("fingerprint") == s.fingerprint)):
            return job["state"]
        e = ledger.get(s.key)
        # A video judged while half copied can be completed without its size or date changing, so look again.
        filled_in = e and e.get("unfinished") and s.key not in self.unfinished
        if e and e.get("fingerprint") == s.fingerprint and not filled_in:
            return e.get("state", "done")
        if s.clock and s.kind != "work":
            return "clock"
        return "incomplete" if not s.complete or s.key in self.copying else "new"

    def _auto_tick(self) -> None:
        found = self.scan()
        ledger = self.store.ledger()
        if not self.store.settings().get("auto_process"):
            for s in found:     # started by a person, then held back for a calibration: that start still counts
                if self.state_of(s, ledger) == "waiting" and self._can_run_now(s):
                    self.enqueue(s.key)
            return
        for s in found:
            # Only queue once the upload has stopped changing for one scan.
            stable = self._sizes.get(s.key) == s.fingerprint
            self._sizes[s.key] = s.fingerprint
            seen = self._first_seen.get(s.key)
            if seen is None or seen[0] != s.fingerprint:
                seen = self._first_seen[s.key] = (s.fingerprint, time.monotonic())
            state = self.state_of(s, ledger)
            # A timestamp file often lands after its video. Without it the clip is scored on worse
            # information and filed under the file date, so give it a while to arrive.
            hold = s.time_source != "sidecar" and time.monotonic() - seen[1] < SIDECAR_WAIT_S
            if stable and not hold and state == "new":
                self.enqueue(s.key)
            elif state == "waiting" and self._can_run_now(s):
                self.enqueue(s.key)

    def _can_run_now(self, s: Session) -> bool:
        """Has the calibration a waiting check needs been filed since? Normally the calibration itself
        starts it again, but with several workers it can finish in the moment before the check starts waiting."""
        return s.complete and not self._calibration_first(s) and all(self.store.latest_passing_calibration(x, before_utc=s.recorded_utc) for x in s.serials)

    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                self._auto_tick()
                self.last_scan, self.scan_error = time.time(), None
            except Exception as e:  # never let the watcher die
                self.scan_error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            self._stop.wait(self.scan_every_s)

    # jobs ---------------------------------------------------------------
    def enqueue(self, key: str) -> dict:
        with self._lock:
            s = self.sessions.get(key)
            if s is None:
                raise KeyError("no such session in the inbox")
            if not s.complete:
                raise ValueError("; ".join(s.problems))
            j = self.jobs.get(key)
            if j and j["state"] in ("queued", "running"):
                return j
            j = {"key": key, "kind": s.kind, "serials": s.serials, "state": "queued", "message": "waiting",
                 "fingerprint": s.fingerprint, "fraction": 0.0, "queued_utc": iso(utcnow())}
            self.jobs[key] = j
        (self.footage_q if s.kind == "work" else self.q).put(key)
        return j

    def _work(self, q: queue.Queue) -> None:
        while not self._stop.is_set():
            try:
                key = q.get(timeout=0.5)
            except queue.Empty:
                continue
            self._run_safely(key)

    def _run_safely(self, key: str) -> None:
        """The one place jobs are executed by the worker: nothing a job does may
        kill the worker thread (that would leave every later job queued forever)."""
        try:
            self._run(key)
        except Exception as e:  # never let the worker die
            traceback.print_exc()
            j = self.jobs.get(key)
            if j is not None:
                j.update(state="error", message=f"{type(e).__name__}: {e}")

    def _run(self, key: str) -> None:
        with self._lock:
            s = self.sessions.get(key)
            j = self.jobs[key]
        if s is None:
            j.update(state="error", message="the files left the inbox before processing")
            return
        j.update(state="running", message="starting", started_utc=iso(utcnow()))

        def progress(msg, frac):
            j.update(message=msg, fraction=max(0.0, min(1.0, float(frac))))

        unfinished = key in self.unfinished
        try:
            newer = self._calibration_first(s)
            if newer:
                raise NotReady(f"waiting for the new calibration of {newer}, which is still being processed")
            path = RUNNERS[s.kind](s, self.store, self.store.settings(), progress)
            rep = json.loads(path.read_text())
            state = "done"
            j.update(state=state, message=("PASS" if rep.get("passed") else "FAIL"), fraction=1.0,
                     passed=bool(rep.get("passed")), fix=classify(rep), report=str(path.relative_to(self.store.root)))
            self.store.mark(key, fingerprint=s.fingerprint, state=state, passed=bool(rep.get("passed")), fix=j["fix"],
                            report=j["report"], processed_utc=iso(utcnow()), error=None, unfinished=unfinished)
        except NotReady as e:
            # Not an outcome: leave the ledger alone so a restart or a new calibration retries it.
            j.update(state="waiting", message=str(e), fraction=0.0)
        except JobError as e:
            j.update(state="error", message=str(e))
            self.store.mark(key, fingerprint=s.fingerprint, state="error", error=str(e), processed_utc=iso(utcnow()), unfinished=unfinished)
        except Exception as e:
            traceback.print_exc()
            msg = f"{type(e).__name__}: {e}"
            j.update(state="error", message=msg)
            self.store.mark(key, fingerprint=s.fingerprint, state="error", error=msg, processed_utc=iso(utcnow()), unfinished=unfinished)
        j["finished_utc"] = iso(utcnow())
        if s.kind == "calib":       # passed or not: a check held back for it now runs against what is on file
            self._retry_waiting(s.serials)

    def _retry_waiting(self, serials: list[str]) -> None:
        """A calibration is done: queue the checks and pose checks that were waiting for one."""
        with self._lock:
            keys = [k for k, w in self.jobs.items() if w["state"] == "waiting" and set(w["serials"]) & set(serials)]
        for k in keys:
            try:
                self.enqueue(k)
            except (KeyError, ValueError) as e:
                # Its files left the inbox or are incomplete again: that job is
                # over, but it must not abort the job that just finished.
                with self._lock:
                    j = self.jobs.get(k)
                    if j is not None:
                        j.update(state="error", message=f"could not retry after calibration: {e}")

    def run_now(self, key: str) -> dict:
        """Process synchronously (used by tests and the CLI)."""
        self.scan()
        self.enqueue(key)
        for q in (self.q, self.footage_q):
            while True:  # also runs any waiting checks this one unblocks
                try:
                    k = q.get_nowait()
                except queue.Empty:
                    break
                self._run_safely(k)
        return self.jobs[key]

    def start(self) -> None:
        """Start the workers and the watcher. The watcher always rescans (so the
        inbox view stays fresh); the auto_process setting decides whether it
        also queues new sessions."""
        self.scan()
        for k in range(self.workers):
            threading.Thread(target=self._work, args=(self.q,), daemon=True, name=f"duet-worker-{k + 1}").start()
        threading.Thread(target=self._work, args=(self.footage_q,), daemon=True, name="duet-footage").start()
        threading.Thread(target=self._watch, daemon=True, name="duet-watch").start()

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self) -> list[dict]:
        ledger = self.store.ledger()
        out = []
        with self._lock:
            sessions = list(self.sessions.values())
        for s in sessions:
            d = s.to_dict()
            d["state"] = self.state_of(s, ledger)
            if d["state"] == "incomplete" and s.key in self.copying:
                d["problems"] = d["problems"] + [self.copying[s.key]]
            led = ledger.get(s.key) if ledger.get(s.key, {}).get("fingerprint") == s.fingerprint else None
            job = self.jobs.get(s.key)
            d["job"] = job
            d["result"] = led
            out.append(d)
        out.sort(key=lambda d: d["recorded_utc"], reverse=True)
        return out


def wait_idle(p: Processor, timeout_s: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if p.q.empty() and p.footage_q.empty() and not any(j["state"] in ("queued", "running") for j in p.jobs.values()):
            return
        time.sleep(0.5)
