"""Local web dashboard: ``duetcal serve``.

Standard library only (no web framework), so it runs on any dock PC that
can run the engine. Binds to localhost unless told otherwise.

API (all JSON)
  GET  /api/state                         fleet, inbox sessions, live jobs, pairs, settings
  GET  /api/headsets/<serial>             reports, windows, status
  GET  /api/headsets/<serial>/certificate buyer-facing certificate
  GET  /api/reports/<serial>/<id>         one raw report (download)
  POST /api/run        {"key": ...}       process an inbox session now
  POST /api/settings   {...}              change settings
  GET  /api/assets/board.pdf | sync.html | tags.pdf   printable board, phone sync page, headband tags
  GET  /api/footage                       work footage: each part, and usable hours per pair and day
  GET  /api/footage/<serial>/<id>         one raw footage report (download)
  GET  /kiosk[?serials=A,B][&lang=ne|bn]  full-screen worker view for a dock station
  GET  /sync                              the phone sync page, opened directly

Every screen on the network can look; only the dock PC itself can change settings or start work.
"""
from __future__ import annotations

import json
import logging
import math
import mimetypes
import os
import re
import urllib.parse
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .fleet import (PAIR_KINDS, SESSION_STATES, UNREADABLE, Store, certificate, classify, headset_status, iso, known_pairs, parse_iso, to_jsonable,
                    utcnow, windows, worker_state)
from .jobs import Processor
from .footage import pair_days
from .site import backup_list, health, is_backed_up, lock
from .tagplan import DEFAULT_TAG_MM, NO_FREE_ID

WEB = Path(__file__).parent / "web"
log = logging.getLogger(__name__)
STALL_AFTER_S = 600   # an incomplete upload untouched this long is stalled, not "checking"


class App:
    def __init__(self, data: str | Path, inbox: str | Path | None = None):
        self.store = Store(data)
        self.inbox = Path(inbox) if inbox else self.store.root / "inbox"
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.proc = Processor(self.store, self.inbox)

    # views ---------------------------------------------------------------
    def pending_for(self, serial: str, sessions: list[dict], last_report: str, settings: dict,
                    pairs: list[dict] | tuple = ()) -> list[dict]:
        """This headset's unprocessed uploads: the one definition of "pending"
        shared by the dashboard, the detail page and the kiosk.

        An upload that could not be processed ("error") stays until a LATER
        report of the same kind shows it was done again. For a calibration or a
        check that is the headset's own newest report (``last_report``). For a
        sync or a pose check it is the newest sync, or pose, report in that
        pair's folder (``pairs`` is ``Store.pairs()``): a board check recorded
        after a pose clip does not redo the pose check, so it must not hide it.

        An incomplete session (one clip still missing) is judged on two things:
          - touched within STALL_AFTER_S: still uploading, so it stays "incomplete" (busy);
          - untouched longer and NEWER than that last report: "stalled"
            (a problem to surface, never a spinner);
          - untouched longer and OLDER than that last report: superseded, skipped,
            exactly like a superseded error."""
        now = utcnow().timestamp()
        last_filed = max((r["_meta"].get("arrived") or parse_iso(r["_meta"]["processed_utc"]).timestamp()
                          for r in self.store.reports(serial) if r["_meta"].get("processed_utc")), default=0.0)
        out = []
        for s in sessions:
            if serial not in s["serials"] or s["state"] == "done" or s.get("kind") == "work":
                continue                                    # hours of footage must not hold up "can I record?"
            if s["state"] == "clock":
                # Its recording time is wrong, so "newer" is judged by when things reached the dock.
                # Its partner in a sync is not to blame and keeps its own screen.
                if serial in s["clock_serials"] and last_filed <= (s["arrived"] or now):
                    out.append(s)
                continue
            if s["state"] == "new" and not settings.get("auto_process"):
                continue                                    # "new" only moves when auto is on
            stalled = s["state"] == "incomplete" and now - _last_touch(s, now) > STALL_AFTER_S
            if s["state"] == "error" or stalled:
                redone = _last_pair_report(pairs, serial, s) if s.get("kind") in PAIR_KINDS else last_report
                if s["recorded_utc"] < redone:
                    continue                                # superseded by a later report of its kind
            if stalled:
                s = {**s, "state": "stalled"}
            out.append(s)
        return out

    def headset_summary(self, serial: str, sessions: list[dict] | None = None, pairs: list[dict] | None = None) -> dict:
        reps = self.store.reports(serial)
        settings = self.store.settings()
        st = headset_status(reps, settings["check_due_hours"])
        sessions = self.proc.snapshot() if sessions is None else sessions
        pairs = self.store.pairs() if pairs is None else pairs
        last_report = _last_report(reps)
        pending = self.pending_for(serial, sessions, last_report, settings, pairs)
        # A failed sync (or pose check) only matters while it is the latest one and still recent.
        def latest(kind):
            best = None
            for p in pairs:
                if serial in (p["a"], p["b"]) and p[kind]:
                    cand = p[kind][-1]
                    age_h = (utcnow() - parse_iso(cand["_meta"]["recorded_utc"])).total_seconds() / 3600
                    if age_h <= settings["check_due_hours"] and (best is None or
                            cand["_meta"]["recorded_utc"] > best["_meta"]["recorded_utc"]):
                        best = cand
            return best
        last_sync, last_pose = latest("syncs"), latest("poses")
        ws = windows(reps)
        cal = next((r for r in reversed(reps) if r["_meta"]["kind"] == "calib" and r.get("passed")), None)
        checks = [r for r in reps if r["_meta"]["kind"] == "check"]
        hours = {}
        for w in ws:
            hours[w["status"]] = hours.get(w["status"], 0) + (parse_iso(w["end"]) - parse_iso(w["start"])).total_seconds() / 3600
        return {
            "serial": serial, "status": st,
            "worker": worker_state(st, pending, last_sync, settings.get("supervisor_name") or "", last_pose),
            "baseline_mm": ((cal or {}).get("stereo") or {}).get("baseline_mm"),
            "last_check": _slim(checks[-1]) if checks else None,
            "n_checks": len(checks), "hours": hours,
        }

    def known_serials(self, sessions: list[dict] | None = None) -> set[str]:
        """Every headset the dashboard has heard of: reports on file, or clips in the inbox."""
        serials = set(self.store.serials())
        for s in self.proc.snapshot() if sessions is None else sessions:
            serials.update(s["serials"])
        return serials

    def footage(self) -> dict:
        foot = self.store.footage()
        pairs = {p["a"] + "__" + p["b"]: p for p in self.store.pairs()}
        saved = backup_list(self.store.root)
        good = {s: [r for r in rs if r["_meta"].get("kind") == "work"] for s, rs in foot.items()}
        parts = []
        for serial, reps in good.items():
            for r in reps:
                files = [Path(f) for f in (r["_meta"].get("files") or {}).get(serial, {}).values()]
                parts.append({"serial": serial, "id": r["_meta"]["id"], "tag": r["_meta"].get("tag"), "recorded_utc": r["_meta"]["recorded_utc"],
                              "time_source": r["_meta"].get("time_source"), "verdict": r.get("verdict"), "reasons": r.get("reasons", []),
                              "notes": r.get("notes", []), "duration_s": r.get("duration_s", 0), "usable_s": r.get("usable_s", 0),
                              "hands": r.get("hands"), "backed_up": bool(files) and all(is_backed_up(saved.get(f.name), f) for f in files)})
        parts.sort(key=lambda r: (r["recorded_utc"], r["serial"]), reverse=True)
        known = known_pairs(self.store)
        return {"days": pair_days(good, known, self.store.reports, lambda a, b: (pairs.get(f"{a}__{b}") or {"syncs": []})["syncs"]),
                "parts": parts, "unreadable": [r[UNREADABLE] for rs in foot.values() for r in rs if r["_meta"].get("kind") == UNREADABLE]}

    def state(self) -> dict:
        sessions = self.proc.snapshot()
        pairs = self.store.pairs()
        serials = self.known_serials(sessions)
        tag_problem, ids = None, None
        try:
            ids = self.store.tag_ids(serials)   # a headset seen for the first time gets its headband tag id here
        except (ValueError, OSError) as e:      # a broken or read-only settings file must not take the dashboard down
            tag_problem = f"{e}."
        settings = self.store.settings()        # read after tag_ids, so an id handed out just now is in it
        if ids is not None:
            # A headset whose id was cleared on Setup has none on purpose: not a problem to report.
            cleared = set(settings["headband_tags_cleared"])
            without = sorted(s for s in serials if s.upper() not in ids and s.upper() not in cleared)
            if without:
                tag_problem = f"{NO_FREE_ID}. Without a tag id: {', '.join(without)}."
        return {
            "tag_problem": tag_problem,
            "now": iso(utcnow()),
            "health": health(self),
            "inbox": str(self.inbox),
            "settings": settings,
            "session_states": SESSION_STATES,
            "headsets": [self.headset_summary(s, sessions, pairs) for s in sorted(serials)],
            "sessions": sessions,
            "pairs": [{"a": p["a"], "b": p["b"], "syncs": [_slim(s) for s in p["syncs"]],
                       "poses": [_slim(s) for s in p["poses"]], "drift": p["drift"], "unreadable": p["unreadable"]}
                      for p in pairs],
        }

    def headset(self, serial: str) -> dict:
        reps = self.store.reports(serial)
        settings = self.store.settings()
        last_report = _last_report(reps)
        return {
            "serial": serial,
            "status": headset_status(reps, settings["check_due_hours"]),
            "windows": windows(reps),
            "reports": [_slim(r) for r in reps if r["_meta"].get("kind") != UNREADABLE],
            "pending": self.pending_for(serial, self.proc.snapshot(), last_report, settings, self.store.pairs()),
        }


def _last_report(reps: list[dict]) -> str:
    return max((r["_meta"]["recorded_utc"] for r in reps if r["_meta"].get("kind") != UNREADABLE), default="")


def _last_pair_report(pairs, serial: str, s: dict) -> str:
    """When the newest report that redoes pair session ``s`` (a sync or a pose
    check) was recorded, "" if there is none. It is looked for in the session's
    own pair folder. A session that does not name exactly two headsets (the
    partner's clip never came, or the pairs could not be told apart) has no
    folder yet, so any pair this headset is in counts."""
    key = "poses" if s["kind"] == "pose" else "syncs"
    both = set(s["serials"]) if len(s["serials"]) == 2 else None
    return max((r["_meta"].get("recorded_utc", "") for p in pairs
                if serial in (p["a"], p["b"]) and (both is None or {p["a"], p["b"]} == both)
                for r in p[key]), default="")


def _last_touch(s: dict, default: float) -> float:
    """Newest file change among a session's files (epoch s); ``default`` if none can be read."""
    times = []
    for cams in s["files"].values():
        for f in cams.values():
            try:
                times.append(os.stat(f).st_mtime)
            except OSError:
                pass
    return max(times, default=default)


def _slim(r: dict) -> dict:
    """A report without the bulky per-frame arrays, for the UI."""
    drop = {"frames", "rectification"}
    out = {k: v for k, v in r.items() if k not in drop}
    out["fix"] = classify(r)
    if "stereo" in out:
        out["stereo"] = {k: v for k, v in out["stereo"].items() if k != "frames_used"}
    return out


def _finite(o):
    """A copy of ``o`` in which NaN and infinity are None."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if o is None or isinstance(o, (str, int)):
        return o
    return _finite(to_jsonable(o))


def dumps_strict(data) -> str:
    """JSON every browser can parse. Python would write NaN and infinity as the
    bare words NaN and Infinity, which JSON.parse refuses, so one such number in
    one old report file would stop every screen. They are sent as null instead."""
    try:
        return json.dumps(data, default=to_jsonable, allow_nan=False)
    except ValueError:      # rare: pay for the copy only when a non-finite number is really there
        return json.dumps(_finite(data), allow_nan=False)


SERIAL = r"([A-Za-z0-9][A-Za-z0-9-]*)"
ROUTES = [
    ("GET", re.compile(r"^/api/state$"), "get_state"),
    ("GET", re.compile(rf"^/api/headsets/{SERIAL}$"), "get_headset"),
    ("GET", re.compile(rf"^/api/headsets/{SERIAL}/certificate$"), "get_certificate"),
    ("GET", re.compile(rf"^/api/reports/{SERIAL}/([A-Za-z0-9_-]+)$"), "get_report"),
    ("GET", re.compile(r"^/api/assets/(board\.pdf|sync\.html|tags\.pdf)$"), "get_asset"),
    ("POST", re.compile(r"^/api/run$"), "post_run"),
    ("GET", re.compile(r"^/api/footage$"), "get_footage"),
    ("GET", re.compile(r"^/api/footage/([A-Za-z0-9-]+)/([A-Za-z0-9._-]+)$"), "get_footage_report"),
    ("GET", re.compile(r"^/sync/?$"), "get_sync_page"),
    ("POST", re.compile(r"^/api/settings$"), "post_settings"),
]


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        server_version = "duetcal"

        def log_message(self, fmt, *args):  # quiet: the UI polls every 2 s
            pass

        # plumbing ------------------------------------------------------
        def _send(self, code, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code=200, extra=None):
            self._send(code, dumps_strict(data).encode(), "application/json", extra)

        def _error(self, code, msg):
            self._json({"error": msg}, code)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _dispatch(self, method):
            path = urllib.parse.urlparse(self.path).path
            for m, rx, name in ROUTES:
                if m == method and (g := rx.match(path)):
                    try:
                        return getattr(self, name)(*g.groups())
                    except (KeyError, FileNotFoundError) as e:
                        return self._error(404, str(e).strip("'"))
                    except ValueError as e:
                        return self._error(400, str(e))
                    except Exception as e:   # a bug must show up as an error, not a dropped connection
                        log.exception("%s %s failed", method, path)
                        return self._error(500, f"internal error: {type(e).__name__}: {e}")
            if method == "GET":
                return self.static(path)
            self._error(404, "not found")

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            # Same-origin only: a page on another site must not trigger jobs.
            origin = self.headers.get("Origin")
            if origin and urllib.parse.urlparse(origin).netloc != self.headers.get("Host"):
                return self._error(403, "cross-origin request refused")
            # The dock PC's own browser comes from localhost, or from the very address it is talking to.
            if self.client_address[0] not in ("127.0.0.1", "::1", "::ffff:127.0.0.1", self.connection.getsockname()[0]):
                return self._error(403, "settings and processing can only be changed on the dock PC itself")
            self._dispatch("POST")

        # routes ----------------------------------------------------------
        def get_state(self):
            self._json(app.state())

        def get_footage(self):
            self._json(app.footage())

        def get_footage_report(self, serial, rid):
            serial = serial.upper()
            p = app.store.footage_dir(serial) / f"{rid}.json"
            if not p.is_file():
                raise FileNotFoundError("no such report")
            self._send(200, p.read_bytes(), "application/json",
                       {"Content-Disposition": f'attachment; filename="{serial}_{rid}.json"'})

        def get_sync_page(self):
            from .sync import write_sync_page
            with tempfile.TemporaryDirectory() as tmp:
                self._send(200, write_sync_page(Path(tmp) / "s.html").read_bytes(), "text/html; charset=utf-8")

        def get_headset(self, serial):
            self._json(app.headset(serial.upper()))

        def get_certificate(self, serial):
            serial = serial.upper()
            cert = certificate(serial, app.store.reports(serial))
            self._json(cert, extra={"Content-Disposition": f'attachment; filename="{serial}_certificate.json"'})

        def get_report(self, serial, rid):
            p = app.store.report_path(serial.upper(), rid)
            if not p.exists():
                raise FileNotFoundError("no such report")
            self._send(200, p.read_bytes(), "application/json",
                       {"Content-Disposition": f'attachment; filename="{serial.upper()}_{rid}.json"'})

        def get_asset(self, name):
            from .board import BoardSpec, write_printable
            from .sync import write_sync_page
            out = app.store.root / "assets"
            out.mkdir(exist_ok=True)
            if name == "board.pdf":
                s = app.store.settings()
                spec = BoardSpec.load(s["board_json"]) if s.get("board_json") else BoardSpec()
                p = write_printable(spec, out / "duet_board.pdf", page="A3")
                self._send(200, Path(p).read_bytes(), "application/pdf",
                           {"Content-Disposition": 'attachment; filename="duet_board.pdf"'})
            elif name == "tags.pdf":
                from .tags import write_tag_sheet
                tags = app.store.tag_ids(app.known_serials())
                if not tags:
                    raise ValueError("no headsets yet: dock a headset (or add it to the tag list) before printing tags")
                with tempfile.TemporaryDirectory() as tmp:   # each download writes its own file
                    data = Path(write_tag_sheet(tags, Path(tmp) / "duet_tags.pdf", size_mm=DEFAULT_TAG_MM,
                                                page="A4")).read_bytes()
                self._send(200, data, "application/pdf", {"Content-Disposition": 'attachment; filename="duet_tags.pdf"'})
            else:
                p = write_sync_page(out / "duet_sync.html")
                self._send(200, Path(p).read_bytes(), "text/html; charset=utf-8",
                           {"Content-Disposition": 'attachment; filename="duet_sync.html"'})

        def post_run(self):
            key = self._body().get("key")
            app.proc.scan()
            app.proc.arrived_now(key)
            app.proc.scan()
            self._json(app.proc.enqueue(key))

        def post_settings(self):
            body = self._body()
            if not isinstance(body, dict):
                raise ValueError("settings must be a JSON object")
            if body.get("board_json") and not Path(body["board_json"]).exists():
                raise ValueError(f"board file {body['board_json']} does not exist")
            self._json(app.store.update_settings(body))   # schema-validated; ValueError -> 400

        def static(self, path):
            if path in ("", "/"):
                path = "/index.html"
            elif path in ("/kiosk", "/kiosk/"):
                path = "/kiosk.html"
            p = (WEB / path.lstrip("/")).resolve()
            if WEB.resolve() not in p.parents or not p.is_file():
                return self._error(404, "not found")
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send(200, p.read_bytes(), ctype)

    return H


def serve(data: str, inbox: str | None, host: str = "127.0.0.1", port: int = 8765) -> None:
    Path(data).mkdir(parents=True, exist_ok=True)
    held = lock(data)       # kept until the process ends
    app = App(data, inbox)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))   # before the workers: a taken port must stop here
    app.proc.start()
    print(f"Duet calibration dashboard on http://{host}:{port}")
    print(f"  inbox: {app.inbox}   (the dock uploads clips here)")
    print(f"  data:  {app.store.root}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.proc.stop()
        httpd.server_close()
        held.close()
