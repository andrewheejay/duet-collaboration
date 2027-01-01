"""The upload app: a small web page on this computer, opened as its own window.

``duetcal uploader`` starts it. The page (``web/upload.html``) shows what ``courier.view()`` says and sends
back which button was pressed. Only this computer can open it.
"""
from __future__ import annotations

import configparser
import http.client
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .cards import DEVICE_RE
from .cloud import PROFILE, Blocked, S3Cloud
from .courier import Courier, SLOW_HOURS
from .fleet import write_json
from .recordings import SERIAL_NAME, Finder

log = logging.getLogger(__name__)
WEB = Path(__file__).parent / "web"
PORT = 8766
FILES = {"/": ("upload.html", "text/html; charset=utf-8"), "/figtree.woff2": ("figtree.woff2", "font/woff2")}
ACTIONS = {"upload", "without_missing", "with_alone", "copy", "back", "pause", "retry", "done", "skip_unplugged"}


# ---------------------------------------------------------------- set-up
def config(data: Path) -> dict | None:
    try:
        c = json.loads((Path(data) / "uploader" / "config.json").read_text(encoding="utf-8"))
        return c if c.get("bucket") and c.get("site") else None
    except (OSError, ValueError, AttributeError):
        return None


def save_setup(data: Path, bucket: str, region: str, site: str, prefix: str = "", key_id: str = "", secret: str = "", home: Path | None = None) -> None:
    """Where to send, in the data folder; the key itself in ~/.aws/credentials, because the data folder gets backed up to drives."""
    if not SERIAL_NAME.match(site):
        raise ValueError("the site name can only hold letters, numbers and dashes")
    write_json(Path(data) / "uploader" / "config.json", {"bucket": bucket, "region": region, "site": site, "prefix": prefix})
    if key_id and secret:
        f = (home or Path.home()) / ".aws" / "credentials"
        c = configparser.RawConfigParser()
        c.read(f, encoding="utf-8")
        c[PROFILE] = {"aws_access_key_id": key_id, "aws_secret_access_key": secret}
        f.parent.mkdir(mode=0o700, exist_ok=True)
        tmp = f.with_name("credentials.duet-tmp")
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
            c.write(fh)
        os.replace(tmp, f)


def save_pairs(data: Path, pairs: list[str]) -> list[list[str]]:
    """Who works with whom, as "A+B". Recordings on a card do not say it. The new list takes the place of the old one."""
    out, seen = [], set()
    for p in pairs:
        two = p.split("+")
        if len(two) != 2 or not all(DEVICE_RE.match(s) for s in two) or two[0] == two[1]:
            raise ValueError(f"{p} is not a pair. Write the two headset names with a plus between them, for example A12+A13")
        if seen & set(two):
            raise ValueError(f"{p}: a headset can only be in one pair")
        seen |= set(two)
        out.append(sorted(two))
    write_json(Path(data) / "uploader" / "set-pairs.json", out)
    return out


# ---------------------------------------------------------------- choosing a folder
def pick_folder(title: str) -> str:
    """The computer's own "choose a folder" window. Returns "" when it was cancelled; raises OSError if there is none."""
    if sys.platform == "darwin":
        cmds = [["osascript", "-e", "on run a", "-e", "tell application \"System Events\" to activate", "-e",
                 "POSIX path of (choose folder with prompt (item 1 of a))", "-e", "end run", title]]
    else:
        tk = ("import sys, tkinter as t; from tkinter import filedialog as f; r = t.Tk(); r.withdraw(); r.attributes('-topmost', True); "
              "sys.stdout.buffer.write((f.askdirectory(title=sys.argv[1], mustexist=True) or '').encode())")
        py = sys.executable.replace("pythonw.exe", "python.exe")
        cmds = [[py, "-I", "-c", tk, title]]
        if os.name != "nt" and shutil.which("zenity"):
            cmds.insert(0, ["zenity", "--file-selection", "--directory", f"--title={title}"])
    for c in cmds:
        r = subprocess.run(c, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode == 0 or b"User canceled" in r.stderr or (c[0] == "zenity" and r.returncode == 1):
            return r.stdout.decode("utf-8", "replace").strip()
    raise OSError("this computer has no window for choosing a folder")


# ---------------------------------------------------------------- web page
def make_handler(courier: Courier, pick=pick_folder):
    choosing = threading.Lock()

    class H(BaseHTTPRequestHandler):
        server_version = "duet-uploader"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code: int = 200) -> None:
            self._send(code, json.dumps(data).encode(), "application/json")

        def _ours(self) -> bool:
            """Asked for by this page on this computer, not by a web site that points a name of its own at it."""
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (not origin or urllib.parse.urlparse(origin).netloc in hosts)

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if not self._ours():
                return self._json({"error": "not from here"}, 403)
            if path == "/api/hello":
                return self._json({"duet": "uploader"})
            if path == "/api/view":
                try:
                    return self._json(courier.view())
                except Exception as e:
                    log.exception("the screen could not be worked out")
                    return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            if path in FILES:
                name, ctype = FILES[path]
                return self._send(200, (WEB / name).read_bytes(), ctype)
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            what = urllib.parse.urlparse(self.path).path.removeprefix("/api/do/")
            if not self._ours() or self.headers.get("X-Duet") != "1":
                return self._json({"error": "not from here"}, 403)
            try:
                if what in ACTIONS:
                    courier.act(what)
                elif what in ("folder", "drive"):
                    if choosing.acquire(blocking=False):        # a second press must not open a second window
                        try:
                            got = pick("Choose the folder with the recordings" if what == "folder" else "Choose the drive to copy to")
                        finally:
                            choosing.release()
                        if got:
                            courier.act(what, path=got)
                            courier.look()
                else:
                    return self._json({"error": "not found"}, 404)
                self._json(courier.view())
            except (ValueError, OSError) as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:
                log.exception("%s failed", what)
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    return H


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"       # on Windows this would let two copies share the port
    daemon_threads = True


def already_running(port: int) -> bool:
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        c.request("GET", "/api/hello")
        return json.loads(c.getresponse().read()).get("duet") == "uploader"
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return False


def open_window(url: str) -> None:
    """In a window without tabs or an address bar when Edge or Chrome is there, else in the normal browser."""
    env = os.environ.get
    spots = [Path(d) / p for d in (env("ProgramFiles(x86)"), env("ProgramFiles"), env("LocalAppData")) if d
             for p in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")]
    spots += [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
              Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")]
    spots += [Path(w) for n in ("google-chrome", "chromium", "microsoft-edge") if (w := shutil.which(n))]
    for exe in spots:
        if exe.is_file():
            try:
                subprocess.Popen([str(exe), f"--app={url}", "--window-size=1280,800"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except OSError:
                continue
    webbrowser.open(url)


def run(data: str, inbox: str | None = None, port: int = PORT, window: bool = True, demo: str | None = None, only_unfinished: bool = False,
        send_drive_again: bool = False) -> int:
    url = f"http://127.0.0.1:{port}/"
    if already_running(port):
        if send_drive_again:
            raise SystemExit("close the uploader first, then run this again")
        if window and not only_unfinished:
            open_window(url)
        return 0
    if demo:
        from .demo_uploader import demo_courier
        courier, pick = demo_courier(demo)
    else:
        folder = Path(data)
        (folder / "uploader").mkdir(parents=True, exist_ok=True)
        logging.getLogger("duet_calib").addHandler(_log_file(folder / "uploader" / "log.txt"))
        cfg, cloud = config(folder), None
        if cfg:
            try:
                cloud = S3Cloud(cfg)
            except Blocked as e:
                log.error("the upload set-up does not work: %s", e.detail)
        cfg = cfg or {}
        courier, pick = Courier(folder, cloud, Finder(Path(inbox) if inbox else folder / "inbox"), site=cfg.get("site", "site"),
                                slow_hours=float(cfg.get("slow_hours", SLOW_HOURS))), pick_folder
        if send_drive_again:
            print(f"{courier.forget_drive_copies()} files that went on a drive will be sent again, if they are still on this laptop or a card")
        if only_unfinished and not (courier.job and courier.job.phase != "done"):
            return 0
    try:
        httpd = Server(("127.0.0.1", port), make_handler(courier, pick))
    except OSError as e:
        raise SystemExit(f"port {port} is taken by another program ({e}). Try --port {port + 1}") from None
    courier.start()
    print(f"Duet uploader on {url}   Leave this window open while it uploads.")
    if window:
        threading.Timer(0.5, open_window, (url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        courier.stop()
        httpd.server_close()
    return 0


def _log_file(path: Path) -> logging.Handler:
    from logging.handlers import RotatingFileHandler
    h = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    return h
