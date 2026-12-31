"""Everything a factory site needs around the dashboard: health, doctor, backup, install kit.

- ``health`` is the list of things wrong right now. The dashboard shows it on every page.
- ``doctor`` is the same list plus checks worth doing once, before the site opens.
- ``backup`` copies the inbox and the reports to another disk and reads every copy back.
- ``site_kit`` packs an installer that needs no internet at the site.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from .fleet import CLOCK_FLOOR, VIDEO_EXT, iso, utcnow, write_json

GB = 1e9
DISK_STOP_GB = 10      # under this, uploads and reports are about to start failing
DISK_WARN_GB = 200     # one pair's shift is about 100 GB, so this is two of them
# MediaPipe's palm detector as converted by OpenCV (Apache 2.0).
HAND_MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/palm_detection_mediapipe/"
                  "palm_detection_mediapipe_2023feb.onnx")
HAND_MODEL_SHA256 = "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"


def _item(level: str, code: str, text: str) -> dict:
    return {"level": level, "code": code, "text": text}   # level: "stop" (fix now) or "warn"


def disk_problems(folders: dict[str, Path]) -> list[dict]:
    out, seen = [], set()
    for what, d in folders.items():
        try:
            dev, free = os.stat(d).st_dev, shutil.disk_usage(d).free
        except OSError as e:
            out.append(_item("stop", "folder", f"The {what} folder {d} cannot be opened ({e.strerror or e}). "
                                               "If it is on an external drive, plug it in again"))
            continue
        if dev in seen:
            continue
        seen.add(dev)
        if free < DISK_STOP_GB * GB:
            out.append(_item("stop", "disk", f"The disk is full ({free / GB:.0f} GB left). Stop docking headsets, run the backup, "
                                             "then remove clips that show as backed up"))
        elif free < DISK_WARN_GB * GB:
            out.append(_item("warn", "disk", f"Only {free / GB:.0f} GB left on the disk. One pair's shift is about 100 GB"))
    return out


def health(app) -> list[dict]:
    """What is wrong with the dock PC right now, worst first. Cheap: asked every 2 s by each screen."""
    settings, proc = app.store.settings(), app.proc
    out = disk_problems({"inbox": app.inbox, "data": app.store.root})
    if utcnow() < CLOCK_FLOOR:
        out.append(_item("stop", "clock", "This computer's clock is wrong. Set the date and time first"))
    if proc.scan_error:
        out.append(_item("stop", "scan", f"The inbox could not be read ({proc.scan_error})"))
    elif proc.last_scan and time.time() - proc.last_scan > 120:
        out.append(_item("stop", "scan", "The inbox has not been looked through for over 2 minutes. Restart the program"))
    if not settings.get("measured_square_mm"):
        out.append(_item("warn", "square", "The printed board has not been measured. Measure one black square with calipers and "
                                           "enter it in Setup before calibrating, or every distance can be 1 to 3% off"))
    if not settings.get("auto_process"):
        out.append(_item("warn", "auto", "Auto-processing is off, so docked clips are not checked until someone presses Process"))
    for f in sorted(app.store.root.glob("ledger.damaged-*.json"))[-1:]:
        if time.time() - f.stat().st_mtime < 86400:
            out.append(_item("warn", "ledger", "The list of processed clips was damaged, probably by a power cut, and was rebuilt "
                                               "from the reports. No results were lost"))
    return sorted(out, key=lambda i: i["level"] != "stop")


# ---------------------------------------------------------------- doctor
def doctor(data: Path, inbox: Path | None = None) -> list[dict]:
    """Checks before a site opens. Each is {"ok": True/False/None, "name", "text"}; None is advice."""
    out = []
    add = lambda ok, name, text: out.append({"ok": ok, "name": name, "text": text})
    add(sys.version_info >= (3, 10), "Python", f"{sys.version.split()[0]} (needs 3.10 or newer)")
    try:
        import numpy as np
        from .board import BoardSpec, board_image
        from .detect import BoardDetector
        from .footage import HandFinder
        spec = BoardSpec()
        img = board_image(spec, 100)
        det = BoardDetector(spec).detect(np.pad(np.dstack([img] * 3), ((60, 60), (60, 60), (0, 0)), constant_values=255))
        n = 0 if det is None else len(det)
        add(n >= 60, "Board reader", f"found {n} of {spec.n_corners} corners on a perfect picture of the board")
        h = HandFinder(Path(data) / "models" / "palm_detection.onnx")
        add(True if h.det else None, "Hand finder", "ready" if h.det else f"off: {h.why}. Footage is still checked for everything else")
    except Exception as e:
        add(False, "Board reader", f"does not run here ({type(e).__name__}: {e})")
    try:
        t = time.time()
        write_json(Path(data) / "doctor.json", {"checked_utc": iso(utcnow())})
        (Path(data) / "doctor.json").unlink()
        add(True, "Data folder", f"{data} can be written ({(time.time() - t) * 1000:.0f} ms)")
    except OSError as e:
        add(False, "Data folder", f"{data} cannot be written ({e})")
    from .server import App
    app = App(data, inbox)
    for i in health(app):
        add(False if i["level"] == "stop" else None, {"disk": "Disk", "square": "Board size", "folder": "Folder", "clock": "Clock"}.get(
            i["code"], "Setup"), i["text"])
    now = _dt.datetime.now().astimezone()
    add(None, "Clock", f"this computer says {now:%A %d %B %Y, %H:%M} ({now.tzname()}). Check it against a phone: headset times are compared with it")
    return out


# ---------------------------------------------------------------- backup
class StillCopying(Exception):
    """The file changed while it was being read."""


def _copy_checked(src: Path, dst: Path, tick=None) -> str:
    """Copy, then read the copy back from the disk. Returns its SHA-256; raises OSError if they differ.
    ``tick(bytes)`` is called for every block, both while writing and while reading back; it may raise to stop."""
    part, h, before = dst.with_name(dst.name + ".part"), hashlib.sha256(), src.stat()
    with open(src, "rb") as a, open(part, "wb") as b:
        while block := a.read(1 << 20):
            h.update(block)
            b.write(block)
            if tick:
                tick(len(block))
        b.flush()
        os.fsync(b.fileno())
        if hasattr(os, "posix_fadvise"):     # drop it from memory, so the read below really comes from the disk
            os.posix_fadvise(b.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    from .footage import sha256
    if (sha256(part, tick=tick) if tick else sha256(part)) != h.hexdigest():
        raise OSError(f"the copy of {src.name} does not match the original; that disk may be failing")
    st = src.stat()
    if (st.st_size, st.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        part.unlink()
        raise StillCopying
    os.utime(part, ns=(st.st_mtime_ns, st.st_mtime_ns))    # the file date is part of how the dashboard knows a clip
    os.replace(part, dst)
    return h.hexdigest()


def backup_list(folder: Path) -> dict:
    """What has been copied, by file name: in the data folder for the Footage page, and on each
    backup disk for what that disk itself holds (two disks can take turns under one drive letter)."""
    try:
        d = json.loads((Path(folder) / "backup.json").read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def is_backed_up(entry: dict | None, path: Path) -> bool:
    """Is this exact file (name, size and date) on another disk with a checked copy? A copy on the
    disk the clip itself is on does not count: this answer decides whether a card may be wiped."""
    if not entry or entry.get("same_disk") or not entry.get("whole"):
        return False
    try:
        st = path.stat()
    except OSError:
        return True
    return entry.get("bytes") == st.st_size and entry.get("mtime_ns") == st.st_mtime_ns


def _same_disk(a: Path, b: Path) -> bool:
    return os.stat(a).st_dev == os.stat(b).st_dev


def backup(data: Path, inbox: Path, to: Path, log=print, settle_s: float = 10.0) -> dict:
    """Copy every clip in the inbox, and all reports, to another disk. Never deletes or writes over
    anything: when a clip changed since it was copied, the earlier copy is kept beside the new one,
    and a file this program did not put there is left alone. Safe to stop and run again.

    Safe while headsets are uploading: a file that changes within ``settle_s``, or a video that is
    not whole and came in the last 10 minutes, is left for the next run."""
    from .footage import sha256, video_finished
    data, inbox, to = Path(data), Path(inbox), Path(to)
    (to / "clips").mkdir(parents=True, exist_ok=True)
    same_disk = _same_disk(to, inbox)
    if same_disk:
        log("WARNING: this folder is on the same disk as the clips, so it does not protect them if the disk fails")
    done, on_disk = backup_list(data), backup_list(to)
    out = {"copied": 0, "already": 0, "failed": [], "skipped": [], "same_disk": same_disk}

    def look() -> dict:
        found = {}
        for p in inbox.iterdir():
            try:
                if p.is_file() and not p.name.startswith("."):
                    st = p.stat()
                    found[p] = (st.st_size, st.st_mtime_ns)
            except FileNotFoundError:       # renamed or removed this very moment
                pass
        return found

    def note(name: str, entry: dict) -> None:
        old = done.get(name)
        if entry["same_disk"] and old and not old.get("same_disk"):
            return                          # a copy on this disk never hides a real one
        if old != entry:
            done[name] = entry
            write_json(data / "backup.json", done)

    first = look()
    time.sleep(settle_s)
    second = look()
    try:
        arrivals = json.loads((data / "arrivals.json").read_text(encoding="utf-8"))
        came = lambda f, st: arrivals[f.name]["at"] if arrivals[f.name]["sig"] == [st.st_size, st.st_mtime_ns] else time.time()
        came_or_now = lambda f, st: came(f, st) if f.name in arrivals else time.time()
    except (OSError, ValueError):
        came_or_now = lambda f, st: st.st_mtime
    for f in sorted(second):
        dst = to / "clips" / f.name
        try:
            st = f.stat()
        except FileNotFoundError:
            out["skipped"].append(f"{f.name}: renamed or removed while the backup was running")
            continue
        if first.get(f) != second[f]:
            out["skipped"].append(f"{f.name}: still being copied from the headset")
            continue
        whole = f.suffix.lower() not in VIDEO_EXT or video_finished(f)
        e = on_disk.get(f.name)
        same = e and (e.get("bytes"), e.get("mtime_ns"), e.get("whole")) == (st.st_size, st.st_mtime_ns, whole)
        if same and dst.exists() and dst.stat().st_size == st.st_size:
            out["already"] += 1
            note(f.name, e)
            continue
        if not whole and time.time() - came_or_now(f, st) < 600:
            out["skipped"].append(f"{f.name}: still being copied from the headset")
            continue
        try:
            there = sha256(dst) if dst.exists() else None
            if there and there != sha256(f):
                if not e or e.get("sha256") != there:
                    raise OSError("a different file with this name is already there; it was left alone. Rename one of them")
                kept = dst.with_name(f"{dst.stem}.earlier-{utcnow():%Y%m%dT%H%M%S%f}{dst.suffix}")
                os.replace(dst, kept)
                log(f"  {f.name} changed since the last backup; the earlier copy is kept as {kept.name}")
                there = None
            digest = there or _copy_checked(f, dst)
        except (StillCopying, FileNotFoundError):
            out["skipped"].append(f"{f.name}: still being copied from the headset")
            continue
        except OSError as err:
            out["failed"].append(f"{f.name}: {err}")
            log(f"  FAILED {f.name}: {err}")
            continue
        # A cut-short video is copied too, but its copy does not count as a backup: it may yet be filled in.
        on_disk[f.name] = {"sha256": digest, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "to": str(to), "utc": iso(utcnow()),
                           "same_disk": same_disk, "whole": whole}
        write_json(to / "backup.json", on_disk)
        note(f.name, on_disk[f.name])
        out["copied"] += 1
        log(f"  copied {f.name}")
    name = to / f"reports-{_dt.datetime.now():%Y-%m-%d-%H%M%S}.zip"
    part = name.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(data.rglob("*")):
            if f.is_file() and inbox not in f.parents and to not in f.parents and f.suffix not in (".tmp", ".lock", ".onnx"):
                z.write(f, f.relative_to(data))
    with zipfile.ZipFile(part) as z:
        if z.testzip():
            raise OSError("the reports backup does not read back; that disk may be failing")
    os.replace(part, name)
    out["reports"] = str(name)
    return out


# ---------------------------------------------------------------- one copy at a time
def lock(data: Path):
    """Hold the data folder for this process, or raise RuntimeError. Two dashboards on one
    folder would each process every clip. The lock goes away with the process, even after a power cut."""
    fh = open(Path(data) / "dashboard.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        raise RuntimeError(f"the dashboard is already running on {data}. Look for its window, or open it in the browser") from None
    return fh


# ---------------------------------------------------------------- install kit
PLATFORMS = {"windows": ["win_amd64"], "linux": ["manylinux_2_28_x86_64", "manylinux_2_27_x86_64", "manylinux2014_x86_64"],
             "mac": ["macosx_14_0_arm64", "macosx_13_0_arm64", "macosx_11_0_arm64"]}

INSTALL_BAT = r"""@echo off
rem Installs the Duet dashboard. Needs Python {py} (64-bit), no internet.
cd /d "%~dp0"
py -{py} -m venv "%USERPROFILE%\duet\app" || (echo Install Python {py} 64-bit first, then run this again. & pause & exit /b 1)
"%USERPROFILE%\duet\app\Scripts\python" -m pip install --no-index --find-links wheels --force-reinstall duet-calib || (echo The install failed. & pause & exit /b 1)
mkdir "%USERPROFILE%\duet\data\models" 2>nul
if exist palm_detection.onnx copy /y palm_detection.onnx "%USERPROFILE%\duet\data\models\" >nul
copy /y start.bat "%USERPROFILE%\duet\" >nul
copy /y backup.bat "%USERPROFILE%\duet\" >nul
copy /y upload.bat "%USERPROFILE%\duet\" >nul
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "[Environment]::GetFolderPath('Desktop')"`) do copy /y upload.bat "%%D\Upload footage.bat" >nul
copy /y resume-upload.bat "%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\duet-upload.bat" >nul
copy /y start.bat "%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\duet-start.bat" >nul
powercfg /change standby-timeout-ac 0
"%USERPROFILE%\duet\app\Scripts\duetcal" doctor --data "%USERPROFILE%\duet\data"
echo.
echo Done. The dashboard starts by itself when this computer is switched on. To start it now, run %USERPROFILE%\duet\start.bat
pause
"""
START_BAT = r"""@echo off
title Duet dashboard - leave this window open
start "" /b cmd /c "timeout /t 6 >nul & start http://localhost:8765/kiosk"
:again
"%USERPROFILE%\duet\app\Scripts\duetcal" serve --data "%USERPROFILE%\duet\data"
echo The dashboard stopped. Starting it again in 5 seconds. Close this window to stop it for good.
timeout /t 5 >nul
goto again
"""
BACKUP_BAT = r"""@echo off
rem Usage: backup.bat E:\duet-backup
if "%~1"=="" (set /p TO=Folder on the backup drive, for example E:\duet-backup: ) else (set "TO=%~1")
"%USERPROFILE%\duet\app\Scripts\duetcal" backup --data "%USERPROFILE%\duet\data" --to "%TO%"
pause
"""
UPLOAD_BAT = r"""@echo off
title Duet uploader - leave this window open
"%USERPROFILE%\duet\app\Scripts\duetcal" uploader --data "%USERPROFILE%\duet\data"
if errorlevel 1 pause
"""
RESUME_UPLOAD_BAT = r"""@echo off
title Duet uploader - leave this window open
"%USERPROFILE%\duet\app\Scripts\duetcal" uploader --data "%USERPROFILE%\duet\data" --only-unfinished
"""
UPLOAD_SH = """#!/bin/sh
# Opens the uploader. Add --only-unfinished to start it only when an upload was cut off.
D="$(cd "$(dirname "$0")" && pwd)"
exec "$D/app/bin/duetcal" uploader --data "$D/data" "$@"
"""
BACKUP_SH = """#!/bin/sh
# Usage: ./backup.sh /media/drive/duet-backup
D="$(cd "$(dirname "$0")" && pwd)"
"$D/app/bin/duetcal" backup --data "$D/data" --to "${1:?give a folder on the backup drive}"
"""
INSTALL_SH = """#!/bin/sh
# Installs the Duet dashboard. Needs Python {py}, no internet.
set -e
cd "$(dirname "$0")"
D="${{DUET_HOME:-$HOME/duet}}"
python{py} -m venv "$D/app" || {{ echo "Install Python {py} (with venv) first, then run this again."; exit 1; }}
"$D/app/bin/python" -m pip install --no-index --find-links wheels --force-reinstall "duet-calib"
mkdir -p "$D/data/models"
[ -f palm_detection.onnx ] && cp palm_detection.onnx "$D/data/models/"
cp start.sh "$D/start.sh"; chmod +x "$D/start.sh"
cp backup.sh "$D/backup.sh"; chmod +x "$D/backup.sh"
cp upload.sh "$D/upload.sh"; chmod +x "$D/upload.sh"
if [ "$(uname)" = Darwin ]; then
  printf '#!/bin/sh\\nexec "%s/upload.sh"\\n' "$D" > "$HOME/Desktop/Upload footage.command"
  chmod +x "$HOME/Desktop/Upload footage.command"
fi
if [ "$(uname)" = Linux ]; then
  mkdir -p "$HOME/.config/autostart"
  printf '[Desktop Entry]\\nType=Application\\nName=Duet dashboard\\nExec=%s/start.sh\\n' "$D" > "$HOME/.config/autostart/duet.desktop"
  printf '[Desktop Entry]\\nType=Application\\nName=Duet uploader\\nExec=%s/upload.sh --only-unfinished\\n' "$D" > "$HOME/.config/autostart/duet-upload.desktop"
  echo "The dashboard starts by itself after login."
fi
"$D/app/bin/duetcal" doctor --data "$D/data" || true
echo "Done. Start it now with $D/start.sh"
"""
START_SH = """#!/bin/sh
# Keeps the Duet dashboard running. Close this window to stop it for good.
D="$(cd "$(dirname "$0")" && pwd)"
( sleep 6; (command -v xdg-open >/dev/null && xdg-open http://localhost:8765/kiosk) || open http://localhost:8765/kiosk ) >/dev/null 2>&1 &
while true; do
  "$D/app/bin/duetcal" serve --data "$D/data"
  echo "The dashboard stopped. Starting it again in 5 seconds."
  sleep 5
done
"""


def site_kit(out: Path, platform: str, python: str = "3.12", log=print) -> Path:
    """Make a folder to carry to the site on a USB stick. Needs internet and the source checkout."""
    src = Path(__file__).resolve().parents[1]
    if not (src / "pyproject.toml").exists():
        raise ValueError("run this from the duet-collaboration folder it was installed from (pip install -e .)")
    out = Path(out)
    wheels = out / "wheels"
    if wheels.exists():
        raise ValueError(f"{out} already holds a kit; give a new folder")
    wheels.mkdir(parents=True)
    pip = [sys.executable, "-m", "pip"]
    with tempfile.TemporaryDirectory() as tmp:      # built from a copy, so no build folder is left in the checkout
        shutil.copytree(src / "duet_calib", Path(tmp) / "duet_calib", ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("pyproject.toml", "README.md"):
            shutil.copy(src / f, tmp)
        subprocess.run([*pip, "wheel", "-q", "--no-deps", "-w", str(wheels), tmp], check=True)
    ours = next(wheels.glob("duet_calib-*.whl"))
    tags = [x for t in PLATFORMS[platform] for x in ("--platform", t)]
    log(f"fetching packages for {platform}, Python {python}")
    subprocess.run([*pip, "download", "-q", "--only-binary=:all:", "--python-version", python, *tags, "-d", str(wheels),
                    str(ours)], check=True)
    import urllib.request
    with urllib.request.urlopen(HAND_MODEL_URL, timeout=60) as r:
        model = r.read()
    if hashlib.sha256(model).hexdigest() != HAND_MODEL_SHA256:
        raise ValueError("the downloaded hand model is not the expected file; try again")
    (out / "palm_detection.onnx").write_bytes(model)
    fill = lambda t: t.format(py=python)
    if platform == "windows":
        for name, text in (("install.bat", fill(INSTALL_BAT)), ("start.bat", START_BAT), ("backup.bat", BACKUP_BAT),
                           ("upload.bat", UPLOAD_BAT), ("resume-upload.bat", RESUME_UPLOAD_BAT)):
            (out / name).write_bytes(text.replace("\n", "\r\n").encode("ascii"))
    else:
        for name, text in (("install.sh", fill(INSTALL_SH)), ("start.sh", START_SH), ("backup.sh", BACKUP_SH), ("upload.sh", UPLOAD_SH)):
            (out / name).write_text(text)
            (out / name).chmod(0o755)
    from .board import BoardSpec, write_printable
    from .sync import write_sync_page
    write_printable(BoardSpec(), out / "duet_board.pdf", page="A3")
    write_sync_page(out / "duet_sync.html")
    if (src / "docs" / "site-setup.md").exists():
        shutil.copy(src / "docs" / "site-setup.md", out / "site-setup.md")
    return out
