"""Reading a headset's memory card. The cards are made up from the headset's file layout; none came from a real headset."""
import json
import os
import shutil
import time
import zlib
from pathlib import Path

import pytest

from duet_calib import cards, courier as courier_mod
from duet_calib.cards import check_video
from duet_calib.courier import Courier
from duet_calib.recordings import DRIVE_FOLDER, Finder
from duet_calib.uploader import save_pairs
from test_uploader import body, keys, make, running, s3, s3_url, until  # noqa: F401

DAY = 1_790_000_000                     # a day in September 2026


def minute(cam: Path, n: int, frames=3, step_s=20.0, part=False):
    cam.mkdir(parents=True, exist_ok=True)
    video, rows, t = b"", ["seq,frame_ns,offset,length,crc32,valid"], 5e9 + n * 60e9
    for k in range(frames):
        f = os.urandom(400)
        rows.append(f"{n * frames + k},{int(t + k * step_s * 1e9)},{len(video)},{len(f)},{zlib.crc32(f)},1")
        video += f
    end = ".part" if part else ""
    (cam / f"{n:06d}.h264{end}").write_bytes(video)
    (cam / f"{n:06d}.csv{end}").write_text("\n".join(rows) + ("\n17,3" if part else "\n"))


def recording(card: Path, device="A12", n=0, minutes=2, kind="stereo", cut=False, when=DAY) -> Path:
    d = card / "duocam" / f"{kind}{n}"
    for cam in ("mipi0", "mipi1"):
        for m in range(minutes):
            minute(d / cam, m)
        if cut:
            minute(d / cam, minutes, part=True)
        (d / cam / "capture.log").write_text("log\n")
    (d / "imu").mkdir()
    (d / "imu" / "000000.csv").write_text("slot_ns\n1\n")
    if device is not None:
        (d / "session.json").write_text(json.dumps({"device_id": device}))
    for f in d.rglob("*"):
        os.utime(f, (when, when))
    return d


def look(tmp_path, *vols, **kw):
    return Finder(tmp_path / "inbox", settle_s=0, volumes=lambda: list(vols), **kw).scan()


def ready(tmp_path, cloud, *vols):
    return make(tmp_path, cloud, lambda: [v for v in vols if v.exists()])


# ------------------------------------------------------------- finding
def test_a_card_is_read_and_its_headset_named(tmp_path):
    d = recording(tmp_path / "card", "a_012")
    (d / "mipi0" / "cal001.bin").write_bytes(b"scratch")
    (d / "mipi0" / "000009.h264.part").write_bytes(b"")         # cut before anything was written
    items = look(tmp_path, tmp_path / "card")
    assert len(items) == 12 and {(i.serial, i.day, i.kind, i.ready) for i in items} == {("a_012", "2026-09-21", "work", True)}
    names = {i.name.split("/", 1)[1] for i in items}
    assert names >= {"session.json", "mipi0/000001.h264", "mipi1/000000.csv", "mipi1/capture.log", "imu/000000.csv"}
    assert sum(i.seconds or 0 for i in items) == 60 + 40        # a full minute, and a last one that stopped after 40 s


def test_one_card_can_hold_two_headsets_and_a_calibration(tmp_path):
    for n, dev in enumerate(("A12", "a12")):
        recording(tmp_path / "card", dev, n)
    recording(tmp_path / "card", "A12", 0, kind="calibration")
    items = look(tmp_path, tmp_path / "card")
    assert {(i.serial, i.kind) for i in items} == {("A12", "work"), ("a12", "work"), ("A12", "calib")}
    assert not any(i.seconds for i in items if i.kind == "calib")


@pytest.mark.parametrize("spot", ["card", "card/duocam", "card/duocam/stereo0", "."])
def test_any_folder_around_the_recordings_can_be_picked(tmp_path, spot):
    recording(tmp_path / "picked" / "card")
    f = Finder(tmp_path / "inbox", settle_s=0, volumes=lambda: [])
    f.folders = [str(tmp_path / "picked" / spot)]
    assert len(f.scan()) == 12


def test_a_copy_of_a_recording_is_the_same_and_a_wiped_card_starts_new_ones(tmp_path):
    card, copy = tmp_path / "card", tmp_path / "copy"
    recording(card)
    shutil.copytree(card / "duocam" / "stereo0", copy / "duocam" / "stereo7")
    one = {i.fp for i in look(tmp_path, card)}
    assert {i.fp for i in look(tmp_path, card, copy)} == one
    shutil.rmtree(card)
    recording(card)                                     # stereo0 again
    assert not {i.fp for i in look(tmp_path, card) if "mipi" in i.name and "log" not in i.name} & one
    assert not {i.name for i in look(tmp_path, card)} & {i.name for i in look(tmp_path, copy)}


def test_a_folder_still_being_copied_waits_as_a_whole(tmp_path):
    recording(tmp_path / "card", None)                  # session.json has not come over yet
    f = Finder(tmp_path / "inbox", settle_s=0.2, volumes=lambda: [tmp_path / "card"])
    assert not any(i.ready for i in f.scan())
    (tmp_path / "card" / "duocam" / "stereo0" / "session.json").write_text('{"device_id": "A12"}')
    time.sleep(0.25)
    assert not any(i.ready for i in f.scan())
    time.sleep(0.25)
    assert {(i.serial, i.ready) for i in f.scan()} == {("A12", True)}


@pytest.mark.parametrize("text", [None, "", "{", '{"device_id": ""}', '{"device_id": "../x"}', '{"device_id": 7}', "[]"])
def test_a_recording_without_a_name_is_still_sent(tmp_path, s3, running, text):
    d = recording(tmp_path / "card", None)
    if text is not None:
        (d / "session.json").write_text(text)
    c = running(ready(tmp_path, s3, tmp_path / "card"))
    v = until(c, "found")
    assert v["rows"][0]["serials"] == [cards.NO_NAME]
    c.act("upload")
    until(c, "done")
    assert len([k for k in keys(s3) if "/unknown/stereo-" in k and k.endswith(".h264")]) == 4


def test_a_clock_that_was_never_set_gives_no_false_date(tmp_path):
    recording(tmp_path / "card", when=86400 * 3650)     # 1979
    assert {i.day for i in look(tmp_path, tmp_path / "card")} == {cards.NO_DATE}


# ------------------------------------------------------------- pairs
def test_headsets_nobody_paired_go_by_themselves(tmp_path, s3, running):
    for s in ("A12", "A13", "A14"):
        recording(tmp_path / s, s)
    c = running(ready(tmp_path, s3, *(tmp_path / s for s in ("A12", "A13", "A14"))))
    v = until(c, "found", "missing")
    assert (v["screen"], v["solo"], v["ready"]) == ("found", True, 3)
    c.act("upload")
    v = until(c, "done")
    assert (v["solo"], v["ready"], v["damaged"], len(keys(s3))) == (True, 3, [], 36)


def test_a_missing_card_is_named_once_the_pairs_are_set(tmp_path):
    save_pairs(tmp_path / "data", ["A13+A12", "B1+B2"])
    recording(tmp_path / "card", "A12")
    c = ready(tmp_path, None, tmp_path / "card", tmp_path / "other")
    c.look()
    assert (c.view()["screen"], c.view()["missing"]) == ("missing", "A13")
    recording(tmp_path / "other", "A13")
    c.look()
    assert c.view()["rows"][0]["serials"] == ["A12", "A13"] and not c.view()["solo"]


@pytest.mark.parametrize("bad", [["A12"], ["A12+A12"], ["A12+A13", "A13+A14"], ["A 1+B"]])
def test_pairs_that_make_no_sense_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        save_pairs(tmp_path, bad)


# ------------------------------------------------------------- sending
def test_a_card_arrives_exactly_with_the_minute_a_power_cut_left(tmp_path, s3, running):
    d = recording(tmp_path / "card", cut=True)
    c = running(ready(tmp_path, s3, tmp_path / "card"))
    until(c, "found")
    c.act("upload")
    until(c, "done")
    files = [f for f in d.rglob("*") if f.is_file()]
    assert len(keys(s3)) == len(files) == 16
    for k in keys(s3):
        site, day, device, folder, rel = k.split("/", 4)
        assert (site, day, device) == ("site-1", "2026-09-21", "A12") and folder.startswith("stereo-")
        assert body(s3, k) == (d / rel).read_bytes()
    by = {e["name"].split("/", 1)[1]: e for e in c.sent.values()}
    assert by["mipi0/000001.h264"]["check"] == "ok" and not by["mipi0/000002.h264.part"]["whole"]
    c.stop()
    c = ready(tmp_path, s3, tmp_path / "card")          # after a restart nothing goes twice
    c.look()
    assert c.view()["screen"] == "done"
    c.act("done")
    assert c.view()["screen"] == "empty"
    c = ready(tmp_path, s3, tmp_path / "card")
    c.look()
    assert c.view()["screen"] == "empty" and not (tmp_path / "data" / "uploader" / "sent.log").exists()


def test_a_line_cut_off_by_a_power_loss_costs_one_file(tmp_path, s3, running):
    recording(tmp_path / "card")
    c = running(ready(tmp_path, s3, tmp_path / "card"))
    until(c, "found")
    c.act("upload")
    until(c, "done")
    c.stop()
    log = tmp_path / "data" / "uploader" / "sent.log"
    log.write_text(log.read_text()[:-30])
    c = ready(tmp_path, s3, tmp_path / "card")
    c.look()
    assert len(c.sent) == 11 and len(c.left()) == 1


def test_a_damaged_video_is_sent_and_the_person_is_told(tmp_path, s3, running):
    d = recording(tmp_path / "card")
    f = d / "mipi1" / "000001.h264"
    b = bytearray(f.read_bytes())
    b[500] ^= 1
    f.write_bytes(b)
    c = running(ready(tmp_path, s3, tmp_path / "card"))
    until(c, "found")
    c.act("upload")
    assert until(c, "done")["damaged"] == ["A12"]
    assert len(keys(s3)) == 12 and [e["check"] for e in c.sent.values() if e.get("check", "ok") != "ok"] == ["1 of 3 frames are damaged"]


def test_a_file_the_card_will_not_give_does_not_stop_the_rest(tmp_path, s3, running, monkeypatch):
    import builtins
    recording(tmp_path / "card")
    real = builtins.open

    def failing(path, mode="r", *a, **kw):
        if str(path).endswith("mipi0/000001.h264") and "b" in mode:
            raise OSError(5, "Input/output error")
        return real(path, mode, *a, **kw)
    monkeypatch.setattr(builtins, "open", failing)
    monkeypatch.setattr("duet_calib.cloud.time.sleep", lambda s: None)
    c = running(ready(tmp_path, s3, tmp_path / "card"))
    until(c, "found")
    c.act("upload")
    assert until(c, "done")["damaged"] == ["A12"] and len(keys(s3)) == 11


def test_a_bad_card_is_not_blamed_on_the_drive(tmp_path, running, monkeypatch):
    recording(tmp_path / "card")
    (tmp_path / "usb").mkdir()

    def copier(src, dst, tick):
        if src.name == "000001.h264":
            raise OSError(5, "Input/output error")
        return courier_mod._copy_checked(src, dst, tick)
    monkeypatch.setattr(courier_mod, "_readable", lambda p: p.name != "000001.h264")
    c = running(make(tmp_path, None, lambda: [tmp_path / "card"], copier=copier))
    until(c, "setup")
    c.act("copy")
    c.act("drive", path=str(tmp_path / "usb"))
    assert until(c, "done")["damaged"] == ["A12"]
    assert len([p for p in (tmp_path / "usb" / DRIVE_FOLDER).rglob("*") if p.is_file() and "_lists" not in str(p)]) == 10


def test_a_card_put_in_late_is_not_used_as_the_drive(tmp_path, running):
    recording(tmp_path / "card")
    late = tmp_path / "late"
    c = ready(tmp_path, None, tmp_path / "card", late)
    c.look()
    c.act("copy")
    (late / "duocam").mkdir(parents=True)               # a headset's card with nothing on it
    c.look()
    assert c.view()["screen"] == "drive" and not (late / DRIVE_FOLDER).exists()


# ------------------------------------------------------------- the video check
def test_what_the_video_check_finds(tmp_path):
    minute(tmp_path, 0)
    v, t = tmp_path / "000000.h264", tmp_path / "000000.csv"
    whole, text = v.read_bytes(), t.read_text()
    assert check_video(str(v), str(t)) == "ok"
    hexed = text.splitlines()
    t.write_text("\n".join([hexed[0], *(",".join([*r.split(",")[:4], f"{int(r.split(',')[4]):08x}", "1"]) for r in hexed[1:])]) + "\n")
    assert check_video(str(v), str(t)) == "ok"
    t.write_text(text)
    v.write_bytes(whole + b"xx")
    assert "2 bytes longer" in check_video(str(v), str(t))
    v.write_bytes(whole[:-5])
    assert "1 of 3" in check_video(str(v), str(t))
    v.write_bytes(whole)
    t.write_text("\n".join([hexed[0], hexed[1], hexed[3]]) + "\n")
    assert "from frame 1" in check_video(str(v), str(t))
    t.write_text("seq\n1\n")
    assert check_video(str(v), str(t)) == "no checksums"
