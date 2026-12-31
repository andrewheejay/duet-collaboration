"""The upload app: what it finds, what it sends, and what happens when something is pulled out half way.

S3 is a stand-in (moto) on this computer. Nothing goes over the internet."""
import errno
import hashlib
import http.client
import json
import os
import threading
import time
from pathlib import Path

import pytest

from duet_calib import cloud as cloud_mod, courier as courier_mod
from duet_calib.cloud import Blocked, Offline, S3Cloud
from duet_calib.courier import Courier
from duet_calib.recordings import DRIVE_FOLDER, Finder, group, pairs_from_clips
from duet_calib.uploader import Server, config, make_handler, save_setup

moto_server = pytest.importorskip("moto.server")
WALL = 1_790_000_000 * 10**9            # a day in September 2026
PART = 5 << 20                          # the smallest piece S3 allows


def box(name, body):
    return (len(body) + 8).to_bytes(4, "big") + name + body


def clip(folder: Path, name: str, size=1000, wall=WALL, ending=True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{name}.mp4"
    f.write_bytes(box(b"ftyp", bytes(16)) + box(b"mdat", os.urandom(size)) + (box(b"moov", os.urandom(40)) if ending else b""))
    (folder / f"{name}.ts.csv").write_text(f"# wall_clock_at_start_ns={wall}\nframe,t_host_ns\n0,1000000000\n1,{1000000000 + 1800 * 10**9}\n")
    return f


def headset(folder: Path, serial: str, tag: str, size=1000):
    clip(folder, f"{serial}_sync_{tag}_L")
    for cam in "LR":
        clip(folder, f"{serial}_work_p1_{cam}", size)


@pytest.fixture(scope="module")
def s3_url():
    srv = moto_server.ThreadedMotoServer(port=0, verbose=False)
    srv.start()
    host, port = srv.get_host_and_port()
    yield f"http://127.0.0.1:{port}"
    srv.stop()


@pytest.fixture
def s3(s3_url, monkeypatch, tmp_path):
    for k, v in {"AWS_ACCESS_KEY_ID": "x", "AWS_SECRET_ACCESS_KEY": "x", "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "none"),
                 "AWS_CONFIG_FILE": str(tmp_path / "none"), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}.items():
        monkeypatch.setenv(k, v)
    bucket = f"b{time.time_ns()}"
    c = S3Cloud({"bucket": bucket, "site": "site-1", "region": "us-east-1", "endpoint": s3_url}, part=PART)
    c.s3.create_bucket(Bucket=bucket)
    yield c
    c.close()


def keys(s3):
    return sorted(o["Key"] for o in s3.s3.list_objects_v2(Bucket=s3.bucket).get("Contents", []) if "/_lists/" not in o["Key"] and "_speedtest" not in o["Key"])


def body(s3, key):
    return s3.s3.get_object(Bucket=s3.bucket, Key=key)["Body"].read()


def make(tmp_path, cloud, vols=lambda: [], **kw):
    kw = {"site": "site-1", "scan_every_s": 0.05, "retry_s": (0.05,), "volumes": vols, "free": lambda p: 1 << 40, "same_disk": lambda a, b: False, **kw}
    return Courier(tmp_path / "data", cloud, Finder(tmp_path / "data" / "inbox", settle_s=0, volumes=vols), **kw)


def until(c, *screens, s=20):
    end = time.monotonic() + s
    while time.monotonic() < end:
        v = c.view()
        if v["screen"] in screens:
            return v
        time.sleep(0.02)
    raise AssertionError(f"still on {v['screen']} {v.get('why')}, wanted {screens}")


@pytest.fixture
def running():
    made = []

    def start(c):
        made.append(c)
        c.start()
        return c
    yield start
    for c in made:
        c.stop()


# ------------------------------------------------------------- finding
def test_a_pair_is_known_from_its_own_sync_clips(tmp_path):
    inbox = tmp_path / "data" / "inbox"
    for s, t in (("HB-0041", "a"), ("HB-0042", "a"), ("HB-0043", "b"), ("HB-0044", "b"), ("HB-0045", "c")):
        headset(inbox, s, t)
    items = Finder(inbox, settle_s=0, volumes=lambda: []).scan()
    gs = group(items, pairs_from_clips(items))
    assert [(g.serials, g.missing) for g in gs] == [(["HB-0041", "HB-0042"], None), (["HB-0043", "HB-0044"], None), (["HB-0045"], "")]
    assert gs[0].items[0].seconds is None and any(i.seconds == 1800 for i in gs[0].items)


def test_a_missing_headset_is_named_from_an_earlier_day(tmp_path):
    c, inbox = make(tmp_path, None), tmp_path / "data" / "inbox"
    headset(inbox, "HB-0041", "a"), headset(inbox, "HB-0042", "a")
    c.look()
    for f in inbox.glob("HB-0042*"):
        f.unlink()
    c = make(tmp_path, None)
    c.look()
    v = c.view()
    assert (v["screen"], v["here"], v["missing"]) == ("missing", "HB-0041", "HB-0042")


def test_the_same_clip_on_a_card_and_in_the_inbox_is_one_clip(tmp_path):
    f = clip(tmp_path / "data" / "inbox", "HB-0041_work_p1_L")
    card = tmp_path / "card"
    (card / "DCIM").mkdir(parents=True)
    (card / "DCIM" / f.name).write_bytes(f.read_bytes())
    found = Finder(tmp_path / "data" / "inbox", settle_s=0, volumes=lambda: [card]).scan()
    assert sorted(i.name for i in found) == ["HB-0041_work_p1_L.mp4", "HB-0041_work_p1_L.ts.csv"]


def test_a_name_used_again_is_a_new_clip(tmp_path):
    inbox = tmp_path / "data" / "inbox"
    fp = lambda: [i.fp for i in Finder(inbox, settle_s=0, volumes=lambda: []).scan() if i.name.endswith("mp4")]
    clip(inbox, "HB-0041_check_start_L")
    old = fp()
    clip(inbox, "HB-0041_check_start_L")
    assert fp() != old


def test_a_file_still_arriving_is_not_ready_and_one_cut_short_is_sent_in_the_end(tmp_path, monkeypatch):
    inbox = tmp_path / "data" / "inbox"
    clip(inbox, "HB-0041_work_p1_L", ending=False)
    f = Finder(inbox, settle_s=0, volumes=lambda: [])
    assert [i.ready for i in f.scan() if i.name.endswith("mp4")] == [False]
    monkeypatch.setattr("duet_calib.recordings.CUT_SHORT_AFTER_S", 0)
    assert [(i.ready, i.whole) for i in f.scan() if i.name.endswith("mp4")] == [(True, False)]


def test_a_drive_that_holds_copies_is_not_a_headset(tmp_path):
    clip(tmp_path / "usb" / DRIVE_FOLDER / "site-1", "HB-0041_work_p1_L")
    clip(tmp_path / "usb", "HB-0041_work_p2_L")
    assert Finder(tmp_path / "in", settle_s=0, volumes=lambda: [tmp_path / "usb"]).scan() == []


# ------------------------------------------------------------- uploading
def test_everything_arrives_exactly_and_is_not_sent_twice(tmp_path, s3, running):
    inbox = tmp_path / "data" / "inbox"
    headset(inbox, "HB-0041", "a", 12 << 20), headset(inbox, "HB-0042", "a", 100)
    c = running(make(tmp_path, s3))
    until(c, "found")
    c.act("upload")
    v = until(c, "done")
    assert v["percent"] == 100 and [r["status"] for r in v["rows"]] == ["sent"]
    assert len(keys(s3)) == 12
    for k in keys(s3):
        site, day, serial, name = k.split("/")
        assert (site, day, serial) == ("site-1", "2026-09-21", name[:7])
        assert body(s3, k) == (inbox / name).read_bytes()
    lists = [o["Key"] for o in s3.s3.list_objects_v2(Bucket=s3.bucket, Prefix="site-1/_lists/")["Contents"]]
    made = json.loads(body(s3, lists[0]))
    assert len(lists) == 1 and len(made["files"]) == 12 and made["known_pairs"] == [["HB-0041", "HB-0042"]]
    c.act("done")
    c.look()
    assert c.view()["screen"] == "empty"
    again = make(tmp_path, s3)                          # after a restart too
    again.look()
    assert again.view()["screen"] == "empty"
    assert not list((tmp_path / "data" / "uploader" / "parts").iterdir())


def test_lost_internet_costs_only_the_pieces_that_were_on_the_way(tmp_path, s3, running, monkeypatch):
    inbox = tmp_path / "data" / "inbox"
    f = clip(inbox, "HB-0041_work_p1_L", 42 << 20)
    down, sent, real = threading.Event(), [], s3._call

    def flaky(name, **kw):
        if down.is_set():
            raise Offline("no route")
        r = real(name, **kw)
        if name == "upload_part":
            sent.append(kw["PartNumber"])
            if len(sent) == 3:
                down.set()
        return r
    monkeypatch.setattr(s3, "_call", flaky)
    monkeypatch.setattr(cloud_mod, "WORKERS", 1)
    c = running(make(tmp_path, s3))
    until(c, "missing")
    c.act("with_alone")
    v = until(c, "offline")
    assert 30 <= v["percent"] <= 40
    c.stop()                                            # and then the laptop is switched off
    time.sleep(0.3)
    down.clear()
    c = running(make(tmp_path, s3))                     # nobody presses anything
    until(c, "done")
    assert sorted(sent) == list(range(1, 10))           # every piece once
    assert body(s3, f"site-1/2026-09-21/HB-0041/{f.name}") == f.read_bytes()


def test_nothing_in_the_store_is_written_over(tmp_path, s3, running):
    for size in (100, 6 << 20):
        f = clip(tmp_path / "data" / "inbox", f"HB-0041_work_p{size}_L", size)
        s3.s3.put_object(Bucket=s3.bucket, Key=f"site-1/2026-09-21/HB-0041/{f.name}", Body=b"older footage")
    c = running(make(tmp_path, s3))
    until(c, "missing")
    c.act("with_alone")
    until(c, "done")
    for e in c.sent.values():
        if e["name"].endswith("mp4"):
            assert body(s3, f"site-1/2026-09-21/HB-0041/{e['name']}") == b"older footage"
            assert hashlib.sha256(body(s3, e["key"])).digest() == hashlib.sha256((tmp_path / "data" / "inbox" / e["name"]).read_bytes()).digest()


def test_a_headset_unplugged_half_way_is_not_called_done(tmp_path, s3, running, monkeypatch):
    card, away = tmp_path / "card", tmp_path / "away"
    headset(card, "HB-0042", "a", 100)
    headset(tmp_path / "data" / "inbox", "HB-0041", "a", 100)
    real = s3._call

    def pull(name, **kw):
        if "HB-0042_work_p1_L.mp4" in kw.get("Key", "") and card.exists() and not away.exists():
            os.rename(card, away)
        return real(name, **kw)
    monkeypatch.setattr(s3, "_call", pull)
    c = running(make(tmp_path, s3, lambda: [card] if card.exists() else []))
    until(c, "found")
    c.act("upload")
    v = until(c, "unplugged")
    assert v["why"]["serial"] == "HB-0042" and v["percent"] < 100
    os.rename(away, card)
    (tmp_path / "away").mkdir()
    until(c, "done")
    assert len(keys(s3)) == 12


def test_finishing_without_an_unplugged_headset_says_so(tmp_path, s3, running):
    card = tmp_path / "card"
    headset(card, "HB-0042", "a", 100), headset(tmp_path / "data" / "inbox", "HB-0041", "a", 100)
    c = make(tmp_path, s3, lambda: [card] if card.exists() else [])
    c.look()
    c.rate, c.net, c.rate_at = 1e9, "ok", time.monotonic()
    c._launch = lambda job: setattr(c, "job", job)
    c.act("upload")
    c._note_owed(c.job, c.left())
    os.rename(card, tmp_path / "away")
    del c._launch
    running(c)
    until(c, "unplugged")
    c.act("skip_unplugged")
    v = until(c, "done")
    assert v["skipped"] == ["HB-0042"] and len(keys(s3)) == 6


def test_a_missing_partner_is_held_back(tmp_path, s3, running):
    inbox = tmp_path / "data" / "inbox"
    for s, t in (("HB-0041", "a"), ("HB-0042", "a"), ("HB-0043", "b")):
        headset(inbox, s, t)
    c = running(make(tmp_path, s3))
    v = until(c, "missing")
    assert v["ready"] == 1
    c.act("without_missing")                            # also when the speed is still being measured
    v = until(c, "done")
    assert not any("HB-0043" in k for k in keys(s3)) and v["rows"][-1]["missing"] == ""
    c.act("done")
    assert until(c, "missing")["here"] == "HB-0043"


def test_a_partner_that_comes_later_is_not_called_alone(tmp_path, s3, running):
    inbox = tmp_path / "data" / "inbox"
    headset(inbox, "HB-0041", "a")
    c = running(make(tmp_path, s3))
    until(c, "missing")
    c.act("with_alone")
    until(c, "done")
    c.act("done")
    headset(inbox, "HB-0042", "a")
    assert until(c, "found", "missing")["screen"] == "found"


def test_yesterdays_upload_does_not_hide_that_a_headset_is_missing_today(tmp_path, s3, running):
    inbox = tmp_path / "data" / "inbox"
    headset(inbox, "HB-0041", "a"), headset(inbox, "HB-0042", "a")
    c = running(make(tmp_path, s3))
    until(c, "found")
    c.act("upload")
    until(c, "done")
    c.act("done")
    clip(inbox, "HB-0041_work_day2_L", wall=WALL + 86400 * 10**9)
    assert until(c, "found", "missing")["missing"] == "HB-0042"


def test_a_lost_drive_can_be_sent_again(copying, tmp_path):
    c, usb = copying()
    until(c, "done")
    c.act("done")
    c.stop()
    c = make(tmp_path, None)
    c.look()
    assert c.view()["screen"] == "empty"
    assert c.forget_drive_copies() == 12 and c.view()["screen"] == "setup"


def test_pause_stops_and_goes_on(tmp_path, s3, running):
    headset(tmp_path / "data" / "inbox", "HB-0041", "a"), headset(tmp_path / "data" / "inbox", "HB-0042", "a")
    c = make(tmp_path, s3)
    c.look()
    c.rate, c.net, c.rate_at = 1e9, "ok", time.monotonic()
    c.act("upload")
    c.act("pause")
    time.sleep(0.4)
    n = len(keys(s3))
    time.sleep(0.4)
    assert len(keys(s3)) == n < 12 and c.view()["paused"]
    running(c)
    c.act("pause")
    until(c, "done")


@pytest.mark.parametrize("code,status,want", [("AccessDenied", 403, "access"), ("RequestTimeTooSkewed", 403, "clock"), ("NoSuchBucket", 404, "access"),
                                              ("SlowDown", 503, None), ("InternalError", 500, None)])
def test_a_refusal_is_told_apart_from_a_lost_connection(s3, monkeypatch, code, status, want):
    from botocore.exceptions import ClientError

    def refuse(**kw):
        raise ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "PutObject")
    monkeypatch.setattr(s3.s3, "put_object", refuse)
    with pytest.raises(Blocked if want else Offline) as e:
        s3.put_json("k", {})
    assert not want or e.value.code == want


def test_no_answer_at_all_is_offline(s3):
    c = S3Cloud({"bucket": "b", "site": "s", "region": "us-east-1", "endpoint": "http://127.0.0.1:9"})
    with pytest.raises(Offline):
        c.put_json("k", {})


def test_the_speed_check_measures(s3):
    assert s3.speed(least_s=0.05) > 1e5


# ------------------------------------------------------------- which screen
@pytest.mark.parametrize("net,rate,screen", [("unknown", None, "checking"), ("offline", None, "nointernet"), ("blocked", None, "problem"),
                                             ("ok", 1e9, "found"), ("ok", 1.0, "slow")])
def test_the_internet_decides_the_screen(tmp_path, s3, net, rate, screen):
    headset(tmp_path / "data" / "inbox", "HB-0041", "a"), headset(tmp_path / "data" / "inbox", "HB-0042", "a")
    c = make(tmp_path, s3)
    c.look()
    c.net, c.rate, c.slow_hours = net, rate, 0.1
    assert c.view()["screen"] == screen


def test_a_laptop_without_a_key_can_still_copy(tmp_path, running):
    headset(tmp_path / "data" / "inbox", "HB-0041", "a"), headset(tmp_path / "data" / "inbox", "HB-0042", "a")
    usb = tmp_path / "usb"
    c = running(make(tmp_path, None, lambda: [usb] if usb.exists() else []))
    until(c, "setup")
    c.act("copy")
    until(c, "drive")
    usb.mkdir()                                         # plugging it in is all it takes
    until(c, "done")
    got = sorted(p.name for p in (usb / DRIVE_FOLDER).rglob("HB-*") if p.is_file())
    assert got == sorted(p.name for p in (tmp_path / "data" / "inbox").iterdir())
    for p in (usb / DRIVE_FOLDER).rglob("HB-*.mp4"):
        assert p.read_bytes() == (tmp_path / "data" / "inbox" / p.name).read_bytes()
    assert len(list((usb / DRIVE_FOLDER / "site-1" / "_lists").iterdir())) == 1


@pytest.fixture
def copying(tmp_path, running):
    """A pair on its way to a drive. ``go(copier)`` starts it."""
    headset(tmp_path / "data" / "inbox", "HB-0041", "a"), headset(tmp_path / "data" / "inbox", "HB-0042", "a")
    usb = tmp_path / "usb"
    usb.mkdir()

    def go(**kw):
        c = running(make(tmp_path, None, **kw))
        until(c, "setup")
        c.act("copy")
        c.act("drive", path=str(usb))
        return c, usb
    return go


def test_a_drive_pulled_out_half_way(copying, tmp_path):
    away, n = tmp_path / "away", []

    def copier(src, dst, tick):
        n.append(1)
        if len(n) == 5:
            os.rename(tmp_path / "usb", away)
        return courier_mod._copy_checked(src, dst, tick)
    c, usb = copying(copier=copier)
    until(c, "drivegone")
    os.rename(away, usb)
    until(c, "done")
    assert len([p for p in (usb / DRIVE_FOLDER).rglob("HB-*") if p.is_file()]) == 12
    assert not list(usb.rglob("*.part"))


@pytest.mark.parametrize("no,code", [(errno.ENOSPC, "full"), (errno.EIO, "drive")])
def test_a_drive_that_fails_says_why_and_another_one_can_be_used(copying, tmp_path, no, code):
    bad = [True]

    def copier(src, dst, tick):
        if bad:
            raise OSError(no, "x")
        return courier_mod._copy_checked(src, dst, tick)
    c, usb = copying(copier=copier)
    assert until(c, "problem")["why"]["code"] == code
    bad.clear()
    other = tmp_path / "other"
    other.mkdir()
    c.act("copy")
    c.act("drive", path=str(other))
    until(c, "done")
    assert len([p for p in other.rglob("HB-*") if p.is_file()]) == 12


def test_a_file_already_on_the_drive_is_never_written_over(copying, tmp_path):
    there = tmp_path / "usb" / DRIVE_FOLDER / "site-1" / "2026-09-21" / "HB-0041" / "HB-0041_work_p1_L.mp4"
    there.parent.mkdir(parents=True)
    there.write_bytes(b"older footage")
    c, usb = copying()
    until(c, "done")
    assert there.read_bytes() == b"older footage" and len(list(there.parent.glob("*/HB-0041_work_p1_L.mp4"))) == 1


def test_a_drive_that_is_too_small_or_holds_the_recordings_is_turned_down(tmp_path):
    headset(tmp_path / "data" / "inbox", "HB-0041", "a"), headset(tmp_path / "data" / "inbox", "HB-0042", "a")
    for kw, word in (({"free": lambda p: 1000}, "bigger"), ({"same_disk": lambda a, b: True}, "different")):
        c = make(tmp_path, None, **kw)
        c.look()
        c.act("copy")
        c.act("drive", path=str(tmp_path))
        assert word in c.view()["notice"] and c.view()["screen"] == "drive"


# ------------------------------------------------------------- the page and the set-up
@pytest.fixture
def page(tmp_path):
    c = make(tmp_path, None)
    c.look()
    srv = Server(("127.0.0.1", 0), make_handler(c, pick=lambda t: ""))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def ask(method, path, **headers):
        h = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        h.request(method, path, headers={"Host": f"127.0.0.1:{port}", **headers})
        r = h.getresponse()
        return r.status, r.read()
    yield ask
    srv.shutdown()


def test_only_the_page_itself_can_press_buttons(page):
    ok = {"X-Duet": "1"}
    assert page("GET", "/")[0] == page("GET", "/figtree.woff2")[0] == page("GET", "/api/view")[0] == 200
    assert page("POST", "/api/do/retry", **ok)[0] == 200
    assert page("POST", "/api/do/retry")[0] == 403                                      # a form on another site
    assert page("POST", "/api/do/retry", Origin="https://evil.example", **ok)[0] == 403
    assert page("GET", "/api/view", Host="evil.example")[0] == 403                      # a name pointed at this computer
    assert page("POST", "/api/do/stop", **ok)[0] == page("GET", "/../cli.py")[0] == 404


def test_the_key_is_kept_out_of_the_data_folder(tmp_path):
    home = tmp_path / "home"
    (home / ".aws").mkdir(parents=True)
    (home / ".aws" / "credentials").write_text("[default]\naws_access_key_id = mine\n")
    save_setup(tmp_path / "data", "b", "ap-south-1", "nepal-1", "", "AKIA", "s3cret%", home=home)
    assert config(tmp_path / "data")["site"] == "nepal-1"
    assert not any("s3cret" in p.read_text() for p in (tmp_path / "data").rglob("*") if p.is_file())
    cred = home / ".aws" / "credentials"
    assert "mine" in cred.read_text() and "s3cret%" in cred.read_text()
    if os.name != "nt":
        assert cred.stat().st_mode & 0o77 == 0
    with pytest.raises(ValueError):
        save_setup(tmp_path / "data", "b", "r", "../up")
