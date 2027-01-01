"""Sending files to S3 in pieces, so that a lost connection or a power cut costs one piece and not the file.

The laptop's key only needs to add files. It cannot read, list, change or delete anything (see docs/uploader.md).
S3 checks every piece against a SHA-256 made here before it accepts it, and refuses to write over a file
that is already there.
"""
from __future__ import annotations

import base64
import concurrent.futures as cf
import hashlib
import json
import os
import time
from pathlib import Path

from .fleet import write_json

PART = 16 << 20                 # 16 MB
MAX_PARTS = 9000                # S3 stops at 10,000
WORKERS = 8                     # pieces on the way at once: one at a time is slow over a long distance
PROFILE = "duet-upload"         # the name of the key in ~/.aws/credentials


class Offline(Exception):
    """No answer. Try again later; nothing is wrong."""


class Blocked(Exception):
    """Trying again will not help until somebody fixes ``code``: setup, access, clock."""
    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code, self.detail = code, detail


class Exists(Exception):
    """A file with this name is already in the store."""


class SourceGone(Exception):
    """The file cannot be read any more: the headset or card was unplugged."""


class Unreadable(Exception):
    """The card is in, but this file cannot be read from it: the card is failing."""


class Changed(Exception):
    """The file is not the one that was looked at. Look again."""


class _Restart(Exception):
    """S3 no longer knows this upload."""


def _b64(data: bytes) -> str:
    return base64.b64encode(hashlib.sha256(data).digest()).decode()


class S3Cloud:
    fixed_rate = None

    def __init__(self, cfg: dict, part: int = PART, session=None):
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ProfileNotFound
        self.cfg, self.part = cfg, part
        self.bucket, self.site = cfg["bucket"], cfg["site"]
        self.prefix = cfg.get("prefix", "").strip("/") + "/" if cfg.get("prefix", "").strip("/") else ""
        try:
            if session is None:
                try:
                    session = boto3.Session(profile_name=PROFILE)
                except ProfileNotFound:
                    session = boto3.Session()               # keys given another way, for example in the environment
            self.s3 = session.client("s3", region_name=cfg.get("region") or None, endpoint_url=cfg.get("endpoint") or None, config=Config(
                connect_timeout=10, read_timeout=60, max_pool_connections=2 * WORKERS, retries={"mode": "standard", "max_attempts": 3}))
        except BotoCoreError as e:
            raise Blocked("setup", str(e)) from None
        self.pool = cf.ThreadPoolExecutor(WORKERS, thread_name_prefix="part")

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    # talking to S3 ---------------------------------------------------
    def _call(self, name: str, **kw):
        from botocore import exceptions as bx
        try:
            return getattr(self.s3, name)(Bucket=self.bucket, **kw)
        except bx.ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            if code == "PreconditionFailed" or status == 412:
                raise Exists(kw.get("Key")) from None
            if code == "NoSuchUpload":
                raise _Restart from None
            if code in ("RequestTimeTooSkewed", "RequestExpired"):
                raise Blocked("clock", str(e)) from None
            if status >= 500 or status in (408, 409, 429) or code in ("RequestTimeout", "SlowDown", "Throttling", "BadDigest",
                                                                      "XAmzContentChecksumMismatch", "XAmzContentSHA256Mismatch"):
                raise Offline(str(e)) from None
            raise Blocked("access", str(e)) from None
        except (bx.NoCredentialsError, bx.PartialCredentialsError, bx.NoRegionError, bx.ParamValidationError, bx.InvalidRegionError) as e:
            raise Blocked("setup", str(e)) from None
        except (bx.HTTPClientError, bx.BotoCoreError, OSError) as e:
            raise Offline(str(e)) from None

    def speed(self, least_s: float = 1.5) -> float:
        """Upload speed in bytes a second, measured by uploading noise. Overwrites its own few test files."""
        size = 64 << 10
        while True:
            t = time.monotonic()
            jobs = [self.pool.submit(self._call, "put_object", Key=f"{self.prefix}_speedtest/{self.site}/{i}", Body=os.urandom(size))
                    for i in range(WORKERS)]
            for j in jobs:
                j.result()
            took = max(time.monotonic() - t, 1e-3)
            if took >= least_s or size >= 8 << 20:
                return size * WORKERS / took
            size = min(int(size * min(max(2, 1.3 * least_s / took), 8)), 8 << 20)

    def put_json(self, key: str, data: dict) -> None:
        body = json.dumps(data, indent=1).encode()
        self._call("put_object", Key=self.prefix + key, Body=body, ChecksumSHA256=_b64(body), ContentType="application/json")

    def send(self, item, key: str, notes: Path, on_bytes, gate) -> dict:
        """Upload one file. ``notes`` is where the finished pieces are written down, so this can stop anywhere and
        go on later. ``on_bytes(total)`` hears how much is there. ``gate()`` runs before every piece: it waits
        while paused, and raises to stop."""
        for name in (key, _aside(key, item.fp)):
            try:
                return self._send(item, self.prefix + name, notes, on_bytes, gate)
            except Exists:                                  # another file has this name, or the notes of this one were lost
                notes.unlink(missing_ok=True)
        return {"key": self.prefix + _aside(key, item.fp), "already": True}     # that name holds the fingerprint: it is this very file

    def _send(self, item, key: str, notes: Path, on_bytes, gate) -> dict:
        size = item.size
        if size <= self.part:
            gate()
            body = _read(item, 0, size)
            _same(item)
            r = self._call("put_object", Key=key, Body=body, ChecksumSHA256=_b64(body), IfNoneMatch="*")
            on_bytes(size)
            return {"key": key, "sha256": hashlib.sha256(body).hexdigest(), "etag": r.get("ETag")}
        try:
            n = json.loads(notes.read_text(encoding="utf-8"))
            ok = n["key"] == key and n["size"] == size and n["fp"] == item.fp
        except (OSError, ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            gate()
            up = self._call("create_multipart_upload", Key=key, ChecksumAlgorithm="SHA256")
            n = {"key": key, "size": size, "fp": item.fp, "upload_id": up["UploadId"], "part": max(self.part, -(-size // MAX_PARTS)), "parts": {}}
            write_json(notes, n)
        step, count = n["part"], -(-size // n["part"])
        length = lambda i: min(step, size - (i - 1) * step)
        have = sum(length(int(i)) for i in n["parts"])
        on_bytes(have)
        stop = []

        def one(i: int):
            if stop:
                return None
            gate()
            body = _read(item, (i - 1) * step, length(i))
            sha = _b64(body)
            r = self._call("upload_part", Key=key, UploadId=n["upload_id"], PartNumber=i, Body=body, ChecksumSHA256=sha)
            return i, r["ETag"], sha

        todo, flying, failed = [i for i in range(1, count + 1) if str(i) not in n["parts"]], set(), None
        while flying or (todo and not failed):
            while todo and not failed and len(flying) < WORKERS:
                flying.add(self.pool.submit(one, todo.pop(0)))
            done, flying = cf.wait(flying, return_when=cf.FIRST_COMPLETED)
            for f in done:
                if f.exception():
                    failed = failed or f.exception()
                    stop.append(1)
                elif f.result():                            # a piece that made it counts even when another one failed
                    i, etag, sha = f.result()
                    n["parts"][str(i)] = [etag, sha]
                    have += length(i)
            write_json(notes, n)
            on_bytes(have)
        try:
            if failed:
                raise failed
            _same(item)
            r = self._call("complete_multipart_upload", Key=key, UploadId=n["upload_id"], IfNoneMatch="*", MultipartUpload={
                "Parts": [{"PartNumber": i, "ETag": n["parts"][str(i)][0], "ChecksumSHA256": n["parts"][str(i)][1]} for i in range(1, count + 1)]})
        except (_Restart, Changed):
            notes.unlink(missing_ok=True)
            raise Changed(item.name) from None
        notes.unlink(missing_ok=True)
        whole = hashlib.sha256(b"".join(base64.b64decode(n["parts"][str(i)][1]) for i in range(1, count + 1))).hexdigest()
        return {"key": key, "part_bytes": step, "sha256_of_part_sha256s": whole, "etag": r.get("ETag")}


def _aside(key: str, fp: str) -> str:
    folder, _, name = key.rpartition("/")
    return f"{folder}/{fp}/{name}"


def _read(item, at: int, n: int) -> bytes:
    for last in (False, True):
        try:
            with open(item.path, "rb") as fh:
                fh.seek(at)
                data = fh.read(n)
            break
        except OSError as e:
            if not last:
                time.sleep(1.0)         # one that is being pulled out is gone by then, and a loose one gets a second try
            elif os.path.exists(item.path):
                raise Unreadable(str(e)) from e
            if not os.path.exists(item.path):
                raise SourceGone(item.serial) from e
    if len(data) != n:
        raise Changed(item.name)
    return data


def _same(item) -> None:
    try:
        st = os.stat(item.path)
    except OSError as e:
        raise SourceGone(item.serial) from e
    if (st.st_size, st.st_mtime_ns) != (item.size, item.mtime_ns):
        raise Changed(item.name)
