"""``duetcal uploader --demo``: the real screens and the real job logic with made-up headsets.

Nothing is read, uploaded or copied. Transfers run about a thousand times faster than life, while the times
on the screen are what three real pairs would take.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from .cloud import Offline
from .courier import Courier
from .recordings import Item

KINDS = ("normal", "slow", "missing", "offline")
MBPS = {"slow": 10}
SECONDS = 25.0              # how long the whole demo transfer takes


class DemoFinder:
    def __init__(self, missing: bool):
        self.missing, self.folders, self.batch = missing, [], 0

    def sources(self):
        return []

    def scan(self) -> list[Item]:
        if not self.folders:
            return []
        out = []
        for n, minutes in enumerate((460, 460, 445, 445, 470, 470)):
            if self.missing and n == 5:
                continue
            s = f"HB-{41 + n:04d}"
            for kind, tag, size, secs in [("sync", f"d1start-{n // 2 + 1}", 20 << 20, None), *(("work", f"p{k:02d}", int(3.1e9), minutes * 60 / 16) for k in range(16))]:
                name = f"{s}_{kind}_{tag}_L.mp4"
                out.append(Item(f"/demo/{name}", name, s, kind, size, 0, "2026-01-01", f"{self.batch}-{name}", seconds=secs))
        return out


class DemoCloud:
    def __init__(self, kind: str):
        self.kind, self.fixed_rate = kind, MBPS.get(kind, 80) * 1e6 / 8
        self.down_until, self.dropped, self.total = 0.0, kind != "offline", 0.0
        self.copy_rate = 1e8
        self.there: dict[str, float] = {}

    def speed(self) -> float:
        time.sleep(1.5)
        return self.fixed_rate

    def put_json(self, key, data):
        pass

    def send(self, item, key, notes, on_bytes, gate) -> dict:
        n, t, step = self.there.get(item.fp, 0.0), time.monotonic(), 3e11 / SECONDS / 2
        while n < item.size:
            gate()
            if not self.dropped and self.total > 1.2e11:
                self.dropped, self.down_until = True, time.monotonic() + 12
            if time.monotonic() < self.down_until:
                raise Offline("demo")
            time.sleep(0.05)
            now = time.monotonic()
            d, t = (now - t) * step, now
            n, self.total = n + d, self.total + d
            self.there[item.fp] = n
            on_bytes(min(n, item.size))
        return {"key": key}


def demo_courier(kind: str = "normal"):
    """(courier, what stands in for the "choose a folder" window)."""
    tmp = Path(tempfile.mkdtemp(prefix="duet-demo-"))
    finder, cloud, drive = DemoFinder(kind == "missing"), DemoCloud(kind), tmp / "drive"
    drive.mkdir()

    class Demo(Courier):
        def _copy_one(self, job, item, key, there, gate):
            calm = DemoCloud("normal")
            return calm.send(item, key, None, there, gate)

        def do_folder(self, path):
            finder.batch += 1
            super().do_folder(path)

        def _look_in(self, path):
            return True

        def _write_manifest(self, job):
            pass

    c = Demo(tmp, cloud, finder, site="demo", scan_every_s=1.0, volumes=lambda: [], free=lambda p: 2e12)
    c.remembered = [["HB-0041", "HB-0042"], ["HB-0043", "HB-0044"], ["HB-0045", "HB-0046"]]
    return c, lambda title: str(drive)
