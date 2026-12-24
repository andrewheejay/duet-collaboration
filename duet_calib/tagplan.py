"""One marker family for everything, split into three id ranges.

AprilTag 36h11 has 587 tags (ids 0 to 586). The calibration board, the
headband tags and the phone sync code all use it, each in its own range, so
one detector reads everything and no id can ever mean two things::

    0 to 43      the markers inside the 11 x 8 ChArUco calibration board
    50 to 149    headband tags, one per headset (100 headsets per site)
    150 to 586   the phone sync code (437 codes, one every 70 ms)

No OpenCV in here, so the fleet bookkeeping can import it.
"""
from __future__ import annotations

FAMILY = "DICT_APRILTAG_36h11"     # the name OpenCV knows it by
FAMILY_NAME = "tag36h11"           # the name AprilTag tools (and duetv0) know it by
N_IDS = 587
BOARD_IDS = range(0, 44)
HEADBAND_IDS = range(50, 150)
SYNC_IDS = range(150, 587)
DEFAULT_TAG_MM = 80.0              # black square edge of a printed headband tag


def assign_tags(existing: dict[str, int], serials) -> dict[str, int]:
    """``existing`` plus the lowest free headband id for every serial not in it yet.

    Ids already on file never change (the tag is glued to the headset). When
    the ids run out, the serials that are last in sorted order get none and
    are simply absent from the result: the caller decides what that means."""
    out = dict(existing)
    used = set(out.values())
    free = iter([i for i in HEADBAND_IDS if i not in used])
    for s in sorted(set(serials) - set(out)):
        i = next(free, None)
        if i is None:
            break
        out[s] = i
    return out


NO_FREE_ID = (f"all {len(HEADBAND_IDS)} headband tag ids are in use. Clear the id of a headset that is gone "
              "on the Setup page to free one")
