"""Headband AprilTags: print them, find them, and measure where they are.

Every headset wears one AprilTag (family tag36h11, an id from
``tagplan.HEADBAND_IDS``) on the front of the headband. When two workers look
at each other, each headset's calibrated stereo cameras see the partner's
tag, and its four corners give where the partner's head is: distance,
direction, and (less precisely) which way it faces.

Conventions (the same as AprilTag 3 and the duetv0 pipeline)
-----------------------------------------------------------
- Tags are printed in the official AprilRobotics orientation. OpenCV's
  bitmaps for this family are those rotated by 180 degrees, so they are
  rotated back here. A tag is upright when its printed label is at the bottom.
- Tag size is the edge of the black square.
- Tag frame: origin at the tag centre, X to the right, Y down, Z into the tag
  face, for a viewer looking at the upright tag. A tag squarely facing a
  camera therefore has the same axes as the camera (identity rotation).
- A pose is ``T_cam_tag``: it takes tag coordinates to the LEFT camera frame
  of the headset that saw it (x right, y down, z forward, metres).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .tagplan import DEFAULT_TAG_MM, FAMILY, FAMILY_NAME, HEADBAND_IDS, N_IDS

CELLS = 8  # 6 x 6 data bits plus the black border, across the black square


def family_dictionary():
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, FAMILY))


# --------------------------------------------------------------------------
# Images and the printable sheet
# --------------------------------------------------------------------------
def tag_cells(tag_id: int) -> np.ndarray:
    """The tag as an 8 x 8 array (0 black, 255 white), official orientation."""
    if not 0 <= tag_id < N_IDS:
        raise ValueError(f"{FAMILY_NAME} has ids 0 to {N_IDS - 1}, not {tag_id}")
    img = cv2.aruco.generateImageMarker(family_dictionary(), int(tag_id), CELLS, borderBits=1)
    return cv2.rotate(img, cv2.ROTATE_180)


def tag_image(tag_id: int, cell_px: int = 40, quiet_cells: int = 2) -> np.ndarray:
    """The tag with a white quiet zone around it, ``cell_px`` pixels per cell."""
    img = np.kron(tag_cells(tag_id), np.ones((cell_px, cell_px), np.uint8))
    q = quiet_cells * cell_px
    return cv2.copyMakeBorder(img, q, q, q, q, cv2.BORDER_CONSTANT, value=255)


def sheet_layout(n_tags: int, size_mm: float, page: str = "A4") -> dict:
    """Where each tag goes on the page (all in mm, origin top-left of the page).

    One block per tag: the black square, a white quiet zone one cell wide,
    5 mm more for the label, then the cut line."""
    pages = {"A4": (210.0, 297.0), "LETTER": (215.9, 279.4), "A3": (297.0, 420.0)}
    if page.upper() not in pages:
        raise ValueError(f"page must be one of {', '.join(pages)}")
    pw, ph = pages[page.upper()]
    quiet, extra, margin, gap, footer = size_mm / CELLS, 5.0, 12.0, 6.0, 22.0
    block = size_mm + 2 * (quiet + extra)
    cols = int((pw - 2 * margin + gap) // (block + gap))
    rows = int((ph - 2 * margin - footer + gap) // (block + gap))
    if cols < 1 or rows < 1:
        raise ValueError(f"a {size_mm:.0f} mm tag does not fit on {page} with its margins; use a bigger page or a smaller tag")
    x0 = (pw - (cols * block + (cols - 1) * gap)) / 2
    slots = []
    for k in range(n_tags):
        r, c = divmod(k % (rows * cols), cols)
        bx, by = x0 + c * (block + gap), margin + r * (block + gap)
        slots.append({"page": k // (rows * cols), "block_x": bx, "block_y": by,
                      "x": bx + quiet + extra, "y": by + quiet + extra})
    return {"page_mm": (pw, ph), "block_mm": block, "per_page": rows * cols, "slots": slots,
            "footer_y": ph - margin - footer + 8.0, "margin": margin}


def write_tag_sheet(tags: dict[str, int], out_pdf: str | Path, size_mm: float = DEFAULT_TAG_MM, page: str = "A4") -> Path:
    """Write a PDF with one headband tag per headset at exact physical size.

    ``tags`` maps headset serial -> tag id. Every page carries a 100 mm check
    line: if it does not measure 100.0 mm on paper the printer scaled the
    page, so measure a tag's black square and enter that size in Setup."""
    from PIL import Image
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfgen import canvas

    if not tags:
        raise ValueError("no headsets to print tags for")
    bad = {s: i for s, i in tags.items() if i not in HEADBAND_IDS}
    if bad:
        raise ValueError(f"headband tag ids are {HEADBAND_IDS.start} to {HEADBAND_IDS.stop - 1}; got {bad}")
    items = sorted(tags.items())
    lay = sheet_layout(len(items), size_mm, page)
    pw, ph = lay["page_mm"]
    out_pdf = Path(out_pdf)
    # pageCompression=0 keeps the placement readable in the file, so a test can check the printed size.
    c = canvas.Canvas(str(out_pdf), pagesize=(pw * mm, ph * mm), pageCompression=0)
    Y = lambda y_top: (ph - y_top) * mm            # our y runs down the page, PDF's runs up

    def footer():
        x, y = lay["margin"], lay["footer_y"]
        c.setStrokeGray(0)
        c.setDash()
        c.setLineWidth(0.6)
        c.line(x * mm, Y(y), (x + 100) * mm, Y(y))
        for xx in (x, x + 100):
            c.line(xx * mm, Y(y - 2), xx * mm, Y(y + 2))
        c.setFont("Helvetica", 8)
        c.drawString((x + 102) * mm, Y(y + 1), "This line must measure 100.0 mm.")
        c.drawString(x * mm, Y(y + 6), f"Duet headband tags, AprilTag {FAMILY_NAME}, black square {size_mm:g} mm. "
                                       "Print at 100% / Actual size on matte paper.")
        c.drawString(x * mm, Y(y + 10), "Cut on the dashed line, keep the white border, glue flat with the label at the bottom. "
                                        "Measure the black square with calipers.")

    for k, ((serial, tag_id), slot) in enumerate(zip(items, lay["slots"])):
        if k and k % lay["per_page"] == 0:
            footer()
            c.showPage()
        b = lay["block_mm"]
        c.setStrokeGray(0.55)
        c.setLineWidth(0.4)
        c.setDash(2, 2)
        c.rect(slot["block_x"] * mm, Y(slot["block_y"] + b), b * mm, b * mm)
        img = Image.fromarray(tag_image(tag_id, cell_px=100, quiet_cells=0))
        c.drawImage(ImageReader(img), slot["x"] * mm, Y(slot["y"] + size_mm), width=size_mm * mm, height=size_mm * mm)
        c.setFillGray(0)
        label = f"{serial}   {FAMILY_NAME} id {tag_id}   {size_mm:g} mm   this edge down"
        # Below about 46 mm the label is wider than the block: shrink it, so cutting on the dashed line keeps all of it.
        c.setFont("Helvetica-Bold", min(8.0, 8.0 * (b - 2) * mm / stringWidth(label, "Helvetica-Bold", 8)))
        c.drawCentredString((slot["block_x"] + b / 2) * mm, Y(slot["block_y"] + b - 1.6), label)
    footer()
    c.showPage()
    c.save()
    return out_pdf


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
class TagDetector:
    """Finds headband tags in an image.

    ``detect`` returns ``{tag id: 4 x 2 corners}`` ordered top-left, top-right,
    bottom-right, bottom-left of the upright printed tag.

    Two passes. A fast pass over the whole frame finds the tags. Then each tag
    is cut out, enlarged until it is about ``refine_px`` across, and its
    corners are found again by fitting a line to each edge (OpenCV's AprilTag
    refinement). Plain corner refinement pulls the corners of a small blurred
    tag inwards, which made tags read about 1% too far away; the edge fit does
    not, and running it on the cut-out keeps it fast. A tag whose edges cannot
    be fitted at any enlargement is left out, so nothing returned comes from
    the rough first pass.

    How precise (synthetic pictures, 80 mm tag at 1 to 1.5 m): about 0.05 to
    0.1 px for a tag rolled 5 degrees or more. A level tag, its edges along
    the pixel rows, reads 0.3 to 0.5 px off, which is 2 to 4 mm of position
    and up to 2.3% of tag size at 1.5 m."""

    def __init__(self, ids: Iterable[int] = HEADBAND_IDS, refine_px: float = 96.0):
        self.ids, self.refine_px = set(ids), refine_px
        self.fast = cv2.aruco.ArucoDetector(family_dictionary(), cv2.aruco.DetectorParameters())
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.fine = cv2.aruco.ArucoDetector(family_dictionary(), p)

    def _refine(self, gray: np.ndarray, quad: np.ndarray, tag_id: int) -> np.ndarray | None:
        edge = float(np.mean(np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)))
        pad = max(0.6 * edge, 10.0)
        x0, y0 = np.maximum(np.floor(quad.min(0) - pad).astype(int), 0)
        x1, y1 = np.ceil(quad.max(0) + pad).astype(int)
        crop = gray[y0:y1, x0:x1]
        # Enlarging also enlarges the blur, and the edge fit finds no square once an edge is about
        # 5 px soft. So on a soft picture the largest enlargement fails where a smaller one works:
        # try each in turn, down to the cut-out as it is. The first-pass corners are never used
        # instead (they sit inside the true edge and read the tag 1 to 2.5% too far).
        for scale in range(int(np.clip(np.ceil(self.refine_px / max(edge, 1e-6)), 1, 4)), 0, -1):
            big = crop if scale == 1 else cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            corners, ids, _ = self.fine.detectMarkers(big)
            for c, i in zip(corners, np.asarray(ids).reshape(-1) if ids is not None else ()):
                if int(i) == tag_id:
                    # OpenCV's AprilTag refinement reports corners with pixel *edges* on the integers
                    # (half a pixel more than every other OpenCV corner). So the cut-out's edge
                    # coordinate divides straight by the scale, and one half pixel comes off to get
                    # back to pixel centres, which is what the calibration uses.
                    return c.reshape(4, 2).astype(np.float64) / scale - 0.5 + [x0, y0]
        return None

    def detect(self, img: np.ndarray) -> dict[int, np.ndarray]:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.fast.detectMarkers(gray)
        out = {}
        if ids is not None:
            for c, i in zip(corners, np.asarray(ids).reshape(-1)):
                if int(i) not in self.ids:
                    continue
                q = self._refine(gray, c.reshape(4, 2), int(i))
                if q is not None:
                    # OpenCV orders corners for its own (rotated) bitmap; put them back in print order.
                    out[int(i)] = q[[2, 3, 0, 1]]
        return out


# --------------------------------------------------------------------------
# Pose
# --------------------------------------------------------------------------
def model_points(size_m: float) -> np.ndarray:
    """The four corners in the tag frame, in the order ``TagDetector`` returns them."""
    h = size_m / 2
    return np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], float)


@dataclass
class TagPose:
    R: np.ndarray         # 3 x 3, tag axes in the left camera frame
    t: np.ndarray         # (3,), tag centre in the left camera frame, metres
    rms_px: float         # how well a flat square of the given size explains the corners
    cams: int             # 1 or 2 cameras used
    size_ratio: float | None = None   # real tag size / assumed size, from stereo depth; None with one camera

    @property
    def range_m(self) -> float:
        return float(np.linalg.norm(self.t))

    @property
    def facing_deg(self) -> float:
        """0 when the tag squarely faces the camera, 90 when seen edge-on."""
        return float(np.degrees(np.arccos(np.clip(self.R[:, 2] @ self.t / max(self.range_m, 1e-9), -1, 1))))


def _project(p, obj, cams):
    """The tag corners projected into every camera, stacked. cams: (K, D, R, T) per camera."""
    Rt = cv2.Rodrigues(p[:3].reshape(3, 1))[0]
    out = []
    for K, D, R, T in cams:
        rv = cv2.Rodrigues(R @ Rt)[0]
        out.append(cv2.projectPoints(obj, rv, R @ p[3:].reshape(3, 1) + T, K, D)[0].reshape(-1, 2))
    return np.concatenate(out).ravel()


def _refine(p0, obj, cams, meas, iters: int = 25):
    """Levenberg-Marquardt on the reprojection error over all cameras (6 unknowns)."""
    p = np.asarray(p0, float).copy()
    r = _project(p, obj, cams) - meas
    cost, lam = float(r @ r), 1e-3
    for _ in range(iters):
        J = np.empty((len(r), 6))
        for k in range(6):
            d = np.zeros(6)
            d[k] = 1e-6
            J[:, k] = (_project(p + d, obj, cams) - meas - r) / 1e-6
        A, g = J.T @ J, J.T @ r
        try:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
        except np.linalg.LinAlgError:
            break
        r2 = _project(p + step, obj, cams) - meas
        c2 = float(r2 @ r2)
        if c2 < cost:
            done = cost - c2 < 1e-12
            p, r, cost, lam = p + step, r2, c2, lam * 0.3
            if done:
                break
        else:
            lam *= 10
            if lam > 1e8:
                break
    return p, cost


def tag_pose(left: np.ndarray | None, right: np.ndarray | None, size_m: float, cal: dict) -> TagPose | None:
    """Pose of one tag from its corners in the left and/or right camera.

    With both cameras the pose is fitted to all eight corners at once. A flat
    tag seen small has two tilts that look almost the same (the planar
    ambiguity); both are tried in both cameras and the best joint fit wins.
    ``cal`` is a loaded calibration (``calibrate.load_calibration``)."""
    obj = model_points(size_m)
    I3, Z3 = np.eye(3), np.zeros((3, 1))
    R, T = cal["stereo"]["R"], cal["stereo"]["T_m"]
    cams, meas, seeds = [], [], []
    for c, side, Rc, Tc in ((left, "left", I3, Z3), (right, "right", R, T)):
        if c is None:
            continue
        K, D = cal[side]["K"], cal[side]["D"]
        cams.append((K, D, Rc, Tc))
        meas.append(np.asarray(c, float).ravel())
        try:
            _, rvs, tvs, _ = cv2.solvePnPGeneric(obj, np.asarray(c, float).reshape(-1, 1, 2), K, D, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            continue
        for rv, tv in zip(rvs, tvs):
            Rt = Rc.T @ cv2.Rodrigues(rv)[0]                      # into the left camera frame
            seeds.append(np.concatenate([cv2.Rodrigues(Rt)[0].ravel(), (Rc.T @ (tv.reshape(3, 1) - Tc)).ravel()]))
    # OpenCV's IPPE answers NaN (it does not raise) for a few perfectly good squares, and NaN gets past
    # every "is it too big" test further on. So only finite numbers go in, and only finite ones come out.
    seeds = [s for s in seeds if np.all(np.isfinite(s))]
    if not seeds:
        return None
    meas = np.concatenate(meas)
    fits = [(p, cost) for p, cost in (_refine(s, obj, cams, meas) for s in seeds) if np.all(np.isfinite(p)) and np.isfinite(cost)]
    if not fits:
        return None
    p, cost = min(fits, key=lambda x: x[1])
    if p[5] <= 0:
        return None
    pose = TagPose(cv2.Rodrigues(p[:3].reshape(3, 1))[0], p[3:].copy(), float(np.sqrt(cost / (len(meas) / 2))), len(cams))
    if left is not None and right is not None:
        pose.size_ratio = _size_ratio(left, right, obj, cal)
    return pose


def _undistorted(corners, K, D) -> np.ndarray | None:
    """Pixel corners -> the same points with the lens distortion taken out (x/z, y/z).

    Taking distortion out is iterative, and OpenCV's default of 5 rounds is not enough far off the
    axis of a wide lens (an 80 mm tag read 85 mm there). So it runs until it settles, and the answer
    is checked by putting the distortion back: where the lens model folds over it never settles,
    and that is None, not a wrong number."""
    px = np.asarray(corners, float).reshape(-1, 1, 2)
    x = cv2.undistortPoints(px, K, D, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-10)).reshape(-1, 2)
    back = cv2.projectPoints(np.column_stack([x, np.ones(len(x))]), np.zeros(3), np.zeros(3), K, D)[0]
    return x if np.all(np.isfinite(back)) and np.abs(back - px).max() < 0.05 else None


def _size_ratio(left, right, obj, cal) -> float | None:
    """Real tag size / assumed size.

    One camera only knows distance per unit of tag size. Two cameras measure
    the distance outright (from the calibrated baseline). Their ratio is the
    tag's true size over the size we assumed, so a tag printed at the wrong
    scale shows up here."""
    xl = _undistorted(left, cal["left"]["K"], cal["left"]["D"])
    xr = _undistorted(right, cal["right"]["K"], cal["right"]["D"])
    if xl is None or xr is None:
        return None
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([cal["stereo"]["R"], cal["stereo"]["T_m"]])
    X = cv2.triangulatePoints(P1, P2, xl.T, xr.T)
    if np.any(np.abs(X[3]) < 1e-12):
        return None
    centre = (X[:3] / X[3]).mean(1)
    try:
        ok, rv, tv = cv2.solvePnP(obj, xl.reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    d_mono = float(np.linalg.norm(tv)) if ok else 0.0
    ratio = float(np.linalg.norm(centre) / d_mono) if d_mono > 0 else np.nan
    if not np.isfinite(ratio) or centre[2] <= 0:      # IPPE can answer NaN without raising
        return None
    return ratio


def measure_tags(frames: Iterable[tuple[int, float, np.ndarray, np.ndarray]], cal: dict, size_m: float,
                 ids: Iterable[int] = HEADBAND_IDS, progress=None, partner: int | None = None) -> dict:
    """Find and locate every headband tag in a stereo recording.

    Returns ``{"frames": n, "tags": {id: [observation, ...]}}``; one
    observation per frame the tag was seen in (by either camera).

    ``progress(k, n)`` is called per frame with how many frames tag ``partner``
    (the id the partner wears) was read in so far; with no ``partner``, the
    most-read tag."""
    det = TagDetector(ids)
    tags: dict[int, list[dict]] = {}
    n = 0
    want = tuple(int(v) for v in cal["image_size"]) if cal.get("image_size") else None
    for k, (i, t, L, R) in enumerate(frames):
        if n == 0 and want is not None:
            for name, img in (("left", L), ("right", R)):
                got = (img.shape[1], img.shape[0])
                if got != want:   # a scaled clip would read every distance wrong and blame the tag
                    raise ValueError(f"the {name} clip is {got[0]} x {got[1]} but this headset was calibrated at "
                                     f"{want[0]} x {want[1]}. Record at the calibrated resolution, or recalibrate at this one.")
        n += 1
        dl, dr = det.detect(L), det.detect(R)
        for tag_id in sorted(set(dl) | set(dr)):
            cl, cr = dl.get(tag_id), dr.get(tag_id)
            pose = tag_pose(cl, cr, size_m, cal)
            if pose is None:
                continue
            c = cl if cl is not None else cr
            edge = float(np.mean(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)))
            tags.setdefault(tag_id, []).append({
                "frame": int(i), "t": float(t), "t_m": pose.t.tolist(),
                "rvec": cv2.Rodrigues(pose.R)[0].ravel().tolist(), "rms_px": pose.rms_px, "edge_px": edge,
                "cams": pose.cams, "size_ratio": pose.size_ratio, "facing_deg": pose.facing_deg})
        if progress:
            progress(k, len(tags.get(partner, ())) if partner is not None else max((len(v) for v in tags.values()), default=0))
    return {"frames": n, "tags": tags}


# --------------------------------------------------------------------------
# The pair pose report
# --------------------------------------------------------------------------
@dataclass
class PoseThresholds:
    min_frames: int = 10              # frames in which the partner's tag must be read
    max_reproj_px: float = 2.0        # a flat square of the right size must explain the corners this well
    max_size_error: float = 0.03      # measured tag size may differ from the Setup value by this fraction
    range_note_m: float = 0.15        # the two directions disagreeing by more is noted, not failed
    # A tag other than the partner's is "the wrong tag" only where a partner stands: in view for this
    # share of the sampled frames, and its median direction this close to straight ahead. No distance
    # limit: workers may stand 2 to 3 m apart.
    wrong_tag_min_share: float = 0.5
    wrong_tag_max_deg: float = 30.0


HOW_TO_LOOK = "Stand 0.5 to 1.5 m apart and look at each other's headsets for 5 seconds."


def _summarise(obs: list[dict], size_mm: float) -> dict:
    P = np.array([o["t_m"] for o in obs])
    med = np.median(P, axis=0)
    rng = np.linalg.norm(P, axis=1)
    ratios = [o["size_ratio"] for o in obs if o["size_ratio"] is not None]
    return {
        "position_m": med.tolist(),
        "range_m": float(np.linalg.norm(med)),
        "range_min_m": float(rng.min()), "range_max_m": float(rng.max()),
        "right_deg": float(np.degrees(np.arctan2(med[0], med[2]))),
        "up_deg": float(np.degrees(np.arctan2(-med[1], np.hypot(med[0], med[2])))),
        "facing_deg": float(np.median([o["facing_deg"] for o in obs])),
        "reproj_px": float(np.median([o["rms_px"] for o in obs])),
        "tag_px": float(np.median([o["edge_px"] for o in obs])),
        "stereo_frames": len(ratios),
        "measured_tag_mm": float(size_mm * np.median(ratios)) if ratios else None,
    }


def _off_axis_deg(obs: list[dict]) -> float:
    """How far from straight ahead the tag was, as the angle of its median position."""
    med = np.median(np.array([o["t_m"] for o in obs]), axis=0)
    return float(np.degrees(np.arctan2(np.hypot(med[0], med[1]), med[2])))


def pose_report(views: list[dict], size_mm: float, th: PoseThresholds | None = None,
                owners: dict[int, str] | None = None) -> dict:
    """Score a pair pose check.

    ``views``: one entry per headset that recorded, each
    ``{"serial", "sees" (partner serial), "expected_tag", "measure" (from measure_tags)}``.
    ``owners`` (tag id -> serial) only makes the wrong-tag message more helpful.

    Three outcomes, the same split as the board check:
    - the partner's tag was not in view long enough: the workers do it again;
    - the tags were measured and are right: pass;
    - something was measured that a redo cannot fix (a different tag where the
      partner's should be, tag size not what Setup says, tag not flat): a
      supervisor fixes it. This wins over a redo when one clip has each.

    "Where the partner's should be" is meant literally: the other tag has to be
    in view for at least half the clip and roughly straight ahead, and the
    partner's own tag never seen. Any other tag in the picture is someone from
    another pair, and the clip is a plain redo that names the tag.

    ``measured`` is False only for the plain redo.
    """
    th = th or PoseThresholds()
    owners = owners or {}
    out_views, faults, redo, notes, frames = {}, [], [], [], {}
    if not views:
        redo.append("no headset recorded a pose clip")
    names = [v["serial"] for v in views]
    if len(set(names)) != len(names):   # the report is keyed by serial: two views under one name would become one
        raise ValueError(f"two views have the same serial ({', '.join(names)}); each headset needs its own name")
    for v in views:
        me, other, want = v["serial"], v["sees"], int(v["expected_tag"])
        tags = v["measure"]["tags"]
        n_frames = v["measure"]["frames"]
        obs = tags.get(want, [])
        d = {"sees": other, "expected_tag": want, "frames": n_frames, "frames_with_tag": len(obs),
             "tags_seen": {str(k): len(o) for k, o in sorted(tags.items())}}
        if "pairing" in v:
            d["pairing"] = v["pairing"]
        if len(obs) >= th.min_frames:
            d.update(_summarise(obs, size_mm))
            frames[me] = [{k: o[k] for k in ("frame", "t", "t_m", "rvec", "rms_px", "cams")} for o in obs]
            if d["reproj_px"] > th.max_reproj_px:
                faults.append(f"{me}'s view of {other}'s tag does not fit a flat square ({d['reproj_px']:.1f} px, limit "
                              f"{th.max_reproj_px:g} px): the tag is curled or peeling, or {me}'s calibration is off")
            mm = d["measured_tag_mm"]
            if mm is None or d["stereo_frames"] < th.min_frames // 2:
                notes.append(f"{other}'s tag size was not checked: {me} had the tag in both cameras in only "
                             f"{d['stereo_frames']} of {len(obs)} frames")
            elif abs(mm / size_mm - 1) > th.max_size_error:
                # The size comes from comparing the two-camera distance with the one-camera
                # distance, so a tag of the wrong size and cameras that have moved look the same.
                faults.append(f"{other}'s tag reads {mm:.1f} mm in {me}'s cameras but Setup says {size_mm:g} mm. Measure "
                              "the black square with calipers: if it is not that size, correct the headband tag size or "
                              f"reprint at 100%. If it is, {me}'s cameras have moved or its calibration scale is off: "
                              f"run a board check on {me}")
        else:
            # Another tag only counts as "the wrong tag" when the partner's own tag was never seen
            # at all AND the other tag was where the partner would be. People from other pairs
            # stand in the picture all the time, a few metres off or to one side.
            others = sorted(((len(o), k) for k, o in tags.items() if k != want), reverse=True)
            name = lambda k: f"tag {k}" + (f" (assigned to {owners[k]})" if k in owners else "")
            partner_like = [k for n, k in others if n >= max(th.min_frames, th.wrong_tag_min_share * n_frames)
                            and _off_axis_deg(tags[k]) <= th.wrong_tag_max_deg]
            if partner_like and not obs:
                faults.append(f"{me} saw {name(partner_like[0])} and never {other}'s tag {want}. Either {other} is wearing "
                              f"the wrong tag, the tag list in Setup is wrong, or {me} and {other} were not partners here")
            elif n_frames < th.min_frames:
                redo.append(f"{me}'s clip gave only {n_frames} frames to look at, and {other}'s tag (id {want}) must be read "
                            f"in {th.min_frames}. Record the full 5 seconds. If the clip was that long, too many frames "
                            "are skipped: lower 'Use every Nth frame' in Setup (--step on the command line)")
            else:
                seen = f" It did read {name(others[0][1])} in {others[0][0]} frames; that is not {other}'s tag." if others else ""
                redo.append(f"{me} did not see {other}'s tag (id {want}) in enough frames: {len(obs)} of {n_frames}, "
                            f"need {th.min_frames}. {HOW_TO_LOOK}{seen}")
        out_views[me] = d
    rep = {"schema": "duet.pair_pose/1", "tag_family": FAMILY_NAME, "tag_size_mm": float(size_mm),
           "views": out_views, "thresholds": dict(th.__dict__),
           "how_to_use": "views[X].position_m is the centre of the partner's tag in X's left camera frame "
                         "(x right, y down, z forward, metres); frames[X] has it per frame with rvec (tag axes: "
                         "x right, y down, z into the tag)"}
    rngs = [d["range_m"] for d in out_views.values() if "range_m" in d]
    if len(rngs) == 2:
        rep["range_difference_m"] = abs(rngs[0] - rngs[1])
        if rep["range_difference_m"] > th.range_note_m:
            notes.append(f"the two headsets disagree on the distance by {rep['range_difference_m']:.2f} m; "
                         "the two clips were probably not recorded at the same moment")
    reasons = faults + redo
    rep.update(measured=bool(faults) or not redo, passed=not reasons, reasons=reasons, notes=notes, frames=frames)
    return rep
