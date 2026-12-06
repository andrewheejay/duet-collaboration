"""ChArUco detection plus the live-feedback helpers a UI needs."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .board import BoardSpec


@dataclass
class Detection:
    ids: np.ndarray       # (N,) int, ChArUco corner ids
    img_pts: np.ndarray   # (N, 2) float32, pixels
    obj_pts: np.ndarray   # (N, 3) float32, metres on the board plane
    sharpness: float      # variance of Laplacian inside the board area

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, ids: np.ndarray) -> "Detection":
        sel = np.isin(self.ids, ids)
        order = np.argsort(self.ids[sel])
        return Detection(self.ids[sel][order], self.img_pts[sel][order],
                         self.obj_pts[sel][order], self.sharpness)


class BoardDetector:
    def __init__(self, spec: BoardSpec, min_corners: int = 10):
        self.spec = spec
        self.board = spec.build()
        self.min_corners = min_corners
        dp = cv2.aruco.DetectorParameters()
        dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE  # charuco corners get their own subpix
        cp = cv2.aruco.CharucoParameters()
        cp.minMarkers = 1
        self.det = cv2.aruco.CharucoDetector(self.board, cp, dp)
        self.all_obj = np.asarray(self.board.getChessboardCorners(), np.float32)

    def detect(self, img: np.ndarray) -> Detection | None:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = self.det.detectBoard(gray)
        if ids is None or len(ids) < self.min_corners:
            return None
        ids = ids.reshape(-1).astype(int)
        pts = corners.reshape(-1, 2).astype(np.float32)
        if self.board.checkCharucoCornersCollinear(ids.reshape(-1, 1)):
            return None
        order = np.argsort(ids)
        ids, pts = ids[order], pts[order]
        return Detection(ids, pts, self.all_obj[ids], _sharpness(gray, pts))


def _sharpness(gray: np.ndarray, pts: np.ndarray) -> float:
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    roi = gray[y0:y1 + 1, x0:x1 + 1]
    if roi.size < 100:
        return 0.0
    return float(cv2.Laplacian(roi, cv2.CV_64F).var())


def common(a: Detection, b: Detection) -> tuple[Detection, Detection]:
    ids = np.intersect1d(a.ids, b.ids)
    return a.subset(ids), b.subset(ids)


class CoverageTracker:
    """Tracks which parts of the image have seen board corners.

    For a live UI: call ``add`` with each accepted detection and draw
    ``grid`` as an overlay. ``hint`` gives a plain-language next move.
    """

    def __init__(self, image_size: tuple[int, int], cells: tuple[int, int] = (8, 6)):
        self.w, self.h = image_size
        self.cx, self.cy = cells
        self.grid = np.zeros((self.cy, self.cx), int)

    def add(self, det: Detection) -> int:
        """Add corners; returns how many new cells this view filled."""
        before = (self.grid > 0).sum()
        gx = np.clip((det.img_pts[:, 0] / self.w * self.cx).astype(int), 0, self.cx - 1)
        gy = np.clip((det.img_pts[:, 1] / self.h * self.cy).astype(int), 0, self.cy - 1)
        np.add.at(self.grid, (gy, gx), 1)
        return int((self.grid > 0).sum() - before)

    @property
    def fraction(self) -> float:
        return float((self.grid > 0).mean())

    def hint(self) -> str:
        empty = self.grid == 0
        if not empty.any():
            return "Coverage complete. Add a few tilted views, then finish."
        if empty.all():
            return "Start with the board in the middle of the view."
        # Split the view into a 3x3 of regions and point at the emptiest one.
        # (The centroid of all empty cells lands in the middle when the
        # corners are empty, which gave useless advice.)
        ys = np.array_split(np.arange(self.cy), 3)
        xs = np.array_split(np.arange(self.cx), 3)
        best, where = -1.0, (1, 1)
        for i, yy in enumerate(ys):
            for j, xx in enumerate(xs):
                frac = empty[np.ix_(yy, xx)].mean()
                if frac > best + 1e-9:
                    best, where = frac, (i, j)
        names = [["top left", "top", "top right"], ["left side", "middle", "right side"],
                 ["bottom left", "bottom", "bottom right"]]
        return f"Move the board to the {names[where[0]][where[1]]} of the view."
