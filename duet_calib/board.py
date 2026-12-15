"""ChArUco board definition and printable output.

The board spec is the single source of truth. The same spec must be used to
print the board and to detect it, otherwise corner IDs will not line up.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .tagplan import BOARD_IDS, FAMILY

ARUCO_DICTS = {
    name: getattr(cv2.aruco, name)
    for name in dir(cv2.aruco)
    if name.startswith("DICT_")
}


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 11
    squares_y: int = 8
    square_mm: float = 30.0
    marker_mm: float = 22.0
    dictionary: str = FAMILY   # AprilTag 36h11, ids 0 to 43 (see tagplan); older boards say DICT_5X5_250
    legacy_pattern: bool = False

    # ---- construction -------------------------------------------------
    def aruco_dictionary(self):
        if self.dictionary not in ARUCO_DICTS:
            raise ValueError(f"Unknown ArUco dictionary {self.dictionary}")
        return cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[self.dictionary])

    def build(self) -> "cv2.aruco.CharucoBoard":
        board = cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_mm / 1000.0,  # metres
            self.marker_mm / 1000.0,
            self.aruco_dictionary(),
        )
        board.setLegacyPattern(self.legacy_pattern)
        top = int(np.max(board.getIds()))
        if self.dictionary == FAMILY and top not in BOARD_IDS:
            raise ValueError(
                f"A {self.squares_x}x{self.squares_y} board uses tag ids up to {top}, but only ids up to "
                f"{BOARD_IDS.stop - 1} are kept for the board (higher ids are headband tags and the sync code). "
                "Use fewer squares, or the older ArUco markers, which have ids of their own "
                "(dictionary DICT_5X5_250; --dictionary on the command line).")
        return board

    def with_measured_square(self, measured_square_mm: float) -> "BoardSpec":
        """Return a spec scaled to the square size measured on the real print.

        Printers often scale by 1 to 3 percent. Feed the caliper measurement
        in here, because a wrong square size silently scales the baseline.
        """
        scale = measured_square_mm / self.square_mm
        return replace(self, square_mm=measured_square_mm, marker_mm=self.marker_mm * scale)

    @property
    def n_corners(self) -> int:
        return (self.squares_x - 1) * (self.squares_y - 1)

    @property
    def width_mm(self) -> float:
        return self.squares_x * self.square_mm

    @property
    def height_mm(self) -> float:
        return self.squares_y * self.square_mm

    # ---- serialisation ------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BoardSpec":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "BoardSpec":
        return cls.from_dict(json.loads(Path(path).read_text()))


def board_image(spec: BoardSpec, px_per_square: int = 200) -> np.ndarray:
    """Render the board as a grayscale image with no margin."""
    board = spec.build()
    size = (spec.squares_x * px_per_square, spec.squares_y * px_per_square)
    return board.generateImage(size, marginSize=0, borderBits=1)


def write_printable(spec: BoardSpec, out_pdf: str | Path, page: str = "A3") -> Path:
    """Write a PDF that prints the board at exact physical size.

    The page carries a 100 mm check line. If it does not measure 100.0 mm on
    paper, the printer scaled the page, so measure a square and pass it in
    with BoardSpec.with_measured_square().
    """
    from reportlab.lib.pagesizes import A3, A4, LETTER, TABLOID, landscape
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    sizes = {"A3": A3, "A4": A4, "LETTER": LETTER, "TABLOID": TABLOID}
    page_size = landscape(sizes[page.upper()])
    pw, ph = page_size

    bw, bh = spec.width_mm * mm, spec.height_mm * mm
    margin = 12 * mm
    if bw > pw - 2 * margin or bh > ph - 2 * margin - 22 * mm:
        raise ValueError(
            f"Board {spec.width_mm:.0f}x{spec.height_mm:.0f} mm does not fit on {page} "
            "with margins. Use a bigger page or smaller squares."
        )

    # Integer pixels per square keeps every edge exact in the raster.
    img = board_image(spec, px_per_square=300)
    from PIL import Image

    pil = Image.fromarray(img)
    out_pdf = Path(out_pdf)
    c = canvas.Canvas(str(out_pdf), pagesize=page_size)
    x0 = (pw - bw) / 2
    y0 = (ph - bh) / 2 + 8 * mm
    c.drawImage(ImageReader(pil), x0, y0, width=bw, height=bh)

    # 100 mm check line
    ly = y0 - 12 * mm
    c.setLineWidth(0.6)
    c.line(x0, ly, x0 + 100 * mm, ly)
    c.line(x0, ly - 2 * mm, x0, ly + 2 * mm)
    c.line(x0 + 100 * mm, ly - 2 * mm, x0 + 100 * mm, ly + 2 * mm)
    c.setFont("Helvetica", 8)
    c.drawString(x0 + 102 * mm, ly - 1 * mm, "This line must measure 100.0 mm. Print at 100% / Actual size.")
    c.drawString(
        x0,
        ly - 7 * mm,
        f"Duet ChArUco {spec.squares_x}x{spec.squares_y}  square {spec.square_mm} mm  "
        f"marker {spec.marker_mm} mm  {spec.dictionary}. Mount flat on rigid board, matte finish.",
    )
    c.showPage()
    c.save()
    return out_pdf
