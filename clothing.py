"""Clothing library: load garments, remove background from photos, warp onto the body.

Layout on disk:
    assets/clothing/top/<name>.png       (RGBA, transparent background)
    assets/clothing/bottom/<name>.png
    assets/clothing/top/<name>.json      (optional anchor override)

Anchors: three points in the garment image, as fractions of width/height:
    [left, right, bottom]
They are matched to body points on screen:
    top    -> left shoulder, right shoulder, hem below the hips
    bottom -> left hip,      right hip,      midpoint of ankles
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import CLOTHING_DIR

KINDS = ("top", "bottom")

DEFAULT_ANCHORS = {
    "top": [(0.0, 0.10), (1.0, 0.10), (0.5, 1.0)],
    "bottom": [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)],
}
MAX_GARMENT_SIDE = 512


@dataclass
class Garment:
    name: str
    kind: str
    image: np.ndarray        # BGRA uint8
    anchors: np.ndarray      # (3, 2) float32, normalized


# ----------------------------------------------------------------- file I/O
def read_image(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    """cv2.imread fails on non-ASCII Windows paths; imdecode does not."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_png(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Could not encode PNG for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def to_bgra(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def _limit_size(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def _load_anchors(sidecar: Path, kind: str) -> np.ndarray:
    if sidecar.exists():
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return np.array(data["anchors"], dtype=np.float32)
    return np.array(DEFAULT_ANCHORS[kind], dtype=np.float32)


# ----------------------------------------------------------- background removal
def has_transparency(img: np.ndarray) -> bool:
    return img.ndim == 3 and img.shape[2] == 4 and bool((img[:, :, 3] < 250).any())


def remove_background(bgr: np.ndarray) -> np.ndarray:
    """Cut the main object out of a photo with GrabCut. Returns BGRA, cropped."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    mask = np.zeros((sh, sw), np.uint8)
    mx, my = int(sw * 0.03), int(sh * 0.03)
    rect = (mx, my, sw - 2 * mx, sh - 2 * my)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)

    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)

    # Keep only the largest blob (drops stray background specks).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        raise ValueError("Could not find a clothing object in this photo.")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = (labels == largest).astype(np.uint8)

    # Fill small holes, pull the edge in by a pixel (removes the white halo
    # GrabCut leaves at the border), then soften the edge.
    kernel = np.ones((5, 5), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    # GrabCut tends to include a rim of background pixels; erode it away.
    erode_px = max(2, int(round(0.012 * max(sh, sw))))
    fg = cv2.erode(fg, np.ones((3, 3), np.uint8), iterations=erode_px)
    alpha_small = cv2.GaussianBlur(fg * 255, (5, 5), 0)

    # Transparent pixels still hold background colour. Warping blends them into
    # the edge, which shows up as a light halo. Replace them with the nearest
    # object colour (inpainting on the small image keeps this fast).
    outside = (alpha_small < 128).astype(np.uint8) * 255
    small_filled = cv2.inpaint(small, outside, 3, cv2.INPAINT_TELEA)

    if scale < 1.0:
        alpha = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
        color = cv2.resize(small_filled, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        alpha, color = alpha_small, small_filled

    bgra = cv2.cvtColor(color, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha

    ys, xs = np.where(alpha > 10)
    return bgra[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def add_garment(photo: Path, kind: str, name: str) -> Path:
    """Turn a clothing photo into a transparent PNG in the library."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    img = read_image(photo, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {photo}")

    if has_transparency(img):
        garment = img  # already a cut-out PNG
    else:
        garment = remove_background(to_bgra(img)[:, :, :3])

    garment = _limit_size(garment, MAX_GARMENT_SIDE)
    out = CLOTHING_DIR / kind / f"{name}.png"
    write_png(out, garment)
    return out


# ------------------------------------------------------------------ wardrobe
class Wardrobe:
    """Holds all garments and which one is currently selected per slot."""

    def __init__(self, root: Path = CLOTHING_DIR) -> None:
        self.root = Path(root)
        self.items: dict[str, list[Garment]] = {k: [] for k in KINDS}
        self.index: dict[str, int] = {k: 0 for k in KINDS}
        self.reload()

    def reload(self) -> None:
        for kind in KINDS:
            folder = self.root / kind
            folder.mkdir(parents=True, exist_ok=True)
            garments: list[Garment] = []
            for png in sorted(folder.glob("*.png")):
                img = read_image(png, cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                img = _limit_size(to_bgra(img), MAX_GARMENT_SIDE)
                anchors = _load_anchors(png.with_suffix(".json"), kind)
                garments.append(Garment(png.stem, kind, img, anchors))
            self.items[kind] = garments
            self.index[kind] = min(self.index[kind], max(len(garments) - 1, 0))

    def current(self, kind: str) -> Garment | None:
        items = self.items[kind]
        return items[self.index[kind]] if items else None

    def cycle(self, kind: str, step: int = 1) -> None:
        items = self.items[kind]
        if items:
            self.index[kind] = (self.index[kind] + step) % len(items)


# ------------------------------------------------------------------- warping
def warp_garment(garment: Garment, targets: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """Warp a garment so its anchors land on `targets` (3x2 px). Returns BGRA canvas-size layer."""
    w_img, h_img = garment.image.shape[1], garment.image.shape[0]
    src = (garment.anchors * np.array([w_img, h_img], dtype=np.float32)).astype(np.float32)
    dst = targets.astype(np.float32)

    # Skip degenerate (collinear) targets, e.g. when the body is barely visible.
    v1, v2 = dst[1] - dst[0], dst[2] - dst[0]
    area = abs(float(v1[0] * v2[1] - v1[1] * v2[0])) / 2
    if area < 1.0:
        return None

    m = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(
        garment.image,
        m,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def alpha_composite(canvas: np.ndarray, layer: np.ndarray) -> None:
    """Blend a BGRA layer onto a BGR canvas in place."""
    a = layer[:, :, 3:4].astype(np.float32) / 255.0
    blended = canvas.astype(np.float32) * (1.0 - a) + layer[:, :, :3].astype(np.float32) * a
    canvas[:] = blended.astype(np.uint8)
