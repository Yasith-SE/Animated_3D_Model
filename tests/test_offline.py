"""Offline checks that do not need a webcam or the MediaPipe models.

    python tests/test_offline.py

Writes tests/out/synthetic_render.png so you can look at the result.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import clothing  # noqa: E402
from avatar_state import AvatarState  # noqa: E402
from clothing import Wardrobe, add_garment  # noqa: E402
from config import (  # noqa: E402
    LM_CHEEK_L, LM_CHEEK_R, LM_CHIN, LM_EYE_OUTER_A, LM_EYE_OUTER_B,
    LM_FOREHEAD_L, LM_FOREHEAD_R, LM_HEAD_TOP, LM_JAW_L, LM_JAW_R,
)
from face_shape import classify_face, measure_face  # noqa: E402
from renderer import BG_COLOR, render  # noqa: E402
from tracking import TrackResult  # noqa: E402

W, H = 640, 480


def synthetic_face() -> np.ndarray:
    """478 normalized landmarks shaped like an oval face."""
    pts = np.full((478, 3), 0.5, dtype=np.float32)
    named = {
        LM_HEAD_TOP: (0.5, 0.12),
        LM_CHIN: (0.5, 0.42),
        LM_FOREHEAD_L: (0.42, 0.17),
        LM_FOREHEAD_R: (0.58, 0.17),
        LM_CHEEK_L: (0.40, 0.27),
        LM_CHEEK_R: (0.60, 0.27),
        LM_JAW_L: (0.43, 0.37),
        LM_JAW_R: (0.57, 0.37),
        LM_EYE_OUTER_A: (0.56, 0.23),
        LM_EYE_OUTER_B: (0.44, 0.23),
    }
    for idx, (x, y) in named.items():
        pts[idx, :2] = (x, y)
    return pts


def synthetic_pose() -> np.ndarray:
    """33 pose landmarks for a person standing with arms slightly out."""
    pose = np.zeros((33, 3), dtype=np.float32)
    coords = {
        11: (0.40, 0.45), 12: (0.60, 0.45),   # shoulders
        13: (0.34, 0.60), 14: (0.66, 0.60),   # elbows
        15: (0.32, 0.72), 16: (0.68, 0.72),   # wrists
        23: (0.43, 0.70), 24: (0.57, 0.70),   # hips
        25: (0.44, 0.85), 26: (0.56, 0.85),   # knees
        27: (0.45, 0.98), 28: (0.55, 0.98),   # ankles
    }
    for idx, (x, y) in coords.items():
        pose[idx] = (x, y, 0.99)
    return pose


def make_shirt_photo(path: Path) -> None:
    """A blue t-shirt-like shape on a white background, like a phone photo."""
    img = np.full((600, 500, 3), 255, dtype=np.uint8)
    blue = (200, 80, 30)  # BGR
    cv2.rectangle(img, (150, 120), (350, 520), blue, -1)        # body
    cv2.rectangle(img, (60, 120), (150, 230), blue, -1)         # left sleeve
    cv2.rectangle(img, (350, 120), (440, 230), blue, -1)        # right sleeve
    cv2.imwrite(str(path), img)


def check(name: str, cond: bool) -> None:
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


def main() -> None:
    # 1. Face measurement and shape classification
    pts = synthetic_face()[:, :2] * np.array([W, H], dtype=np.float32)
    m = measure_face(pts)
    shape = classify_face(m)
    check(f"face measured (forehead={m['forehead']:.0f}, cheek={m['cheek']:.0f}, jaw={m['jaw']:.0f})",
          m["cheek"] > 0 and m["length"] > 0)
    check(f"classify_face returns a known label ({shape})",
          shape in {"oval", "round", "square", "heart", "long"})
    check("long face classified as long",
          classify_face({"forehead": 100, "cheek": 100, "jaw": 90, "length": 160}) == "long")
    check("heart face classified as heart",
          classify_face({"forehead": 110, "cheek": 100, "jaw": 70, "length": 115}) == "heart")

    # 2. Background removal + adding garment to a temp library
    tmp = Path(tempfile.mkdtemp(prefix="avatar_test_"))
    photo = tmp / "shirt.jpg"
    make_shirt_photo(photo)
    clothing.CLOTHING_DIR = tmp / "clothing"
    out = add_garment(photo, "top", "blue_tee")
    check("add_garment wrote a PNG", out.exists())
    garment = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    check("garment has alpha channel", garment is not None and garment.shape[2] == 4)
    alpha = garment[:, :, 3]
    check("garment centre is opaque", alpha[alpha.shape[0] // 2, alpha.shape[1] // 2] > 200)
    check("garment corners are transparent", alpha[0, 0] < 20 and alpha[-1, -1] < 20)

    # 3. Render a synthetic avatar with a garment and save it for visual check
    wardrobe = Wardrobe(clothing.CLOTHING_DIR)
    check("wardrobe loaded the top garment", wardrobe.current("top") is not None)

    state = AvatarState()
    res = TrackResult(face=synthetic_face(), blendshapes={"jawOpen": 0.4, "mouthSmileLeft": 0.5,
                                                          "mouthSmileRight": 0.5},
                      yaw=0.1, pitch=0.0, pose=synthetic_pose())
    state.update(res, W, H)
    check("head geometry built", state.face.head is not None)

    canvas = np.full((H, W, 3), BG_COLOR, dtype=np.uint8)
    render(canvas, state, wardrobe, show_top=True, show_bottom=True)
    check("render produced a non-background image", (canvas != np.array(BG_COLOR)).any())

    # 4. No face and no body must not crash
    empty = AvatarState()
    empty.update(TrackResult(), W, H)
    blank = np.full((H, W, 3), BG_COLOR, dtype=np.uint8)
    render(blank, empty, wardrobe)
    check("render with nothing detected does not crash", True)

    out_dir = ROOT / "tests" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "synthetic_render.png"), canvas)
    cv2.imwrite(str(out_dir / "synthetic_garment.png"), garment)
    print(f"Saved preview images in {out_dir}")
    print("All offline checks passed.")


if __name__ == "__main__":
    main()
