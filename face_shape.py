"""Face shape measurement, classification and head outline geometry.

All functions take pixel coordinates (N, 2) of the 478 face landmarks.
Classification is a simple ratio heuristic; thresholds are meant to be tuned
on your own face (see the constants below).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import (
    LM_CHEEK_L,
    LM_CHEEK_R,
    LM_CHIN,
    LM_FOREHEAD_L,
    LM_FOREHEAD_R,
    LM_HEAD_TOP,
    LM_JAW_L,
    LM_JAW_R,
)

# Heights (0 = top of head, 1 = chin) at which the head outline has a width.
PROFILE_LEVELS = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 1.0], dtype=np.float32)

# Head top sits a bit above the forehead landmark (hairline), as a fraction of face length.
HAIR_ABOVE_FRACTION = 0.12


@dataclass
class HeadGeometry:
    center_x: float
    top: float          # y of top of head (px)
    bottom: float       # y of chin (px)
    half_widths: np.ndarray  # px, one per PROFILE_LEVELS entry
    roll: float         # radians, in-plane tilt of the eye line
    shape: str          # "oval" | "round" | "square" | "heart" | "long"


def measure_face(pts: np.ndarray) -> dict[str, float]:
    """Return the four widths/lengths (px) used for classification."""

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(pts[a] - pts[b]))

    return {
        "forehead": dist(LM_FOREHEAD_L, LM_FOREHEAD_R),
        "cheek": dist(LM_CHEEK_L, LM_CHEEK_R),
        "jaw": dist(LM_JAW_L, LM_JAW_R),
        "length": dist(LM_HEAD_TOP, LM_CHIN),
    }


def classify_face(m: dict[str, float]) -> str:
    """Rough face shape from width/length ratios (relative to cheek width)."""
    cheek = max(m["cheek"], 1e-6)
    length = m["length"] / cheek
    jaw = m["jaw"] / cheek
    forehead = m["forehead"] / cheek

    if length >= 1.45:
        return "long"
    if forehead >= 0.9 and forehead - jaw >= 0.15:
        return "heart"
    if length < 1.2 and jaw >= 0.9:
        return "square"
    if length < 1.2:
        return "round"
    return "oval"


def head_geometry(pts: np.ndarray, roll: float) -> HeadGeometry:
    """Build the head outline from landmarks. `pts` is in pixels."""
    m = measure_face(pts)
    shape = classify_face(m)

    length = m["length"]
    bottom = float(pts[LM_CHIN, 1])
    top = float(pts[LM_HEAD_TOP, 1]) - HAIR_ABOVE_FRACTION * length
    center_x = float((pts[LM_CHEEK_L, 0] + pts[LM_CHEEK_R, 0]) / 2)

    half_widths = np.array(
        [
            m["forehead"] * 0.35,   # top of head is narrower than the forehead
            m["forehead"] / 2,
            m["cheek"] / 2,
            m["jaw"] / 2,
            m["jaw"] / 2 * 0.8,
            m["jaw"] / 2 * 0.35,    # chin
        ],
        dtype=np.float32,
    )

    return HeadGeometry(
        center_x=center_x,
        top=top,
        bottom=bottom,
        half_widths=half_widths,
        roll=roll,
        shape=shape,
    )
