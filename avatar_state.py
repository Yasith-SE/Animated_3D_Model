"""Turns raw per-frame tracking output into smoothed avatar state.

The renderer only reads AvatarState; it never touches MediaPipe directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from config import (
    LM_EYE_OUTER_A,
    LM_EYE_OUTER_B,
    MIN_JOINT_VISIBILITY,
    SMOOTHING,
)
from face_shape import HeadGeometry, head_geometry
from tracking import TrackResult


def _blend(old: float, new: float, a: float) -> float:
    return new if old is None else old + (new - old) * a


@dataclass
class FaceState:
    head: HeadGeometry | None = None
    blink_l: float = 0.0
    blink_r: float = 0.0
    jaw: float = 0.0
    smile: float = 0.0
    brow: float = 0.0
    look_x: float = 0.0
    look_y: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0


@dataclass
class BodyState:
    joints: np.ndarray | None = None          # (33, 2) px, smoothed
    visible: np.ndarray = field(default_factory=lambda: np.zeros(33, bool))


class AvatarState:
    def __init__(self) -> None:
        self.face = FaceState()
        self.body = BodyState()
        self.smoothing = SMOOTHING

    # ------------------------------------------------------------------ update
    def update(self, res: TrackResult, width: int, height: int) -> None:
        if res.face is not None:
            self._update_face(res, width, height)
        else:
            self.face.head = None  # no face this frame -> hide the head

        if res.pose is not None:
            self._update_body(res.pose, width, height)
        else:
            self.body.visible[:] = False

    def _update_face(self, res: TrackResult, w: int, h: int) -> None:
        a = self.smoothing
        f = self.face
        pts = res.face[:, :2] * np.array([w, h], dtype=np.float32)

        # Head roll: angle of the line between the two outer eye corners.
        # Sort by x so the result does not depend on which eye is "left".
        eye_a, eye_b = pts[LM_EYE_OUTER_A], pts[LM_EYE_OUTER_B]
        if eye_a[0] > eye_b[0]:
            eye_a, eye_b = eye_b, eye_a
        roll = math.atan2(eye_b[1] - eye_a[1], eye_b[0] - eye_a[0])
        roll_s = _blend(f.head.roll if f.head else roll, roll, a)

        geo = head_geometry(pts, roll_s)
        if f.head is not None:
            # Smooth the shape so the outline does not jitter frame to frame.
            geo.center_x = _blend(f.head.center_x, geo.center_x, a)
            geo.top = _blend(f.head.top, geo.top, a)
            geo.bottom = _blend(f.head.bottom, geo.bottom, a)
            geo.half_widths = (
                f.head.half_widths + (geo.half_widths - f.head.half_widths) * a
            ).astype(np.float32)
        f.head = geo

        bs = res.blendshapes
        f.blink_l = _blend(f.blink_l, bs.get("eyeBlinkRight", 0.0), a)
        f.blink_r = _blend(f.blink_r, bs.get("eyeBlinkLeft", 0.0), a)
        f.jaw = _blend(f.jaw, bs.get("jawOpen", 0.0), a)
        smile = (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) / 2
        f.smile = _blend(f.smile, smile, a)
        f.brow = _blend(f.brow, bs.get("browInnerUp", 0.0), a)
        f.look_x = _blend(
            f.look_x,
            bs.get("eyeLookInLeft", 0.0) - bs.get("eyeLookOutLeft", 0.0),
            a,
        )
        f.look_y = _blend(
            f.look_y,
            bs.get("eyeLookDownLeft", 0.0) - bs.get("eyeLookUpLeft", 0.0),
            a,
        )
        f.yaw = _blend(f.yaw, res.yaw, a)
        f.pitch = _blend(f.pitch, res.pitch, a)

    def _update_body(self, pose: np.ndarray, w: int, h: int) -> None:
        b = self.body
        xy = pose[:, :2] * np.array([w, h], dtype=np.float32)
        ok = pose[:, 2] >= MIN_JOINT_VISIBILITY
        b.visible = ok

        if b.joints is None:
            b.joints = xy.copy()
        else:
            # Only smooth joints that are currently seen; unseen joints keep their last value.
            b.joints[ok] += (xy[ok] - b.joints[ok]) * self.smoothing

    # ------------------------------------------------------------ convenience
    def joint(self, idx: int) -> np.ndarray | None:
        if self.body.joints is None or not self.body.visible[idx]:
            return None
        return self.body.joints[idx]
