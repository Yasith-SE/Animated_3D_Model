"""Draws the animated avatar and the selected clothing onto a BGR canvas.

Draw order (back to front):
    bottom garment base (pants) -> torso base (shirt) -> arms -> bottom garment
    -> top garment -> neck -> head (hair, ears, face features)
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from avatar_state import AvatarState
from clothing import Wardrobe, alpha_composite, warp_garment
from config import (
    POSE_L_ANKLE,
    POSE_L_ELBOW,
    POSE_L_HIP,
    POSE_L_KNEE,
    POSE_L_SHOULDER,
    POSE_L_WRIST,
    POSE_R_ANKLE,
    POSE_R_ELBOW,
    POSE_R_HIP,
    POSE_R_KNEE,
    POSE_R_SHOULDER,
    POSE_R_WRIST,
)
from face_shape import PROFILE_LEVELS

# Colors are BGR (OpenCV order).
BG_COLOR = (44, 32, 28)
SKIN = (170, 214, 255)
SKIN_SHADOW = (140, 185, 235)
HAIR = (30, 50, 90)
EYE_WHITE = (255, 255, 255)
PUPIL = (45, 35, 30)
MOUTH_INNER = (55, 35, 140)
TONGUE = (120, 105, 235)
LINE = (35, 45, 65)
BASE_SHIRT = (180, 110, 60)
BASE_PANTS = (70, 60, 50)


# ---------------------------------------------------------------- helpers
def _pt(p: np.ndarray | tuple) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def _sort_lr(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order two points so the one further left on screen comes first."""
    return (a, b) if a[0] <= b[0] else (b, a)


def _rotate(p: np.ndarray, center: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    d = p - center
    return center + np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c], dtype=np.float32)


# ------------------------------------------------------------------- body
def _draw_legs(img: np.ndarray, st: AvatarState, thick: int) -> None:
    for hip_i, knee_i, ankle_i in ((POSE_L_HIP, POSE_L_KNEE, POSE_L_ANKLE),
                                   (POSE_R_HIP, POSE_R_KNEE, POSE_R_ANKLE)):
        hip, knee, ankle = st.joint(hip_i), st.joint(knee_i), st.joint(ankle_i)
        if hip is None or knee is None:
            continue
        cv2.line(img, _pt(hip), _pt(knee), BASE_PANTS, thick, cv2.LINE_AA)
        cv2.circle(img, _pt(knee), thick // 2, BASE_PANTS, -1, cv2.LINE_AA)
        if ankle is not None:
            cv2.line(img, _pt(knee), _pt(ankle), BASE_PANTS, thick, cv2.LINE_AA)
            cv2.circle(img, _pt(ankle), thick // 2, BASE_PANTS, -1, cv2.LINE_AA)


def _draw_arms(img: np.ndarray, st: AvatarState, thick: int) -> None:
    for sh_i, el_i, wr_i in ((POSE_L_SHOULDER, POSE_L_ELBOW, POSE_L_WRIST),
                             (POSE_R_SHOULDER, POSE_R_ELBOW, POSE_R_WRIST)):
        sh, el, wr = st.joint(sh_i), st.joint(el_i), st.joint(wr_i)
        if sh is None or el is None:
            continue
        cv2.line(img, _pt(sh), _pt(el), SKIN, thick, cv2.LINE_AA)
        cv2.circle(img, _pt(el), thick // 2, SKIN, -1, cv2.LINE_AA)
        if wr is not None:
            cv2.line(img, _pt(el), _pt(wr), SKIN, thick, cv2.LINE_AA)
            cv2.circle(img, _pt(wr), int(thick * 0.6), SKIN, -1, cv2.LINE_AA)


def _torso_points(st: AvatarState, sw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    ls, rs = st.joint(POSE_L_SHOULDER), st.joint(POSE_R_SHOULDER)
    if ls is None or rs is None:
        return None
    ls, rs = _sort_lr(ls, rs)
    lh, rh = st.joint(POSE_L_HIP), st.joint(POSE_R_HIP)
    if lh is not None and rh is not None:
        hl, hr = _sort_lr(lh, rh)
    else:
        # Hips not visible: estimate them below the shoulders.
        hc = (ls + rs) / 2 + np.array([0.0, 1.4 * sw], dtype=np.float32)
        hl, hr = hc - [0.4 * sw, 0.0], hc + [0.4 * sw, 0.0]
    return ls, rs, hl, hr


def _hip_center(st: AvatarState) -> np.ndarray | None:
    lh, rh = st.joint(POSE_L_HIP), st.joint(POSE_R_HIP)
    if lh is None or rh is None:
        return None
    return (lh + rh) / 2


def _ankle_center(st: AvatarState) -> np.ndarray | None:
    la, ra = st.joint(POSE_L_ANKLE), st.joint(POSE_R_ANKLE)
    if la is not None and ra is not None:
        return (la + ra) / 2
    # Ankles hidden: extend from the knees downward.
    hip = _hip_center(st)
    lk, rk = st.joint(POSE_L_KNEE), st.joint(POSE_R_KNEE)
    if hip is None or lk is None or rk is None:
        return None
    knee = (lk + rk) / 2
    return knee + (knee - hip) * 0.8


def _draw_torso(img: np.ndarray, st: AvatarState, sw: float) -> None:
    pts = _torso_points(st, sw)
    if pts is None:
        return
    ls, rs, hl, hr = pts
    poly = np.array(
        [
            ls - [0.12 * sw, 0.0],
            rs + [0.12 * sw, 0.0],
            hr + [0.06 * sw, 0.0],
            hl - [0.06 * sw, 0.0],
        ],
        dtype=np.float32,
    )
    cv2.fillConvexPoly(img, np.round(poly).astype(np.int32), BASE_SHIRT, cv2.LINE_AA)


# ------------------------------------------------------------------- head
def _draw_head(img: np.ndarray, st: AvatarState) -> None:
    f = st.face
    geo = f.head
    if geo is None:
        return

    top, bottom = geo.top, geo.bottom
    H = bottom - top
    cx = geo.center_x
    hw = geo.half_widths
    roll = geo.roll

    # Small head turns shift the features sideways/vertically (parallax).
    shift = f.yaw * hw[2] * 0.4
    dy_feat = f.pitch * H * 0.08

    center = np.array([cx + shift, top + H / 2], dtype=np.float32)
    angle_deg = math.degrees(roll)

    def width_at(frac: float) -> float:
        return float(np.interp(frac, PROFILE_LEVELS, hw))

    def y_at(frac: float) -> float:
        return top + frac * H

    # Ears
    ear_r = max(4.0, 0.09 * H)
    for side in (-1, 1):
        ep = _rotate(np.array([cx + shift + side * width_at(0.5), y_at(0.5)], np.float32), center, roll)
        cv2.circle(img, _pt(ep), int(ear_r), SKIN_SHADOW, -1, cv2.LINE_AA)

    # Hair: a dome above the face. The face polygon is drawn over its lower part.
    hair_c = _rotate(np.array([cx + shift, y_at(0.32)], np.float32), center, roll)
    hair_axes = (int(hw.max() * 1.08), int(0.42 * H))
    cv2.ellipse(img, _pt(hair_c), hair_axes, angle_deg, 0, 360, HAIR, -1, cv2.LINE_AA)

    # Face outline from the measured profile.
    ys = np.linspace(0.0, 1.0, 40, dtype=np.float32)
    half = np.interp(ys, PROFILE_LEVELS, hw)
    left = np.stack([cx + shift - half, top + ys * H], axis=1)
    right = np.stack([cx + shift + half, top + ys * H], axis=1)
    outline = np.concatenate([left, right[::-1]], axis=0)
    outline = np.array([_rotate(p, center, roll) for p in outline], dtype=np.float32)
    cv2.fillPoly(img, [np.round(outline).astype(np.int32)], SKIN, cv2.LINE_AA)
    cv2.polylines(img, [np.round(outline).astype(np.int32)], True, SKIN_SHADOW, 2, cv2.LINE_AA)

    # Eyes
    cheek_half = width_at(0.5)
    eye_y = y_at(0.44) + dy_feat
    eye_half_w = max(4.0, 0.2 * cheek_half)
    eye_full_h = 0.34 * cheek_half
    for side, blink in ((-1, f.blink_l), (1, f.blink_r)):
        ep = _rotate(np.array([cx + shift + side * 0.5 * cheek_half, eye_y], np.float32), center, roll)
        open_h = eye_full_h * (1.0 - min(blink * 1.2, 0.95))
        if open_h > eye_half_w * 0.35:
            cv2.ellipse(img, _pt(ep), (int(eye_half_w), int(open_h / 2)), angle_deg,
                        0, 360, EYE_WHITE, -1, cv2.LINE_AA)
            pupil_r = max(2, int(eye_half_w * 0.5))
            pp = ep + _rotate(np.array([f.look_x * eye_half_w * 0.45, f.look_y * eye_half_w * 0.3],
                                       np.float32), np.zeros(2, np.float32), roll)
            cv2.circle(img, _pt(pp), pupil_r, PUPIL, -1, cv2.LINE_AA)
            cv2.circle(img, _pt(pp - [pupil_r * 0.3, pupil_r * 0.3]), max(1, pupil_r // 3),
                       EYE_WHITE, -1, cv2.LINE_AA)
        else:
            a = ep - _rotate(np.array([eye_half_w, 0], np.float32), np.zeros(2, np.float32), roll)
            b = ep + _rotate(np.array([eye_half_w, 0], np.float32), np.zeros(2, np.float32), roll)
            cv2.line(img, _pt(a), _pt(b), LINE, max(2, int(eye_half_w * 0.25)), cv2.LINE_AA)

        # Eyebrow, raised by the brow blendshape
        brow_off = (1.3 + 0.7 * f.brow) * eye_half_w
        bp = ep - _rotate(np.array([0, brow_off], np.float32), np.zeros(2, np.float32), roll)
        half_b = _rotate(np.array([eye_half_w, 0], np.float32), np.zeros(2, np.float32), roll)
        cv2.line(img, _pt(bp - half_b), _pt(bp + half_b), LINE,
                 max(2, int(eye_half_w * 0.22)), cv2.LINE_AA)

    # Nose
    nose = _rotate(np.array([cx + shift * 1.2, y_at(0.6) + dy_feat], np.float32), center, roll)
    ns = 0.06 * cheek_half
    cv2.circle(img, _pt(nose), max(2, int(ns)), SKIN_SHADOW, -1, cv2.LINE_AA)

    # Mouth: width follows the smile, height follows the jaw
    mouth_c = _rotate(np.array([cx + shift, y_at(0.76) + dy_feat], np.float32), center, roll)
    mouth_w = (0.54 + 0.35 * f.smile) * cheek_half
    mouth_open = (0.08 + 0.54 * f.jaw) * cheek_half
    if mouth_open > 0.16 * cheek_half:
        cv2.ellipse(img, _pt(mouth_c), (int(mouth_w / 2), int(mouth_open / 2)), angle_deg,
                    0, 360, MOUTH_INNER, -1, cv2.LINE_AA)
        tongue_c = mouth_c + _rotate(np.array([0, mouth_open * 0.2], np.float32),
                                     np.zeros(2, np.float32), roll)
        cv2.ellipse(img, _pt(tongue_c), (int(mouth_w * 0.33), int(mouth_open * 0.25)), angle_deg,
                    0, 360, TONGUE, -1, cv2.LINE_AA)
    else:
        arc_h = (0.06 + 0.12 * max(f.smile, 0.0)) * cheek_half
        cv2.ellipse(img, _pt(mouth_c), (int(mouth_w / 2), int(arc_h)), angle_deg,
                    0, 180, LINE, max(2, int(cheek_half * 0.04)), cv2.LINE_AA)


def _draw_neck(img: np.ndarray, st: AvatarState, sw: float) -> None:
    geo = st.face.head
    ls, rs = st.joint(POSE_L_SHOULDER), st.joint(POSE_R_SHOULDER)
    if geo is None or ls is None or rs is None:
        return
    sc = (ls + rs) / 2
    nw = 0.16 * sw
    chin = geo.bottom - 0.1 * (geo.bottom - geo.top)
    poly = np.array(
        [
            [geo.center_x - nw, chin],
            [geo.center_x + nw, chin],
            [sc[0] + nw, sc[1]],
            [sc[0] - nw, sc[1]],
        ],
        dtype=np.float32,
    )
    cv2.fillConvexPoly(img, np.round(poly).astype(np.int32), SKIN_SHADOW, cv2.LINE_AA)


# --------------------------------------------------------------- clothing
def _draw_garments(img: np.ndarray, st: AvatarState, wardrobe: Wardrobe,
                   show_top: bool, show_bottom: bool) -> None:
    h, w = img.shape[:2]
    size = (w, h)

    if show_bottom:
        g = wardrobe.current("bottom")
        hl, hr = st.joint(POSE_L_HIP), st.joint(POSE_R_HIP)
        ankle = _ankle_center(st)
        if g is not None and hl is not None and hr is not None and ankle is not None:
            hl, hr = _sort_lr(hl, hr)
            layer = warp_garment(g, np.stack([hl, hr, ankle]), size)
            if layer is not None:
                alpha_composite(img, layer)

    if show_top:
        g = wardrobe.current("top")
        ls, rs = st.joint(POSE_L_SHOULDER), st.joint(POSE_R_SHOULDER)
        hip = _hip_center(st)
        if g is not None and ls is not None and rs is not None and hip is not None:
            ls, rs = _sort_lr(ls, rs)
            shoulder_c = (ls + rs) / 2
            hem = hip + (hip - shoulder_c) * 0.2
            layer = warp_garment(g, np.stack([ls, rs, hem]), size)
            if layer is not None:
                alpha_composite(img, layer)


# ----------------------------------------------------------------- public
def render(canvas: np.ndarray, st: AvatarState, wardrobe: Wardrobe,
           show_top: bool = True, show_bottom: bool = True) -> None:
    """Draw the whole avatar onto `canvas` (BGR, modified in place)."""
    ls, rs = st.joint(POSE_L_SHOULDER), st.joint(POSE_R_SHOULDER)
    sw = float(np.linalg.norm(rs - ls)) if ls is not None and rs is not None else 0.0
    sw = max(sw, 40.0)
    limb = max(4, int(sw * 0.2))

    _draw_legs(canvas, st, max(6, int(sw * 0.26)))
    _draw_torso(canvas, st, sw)
    _draw_arms(canvas, st, limb)
    _draw_garments(canvas, st, wardrobe, show_top, show_bottom)
    _draw_neck(canvas, st, sw)
    _draw_head(canvas, st)
