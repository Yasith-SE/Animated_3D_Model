"""MediaPipe wrappers: turn a camera frame into raw face + pose landmarks."""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from config import (
    FACE_MODEL_PATH,
    FACE_MODEL_URL,
    POSE_MODEL_PATH,
    POSE_MODEL_URL,
)


@dataclass
class TrackResult:
    """Raw output of one frame. Coordinates are normalized to 0..1."""

    face: np.ndarray | None = None          # (478, 3) x, y, z
    blendshapes: dict[str, float] = field(default_factory=dict)
    yaw: float = 0.0
    pitch: float = 0.0
    pose: np.ndarray | None = None          # (33, 3) x, y, visibility


def ensure_model(path: Path, url: str) -> None:
    """Download a model file once. Writes to a temp name first, then renames."""
    if path.exists():
        return
    print(f"Downloading model: {path.name} ...")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    print("Download complete.")


class Tracker:
    """Runs MediaPipe Face Landmarker and Pose Landmarker on each frame."""

    def __init__(self) -> None:
        ensure_model(FACE_MODEL_PATH, FACE_MODEL_URL)
        ensure_model(POSE_MODEL_PATH, POSE_MODEL_URL)

        self._face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=1,
            )
        )
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
                num_poses=1,
            )
        )

    def process(self, rgb: np.ndarray) -> TrackResult:
        """rgb: contiguous uint8 HxWx3 RGB image."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = TrackResult()

        face_res = self._face.detect(image)
        if face_res.face_landmarks:
            lms = face_res.face_landmarks[0]
            result.face = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)

        if face_res.face_blendshapes:
            result.blendshapes = {
                c.category_name: c.score for c in face_res.face_blendshapes[0]
            }

        if face_res.facial_transformation_matrixes:
            mat = np.array(face_res.facial_transformation_matrixes[0])
            result.yaw = math.atan2(mat[0, 2], mat[2, 2])
            result.pitch = math.asin(max(-1.0, min(1.0, -mat[1, 2])))

        pose_res = self._pose.detect(image)
        if pose_res.pose_landmarks:
            lms = pose_res.pose_landmarks[0]
            result.pose = np.array(
                [[p.x, p.y, p.visibility] for p in lms], dtype=np.float32
            )

        return result

    def close(self) -> None:
        self._face.close()
        self._pose.close()
