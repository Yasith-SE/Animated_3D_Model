"""Central configuration: paths, camera settings, tuning constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --- Model files -------------------------------------------------------------
# Official MediaPipe model files from Google's storage bucket. These are model
# weights (.task = data bundle), not executables. Downloaded only if missing.
FACE_MODEL_PATH = ROOT / "face_landmarker.task"
POSE_MODEL_PATH = ROOT / "pose_landmarker_lite.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# --- Clothing library --------------------------------------------------------
# assets/clothing/top/*.png and assets/clothing/bottom/*.png (RGBA, transparent bg)
CLOTHING_DIR = ROOT / "assets" / "clothing"

# --- Camera / window ---------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
WINDOW_NAME = "Animated Avatar"

# --- Tracking -----------------------------------------------------------------
# 0..1. Higher = follows faster but more jitter; lower = smoother but laggy.
SMOOTHING = 0.45
# Pose landmarks below this visibility score are ignored for drawing.
MIN_JOINT_VISIBILITY = 0.5

# --- Face landmark indices (MediaPipe Face Mesh, 478 points) ----------------
LM_HEAD_TOP = 10          # top of forehead
LM_CHIN = 152             # bottom of chin
LM_FOREHEAD_L = 103       # upper temple, one side
LM_FOREHEAD_R = 332       # upper temple, other side
LM_CHEEK_L = 234          # widest cheek point, one side
LM_CHEEK_R = 454          # widest cheek point, other side
LM_JAW_L = 172            # lower jaw corner, one side
LM_JAW_R = 397            # lower jaw corner, other side
LM_EYE_OUTER_A = 263      # outer eye corner (used for head roll)
LM_EYE_OUTER_B = 33       # outer eye corner, other eye

# --- Pose landmark indices (MediaPipe Pose, 33 points) ----------------------
POSE_L_SHOULDER, POSE_R_SHOULDER = 11, 12
POSE_L_ELBOW, POSE_R_ELBOW = 13, 14
POSE_L_WRIST, POSE_R_WRIST = 15, 16
POSE_L_HIP, POSE_R_HIP = 23, 24
POSE_L_KNEE, POSE_R_KNEE = 25, 26
POSE_L_ANKLE, POSE_R_ANKLE = 27, 28
