import json
import os
import urllib.request
import cv2
from google import genai
from google.genai import types
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from pydantic import BaseModel

# 1. Check Gemini API Key
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
  raise ValueError(
      "GEMINI_API_KEY not found! Run: set GEMINI_API_KEY=your_key in terminal."
  )

client = genai.Client(api_key=api_key)

# 2. Download MediaPipe Pose & Hand models automatically if missing
MODELS = {
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
}

for filename, url in MODELS.items():
  if not os.path.exists(filename):
    print(f"Downloading {filename}...")
    urllib.request.urlretrieve(url, filename)
    print(f"{filename} downloaded!")

# 3. Initialize Pose & Hand Landmarkers
pose_detector = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="pose_landmarker_lite.task"
        ),
        num_poses=1,
    )
)

hand_detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="hand_landmarker.task"
        ),
        num_hands=2,
    )
)


# 4. Gemini AI Output Schema (3D Character Blueprint)
class AvatarProfile(BaseModel):
  gender_presentation: str  # "masculine", "feminine", "neutral"
  body_build: str  # "slim", "average", "athletic", "heavy"
  height_category: str  # "short", "average", "tall"
  skin_tone_hex: str  # e.g. "#C68642"
  hair_style: str  # e.g. "long_curly", "short_straight", "fade"
  hair_color_hex: str
  glasses: bool
  top_clothing_type: str  # e.g. "t-shirt", "hoodie", "shirt"
  top_clothing_color: str
  bottom_clothing_type: str  # e.g. "jeans", "shorts", "trousers"
  bottom_clothing_color: str


def calculate_body_ratios(landmarks):
  """Calculate body proportions from 33 pose landmarks."""
  l_shoulder, r_shoulder = landmarks[11], landmarks[12]
  l_hip, r_hip = landmarks[23], landmarks[24]
  l_wrist, l_elbow = landmarks[15], landmarks[13]
  l_ankle = landmarks[27]

  shoulder_width = abs(l_shoulder.x - r_shoulder.x)
  hip_width = abs(l_hip.x - r_hip.x)
  torso_length = abs(l_shoulder.y - l_hip.y)
  leg_length = abs(l_hip.y - l_ankle.y)
  arm_length = abs(l_shoulder.y - l_elbow.y) + abs(l_elbow.y - l_wrist.y)

  return {
      "shoulder_to_torso": round(shoulder_width / (torso_length + 1e-5), 2),
      "hip_to_shoulder": round(hip_width / (shoulder_width + 1e-5), 2),
      "leg_to_torso": round(leg_length / (torso_length + 1e-5), 2),
      "arm_to_torso": round(arm_length / (torso_length + 1e-5), 2),
  }


def analyze_with_gemini(frame, ratios):
  _, buffer = cv2.imencode(".jpg", frame)
  image_bytes = buffer.tobytes()

  prompt = f"""
    Analyze this full-body webcam image to generate a 3D animated character matching this person.
    Measured body proportions from pose scan: {json.dumps(ratios)}.
    Extract accurate body build, skin tone hex, hair style/color, glasses, and outfit colors.
    """

  response = client.models.generate_content(
      model="gemini-2.5-flash",
      contents=[
          types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
          prompt,
      ],
      config={
          "response_mime_type": "application/json",
          "response_schema": AvatarProfile,
      },
  )
  return json.loads(response.text)


# 5. Start Webcam Full-Body Scanner
cap = cv2.VideoCapture(0)
print("\n--- FULL BODY AI SCANNER READY ---")
print("1. Step back so your head, arms, and legs are visible.")
print("2. Press 'S' on your keyboard to Scan & Generate Avatar Blueprint.")
print("3. Press 'Q' to quit.\n")

while cap.isOpened():
  ret, frame = cap.read()
  if not ret:
    break

  frame = cv2.flip(frame, 1)
  h, w, _ = frame.shape
  rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

  pose_res = pose_detector.detect(mp_image)
  hand_res = hand_detector.detect(mp_image)

  # Draw Body Landmarks (Green dots)
  if pose_res.pose_landmarks:
    for lm in pose_res.pose_landmarks[0]:
      cx, cy = int(lm.x * w), int(lm.y * h)
      cv2.circle(frame, (cx, cy), 5, (0, 255, 120), -1)

  # Draw Hand Landmarks (Cyan dots)
  if hand_res.hand_landmarks:
    for hand in hand_res.hand_landmarks:
      for lm in hand:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (255, 220, 0), -1)

  cv2.putText(
      frame,
      "Press 'S' to Scan Full Body | 'Q' to Quit",
      (20, 40),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
      (0, 255, 0),
      2,
  )
  cv2.imshow("Full Body AI Scanner", frame)

  key = cv2.waitKey(1) & 0xFF
  if key == ord("s"):
    if not pose_res.pose_landmarks:
      print("No body detected! Step back into the camera view and try again.")
      continue

    print("Scanning body proportions...")
    ratios = calculate_body_ratios(pose_res.pose_landmarks[0])

    print("Sending scan to Gemini AI...")
    gemini_profile = analyze_with_gemini(frame, ratios)

    # Combine measurements + Gemini AI profile and save to JSON
    blueprint = {"measurements": ratios, "appearance": gemini_profile}
    with open("avatar_blueprint.json", "w") as f:
      json.dump(blueprint, f, indent=2)

    print("\nSUCCESS! Saved 'avatar_blueprint.json':")
    print(json.dumps(blueprint, indent=2))
    break

  elif key == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()