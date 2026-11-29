# Webcam Animated Avatar with Clothing

A Bitmoji-style 2D avatar that follows you through the webcam:

- **Face**: head tilt, blinking, eye gaze, mouth open and smile are copied from your face.
- **Face shape**: the head outline is built from your measured face (forehead, cheek, jaw and length), and the shape is labelled as oval / round / square / heart / long.
- **Body**: shoulders, arms, hips and legs follow your pose.
- **Clothing**: give it a photo of a garment. The background is removed automatically and the garment is stretched onto your body with the shoulders and hips as anchors.

## Project layout

```
config.py          paths, camera settings, landmark indices, smoothing
tracking.py        MediaPipe Face Landmarker + Pose Landmarker wrappers (raw data)
face_shape.py      face measurement, shape classification, head outline geometry
avatar_state.py    smoothing, turns raw data into avatar state
clothing.py        wardrobe, background removal, garment warping
renderer.py        draws the avatar and clothing (OpenCV)
main.py            webcam loop, keyboard controls, add-clothing command
tests/test_offline.py   checks that run without a webcam
assets/clothing/top/     top garments (PNG)
assets/clothing/bottom/  bottom garments (PNG)
```

`avatar_test.py` is your original face-only test and is not changed.

## Setup

Use Python 3.12 or 3.14 (3.14 is what this project was tested with).

```powershell
cd C:\Users\Acer\Documents\testAnimatedPy
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

The first run downloads two model files from Google's official MediaPipe storage
(`face_landmarker.task` ~3.7 MB and `pose_landmarker_lite.task` ~5.8 MB). They are
model weights, not programs, and nothing is executed from them.

### Safety notes on downloads
- Install packages only from PyPI with `pip install -r requirements.txt`. The versions are pinned.
- Do not run `.exe`/`.bat` files from random sites for this project. None are needed.
- Your environment currently has both `opencv-python` and `opencv-contrib-python` installed. They both provide `cv2` and can conflict. The project only needs `opencv-python`, so you can run `python -m pip uninstall -y opencv-contrib-python` and then `python -m pip install opencv-python==5.1.0.95`.

## Run

```powershell
python main.py
```

| Key | Action |
|-----|--------|
| `n` | next top garment |
| `m` | next bottom garment |
| `t` | show / hide top |
| `y` | show / hide bottom |
| `c` | camera image behind the avatar on / off |
| `r` | reload the clothing folder |
| `q` / `Esc` | quit |

## Add clothing from a photo

```powershell
python main.py add-clothing C:\path\to\tshirt.jpg --kind top --name red_tee
python main.py add-clothing C:\path\to\jeans.jpg --kind bottom --name blue_jeans
```

Then press `r` in the avatar window. Tips for good results:
- Photograph the garment flat on a plain background, with good light and no shadows.
- The garment should fill most of the photo.
- You can also use a PNG with a transparent background. It is used as-is.

To fine-tune the fit, place a `name.json` file next to the PNG:

```json
{ "anchors": [[0.0, 0.10], [1.0, 0.10], [0.5, 1.0]] }
```

The three points are `[left, right, bottom]` as fractions of the garment image (0..1).
For tops, left/right should be the shoulder points and bottom the hem centre.
For bottoms, left/right should be the waist corners and bottom the ankle centre.

## Tuning

Everything tunable is in `config.py`:
- `SMOOTHING`: higher = faster but jittery, lower = smoother but laggy.
- `MIN_JOINT_VISIBILITY`: lower = more body parts drawn, but less reliable.
- `classify_face()` in `face_shape.py`: the face-shape thresholds are a simple heuristic. Adjust them for your own face.

## Tests

```powershell
python tests/test_offline.py
```

This checks face measurement, shape classification, background removal, garment warping and rendering, using synthetic data. It writes preview images to `tests/out/`.

## Known limits
- Clothing type (`top` / `bottom`) is chosen by you, not detected automatically from the photo.
- Best with the upper body visible. Full-body tracking works only when the legs are in frame.
- The avatar is 2D. Clothing is a flat warp, so it does not follow body folds.
- Face-shape labels are approximate.
# 3D_Ai_animated_model
