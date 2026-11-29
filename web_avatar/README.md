# 3D Webcam Avatar (browser)

A 3D procedural character that follows your face and body through the webcam.
It runs in the browser with three.js and MediaPipe.

## Run

Camera needs a secure context, so serve the folder over localhost:

```powershell
cd C:\Users\Acer\Documents\testAnimatedPy\web_avatar
python -m http.server 8000
```

Open `http://localhost:8000` and press **Start camera**.

To preview without a camera, open `http://localhost:8000/?demo`.

## What it does

- **Face**: head turn, tilt and nod, blink, mouth open, smile, brow raise and eye gaze.
- **Face shape**: the head is a lathe built from your measured face (forehead, cheek, jaw, length), and the label shows oval / round / square / heart / long.
- **Body**: arms and legs are aimed from the pose landmarks. Limbs on the screen-left and screen-right are assigned by where they appear on screen.
- **Clothing**: pick a colour for the top and bottom, or upload a PNG. The top image is shown as a decal on the chest. The bottom image is shown on the legs.

## Files

```
index.html          UI, layout, import map for three.js
js/main.js          webcam, loop, wiring, demo data
js/tracking.js      MediaPipe FaceLandmarker + PoseLandmarker (browser)
js/avatar.js        3D character: head lathe, face parts, limbs, clothing
js/face_math.js     pure maths: face shape, head pose, expression mapping (no DOM, no three.js)
```

Libraries come from CDNs: three.js 0.170.0 (jsdelivr) and @mediapipe/tasks-vision 0.10.14 (jsdelivr). Model files come from Google's official MediaPipe storage. Nothing is installed on the PC.

## Known limits

- Head pose and arm direction are estimated from 2D landmarks, so they are approximate. Depth is not tracked.
- Clothing images are flat decals. They do not follow body folds or the turn of the body.
- Hands are simple spheres. Fingers are not tracked.
- The face-shape thresholds are a heuristic. Tune them in `face_math.js`.
