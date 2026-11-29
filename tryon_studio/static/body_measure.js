// Body measurement from a webcam photo, using MediaPipe Pose (same official model as the Python tools).
// Output is in stature units: every length is divided by the person's standing height, so
// people of any size compare on the same scale. Lengths come from a flat frontal photo, so they
// are approximate: arms held out from the body and foreshortening change them.

import { PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const POSE_MODEL = "models/pose_landmarker_lite.task";

// MediaPipe Pose indices.
const NOSE = 0, EYE_L = 2, EYE_R = 5, EAR_L = 7, EAR_R = 8;
const SH_L = 11, SH_R = 12, EL_L = 13, EL_R = 14, WR_L = 15, WR_R = 16;
const HIP_L = 23, HIP_R = 24, KN_L = 25, KN_R = 26, AN_L = 27, AN_R = 28;

// Nose to ankle is about 92% of standing height (the top of the head sits above the nose).
const NOSE_TO_ANKLE_RATIO = 0.92;
const VIS = 0.5;

let landmarkerPromise = null;

function getLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
      return PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: POSE_MODEL },
        runningMode: "IMAGE",
        numPoses: 1,
      });
    })();
  }
  return landmarkerPromise;
}

// Measure a full-body photo. `image` is an HTMLImageElement or canvas.
// Returns { segments, face, width, height } or throws if no person is found.
export async function measureBody(image) {
  const width = image.naturalWidth || image.width;
  const height = image.naturalHeight || image.height;
  const landmarker = await getLandmarker();
  const result = landmarker.detect(image);
  const lm = result.landmarks && result.landmarks[0];
  if (!lm) throw new Error("No person found. Stand in full view of the camera, facing it, with arms slightly away from the body.");

  const p = (i) => ({ x: lm[i].x * width, y: lm[i].y * height, v: lm[i].visibility ?? 1 });
  const ok = (...ids) => ids.every((i) => p(i).v >= VIS);
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const avg = (vals) => (vals.length ? vals.reduce((s, v) => s + v, 0) / vals.length : 0);

  if (!ok(NOSE, AN_L, AN_R, SH_L, SH_R, HIP_L, HIP_R)) {
    throw new Error("Could not see your head, shoulders, hips and ankles. Step back so your full body fits in the frame.");
  }

  const stature = dist(p(NOSE), mid(p(AN_L), p(AN_R))) / NOSE_TO_ANKLE_RATIO;
  const norm = (px) => px / stature;

  const limb = (pairs) => avg(pairs.flatMap(([a, b]) => (ok(a, b) ? [dist(p(a), p(b))] : [])));

  const segments = {
    torso: norm(dist(mid(p(SH_L), p(SH_R)), mid(p(HIP_L), p(HIP_R)))),
    shoulders: norm(dist(p(SH_L), p(SH_R))),
    hips: norm(dist(p(HIP_L), p(HIP_R))),
    upperArm: norm(limb([[SH_L, EL_L], [SH_R, EL_R]])),
    forearm: norm(limb([[EL_L, WR_L], [EL_R, WR_R]])),
    thigh: norm(limb([[HIP_L, KN_L], [HIP_R, KN_R]])),
    shin: norm(limb([[KN_L, AN_L], [KN_R, AN_R]])),
  };
  // Missing limb lengths (hidden by clothing or pose) are left out, so the body keeps its default proportions.
  Object.keys(segments).forEach((k) => {
    if (!(segments[k] > 0)) delete segments[k];
  });

  // Head box in photo pixels (crown to chin), from the ear span. Ear landmarks sit at the ear canal,
  // so the full head width is about 1.55 times the ear span; head height is about 1.5 times the width,
  // and the head centre sits just below the eyes.
  let face = null;
  if (ok(EAR_L, EAR_R)) {
    const earSpan = dist(p(EAR_L), p(EAR_R));
    const headW = earSpan * 1.55;
    const headH = headW * 1.5;
    const eyeY = ok(EYE_L, EYE_R) ? (p(EYE_L).y + p(EYE_R).y) / 2 : p(EAR_L).y - headH * 0.05;
    face = {
      cx: (p(EAR_L).x + p(EAR_R).x) / 2,
      cy: eyeY + 0.05 * headH,
      w: headW,
      h: headH,
    };
  }

  return { segments, face, width, height, stature };
}
