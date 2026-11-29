// Browser-side MediaPipe: face landmarks + blendshapes, and body pose.
// Models are the same official files the Python version downloads.

import { FaceLandmarker, PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const FACE_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const POSE_MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";

export async function createTracker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);

  const face = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: FACE_MODEL },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true,
  });

  const pose = await PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: POSE_MODEL },
    runningMode: "VIDEO",
    numPoses: 1,
  });

  let lastTs = -1;

  return {
    // Returns { face, blendshapes, pose, worldPose } or nulls when nothing is found.
    // `video` is the HTMLVideoElement. `now` is performance.now().
    detect(video, now) {
      // MediaPipe needs strictly increasing timestamps.
      const ts = Math.max(now, lastTs + 1);
      lastTs = ts;

      const faceRes = face.detectForVideo(video, ts);
      const poseRes = pose.detectForVideo(video, ts);

      const faceLm = faceRes.faceLandmarks && faceRes.faceLandmarks[0];
      const bsList = faceRes.faceBlendshapes && faceRes.faceBlendshapes[0];
      const blendshapes = {};
      if (bsList) for (const c of bsList.categories) blendshapes[c.categoryName] = c.score;

      const poseLm = poseRes.landmarks && poseRes.landmarks[0];

      return {
        face: faceLm || null,           // normalized 0..1, not yet mirrored
        blendshapes,
        pose: poseLm || null,           // normalized 0..1, not yet mirrored
      };
    },
    close() {
      face.close();
      pose.close();
    },
  };
}
