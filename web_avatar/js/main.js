// Wires webcam, tracking, the 3D avatar and the UI together.

import * as THREE from "three";
import { createAvatar } from "./avatar.js";
import { createTracker } from "./tracking.js";
import {
  measureFace, classifyFace, headProfile, estimateHeadPose,
  mapExpression, boneDirection, smooth, smoothArray, LM,
} from "./face_math.js";

const $ = (id) => document.getElementById(id);
const video = $("cam");
const canvas = $("scene");
const statusEl = $("status");
const shapeEl = $("shape");

// ------------------------------------------------------------ three.js setup
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color("#1c202c");
scene.add(new THREE.HemisphereLight("#ffffff", "#445066", 1.6));
const key = new THREE.DirectionalLight("#ffffff", 2.0);
key.position.set(3, 6, 8);
scene.add(key);

const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
camera.position.set(0, -2.0, 17);
camera.lookAt(0, -2.0, 0);

const avatar = createAvatar();
scene.add(avatar.root);

function resize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

// ------------------------------------------------------------ smoothed state
const SMOOTH = 0.45;
const expr = { blinkLeft: 0, blinkRight: 0, jaw: 0, smile: 0, frown: 0, brow: 0, lookX: 0, lookY: 0 };
let head = { yaw: 0, pitch: 0, roll: 0 };
let profile = null;
let tracker = null;

// ------------------------------------------------------------ tracking -> avatar
function applyTracking(t, W, H) {
  const aspect = W / H;

  if (t.face) {
    // Pixel coords in display space (mirrored), for distances and angles.
    const px = t.face.map((p) => ({ x: (1 - p.x) * W, y: p.y * H }));

    const m = measureFace(px);
    shapeEl.textContent = `Face shape: ${classifyFace(m)}`;
    profile = smoothArray(profile, headProfile(m), 0.3);
    avatar.setHeadProfile(profile);

    const pose = estimateHeadPose(px);
    head = {
      yaw: smooth(head.yaw, pose.yaw, SMOOTH),
      pitch: smooth(head.pitch, pose.pitch, SMOOTH),
      roll: smooth(head.roll, pose.roll, SMOOTH),
    };
    avatar.setHeadRotation(head.yaw, head.pitch, head.roll);

    const target = mapExpression(t.blendshapes);
    for (const k of Object.keys(expr)) expr[k] = smooth(expr[k], target[k], 0.6);
    avatar.setExpression(expr, performance.now());
  } else {
    shapeEl.textContent = "Face shape: no face";
    applyIdle(performance.now());
  }

  if (t.pose) {
    applyPose(t.pose, aspect);
  } else {
    [avatar.armR, avatar.armL, avatar.legR, avatar.legL].forEach(avatar.resetLimb);
  }
}

// Idle breathing, slow head sway and blinking when the face is lost.
function applyIdle(now) {
  const s = now / 1000;
  avatar.setHeadRotation(Math.sin(s * 0.6) * 0.08, Math.sin(s * 0.4) * 0.03, 0);
  const blink = (s % 3.5) < 0.12 ? 1 : 0;
  avatar.setExpression({ blinkLeft: blink, blinkRight: blink, jaw: 0, smile: 0, frown: 0, brow: 0, lookX: 0, lookY: 0 }, now);
}

// Pose landmarks -> limb directions. Sides are picked by on-screen x, so the
// limb on the character's right is the body part on the screen right.
const ARM_CHAINS = [[11, 13, 15], [12, 14, 16]];
const LEG_CHAINS = [[23, 25, 27], [24, 26, 28]];

function mirrored(lm) {
  return { x: 1 - lm.x, y: lm.y, visibility: lm.visibility ?? 1 };
}

function aimChain(limb, chain, pose, aspect) {
  const pts = chain.map((i) => {
    const lm = pose[i];
    return lm && (lm.visibility ?? 1) > 0.5 ? mirrored(lm) : null;
  });
  const d1 = boneDirection(pts[0], pts[1], aspect);
  if (!d1) {
    avatar.resetLimb(limb);
    return;
  }
  const d2 = boneDirection(pts[1], pts[2], aspect) || d1;
  avatar.aimLimb(
    limb,
    new THREE.Vector3(d1[0], d1[1], 0).normalize(),
    new THREE.Vector3(d2[0], d2[1], 0).normalize(),
  );
}

function applyPose(pose, aspect) {
  const bySide = (chains) => {
    const sorted = chains.slice().sort((a, b) => mirrored(pose[a[0]]).x - mirrored(pose[b[0]]).x);
    return { left: sorted[0], right: sorted[1] };
  };
  const arms = bySide(ARM_CHAINS);
  const legs = bySide(LEG_CHAINS);
  aimChain(avatar.armR, arms.right, pose, aspect);
  aimChain(avatar.armL, arms.left, pose, aspect);
  aimChain(avatar.legR, legs.right, pose, aspect);
  aimChain(avatar.legL, legs.left, pose, aspect);
}

// ------------------------------------------------------------ clothing + colours
function loadTexture(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const tex = new THREE.Texture(img);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.needsUpdate = true;
      URL.revokeObjectURL(url);
      resolve(tex);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not read that image"));
    };
    img.src = url;
  });
}

function wireUi() {
  $("skin").addEventListener("input", (e) => avatar.setSkinColor(e.target.value));
  $("hair").addEventListener("input", (e) => avatar.setHairColor(e.target.value));
  $("shirtColor").addEventListener("input", (e) => avatar.setClothingColor("top", e.target.value));
  $("pantsColor").addEventListener("input", (e) => avatar.setClothingColor("bottom", e.target.value));
  $("showCam").addEventListener("change", (e) => { video.style.display = e.target.checked ? "block" : "none"; });

  for (const [inputId, kind] of [["shirtFile", "top"], ["pantsFile", "bottom"]]) {
    $(inputId).addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        avatar.setClothingTexture(kind, await loadTexture(file));
      } catch (err) {
        statusEl.textContent = err.message;
      }
    });
  }
  document.querySelectorAll("[data-clear]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const kind = btn.dataset.clear;
      avatar.setClothingTexture(kind, null);
      $(kind === "top" ? "shirtFile" : "pantsFile").value = "";
    });
  });

  $("start").addEventListener("click", startCamera);
}

async function startCamera() {
  const btn = $("start");
  btn.disabled = true;
  try {
    statusEl.textContent = "Starting camera...";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    statusEl.textContent = "Loading face and body models (first time takes a few seconds)...";
    tracker = await createTracker();
    statusEl.textContent = "Tracking. Move your face and body.";
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    btn.disabled = false;
  }
}

// ------------------------------------------------------------ demo mode (no camera)
// Open index.html?demo to see the avatar move with made-up face and pose data.
const DEMO = new URLSearchParams(location.search).has("demo");
const DEMO_W = 640;
const DEMO_H = 480;

function demoTrack(now) {
  const s = now / 1000;
  // Face in display pixels, then converted to raw (unmirrored) normalized coords.
  const d = Array.from({ length: 478 }, () => ({ x: 320, y: 240 }));
  const put = (i, x, y) => (d[i] = { x, y });
  const yaw = Math.sin(s * 0.8) * 25;                 // nose moves sideways
  put(LM.HEAD_TOP, 320, 60); put(LM.CHIN, 320, 210);
  put(LM.FOREHEAD_L, 270, 90); put(LM.FOREHEAD_R, 370, 90);
  put(LM.CHEEK_L, 250, 150); put(LM.CHEEK_R, 390, 150);
  put(LM.JAW_L, 275, 190); put(LM.JAW_R, 365, 190);
  put(LM.EYE_OUTER_A, 350, 130 + Math.sin(s) * 6); put(LM.EYE_OUTER_B, 290, 130);
  put(LM.EYE_LEFT_CENTER, 300, 128); put(LM.EYE_RIGHT_CENTER, 340, 128);
  put(LM.NOSE_TIP, 320 + yaw, 180);
  const face = d.map((p) => ({ x: 1 - p.x / DEMO_W, y: p.y / DEMO_H, z: 0 }));

  const open = (Math.sin(s * 1.5) + 1) / 2;           // mouth opens and closes
  const blink = (s % 3) < 0.15 ? 1 : 0;
  const blendshapes = {
    jawOpen: open * 0.7,
    mouthSmileLeft: 0.5 + 0.3 * Math.sin(s * 0.5),
    mouthSmileRight: 0.5 + 0.3 * Math.sin(s * 0.5),
    eyeBlinkLeft: blink,
    eyeBlinkRight: blink,
    browInnerUp: Math.max(0, Math.sin(s * 0.7)),
  };

  // Pose: left arm waves up, right arm hangs down. Coordinates are raw (unmirrored).
  const pose = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 1 }));
  const set = (i, x, y) => (pose[i] = { x, y, visibility: 1 });
  set(11, 0.42, 0.40); set(12, 0.58, 0.40);
  set(23, 0.44, 0.70); set(24, 0.56, 0.70);
  set(25, 0.45, 0.85); set(26, 0.55, 0.85);
  set(27, 0.45, 0.98); set(28, 0.55, 0.98);
  set(13, 0.40 - 0.08 * Math.cos(s), 0.20 + 0.02 * Math.sin(s)); set(15, 0.36 - 0.10 * Math.cos(s), 0.08);
  set(14, 0.60, 0.58); set(16, 0.60, 0.72);
  return { face, blendshapes, pose };
}

// ------------------------------------------------------------ main loop
function frame(now) {
  requestAnimationFrame(frame);

  try {
    if (DEMO) {
      applyTracking(demoTrack(now), DEMO_W, DEMO_H);
    } else if (tracker && video.readyState >= 2 && video.videoWidth > 0) {
      const t = tracker.detect(video, now);
      applyTracking(t, video.videoWidth, video.videoHeight);
    } else {
      applyIdle(now);
    }
  } catch (err) {
    // Keep rendering even if one frame fails.
    console.warn("frame skipped:", err);
  }

  renderer.render(scene, camera);
}

wireUi();
if (DEMO) statusEl.textContent = "Demo mode: made-up face and pose data.";
requestAnimationFrame(frame);
