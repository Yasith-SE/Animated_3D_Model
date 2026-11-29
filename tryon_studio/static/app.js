// Try-On Studio front end: 3D scene, customisation, wardrobe, and calls to the server's AI API.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Character, DEFAULT_APPEARANCE } from "./avatar3d.js";
import { TOPS, BOTTOMS, fabricTexture } from "./catalog.js";
import { createRealisticCharacter, posesFor } from "./glb_character.js";
import { measureBody } from "./body_measure.js";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";

// Declared before the first frame() call, which reads it.
let realistic = null; // the active realistic (GLB) character, or null in stylised mode

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

// ------------------------------------------------------------------ 3D scene

const canvas = $("#scene");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const scene = new THREE.Scene();
// Opaque canvas (alpha: false) renders reliably; the stage gradient is drawn as the scene background.
function stageGradient() {
  const css = getComputedStyle(document.documentElement);
  const top = css.getPropertyValue("--stage-top").trim() || "#2a3350";
  const bottom = css.getPropertyValue("--stage-bottom").trim() || "#161c2c";
  const c = document.createElement("canvas");
  c.width = 4;
  c.height = 256;
  const g = c.getContext("2d");
  const grad = g.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, top);
  grad.addColorStop(1, bottom);
  g.fillStyle = grad;
  g.fillRect(0, 0, 4, 256);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
scene.background = stageGradient();

const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
camera.position.set(0, -3.0, 19);

const controls = new OrbitControls(camera, canvas);
controls.target.set(0, -3.0, 0);
controls.enablePan = false;
controls.minDistance = 8;
controls.maxDistance = 32;
controls.update();

scene.add(new THREE.HemisphereLight(0xffffff, 0x556070, 1.8));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(5, 10, 8);
scene.add(sun);

const character = new Character();
scene.add(character.root);

function resize() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
// The stage can change size after startup (fonts, layout, phone rotation). Follow it.
if (window.ResizeObserver) new ResizeObserver(resize).observe(canvas);
resize();

const clock = new THREE.Clock();
let elapsed = 0;
function frame() {
  const dt = Math.min(clock.getDelta(), 0.05);
  elapsed += dt;
  character.update(elapsed, dt);
  if (realistic) realistic.update(dt);
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
frame();

// ------------------------------------------------------------------ state

const state = {
  photo: null,        // data URL of the shopper's photo (downscaled), sent to the AI
  garment: null,      // data URL of a garment photo for AI try-on
  blueprint: null,    // last blueprint returned by the AI
  look: { ...defaultLook() },
  top: TOPS[0],
  bottom: BOTTOMS[0],
  topPrint: null,     // THREE.Texture: user's own print on the top
  bottomPrint: null,
  configured: false,
  scan: null, // { img, segments, face } from the webcam/photo body measurement
  outfitChosen: false, // true once the user picks clothes or an AI outfit; until then the model keeps its own outfit
  body: "realistic-male", // "realistic-female" | "realistic-male" | "stylised"
};

function defaultLook() {
  return {
    skin: DEFAULT_APPEARANCE.skin,
    hair: DEFAULT_APPEARANCE.hair,
    hairStyle: DEFAULT_APPEARANCE.hairStyle,
    build: DEFAULT_APPEARANCE.build,
    height: DEFAULT_APPEARANCE.height,
    glasses: DEFAULT_APPEARANCE.glasses,
  };
}

function renderCharacter() {
  const { look, top, bottom } = state;
  character.setAppearance({
    skin: look.skin,
    hair: look.hair,
    hairStyle: look.hairStyle,
    build: look.build,
    height: look.height,
    glasses: look.glasses,
    top: { type: top.type, color: top.color, texture: fabricTexture(top), decal: state.topPrint },
    bottom: { type: bottom.type, color: bottom.color, texture: fabricTexture(bottom), decal: state.bottomPrint },
  });
  if (realistic) {
    realistic.setAppearance({ build: look.build, height: look.height });
    realistic.setOutfit(state.outfitChosen ? { top: top.color, bottom: bottom.color } : null);
  }
}

// ------------------------------------------------------------------ helpers

async function api(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let data = {};
  try {
    data = await res.json();
  } catch {
    // Non-JSON error page; handled below.
  }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status}).`);
  return data;
}

let busyCount = 0;
// Runs an AI call with a busy indicator. `fn` must set the message text on success.
async function withBusy(msgSel, fn) {
  const msg = $(msgSel);
  msg.className = "msg";
  msg.textContent = "Working... this can take 10 to 30 seconds.";
  busyCount++;
  $("#busy").hidden = false;
  try {
    await fn();
  } catch (err) {
    msg.className = "msg error";
    msg.textContent = err.message || "Something went wrong.";
  } finally {
    busyCount--;
    if (busyCount === 0) $("#busy").hidden = true;
  }
}

function setMsg(sel, text, kind = "") {
  const el = $(sel);
  el.className = kind ? `msg ${kind}` : "msg";
  el.textContent = text;
}

// Downscale the picture so uploads stay small. Returns a data URL.
async function fileToDataUrl(file, { maxSide = 1024, keepPng = false } = {}) {
  if (!file || !file.type.startsWith("image/")) {
    throw new Error("Please choose an image file (JPEG, PNG or WebP).");
  }
  if (file.size > 20 * 1024 * 1024) {
    throw new Error("That file is over 20 MB. Please choose a smaller image.");
  }
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const out = document.createElement("canvas");
  out.width = width;
  out.height = height;
  const ctx = out.getContext("2d");
  const usePng = keepPng && file.type === "image/png";
  if (!usePng) {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);
  }
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return usePng ? out.toDataURL("image/png") : out.toDataURL("image/jpeg", 0.9);
}

function loadTexture(dataUrl) {
  return new Promise((resolve, reject) => {
    new THREE.TextureLoader().load(
      dataUrl,
      (texture) => {
        texture.colorSpace = THREE.SRGBColorSpace;
        resolve(texture);
      },
      undefined,
      () => reject(new Error("Could not read that image.")),
    );
  });
}

function showImage(sel, src) {
  const el = $(sel);
  el.src = src;
  el.hidden = false;
}

// ------------------------------------------------------------------ body: stylised or realistic

const realisticChars = new Map(); // body key -> loaded character
let bodyToken = 0;               // ignores slow loads that a newer choice has overtaken

const STYLISED_POSES = [
  { id: "idle", label: "Idle" },
  { id: "wave", label: "Wave" },
  { id: "walk", label: "Walk" },
  { id: "hands", label: "Hands on hips" },
  { id: "tpose", label: "T-pose" },
  { id: "turn", label: "Turn" },
];

function bodyFromGender(gender) {
  if (gender === "feminine") return "realistic-female";
  if (gender === "masculine") return "realistic-male";
  return null;
}

function frameCamera(mode) {
  if (mode === "realistic") {
    controls.minDistance = 3;
    controls.target.set(0, 0.9, 0);
    camera.position.set(0, 1.1, 4.6);
  } else {
    controls.minDistance = 8;
    controls.target.set(0, -3.0, 0);
    camera.position.set(0, -3.0, 19);
  }
  controls.update();
}

function setActivePose(id) {
  $$(".pose").forEach((b) => b.classList.toggle("active", b.dataset.pose === id));
}

function renderPoseButtons(poses) {
  const wrap = $("#poses");
  wrap.textContent = "";
  for (const pose of poses) {
    const button = document.createElement("button");
    button.className = "pose";
    button.type = "button";
    button.dataset.pose = pose.id;
    button.textContent = pose.label;
    button.addEventListener("click", () => playPose(pose.id));
    wrap.appendChild(button);
  }
}

function playPose(id) {
  setActivePose(id);
  if (state.body === "stylised") character.setPose(id);
  else if (realistic) realistic.play(id);
}

function setBodyButtons(body) {
  $$(".body-btn").forEach((b) => b.classList.toggle("active", b.dataset.body === body));
}

// Wardrobe works on the stylised body (full swaps) and on the male body (outfit colours).
function setWardrobeEnabled(on) {
  $$("#topGrid button, #bottomGrid button, #printTop, #printBottom, #clearTopPrint, #clearBottomPrint")
    .forEach((el) => (el.disabled = !on));
  $("#wardrobeNote").hidden = on;
}

async function setBody(body) {
  state.body = body;
  const stylised = body === "stylised";
  const token = ++bodyToken;
  setBodyButtons(body);

  // Stylised-only controls are disabled in realistic mode.
  ["#skin", "#hair", "#hairStyle", "#glasses"].forEach((sel) => ($(sel).disabled = !stylised));
  setWardrobeEnabled(stylised);

  character.root.visible = stylised;
  if (stylised) {
    realistic = null;
    realisticChars.forEach((c) => (c.object.visible = false));
    frameCamera("stylised");
    renderPoseButtons(STYLISED_POSES);
    playPose("idle");
    return;
  }

  $("#busy").hidden = false;
  $("#busy").textContent = "Loading realistic model...";
  try {
    if (!realisticChars.has(body)) {
      const char = await createRealisticCharacter(body);
      realisticChars.set(body, char);
      scene.add(char.object);
    }
    if (token !== bodyToken) return; // user switched again while loading

    realisticChars.forEach((c, key) => (c.object.visible = key === body));
    realistic = realisticChars.get(body);
    applyScan(realistic);
    frameCamera("realistic");
    renderPoseButtons(posesFor(body));
    setWardrobeEnabled(realistic.supportsOutfit);
    renderCharacter();
    playPose("idle");
  } catch (err) {
    if (token === bodyToken) {
      alert(`Could not load the realistic model: ${err.message}`);
      setBody("stylised");
    }
  } finally {
    if (token === bodyToken) {
      $("#busy").hidden = true;
      $("#busy").textContent = "Working...";
    }
  }
}

// ------------------------------------------------------------------ blueprint

function applyBlueprint(bp) {
  state.blueprint = bp;
  state.look = {
    skin: bp.skin_tone_hex,
    hair: bp.hair_color_hex,
    hairStyle: bp.hair_style,
    build: bp.body_build,
    height: bp.height_category,
    glasses: bp.glasses,
  };
  state.top = { id: "ai-top", name: "Your top", kind: "top", type: bp.top_type, color: bp.top_color_hex };
  state.bottom = { id: "ai-bottom", name: "Your bottoms", kind: "bottom", type: bp.bottom_type, color: bp.bottom_color_hex };
  syncLookControls();
  renderGrids();
  renderCharacter();
  state.outfitChosen = true;
  const body = bodyFromGender(bp.gender_presentation);
  if (body) setBody(body);
}

function currentBlueprint() {
  const bp = state.blueprint || {};
  return {
    gender_presentation: bp.gender_presentation || "neutral",
    body_build: state.look.build,
    height_category: state.look.height,
    skin_tone_hex: state.look.skin,
    hair_style: state.look.hairStyle,
    hair_color_hex: state.look.hair,
    glasses: state.look.glasses,
    top_type: state.top.type,
    top_color_hex: state.top.color,
    bottom_type: state.bottom.type,
    bottom_color_hex: state.bottom.color,
    summary: bp.summary || "",
  };
}

function showSummary(bp) {
  const el = $("#summary");
  el.textContent = "";
  [
    bp.summary,
    `Build: ${bp.body_build}, height: ${bp.height_category}, hair: ${bp.hair_style}${bp.glasses ? ", glasses" : ""}`,
    `Outfit: ${bp.top_type} and ${bp.bottom_type}`,
  ]
    .filter(Boolean)
    .forEach((line) => {
      const p = document.createElement("div");
      p.textContent = line;
      el.appendChild(p);
    });
  el.hidden = false;
}

// ------------------------------------------------------------------ controls

const LOOK_CONTROLS = { skin: "#skin", hair: "#hair", hairStyle: "#hairStyle", build: "#build", height: "#height" };

function syncLookControls() {
  for (const [key, sel] of Object.entries(LOOK_CONTROLS)) $(sel).value = state.look[key];
  $("#glasses").checked = state.look.glasses;
}

for (const [key, sel] of Object.entries(LOOK_CONTROLS)) {
  $(sel).addEventListener("input", (e) => {
    state.look[key] = e.target.value;
    renderCharacter();
  });
}
$$(".body-btn").forEach((btn) => btn.addEventListener("click", () => setBody(btn.dataset.body)));
$("#glasses").addEventListener("change", (e) => {
  state.look.glasses = e.target.checked;
  renderCharacter();
});

function swatchBackground(item) {
  if (!item.pattern) return item.color;
  return `repeating-linear-gradient(90deg, ${item.color} 0 12px, ${item.color2} 12px 24px)`;
}

function renderGrid(el, items, kind) {
  el.textContent = "";
  for (const item of items) {
    const button = document.createElement("button");
    button.className = "swatch";
    button.type = "button";
    button.setAttribute("aria-pressed", String(state[kind].id === item.id));
    if (state[kind].id === item.id) button.classList.add("selected");

    const chip = document.createElement("span");
    chip.className = "chip";
    chip.style.background = swatchBackground(item);
    const label = document.createElement("span");
    label.textContent = item.name;
    button.append(chip, label);

    button.addEventListener("click", () => {
      state[kind] = item;
      state.outfitChosen = true;
      renderGrids();
      renderCharacter();
    });
    el.appendChild(button);
  }
}

function renderGrids() {
  renderGrid($("#topGrid"), TOPS, "top");
  renderGrid($("#bottomGrid"), BOTTOMS, "bottom");
}

$("#printTop").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const url = await fileToDataUrl(file, { keepPng: true });
    state.topPrint = await loadTexture(url);
    renderCharacter();
  } catch (err) {
    alert(err.message);
  }
});
$("#printBottom").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const url = await fileToDataUrl(file, { keepPng: true });
    state.bottomPrint = await loadTexture(url);
    renderCharacter();
  } catch (err) {
    alert(err.message);
  }
});
$("#clearTopPrint").addEventListener("click", () => {
  state.topPrint = null;
  $("#printTop").value = "";
  renderCharacter();
});
$("#clearBottomPrint").addEventListener("click", () => {
  state.bottomPrint = null;
  $("#printBottom").value = "";
  renderCharacter();
});

// Tabs
$$(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    $$(".tab").forEach((t) => {
      const active = t === tab;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", String(active));
    });
    $$(".tabpanel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab.dataset.tab}`));
  });
});


// ------------------------------------------------------------------ photo -> character

$("#photoInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    state.photo = await fileToDataUrl(file);
    showImage("#photoPreview", state.photo);
    setMsg("#photoMsg", "Photo ready. Press Create my character.", "ok");
    updateAiButtons();
  } catch (err) {
    state.photo = null;
    setMsg("#photoMsg", err.message, "error");
    updateAiButtons();
  }
});

$("#makeAvatar").addEventListener("click", () => {
  if (!state.photo) return;
  withBusy("#photoMsg", async () => {
    const scanNote = await measureScan();
    const { blueprint } = await api("/api/character", { image: state.photo });
    applyBlueprint(blueprint);
    showSummary(blueprint);
    setMsg("#photoMsg", `${scanNote} Character created. Adjust it in Look, or try clothes in Wardrobe.`, state.scan ? "ok" : "error");
  });
});

$("#demoAvatar").addEventListener("click", () => {
  state.blueprint = null;
  state.look = { ...defaultLook() };
  state.top = TOPS[0];
  state.bottom = BOTTOMS[0];
  $("#summary").hidden = true;
  state.outfitChosen = false;
  setBody("stylised");
  syncLookControls();
  renderGrids();
  renderCharacter();
  setMsg("#photoMsg", "Demo character loaded. No AI was used.", "ok");
});

// ------------------------------------------------------------------ AI looks

$("#makePortrait").addEventListener("click", () => {
  withBusy("#aiMsg", async () => {
    const body = { blueprint: currentBlueprint() };
    if ($("#usePhotoRef").checked && state.photo) body.photo = state.photo;
    const { image } = await api("/api/portrait", body);
    showImage("#portraitOut", image);
    setMsg("#aiMsg", "Portrait ready.", "ok");
  });
});

$("#garmentFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    state.garment = await fileToDataUrl(file, { keepPng: true });
    showImage("#garmentPreview", state.garment);
    setMsg("#aiMsg", "Garment photo ready.", "ok");
  } catch (err) {
    state.garment = null;
    setMsg("#aiMsg", err.message, "error");
  }
});

$("#runTryon").addEventListener("click", () => {
  if (!state.photo) return setMsg("#aiMsg", "Add your photo in step 1 first.", "error");
  if (!state.garment) return setMsg("#aiMsg", "Choose a garment photo first.", "error");
  withBusy("#aiMsg", async () => {
    const { image } = await api("/api/tryon", {
      person: state.photo,
      garment: state.garment,
      garmentType: $("#garmentType").value,
      note: $("#tryNote").value,
    });
    showImage("#tryonOut", image);
    setMsg("#aiMsg", "Try-on ready. This is an AI estimate, not a guarantee of fit.", "ok");
  });
});

function updateAiButtons() {
  $("#makeAvatar").disabled = !(state.photo && state.configured);
  $("#makePortrait").disabled = !state.configured;
  $("#runTryon").disabled = !state.configured;
}

async function loadStatus() {
  const pill = $("#aiStatus");
  try {
    const res = await fetch("/api/status");
    const status = await res.json();
    state.configured = !!status.configured;
    pill.textContent = status.configured ? `AI ready · ${status.imageModel}` : "AI off: GEMINI_API_KEY not set on server";
    pill.className = `pill ${status.configured ? "pill-ok" : "pill-bad"}`;
  } catch {
    state.configured = false;
    pill.textContent = "Server not reachable. Start server.py";
    pill.className = "pill pill-bad";
  }
  updateAiButtons();
}

// ------------------------------------------------------------------ body scan -> realistic shape and face

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not read the photo."));
    img.src = src;
  });
}

// Measures the body in state.photo and stores it. Returns a short message; never throws,
// so the AI character still gets created when measurement fails.
async function measureScan() {
  try {
    const img = await loadImage(state.photo);
    const m = await measureBody(img);
    state.scan = { img, segments: m.segments, face: m.face };
    return `Body measured from your photo (${Object.keys(m.segments).length} proportions${m.face ? ", face found" : ", no face found"}).`;
  } catch (err) {
    state.scan = null;
    return `Body not measured: ${err.message}`;
  }
}

// Apply the stored scan to a realistic character. Without a scan, the original body is restored.
function applyScan(char) {
  if (!state.scan) {
    char.setShape(null);
    return;
  }
  char.setShape(state.scan.segments);
  if (char.supportsFace && state.scan.face) {
    char.setFace(state.scan.img, state.scan.face);
  }
}

// Export the current realistic character as a standard glTF 2.0 binary (.glb).
$("#downloadGlb").addEventListener("click", () => {
  if (!realistic) return setMsg("#photoMsg", "Choose Male or Female first.", "error");
  const exporter = new GLTFExporter();
  exporter.parse(
    realistic.object,
    (glb) => {
      const url = URL.createObjectURL(new Blob([glb], { type: "model/gltf-binary" }));
      const a = document.createElement("a");
      a.href = url;
      a.download = `character-${state.body}.glb`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
      setMsg("#photoMsg", "GLB downloaded. The face photo is shown in the viewer only and is not in the file.", "ok");
    },
    (err) => setMsg("#photoMsg", `Export failed: ${err.message || err}`, "error"),
    { binary: true },
  );
});

// ------------------------------------------------------------------ webcam full-body scan

let camStream = null;

function stopCamera() {
  if (camStream) camStream.getTracks().forEach((t) => t.stop());
  camStream = null;
  $("#camPreview").srcObject = null;
  $("#camBox").hidden = true;
  $("#scanCam").disabled = false;
}

$("#scanCam").addEventListener("click", async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return setMsg("#photoMsg", "This browser cannot open the webcam. Use Chrome or Edge, or choose a photo instead.", "error");
  }
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 1280 } },
      audio: false,
    });
    $("#camPreview").srcObject = camStream;
    $("#camBox").hidden = false;
    $("#scanCam").disabled = true;
    setMsg("#photoMsg", "Stand back so your head to your feet are in the frame, then press Capture.");
  } catch (err) {
    setMsg("#photoMsg", `Webcam not available: ${err.message}`, "error");
  }
});

$("#stopCam").addEventListener("click", () => {
  stopCamera();
  setMsg("#photoMsg", "");
});

$("#captureCam").addEventListener("click", () => {
  const video = $("#camPreview");
  if (!video.videoWidth) return setMsg("#photoMsg", "The camera is still starting. Try again in a moment.", "error");
  const scale = Math.min(1, 1024 / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  const ctx = canvas.getContext("2d");
  ctx.translate(canvas.width, 0); // the preview is mirrored; flip back so the saved photo is not reversed
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  state.photo = canvas.toDataURL("image/jpeg", 0.9);
  showImage("#photoPreview", state.photo);
  stopCamera();
  updateAiButtons();
  setMsg("#photoMsg", "Scan captured. Creating your character...", "ok");
  $("#makeAvatar").click();
});

// ------------------------------------------------------------------ start

syncLookControls();
renderGrids();
renderCharacter();
setBody(state.body);
loadStatus();
