// Realistic character loader: GLB model, size normalisation, animation, outfit colours,
// reshaping from a webcam scan, and a face photo projected onto the head.
//   Male   = Ready Player Me sample model (procedural motion, outfit recolour, head face projection).
//   Female = Michelle (own clips for T-pose and dance, procedural motion for idle, walk and run).

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { createProcedural } from "./procedural.js";
import { baseSegments, factorsFrom, captureRig, restoreRig, reshapeRig, findMesh } from "./reshape.js";

export const REALISTIC_FILES = {
  "realistic-male": "models/male_rpm.glb",
  "realistic-female": "models/female_michelle.glb",
};

const TARGET_HEIGHT = 1.75;
const BUILD_WIDTH = { slim: 0.9, average: 1, athletic: 1.04, heavy: 1.14 };
const HEIGHT_SCALE = { short: 0.94, average: 1, tall: 1.06 };
const FACE_MESH_NAMES = ["Wolf3D_Head"];

// Pose definitions. Per body, `planFor` decides how each one is played.
export const REALISTIC_POSES = [
  { id: "idle", label: "Idle", gait: 0 },
  { id: "walk", label: "Walk", gait: 1 },
  { id: "run", label: "Run", gait: 1.8 },
  { id: "tpose", label: "T-pose" },
  { id: "dance", label: "Dance", femaleOnly: true },
  { id: "turn", label: "Turn", spin: 0.9 },
];

function planFor(pose, bodyKey) {
  const female = bodyKey === "realistic-female";
  if (pose.spin) return { kind: "spin", spin: pose.spin };
  if (pose.gait !== undefined) return { kind: "procedural", gait: pose.gait, label: pose.label };
  if (pose.id === "tpose") {
    return female ? { kind: "clip", clip: "TPose", label: "T-pose" } : { kind: "rest", label: "Rest" };
  }
  if (pose.id === "dance") {
    return female ? { kind: "clip", clip: "SambaDance", label: "Dance" } : null;
  }
  return null;
}

// Pose buttons for one body: [{ id, label }].
export function posesFor(bodyKey) {
  return REALISTIC_POSES.map((p) => ({ p, plan: planFor(p, bodyKey) }))
    .filter((x) => x.plan)
    .map((x) => ({ id: x.p.id, label: x.plan.label || x.p.label }));
}

const loader = new GLTFLoader();
const fileCache = new Map();
function loadFile(url) {
  if (!fileCache.has(url)) fileCache.set(url, loader.loadAsync(url));
  return fileCache.get(url);
}

// Face projection: the photo is projected from the front onto the head, inside an oval mask.
// It is shader-only, so it does not appear in an exported GLB (the export keeps the shape and outfit colours).
function faceMaterialSetup(material, uniforms) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uFace = uniforms.uFace;
    shader.uniforms.uFaceBox = uniforms.uFaceBox;
    shader.uniforms.uFaceZ = uniforms.uFaceZ;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vRestPos;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvRestPos = position;");
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        "#include <common>\nvarying vec3 vRestPos;\nuniform sampler2D uFace;\nuniform vec4 uFaceBox;\nuniform vec2 uFaceZ;",
      )
      .replace(
        "#include <map_fragment>",
        `#include <map_fragment>
        {
          vec2 fuv = (vRestPos.xy - uFaceBox.xy) / (uFaceBox.zw - uFaceBox.xy);
          vec2 d = (fuv - vec2(0.5, 0.56)) * vec2(1.0, 0.9);
          float m = 1.0 - smoothstep(0.34, 0.5, length(d));
          m *= smoothstep(uFaceZ.x - 0.1 * uFaceZ.y, uFaceZ.x + 0.15 * uFaceZ.y, vRestPos.z);
          diffuseColor.rgb = mix(diffuseColor.rgb, texture2D(uFace, fuv).rgb, m);
        }`,
      );
  };
  material.customProgramCacheKey = () => "face-projection";
}

export async function createRealisticCharacter(bodyKey) {
  const gltf = await loadFile(REALISTIC_FILES[bodyKey]);

  // The loaded scene is used directly (one instance per body). Reshaping always restarts from the
  // captured original, so repeated scans do not stack up.
  const model = gltf.scene;
  const baseScale = model.scale.clone();
  model.updateMatrixWorld(true);
  const rig = captureRig(model);

  model.traverse((o) => {
    if (o.isMesh) o.frustumCulled = false; // Mixamo bounds are in centimetres; culling can hide them
  });
  const holder = new THREE.Group();
  holder.add(model);

  // Stand the model on y=0 at TARGET_HEIGHT, centred on x/z. The file's own root scale is kept.
  function normalise() {
    model.position.set(0, 0, 0);
    model.scale.copy(baseScale);
    model.updateMatrixWorld(true);
    const size = new THREE.Box3().setFromObject(model).getSize(new THREE.Vector3());
    model.scale.copy(baseScale).multiplyScalar(TARGET_HEIGHT / size.y);
    model.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(model);
    const centre = box.getCenter(new THREE.Vector3());
    model.position.set(-centre.x, -box.min.y, -centre.z);
    model.updateMatrixWorld(true);
  }
  normalise();

  const mixer = new THREE.AnimationMixer(model);
  const clipActions = new Map();
  for (const clip of gltf.animations) clipActions.set(clip.name, mixer.clipAction(clip, model));

  const procedural = createProcedural(model);

  // Outfit: materials whose name marks them as top or bottom clothing (Ready Player Me).
  const outfit = { top: [], bottom: [] };
  model.traverse((o) => {
    if (!o.isMesh) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    for (const m of mats) {
      if (/outfit_?top/i.test(m.name)) outfit.top.push(m);
      if (/outfit_?bottom/i.test(m.name)) outfit.bottom.push(m);
    }
  });
  [...outfit.top, ...outfit.bottom].forEach((m) => (m.userData.origColor = m.color.clone()));

  // Face projection state (created on first setFace).
  const headMesh = findMesh(model, FACE_MESH_NAMES);
  let faceUniforms = null;
  let faceReady = false;

  let shapeFactors = null;

  // Reshape from a person's measured segments (body_measure.js). Pass null to return to the original body.
  function setShape(person) {
    restoreRig(rig);
    if (person) {
      model.position.set(0, 0, 0);
      model.scale.copy(baseScale);
      model.updateMatrixWorld(true);
      shapeFactors = factorsFrom(person, baseSegments(model));
      reshapeRig(model, rig, shapeFactors);
    } else {
      shapeFactors = null;
    }
    normalise();
    if (faceReady) refreshFaceUniforms();
    return shapeFactors;
  }

  function headBox() {
    if (!headMesh) return null;
    const geom = headMesh.geometry;
    geom.computeBoundingBox();
    return geom.boundingBox;
  }

  function refreshFaceUniforms() {
    const box = headBox();
    if (!box || !faceUniforms) return;
    faceUniforms.uFaceBox.value.set(box.min.x, box.min.y, box.max.x, box.max.y);
    faceUniforms.uFaceZ.value.set((box.min.z + box.max.z) / 2, (box.max.z - box.min.z) / 2);
  }

  // scanImage: HTMLImageElement/canvas of the full-body photo. faceRect: { cx, cy, w } in its pixels.
  function setFace(scanImage, faceRect) {
    if (!headMesh || !faceRect) return false;
    const box = headBox();
    const aspect = (box.max.y - box.min.y) / (box.max.x - box.min.x); // head height / width
    const sw = faceRect.w;
    const sh = sw * aspect;
    const size = 512;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = Math.round(size * aspect);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(scanImage, faceRect.cx - sw / 2, faceRect.cy - sh / 2, sw, sh, 0, 0, canvas.width, canvas.height);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;

    if (!faceReady) {
      faceUniforms = {
        uFace: { value: texture },
        uFaceBox: { value: new THREE.Vector4() },
        uFaceZ: { value: new THREE.Vector2() },
      };
      // Clone so only the head changes; the rest of the body keeps its material.
      headMesh.material = headMesh.material.clone();
      faceMaterialSetup(headMesh.material, faceUniforms);
      faceReady = true;
    } else {
      faceUniforms.uFace.value.dispose();
      faceUniforms.uFace.value = texture;
    }
    refreshFaceUniforms();
    headMesh.material.needsUpdate = true;
    return true;
  }

  let mode = "procedural"; // "procedural" | "clip" | "rest"
  let current = null;      // active clip action
  let gaitTarget = 0;
  let gaitNow = 0;
  let spin = 0;
  let time = 0;

  function stopClip() {
    if (current) current.fadeOut(0.3);
    current = null;
  }

  return {
    object: holder,
    body: bodyKey,
    supportsOutfit: outfit.top.length + outfit.bottom.length > 0,
    supportsFace: !!headMesh,

    hasPose(id) {
      const pose = REALISTIC_POSES.find((p) => p.id === id);
      return !!pose && !!planFor(pose, bodyKey);
    },

    play(id) {
      const pose = REALISTIC_POSES.find((p) => p.id === id);
      const plan = pose && planFor(pose, bodyKey);
      if (!plan) return;
      if (plan.kind === "spin") {
        spin = plan.spin; // keeps whatever motion is running
        return;
      }
      spin = 0;
      if (plan.kind === "procedural") {
        stopClip();
        mode = "procedural";
        gaitTarget = plan.gait;
      } else if (plan.kind === "rest") {
        stopClip();
        mode = "rest";
        gaitTarget = 0;
      } else if (plan.kind === "clip") {
        const next = clipActions.get(plan.clip);
        if (!next) return;
        mode = "clip";
        gaitTarget = 0;
        if (current !== next) {
          next.reset().fadeIn(0.3).play();
          if (current) current.fadeOut(0.3);
          current = next;
        }
      }
    },

    setShape,
    setFace,
    getShape: () => shapeFactors,

    setAppearance({ build = "average", height = "average" } = {}) {
      const w = BUILD_WIDTH[build] ?? 1;
      const h = HEIGHT_SCALE[height] ?? 1;
      holder.scale.set(w, h, w);
    },

    // colours: { top: "#rrggbb", bottom: "#rrggbb" } or null to restore the original look.
    setOutfit(colours) {
      const apply = (mats, hex) =>
        mats.forEach((m) => (hex ? m.color.set(hex) : m.color.copy(m.userData.origColor)));
      apply(outfit.top, colours && colours.top);
      apply(outfit.bottom, colours && colours.bottom);
    },

    update(dt) {
      time += dt;
      mixer.update(dt);
      gaitNow += (gaitTarget - gaitNow) * (1 - Math.exp(-dt * 6));
      if (mode === "procedural") procedural.update(time, gaitNow);
      else if (mode === "rest") procedural.reset();
      holder.rotation.y += spin * dt;
    },
  };
}
