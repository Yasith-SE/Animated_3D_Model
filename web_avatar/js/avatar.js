// 3D procedural avatar built from three.js primitives.
// Coordinates: head length = 1 unit. Character faces +Z (toward the camera).
// Rig: root > neck/head, torso, shoulder pivots (arms), hip pivots (legs).

import * as THREE from "three";
import { PROFILE_LEVELS } from "./face_math.js";

const HIP_Y = -2.3;
const HEAD_SCALE = 1.7;
const SHOULDER_Y = -0.55;
const SHOULDER_X = 0.95;
const HIP_X = 0.36;

const UPPER_ARM = { len: 1.2, r: 0.2 };
const FOREARM = { len: 1.1, r: 0.18 };
const THIGH = { len: 1.4, r: 0.3 };
const SHIN = { len: 1.4, r: 0.26 };

// Rest direction of a limb hanging straight down.
const DOWN = new THREE.Vector3(0, -1, 0);

// Capsule pivot: geometry is centred, so offset it so its top sits at the pivot.
function capsuleAt(pivot, len, r, material) {
  const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(r, len, 6, 14), material);
  mesh.position.y = -(len / 2 + r);
  pivot.add(mesh);
  return mesh;
}

// Lathe profile: a 2D outline spun around the Y axis gives a true 3D head.
// Points go bottom -> top as LatheGeometry expects.
// y = 0 at the chin, y = 1 at the top of the skull.
// PROFILE_LEVELS are measured from the top, so level = 1 - y.
export function headLatheGeometry(halfWidths, segments = 48) {
  const pts = [new THREE.Vector2(0, 0)];
  const steps = 40;
  for (let i = 0; i <= steps; i++) {
    const y = i / steps;
    const r = interp(1 - y, PROFILE_LEVELS, halfWidths);
    pts.push(new THREE.Vector2(Math.max(r, 0.001), y));
  }
  pts.push(new THREE.Vector2(0, 1));
  return new THREE.LatheGeometry(pts, segments);
}

export function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) {
    if (x <= xs[i]) {
      const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
      return ys[i - 1] + (ys[i] - ys[i - 1]) * t;
    }
  }
  return ys[ys.length - 1];
}

// Surface depth at height `y` (head units) and sideways offset `x`, for placing features on the front.
function frontZ(halfWidths, y, x) {
  const t = 1 - y;                                   // 0 top, 1 chin
  const r = interp(t, PROFILE_LEVELS, halfWidths);
  const k = Math.max(0, 1 - (x / Math.max(r, 1e-3)) ** 2);
  return r * Math.sqrt(k) * 0.98 + 0.02;
}

export function createAvatar({ skinColor = "#ffd6aa", hairColor = "#5a3b22", shirtColor = "#3c6eb4", pantsColor = "#3a3f4c" } = {}) {
  const root = new THREE.Group();

  const mat = {
    skin: new THREE.MeshStandardMaterial({ color: skinColor, roughness: 0.65 }),
    hair: new THREE.MeshStandardMaterial({ color: hairColor, roughness: 0.8 }),
    white: new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.3 }),
    dark: new THREE.MeshStandardMaterial({ color: "#1e1b1a", roughness: 0.4 }),
    mouth: new THREE.MeshStandardMaterial({ color: "#7a1f2e", roughness: 0.5 }),
    tongue: new THREE.MeshStandardMaterial({ color: "#e86b7c", roughness: 0.5 }),
    shirt: new THREE.MeshStandardMaterial({ color: shirtColor, roughness: 0.8, side: THREE.DoubleSide }),
    pants: new THREE.MeshStandardMaterial({ color: pantsColor, roughness: 0.8 }),
  };

  // ------------------------------------------------------------ head
  const neckPivot = new THREE.Group();
  neckPivot.position.y = 0;
  root.add(neckPivot);

  const headPivot = new THREE.Group();   // rotated by head pose
  headPivot.scale.setScalar(HEAD_SCALE); // bigger head = cartoon proportions
  neckPivot.add(headPivot);

  const headMat = mat.skin;
  const head = new THREE.Mesh(new THREE.BufferGeometry(), headMat);
  headPivot.add(head);

  const hair = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 20, 0, Math.PI * 2, 0, Math.PI / 2), mat.hair);
  headPivot.add(hair);

  const ears = [-1, 1].map((side) => {
    const e = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), headMat);
    headPivot.add(e);
    return { mesh: e, side };
  });

  const eyes = [-1, 1].map((side) => {
    const white = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), mat.white);
    const pupil = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), mat.dark);
    headPivot.add(white);
    headPivot.add(pupil);
    const brow = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat.hair);
    headPivot.add(brow);
    return { side, white, pupil, brow };
  });

  const nose = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), headMat);
  headPivot.add(nose);

  const mouth = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 14), mat.mouth);
  headPivot.add(mouth);
  const tongue = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), mat.tongue);
  headPivot.add(tongue);

  // Position all face parts from the current head profile.
  function layoutHead(halfWidths) {
    head.geometry.dispose();
    head.geometry = headLatheGeometry(halfWidths);

    const cheek = halfWidths[2];
    const eyeY = 0.56;                          // 0.44 from top in the Python version
    const eyeX = cheek * 0.42;
    const eyeHalfW = Math.max(0.05, cheek * 0.2);
    const eyeHalfH = eyeHalfW * 1.25;

    // Hair: a dome that sits over the top of the head and is slightly wider than the skull.
    hair.position.set(0, 0.62, 0);
    hair.scale.set(cheek * 1.12, 0.45, cheek * 1.12);

    ears.forEach(({ mesh, side }) => {
      mesh.position.set(side * (cheek + 0.02), 0.5, 0);
      mesh.scale.set(cheek * 0.18, cheek * 0.25, cheek * 0.12);
    });

    eyes.forEach((e) => {
      const x = e.side * eyeX;
      const z = frontZ(halfWidths, eyeY, x);
      e.white.position.set(x, eyeY, z);
      e.white.userData = { halfW: eyeHalfW, halfH: eyeHalfH, x, z };
      e.white.scale.set(eyeHalfW, eyeHalfH, eyeHalfW * 0.6);
      e.pupil.userData = { r: eyeHalfW * 0.5 };
      e.pupil.scale.setScalar(eyeHalfW * 0.5);
      e.brow.userData = { x, eyeHalfW };
      e.brow.scale.set(eyeHalfW * 2.1, cheek * 0.07, cheek * 0.06);
    });

    const noseZ = frontZ(halfWidths, 0.42, 0) + 0.02;
    nose.position.set(0, 0.42, noseZ);
    nose.scale.setScalar(cheek * 0.1);

    const mouthZ = frontZ(halfWidths, 0.25, 0);
    mouth.position.set(0, 0.25, mouthZ);
    tongue.position.set(0, 0.22, mouthZ + 0.01);
  }

  // Keep geometry reuse simple: recompute layout only when the profile changes.
  let lastProfileKey = "";
  let lastProfile = null;
  function setHeadProfile(halfWidths) {
    const key = halfWidths.map((v) => v.toFixed(3)).join(",");
    if (key === lastProfileKey) return;
    lastProfileKey = key;
    lastProfile = halfWidths.slice();
    layoutHead(halfWidths);
  }
  layoutHead([0.22, 0.27, 0.36, 0.3, 0.26, 0.14]); // default round-ish head
  setHeadProfile([0.22, 0.27, 0.36, 0.3, 0.26, 0.14]);

  // ------------------------------------------------------------ body
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.32, 0.5, 16), mat.skin);
  neck.position.y = -0.25;
  neckPivot.add(neck);

  const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 0.7, 2.0, 32), mat.skin);
  torso.position.y = -1.5;
  torso.scale.z = 0.6;
  root.add(torso);

  const hips = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.62, 0.7, 32), mat.pants);
  hips.position.y = HIP_Y + 0.05;
  hips.scale.z = 0.6;
  root.add(hips);

  // Clothing layers on top of the body.
  const shirt = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.76, 2.1, 32, 1, true), mat.shirt);
  shirt.position.y = -1.5;
  shirt.scale.z = 0.66;
  root.add(shirt);
  const shirtDecal = new THREE.Mesh(new THREE.PlaneGeometry(1.7, 1.9), new THREE.MeshStandardMaterial({ transparent: true, alphaTest: 0.05, side: THREE.DoubleSide }));
  shirtDecal.position.set(0, -1.45, 0.72);
  shirtDecal.visible = false;
  root.add(shirtDecal);

  const pantsDecal = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 3.4), new THREE.MeshStandardMaterial({ transparent: true, alphaTest: 0.05, side: THREE.DoubleSide }));
  pantsDecal.position.set(0, -3.9, 0.36);
  pantsDecal.visible = false;
  root.add(pantsDecal);

  // Arms: pivot at shoulder, child pivot at elbow.
  function makeLimb(x, y, upper, lower, upperMat, lowerMat) {
    const pivot = new THREE.Group();
    pivot.position.set(x, y, 0);
    root.add(pivot);
    capsuleAt(pivot, upper.len, upper.r, upperMat);
    const elbow = new THREE.Group();
    elbow.position.y = -(upper.len + 2 * upper.r);
    pivot.add(elbow);
    capsuleAt(elbow, lower.len, lower.r, lowerMat);
    const end = new THREE.Group();
    end.position.y = -(lower.len + 2 * lower.r);
    elbow.add(end);
    return { pivot, elbow, end };
  }

  const armR = makeLimb(SHOULDER_X, SHOULDER_Y, UPPER_ARM, FOREARM, mat.shirt, mat.skin);
  const armL = makeLimb(-SHOULDER_X, SHOULDER_Y, UPPER_ARM, FOREARM, mat.shirt, mat.skin);
  // Hands
  [armR, armL].forEach((a) => {
    const hand = new THREE.Mesh(new THREE.SphereGeometry(0.24, 16, 12), mat.skin);
    hand.position.y = -0.2;
    a.end.add(hand);
  });

  const legR = makeLimb(HIP_X, HIP_Y, THIGH, SHIN, mat.pants, mat.pants);
  const legL = makeLimb(-HIP_X, HIP_Y, THIGH, SHIN, mat.pants, mat.pants);
  [legR, legL].forEach((l) => {
    const foot = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.22, 0.7), mat.dark);
    foot.position.set(0, -0.12, 0.15);
    l.end.add(foot);
  });

  // ------------------------------------------------------------ pose API

  // Point a limb along `dirUpper` (unit Vector3). The child's local rotation is
  // made relative to the parent so the forearm points where the landmarks say.
  function aimLimb(limb, dirUpper, dirLower) {
    limb.pivot.quaternion.setFromUnitVectors(DOWN, dirUpper);
    limb.elbow.quaternion.setFromUnitVectors(DOWN, dirLower);
    limb.elbow.quaternion.premultiply(limb.pivot.quaternion.clone().invert());
  }

  function resetLimb(limb) {
    limb.pivot.quaternion.identity();
    limb.elbow.quaternion.identity();
  }

  function setHeadRotation(yaw, pitch, roll) {
    headPivot.rotation.set(pitch, yaw, roll, "YXZ");
  }

  // Expression: blink, mouth, brows, gaze. e = output of mapExpression().
  function setExpression(e, time) {
    const cheek = lastProfile ? lastProfile[2] : 0.36;
    eyes.forEach((eye) => {
      const blink = eye.side === -1 ? e.blinkLeft : e.blinkRight;
      const { halfW, halfH, x, z } = eye.white.userData;
      const openY = Math.max(0.02, 1 - Math.min(blink * 1.2, 0.95));
      eye.white.scale.set(halfW, halfH * openY, halfW * 0.6);
      eye.white.position.set(x, 0.56, z);

      const pr = eye.pupil.userData.r;
      const gx = e.lookX * halfW * 0.45;
      const gy = e.lookY * halfH * 0.3;
      eye.pupil.position.set(x + gx, 0.56 + gy, z + halfW * 0.45);
      eye.pupil.scale.setScalar(pr * Math.max(0.1, openY));

      // Brow sits above the eye and rises with the brow blendshape.
      const browY = 0.56 + (1.3 + 0.7 * e.brow) * halfW;
      eye.brow.position.set(x, browY, z + 0.02);
      eye.brow.rotation.z = eye.side * -0.12 + e.frown * eye.side * 0.2;
    });

    const mouthW = (0.5 + 0.35 * e.smile) * cheek;
    const mouthH = Math.max(0.02, (0.04 + 0.5 * e.jaw) * cheek);
    mouth.scale.set(mouthW / 2, mouthH / 2, cheek * 0.1);
    mouth.position.y = 0.25 - mouthH * 0.1;
    tongue.visible = e.jaw > 0.2;
    tongue.scale.set(mouthW * 0.3, mouthH * 0.22, cheek * 0.05);
    tongue.position.y = 0.25 - mouthH * 0.35;

    // Subtle idle breathing for the torso.
    const breath = Math.sin(time * 0.002) * 0.015;
    torso.scale.y = 1 + breath;
  }

  function setClothingTexture(kind, texture) {
    const decal = kind === "top" ? shirtDecal : pantsDecal;
    decal.material.map = texture;
    decal.material.needsUpdate = true;
    decal.visible = !!texture;
  }

  function setClothingColor(kind, color) {
    const m = kind === "top" ? mat.shirt : mat.pants;
    m.color.set(color);
  }

  function setSkinColor(color) {
    mat.skin.color.set(color);
  }

  function setHairColor(color) {
    mat.hair.color.set(color);
  }

  function setTopVisible(v) {
    shirt.visible = v;
    shirtDecal.visible = v && !!shirtDecal.material.map;
  }

  return {
    root,
    headPivot,
    armR, armL, legR, legL,
    setHeadProfile,
    setHeadRotation,
    setExpression,
    aimLimb,
    resetLimb,
    setClothingTexture,
    setClothingColor,
    setSkinColor,
    setHairColor,
    setTopVisible,
    getHeadProfile: () => lastProfile,
  };
}
