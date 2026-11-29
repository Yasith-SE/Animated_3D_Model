// 3D character built from three.js primitives, driven by an appearance object.
// Units: head length ~1 unit. The character faces +Z (toward the camera).
// Rig: root > neck/head, torso, hips, shoulder pivots (arms) and hip pivots (legs).

import * as THREE from "three";

const SHOULDER_Y = -0.55;
const SHOULDER_X = 0.95;
const HIP_Y = -2.3;
const HIP_X = 0.36;
const HEAD_SCALE = 1.7;

const UPPER_ARM = { len: 1.2, r: 0.2 };
const FOREARM = { len: 1.1, r: 0.18 };
const THIGH = { len: 1.4, r: 0.3 };
const SHIN = { len: 1.4, r: 0.26 };

// Head outline: half-width at each height, measured from the top of the skull.
const HEAD_LEVELS = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0];
const HEAD_WIDTHS = [0.22, 0.27, 0.36, 0.3, 0.26, 0.14];
const CHEEK = 0.36;

const BUILD_WIDTH = { slim: 0.85, average: 1, athletic: 1.08, heavy: 1.2 };
const HEIGHT_SCALE = { short: 0.92, average: 1, tall: 1.08 };
const LONG_SLEEVE = new Set(["shirt", "hoodie", "jacket", "sweater"]);

export const POSE_NAMES = ["idle", "wave", "walk", "hands", "tpose", "turn"];

// Each pose returns target angles. Joint values are [x, z] radians:
// x = swing forward/back, z = splay outward (for a right-side limb, positive = away from the body).
// Right arm, left arm and legs are listed explicitly so the left side can differ from the right.
const POSES = {
  idle: (t) => ({
    spin: 0, bob: 0, yaw: Math.sin(t * 0.7) * 0.06,
    rUp: [0, 0.12], rLow: [0, 0.08], lUp: [0, -0.12], lLow: [0, -0.08],
    rLeg: [0, 0], rKnee: [0, 0], lLeg: [0, 0], lKnee: [0, 0],
  }),
  wave: (t) => ({
    spin: 0, bob: 0, yaw: 0.12,
    rUp: [0, 2.2], rLow: [0, 0.6 + Math.sin(t * 9) * 0.35], lUp: [0, -0.12], lLow: [0, -0.08],
    rLeg: [0, 0], rKnee: [0, 0], lLeg: [0, 0], lKnee: [0, 0],
  }),
  walk: (t) => {
    const s = Math.sin(t * 5);
    return {
      spin: 0, bob: Math.abs(s) * 0.05, yaw: 0,
      rUp: [s * 0.5, 0.1], rLow: [Math.max(0, -s) * 0.5, 0.05],
      lUp: [-s * 0.5, -0.1], lLow: [Math.max(0, s) * 0.5, -0.05],
      rLeg: [-s * 0.5, 0], rKnee: [Math.max(0, s) * 0.8, 0],
      lLeg: [s * 0.5, 0], lKnee: [Math.max(0, -s) * 0.8, 0],
    };
  },
  hands: () => ({
    spin: 0, bob: 0, yaw: 0,
    rUp: [0, 0.5], rLow: [0, -1.0], lUp: [0, -0.5], lLow: [0, 1.0],
    rLeg: [0, 0], rKnee: [0, 0], lLeg: [0, 0], lKnee: [0, 0],
  }),
  tpose: () => ({
    spin: 0, bob: 0, yaw: 0,
    rUp: [0, 1.5708], rLow: [0, 0], lUp: [0, -1.5708], lLow: [0, 0],
    rLeg: [0, 0], rKnee: [0, 0], lLeg: [0, 0], lKnee: [0, 0],
  }),
  turn: (t) => ({
    spin: 0.9, bob: 0, yaw: 0,
    rUp: [0, 0.12], rLow: [0, 0.08], lUp: [0, -0.12], lLow: [0, -0.08],
    rLeg: [0, 0], rKnee: [0, 0], lLeg: [0, 0], lKnee: [0, 0],
  }),
};

const JOINT_KEYS = ["rUp", "rLow", "lUp", "lLow", "rLeg", "rKnee", "lLeg", "lKnee"];

// Lathe profile: a 2D outline spun around the Y axis gives a true 3D head. y = 0 at chin, 1 at top.
function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) {
    if (x <= xs[i]) {
      const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
      return ys[i - 1] + (ys[i] - ys[i - 1]) * t;
    }
  }
  return ys[ys.length - 1];
}

function headGeometry() {
  const pts = [new THREE.Vector2(0, 0)];
  const steps = 40;
  for (let i = 0; i <= steps; i++) {
    const y = i / steps;
    const r = interp(1 - y, HEAD_LEVELS, HEAD_WIDTHS);
    pts.push(new THREE.Vector2(Math.max(r, 0.001), y));
  }
  pts.push(new THREE.Vector2(0, 1));
  return new THREE.LatheGeometry(pts, 48);
}

// Depth of the head surface at height y and sideways offset x, so features sit on the face.
function frontZ(y, x) {
  const r = interp(1 - y, HEAD_LEVELS, HEAD_WIDTHS);
  const k = Math.max(0, 1 - (x / Math.max(r, 1e-3)) ** 2);
  return r * Math.sqrt(k) * 0.98 + 0.02;
}

// Capsule whose top sits at the parent's origin (the pivot).
function capsuleAt(parent, len, r, material) {
  const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(r, len, 6, 14), material);
  mesh.position.y = -(len / 2 + r);
  parent.add(mesh);
  return mesh;
}

function makeLimb(parent, x, y, upper, lower, mats) {
  const pivot = new THREE.Group();
  pivot.position.set(x, y, 0);
  pivot.rotation.order = "XZY";
  parent.add(pivot);
  const upperMesh = capsuleAt(pivot, upper.len, upper.r, mats.upper);
  const upperSleeve = capsuleAt(pivot, upper.len, upper.r * 1.2, mats.sleeve);

  const elbow = new THREE.Group();
  elbow.position.y = -(upper.len + 2 * upper.r);
  elbow.rotation.order = "XZY";
  pivot.add(elbow);
  const lowerMesh = capsuleAt(elbow, lower.len, lower.r, mats.lower);
  const lowerSleeve = capsuleAt(elbow, lower.len, lower.r * 1.18, mats.sleeve);

  const end = new THREE.Group();
  end.position.y = -(lower.len + 2 * lower.r);
  elbow.add(end);
  return { pivot, elbow, end, upperMesh, upperSleeve, lowerMesh, lowerSleeve };
}

const std = (color, roughness = 0.7, extra = {}) =>
  new THREE.MeshStandardMaterial({ color, roughness, ...extra });

export const DEFAULT_APPEARANCE = {
  skin: "#e0ac84",
  hair: "#3b2a1e",
  hairStyle: "short",
  build: "average",
  height: "average",
  glasses: false,
  top: { type: "t-shirt", color: "#3c6eb4", texture: null, decal: null },
  bottom: { type: "jeans", color: "#3a3f4c", texture: null, decal: null },
};

export class Character {
  constructor() {
    this.root = new THREE.Group();
    this.appearance = null;

    this.mat = {
      skin: std("#e0ac84", 0.65),
      hair: std("#3b2a1e", 0.8),
      shirt: std("#3c6eb4", 0.8, { side: THREE.DoubleSide }),
      pants: std("#3a3f4c", 0.85),
      white: std("#ffffff", 0.3),
      dark: std("#1e1b1a", 0.4),
      frame: std("#222222", 0.3),
      mouth: std("#7a1f2e", 0.5),
    };

    this.buildHead();
    this.buildBody();
    this.buildGroundShadow();

    this.cur = {};
    for (const key of JOINT_KEYS) this.cur[key] = [0, 0];
    this.cur.yaw = 0;
    this.cur.bob = 0;
    this.cur.spin = 0;
    this.pose = "idle";
  }

  // ------------------------------------------------------------ construction

  buildHead() {
    this.neckPivot = new THREE.Group();
    this.root.add(this.neckPivot);

    this.headPivot = new THREE.Group();
    this.headPivot.scale.setScalar(HEAD_SCALE);
    this.neckPivot.add(this.headPivot);

    this.head = new THREE.Mesh(headGeometry(), this.mat.skin);
    this.headPivot.add(this.head);

    const ears = [-1, 1].map((side) => {
      const e = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), this.mat.skin);
      e.position.set(side * (CHEEK + 0.02), 0.5, 0);
      e.scale.set(CHEEK * 0.18, CHEEK * 0.25, CHEEK * 0.12);
      this.headPivot.add(e);
      return e;
    });

    const eyeY = 0.56;
    const eyeX = CHEEK * 0.42;
    const eyeHalfW = Math.max(0.05, CHEEK * 0.2);
    const eyeHalfH = eyeHalfW * 1.25;
    this.eyes = [-1, 1].map((side) => {
      const x = side * eyeX;
      const z = frontZ(eyeY, x);
      const white = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), this.mat.white);
      white.position.set(x, eyeY, z);
      white.scale.set(eyeHalfW, eyeHalfH, eyeHalfW * 0.6);
      const pupil = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), this.mat.dark);
      pupil.position.set(x, eyeY, z + eyeHalfW * 0.45);
      pupil.scale.setScalar(eyeHalfW * 0.5);
      const brow = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), this.mat.hair);
      brow.position.set(x, eyeY + 1.3 * eyeHalfW, z + 0.02);
      brow.scale.set(eyeHalfW * 2.1, CHEEK * 0.07, CHEEK * 0.06);
      this.headPivot.add(white, pupil, brow);
      return { white, pupil, halfH: eyeHalfH, halfW: eyeHalfW, y: eyeY };
    });

    const nose = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), this.mat.skin);
    nose.position.set(0, 0.42, frontZ(0.42, 0) + 0.02);
    nose.scale.setScalar(CHEEK * 0.1);
    const mouth = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 10), this.mat.mouth);
    mouth.position.set(0, 0.25, frontZ(0.25, 0));
    mouth.scale.set(0.12, 0.022, 0.03);
    this.headPivot.add(nose, mouth);

    this.hairGroups = {};
    this.hairGroups.short = this.hairGroup(this.dome(1.12));
    this.hairGroups.medium = this.hairGroup(this.dome(1.12), this.sideHair());
    this.hairGroups.long = this.hairGroup(this.dome(1.12), this.sideHair(), this.backHair());
    this.hairGroups.bun = this.hairGroup(this.dome(1.12), this.bun());
    this.hairGroups.curly = this.hairGroup(this.dome(1.25), this.curls());

    this.glasses = this.buildGlasses(eyeX, eyeY, eyeHalfW);
    this.headPivot.add(this.glasses);
  }

  hairGroup(...parts) {
    const g = new THREE.Group();
    parts.forEach((p) => g.add(p));
    this.headPivot.add(g);
    return g;
  }

  dome(scale) {
    const m = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 20, 0, Math.PI * 2, 0, Math.PI / 2), this.mat.hair);
    m.position.set(0, 0.62, 0);
    m.scale.set(CHEEK * scale, 0.45, CHEEK * scale);
    return m;
  }

  sideHair() {
    const g = new THREE.Group();
    [-1, 1].forEach((side) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), this.mat.hair);
      m.position.set(side * CHEEK * 0.98, 0.5, -0.05);
      m.scale.set(0.16, 0.5, 0.3);
      g.add(m);
    });
    return g;
  }

  backHair() {
    const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), this.mat.hair);
    m.position.set(0, 0.25, -0.42);
    m.scale.set(CHEEK * 2.1, 1.25, 0.3);
    return m;
  }

  bun() {
    const g = new THREE.Group();
    const knot = new THREE.Mesh(new THREE.SphereGeometry(0.22, 20, 14), this.mat.hair);
    knot.position.set(0, 1.08, -0.2);
    g.add(knot);
    return g;
  }

  curls() {
    const g = new THREE.Group();
    for (let i = 0; i < 9; i++) {
      const a = (i / 9) * Math.PI * 2;
      const c = new THREE.Mesh(new THREE.SphereGeometry(0.14, 12, 10), this.mat.hair);
      c.position.set(Math.cos(a) * CHEEK * 0.95, 0.82 + 0.1 * (i % 2), Math.sin(a) * CHEEK * 0.95);
      g.add(c);
    }
    return g;
  }

  buildGlasses(eyeX, eyeY, eyeHalfW) {
    const g = new THREE.Group();
    const ringGeo = new THREE.TorusGeometry(eyeHalfW * 1.5, 0.012, 8, 24);
    [-1, 1].forEach((side) => {
      const ring = new THREE.Mesh(ringGeo, this.mat.frame);
      ring.position.set(side * eyeX, eyeY, frontZ(eyeY, side * eyeX) + 0.03);
      g.add(ring);
    });
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), this.mat.frame);
    bridge.position.set(0, eyeY, frontZ(eyeY, 0) + 0.03);
    bridge.scale.set(eyeX * 1.1, 0.012, 0.012);
    g.add(bridge);
    g.visible = false;
    return g;
  }

  buildBody() {
    this.neck = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.32, 0.5, 16), this.mat.skin);
    this.neck.position.y = -0.25;
    this.neckPivot.add(this.neck);

    this.torso = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 0.7, 2.0, 32), this.mat.skin);
    this.torso.position.y = -1.5;
    this.torso.scale.z = 0.6;
    this.root.add(this.torso);

    this.shirtBody = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.76, 2.1, 32, 1, true), this.mat.shirt);
    this.shirtBody.position.y = -1.5;
    this.shirtBody.scale.z = 0.66;
    this.root.add(this.shirtBody);

    this.hips = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.62, 0.7, 32), this.mat.pants);
    this.hips.position.y = HIP_Y + 0.05;
    this.hips.scale.z = 0.6;
    this.root.add(this.hips);

    this.topDecal = this.decalPlane(1.7, 1.9, 0.72, -1.45);
    this.bottomDecal = this.decalPlane(1.5, 3.4, 0.36, -3.9);

    const armMats = (sleeve) => ({ upper: this.mat.skin, lower: this.mat.skin, sleeve });
    this.armR = makeLimb(this.root, SHOULDER_X, SHOULDER_Y, UPPER_ARM, FOREARM, armMats(this.mat.shirt));
    this.armL = makeLimb(this.root, -SHOULDER_X, SHOULDER_Y, UPPER_ARM, FOREARM, armMats(this.mat.shirt));
    [this.armR, this.armL].forEach((a) => {
      const hand = new THREE.Mesh(new THREE.SphereGeometry(0.24, 16, 12), this.mat.skin);
      hand.position.y = -0.2;
      a.end.add(hand);
    });

    const legMats = { upper: this.mat.pants, lower: this.mat.pants, sleeve: this.mat.pants };
    this.legR = makeLimb(this.root, HIP_X, HIP_Y, THIGH, SHIN, legMats);
    this.legL = makeLimb(this.root, -HIP_X, HIP_Y, THIGH, SHIN, legMats);
    [this.legR, this.legL].forEach((l) => {
      l.upperSleeve.visible = false;
      l.lowerSleeve.visible = false;
      const foot = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.22, 0.7), this.mat.dark);
      foot.position.set(0, -0.12, 0.15);
      l.end.add(foot);
    });
  }

  decalPlane(w, h, z, y) {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshStandardMaterial({ transparent: true, alphaTest: 0.05, side: THREE.DoubleSide }),
    );
    m.position.set(0, y, z);
    m.visible = false;
    this.root.add(m);
    return m;
  }

  buildGroundShadow() {
    const shadow = new THREE.Mesh(
      new THREE.CircleGeometry(2.2, 40),
      new THREE.MeshBasicMaterial({ color: "#000000", transparent: true, opacity: 0.22, depthWrite: false }),
    );
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.y = -6.45;
    this.root.add(shadow);
  }

  // ------------------------------------------------------------ appearance

  setAppearance(a) {
    const app = { ...DEFAULT_APPEARANCE, ...a };
    app.top = { ...DEFAULT_APPEARANCE.top, ...(a.top || {}) };
    app.bottom = { ...DEFAULT_APPEARANCE.bottom, ...(a.bottom || {}) };
    this.appearance = app;

    const w = BUILD_WIDTH[app.build] ?? 1;
    this.root.scale.setScalar(HEIGHT_SCALE[app.height] ?? 1);
    [this.torso, this.shirtBody, this.hips].forEach((m) => (m.scale.x = w));
    this.armR.pivot.position.x = SHOULDER_X * w;
    this.armL.pivot.position.x = -SHOULDER_X * w;
    this.legR.pivot.position.x = HIP_X * w;
    this.legL.pivot.position.x = -HIP_X * w;

    this.mat.skin.color.set(app.skin);
    this.mat.hair.color.set(app.hair);
    Object.entries(this.hairGroups).forEach(([style, g]) => (g.visible = style === app.hairStyle));
    this.glasses.visible = !!app.glasses;

    // Top: a shirt body, plus sleeves. Short sleeve = upper arm only.
    const longSleeve = LONG_SLEEVE.has(app.top.type);
    this.setFabric(this.mat.shirt, app.top);
    [this.armR, this.armL].forEach((a) => {
      a.upperSleeve.visible = true;
      a.lowerSleeve.visible = longSleeve;
    });
    this.setDecal(this.topDecal, app.top.decal);

    // Bottom: trousers or jeans cover the legs. Shorts leave the lower leg bare.
    this.setFabric(this.mat.pants, app.bottom);
    const shorts = app.bottom.type === "shorts";
    [this.legR, this.legL].forEach((l) => {
      l.lowerMesh.material = shorts ? this.mat.skin : this.mat.pants;
    });
    this.setDecal(this.bottomDecal, app.bottom.decal);
  }

  setFabric(material, garment) {
    material.map = garment.texture || null;
    material.color.set(garment.texture ? "#ffffff" : garment.color);
    material.needsUpdate = true;
  }

  setDecal(mesh, texture) {
    mesh.material.map = texture || null;
    mesh.material.needsUpdate = true;
    mesh.visible = !!texture;
  }

  // ------------------------------------------------------------ animation

  setPose(name) {
    if (POSES[name]) this.pose = name;
  }

  update(t, dt) {
    const target = POSES[this.pose](t);
    const k = 1 - Math.exp(-dt * 9);

    for (const key of JOINT_KEYS) {
      const c = this.cur[key];
      const goal = target[key];
      c[0] += (goal[0] - c[0]) * k;
      c[1] += (goal[1] - c[1]) * k;
    }
    this.cur.yaw += (target.yaw - this.cur.yaw) * k;
    this.cur.bob += (target.bob - this.cur.bob) * k;
    this.cur.spin += (target.spin - this.cur.spin) * k;

    const set = (obj, v) => {
      obj.rotation.x = v[0];
      obj.rotation.z = v[1];
    };
    set(this.armR.pivot, this.cur.rUp);
    set(this.armR.elbow, this.cur.rLow);
    set(this.armL.pivot, this.cur.lUp);
    set(this.armL.elbow, this.cur.lLow);
    set(this.legR.pivot, this.cur.rLeg);
    set(this.legR.elbow, this.cur.rKnee);
    set(this.legL.pivot, this.cur.lLeg);
    set(this.legL.elbow, this.cur.lKnee);

    this.root.rotation.y += this.cur.spin * dt;
    this.root.position.y = this.cur.bob;
    this.headPivot.rotation.set(0, this.cur.yaw, 0);
    this.torso.scale.y = 1 + Math.sin(t * 2.2) * 0.012;

    // Blink every few seconds.
    const blink = t % 3.6 < 0.12 ? 0.12 : 1;
    this.eyes.forEach((e) => {
      e.white.scale.y = e.halfH * blink;
      e.pupil.scale.setScalar(e.halfW * 0.5 * Math.max(0.15, blink));
    });
  }
}
