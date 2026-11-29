// Rig reshaping: change the bone lengths to a person's proportions and move the skin with them.
//
// The skin is bound to the skeleton with weights. When a bone moves in the rest pose, each vertex has
// to move by the weighted sum of its bones' transforms, the same maths the renderer uses when it poses
// the skin. We apply that once to the rest pose, then recompute the inverse bind matrices, so the
// reshaped skeleton plays back exactly like the original (procedural motion and clips still work).

import * as THREE from "three";

const SHORT = (name) => name.replace(/^mixamorig:?/, "");

function boneMap(root) {
  const map = new Map();
  root.traverse((o) => {
    if (o.isBone) {
      const key = SHORT(o.name);
      if (!map.has(key)) map.set(key, o);
    }
  });
  return map;
}

// Proportions of the unmodified rig, in the same stature units as body_measure.js.
export function baseSegments(root) {
  root.updateMatrixWorld(true);
  const b = boneMap(root);
  const at = (k) => (b.get(k) ? b.get(k).getWorldPosition(new THREE.Vector3()) : null);
  const d = (k1, k2) => {
    const p = at(k1);
    const q = at(k2);
    return p && q ? p.distanceTo(q) : 0;
  };
  const avg = (...vals) => {
    const ok = vals.filter((v) => v > 0);
    return ok.length ? ok.reduce((s, v) => s + v, 0) / ok.length : 0;
  };
  const stature = d("LeftFoot", "HeadTop_End") || d("LeftFoot", "Head") * 1.12;
  const norm = (x) => x / stature;
  // Same definition as body_measure.js: hip centre to shoulder centre (not to a spine bone).
  const hipCentre = at("Hips");
  const shoulderCentre = at("LeftArm") && at("RightArm") ? at("LeftArm").add(at("RightArm")).multiplyScalar(0.5) : null;
  const torso = hipCentre && shoulderCentre ? hipCentre.distanceTo(shoulderCentre) : 0;
  return {
    stature,
    torso: norm(torso),
    shoulders: norm(d("LeftArm", "RightArm")),
    hips: norm(d("LeftUpLeg", "RightUpLeg")),
    upperArm: norm(avg(d("LeftArm", "LeftForeArm"), d("RightArm", "RightForeArm"))),
    forearm: norm(avg(d("LeftForeArm", "LeftHand"), d("RightForeArm", "RightHand"))),
    thigh: norm(avg(d("LeftUpLeg", "LeftLeg"), d("RightUpLeg", "RightLeg"))),
    shin: norm(avg(d("LeftLeg", "LeftFoot"), d("RightLeg", "RightFoot"))),
  };
}

// Person / base ratio per segment, clamped so a bad measurement cannot distort the body.
// Segments the photo could not measure are left out (factor 1).
export function factorsFrom(person, base) {
  const LIMITS = [0.85, 1.2];
  const f = {};
  const clamp = (v) => Math.min(LIMITS[1], Math.max(LIMITS[0], v));
  for (const key of ["torso", "shoulders", "hips", "upperArm", "forearm", "thigh", "shin"]) {
    if (person[key] > 0 && base[key] > 0) f[key] = clamp(person[key] / base[key]);
  }
  return f;
}

// Remember the rig before any change, so every new shape starts from the original model.
export function captureRig(root) {
  const bones = [];
  root.traverse((o) => {
    if (o.isBone) bones.push({ bone: o, pos: o.position.clone() });
  });
  const meshes = [];
  root.traverse((o) => {
    if (o.isSkinnedMesh) meshes.push(o);
  });
  const geoms = new Map();
  const skeletons = new Map();
  meshes.forEach((m) => {
    if (!geoms.has(m.geometry)) {
      geoms.set(m.geometry, {
        pos: m.geometry.attributes.position.array.slice(),
        nrm: m.geometry.attributes.normal ? m.geometry.attributes.normal.array.slice() : null,
      });
    }
    if (!skeletons.has(m.skeleton)) {
      skeletons.set(m.skeleton, m.skeleton.boneInverses.map((x) => x.clone()));
    }
  });
  return { bones, meshes, geoms, skeletons };
}

export function restoreRig(state) {
  state.bones.forEach(({ bone, pos }) => bone.position.copy(pos));
  state.geoms.forEach((saved, geom) => {
    geom.attributes.position.array.set(saved.pos);
    geom.attributes.position.needsUpdate = true;
    if (saved.nrm) {
      geom.attributes.normal.array.set(saved.nrm);
      geom.attributes.normal.needsUpdate = true;
    }
    geom.computeBoundingBox();
    geom.computeBoundingSphere();
  });
  state.skeletons.forEach((saved, skel) => saved.forEach((m, i) => skel.boneInverses[i].copy(m)));
}

// Apply factors (from factorsFrom) to the rig. `root` must be at its load-time transform,
// and restoreRig(state) must have been called first.
export function reshapeRig(root, state, f) {
  const b = boneMap(root);
  const scale = (names, s, axis) => {
    if (!(s > 0) || s === 1) return;
    names.forEach((n) => {
      const bone = b.get(n);
      if (!bone) return;
      if (axis === "x") bone.position.x *= s;
      else bone.position.multiplyScalar(s);
    });
  };
  if (f.torso) scale(["Spine", "Spine1", "Spine2"], f.torso);
  if (f.shoulders) scale(["LeftArm", "RightArm"], f.shoulders, "x");
  if (f.hips) scale(["LeftUpLeg", "RightUpLeg"], f.hips, "x");
  if (f.upperArm) scale(["LeftForeArm", "RightForeArm"], f.upperArm);
  if (f.forearm) scale(["LeftHand", "RightHand"], f.forearm);
  if (f.thigh) scale(["LeftLeg", "RightLeg"], f.thigh);
  if (f.shin) scale(["LeftFoot", "RightFoot"], f.shin);

  root.updateMatrixWorld(true);

  state.skeletons.forEach((_, skel) => {
    const oldInv = skel.boneInverses.map((x) => x.clone());
    // Per-mesh transform from the old rest pose to the new one, expressed in each mesh's bind space.
    const meshes = state.meshes.filter((m) => m.skeleton === skel);
    const done = new Set();
    for (const mesh of meshes) {
      const geom = mesh.geometry;
      if (done.has(geom)) continue;
      done.add(geom);

      const bindInv = mesh.bindMatrixInverse;
      const bind = mesh.bindMatrix;
      const M = skel.bones.map((bone, i) =>
        new THREE.Matrix4().multiplyMatrices(bindInv, new THREE.Matrix4().multiplyMatrices(bone.matrixWorld, oldInv[i])).multiply(bind),
      );
      const NM = M.map((m) => new THREE.Matrix3().getNormalMatrix(m));

      const pos = geom.attributes.position;
      const nrm = geom.attributes.normal;
      const sIdx = geom.attributes.skinIndex;
      const sW = geom.attributes.skinWeight;
      const v = new THREE.Vector3();
      const out = new THREE.Vector3();
      const n = new THREE.Vector3();
      const nOut = new THREE.Vector3();
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i);
        out.set(0, 0, 0);
        nOut.set(0, 0, 0);
        let wSum = 0;
        for (let k = 0; k < 4; k++) {
          const w = sW.getComponent(i, k);
          if (w <= 0) continue;
          const bi = sIdx.getComponent(i, k);
          wSum += w;
          out.addScaledVector(v.clone().applyMatrix4(M[bi]), w);
          if (nrm) nOut.addScaledVector(n.fromBufferAttribute(nrm, i).applyMatrix3(NM[bi]), w);
        }
        if (wSum > 0) out.divideScalar(wSum);
        pos.setXYZ(i, out.x, out.y, out.z);
        if (nrm && nOut.lengthSq() > 0) {
          nOut.normalize();
          nrm.setXYZ(i, nOut.x, nOut.y, nOut.z);
        }
      }
      pos.needsUpdate = true;
      if (nrm) nrm.needsUpdate = true;
      geom.computeBoundingBox();
      geom.computeBoundingSphere();
    }

    // The new rest pose becomes the bind pose, so inverse bind matrices are the inverse of the new bone worlds.
    skel.bones.forEach((bone, i) => skel.boneInverses[i].copy(bone.matrixWorld).invert());
    skel.update();
  });
}

export function findMesh(root, names) {
  let found = null;
  root.traverse((o) => {
    if (!found && o.isMesh && names.includes(o.name)) found = o;
  });
  return found;
}
