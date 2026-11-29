// Procedural animation for rigged humans without clips (Ready Player Me, Mixamo rigs).
// Works on bones by name (the "mixamorig" prefix is ignored), so it is the same for both bodies.
// Each frame, every driven bone = its rest rotation * a small delta. Nothing accumulates.

import * as THREE from "three";

const PREFIX = /^mixamorig/;
const LEG_SWING = 0.42;
const KNEE_BEND = 0.55;
const ARM_SWING = 0.32;

export function createProcedural(root) {
  const bones = new Map(); // short name -> Bone
  root.traverse((o) => {
    if (o.isBone) {
      const key = o.name.replace(PREFIX, "");
      if (!bones.has(key)) bones.set(key, o);
    }
  });
  const rest = new Map();
  bones.forEach((bone, key) => rest.set(key, bone.quaternion.clone()));

  // Ready Player Me avatars stand in an A-pose, Mixamo models in a T-pose.
  // Arm swing only looks right when the arms hang down, so detect that from the rest pose.
  const armsDown = (() => {
    const shoulder = bones.get("LeftArm");
    const elbow = bones.get("LeftForeArm");
    if (!shoulder || !elbow) return false;
    root.updateMatrixWorld(true);
    const a = shoulder.getWorldPosition(new THREE.Vector3());
    const b = elbow.getWorldPosition(new THREE.Vector3());
    return b.y < a.y - Math.abs(b.x - a.x) * 0.8;
  })();

  const tmpEuler = new THREE.Euler();
  const tmpQuat = new THREE.Quaternion();

  function drive(key, x, y = 0, z = 0) {
    const bone = bones.get(key);
    if (!bone) return;
    tmpEuler.set(x, y, z);
    tmpQuat.setFromEuler(tmpEuler);
    bone.quaternion.copy(rest.get(key)).multiply(tmpQuat);
  }

  function resetRest() {
    bones.forEach((bone, key) => bone.quaternion.copy(rest.get(key)));
  }

  return {
    armsDown,
    hasBones: bones.size > 0,
    // gait: 0 = standing, 1 = walking, >1 = faster. Breathing and head motion run all the time.
    update(t, gait) {
      const phase = t * (3.6 + 0.9 * Math.min(gait, 2));
      const s = Math.sin(phase);
      const amp = Math.min(gait, 1.6);
      if (gait > 0.01) {
        drive("LeftUpLeg", s * LEG_SWING * amp);
        drive("RightUpLeg", -s * LEG_SWING * amp);
        drive("LeftLeg", -Math.max(0, -s) * KNEE_BEND * amp);
        drive("RightLeg", -Math.max(0, s) * KNEE_BEND * amp);
        if (armsDown) {
          drive("LeftArm", -s * ARM_SWING * amp);
          drive("RightArm", s * ARM_SWING * amp);
        }
      } else {
        // Standing: keep legs and arms at rest.
        ["LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftArm", "RightArm"].forEach((k) => drive(k));
      }
      drive("Spine1", Math.sin(t * 1.8) * 0.012);
      drive("Head", Math.sin(t * 0.55) * 0.03, Math.sin(t * 0.35) * 0.07);
    },
    reset: resetRest,
  };
}
