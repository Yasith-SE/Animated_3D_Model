// Pure math helpers. No three.js or DOM here, so they can be tested with plain Node.
// All points are in DISPLAY space: x already mirrored (1 - x), y down, in 0..1 units.

export const LM = {
  HEAD_TOP: 10,
  CHIN: 152,
  FOREHEAD_L: 103,
  FOREHEAD_R: 332,
  CHEEK_L: 234,
  CHEEK_R: 454,
  JAW_L: 172,
  JAW_R: 397,
  EYE_OUTER_A: 263,
  EYE_OUTER_B: 33,
  NOSE_TIP: 1,
  EYE_LEFT_CENTER: 159,  // upper-eyelid area, used for vertical reference
  EYE_RIGHT_CENTER: 386,
};

// Heights along the head (0 = top of skull, 1 = chin) where the outline has a width.
export const PROFILE_LEVELS = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0];

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// Exponential smoothing. a in 0..1 (higher = more responsive).
export function smooth(prev, next, a) {
  return prev == null ? next : prev + (next - prev) * a;
}

export function smoothArray(prev, next, a) {
  if (!prev) return next.slice();
  return next.map((v, i) => prev[i] + (v - prev[i]) * a);
}

// pts: array of {x, y} in pixels (already in display space).
export function measureFace(pts) {
  const d = (a, b) => Math.hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y);
  return {
    forehead: d(LM.FOREHEAD_L, LM.FOREHEAD_R),
    cheek: d(LM.CHEEK_L, LM.CHEEK_R),
    jaw: d(LM.JAW_L, LM.JAW_R),
    length: d(LM.HEAD_TOP, LM.CHIN),
  };
}

// Same rules as face_shape.py in the Python version.
export function classifyFace(m) {
  const cheek = Math.max(m.cheek, 1e-6);
  const length = m.length / cheek;
  const jaw = m.jaw / cheek;
  const forehead = m.forehead / cheek;
  if (length >= 1.45) return "long";
  if (forehead >= 0.9 && forehead - jaw >= 0.15) return "heart";
  if (length < 1.2 && jaw >= 0.9) return "square";
  if (length < 1.2) return "round";
  return "oval";
}

// Half-widths at PROFILE_LEVELS, normalized so head length = 1.
export function headProfile(m) {
  const L = Math.max(m.length, 1e-6);
  const half = [
    (m.forehead * 0.35) / L,
    m.forehead / 2 / L,
    m.cheek / 2 / L,
    m.jaw / 2 / L,
    (m.jaw / 2 / L) * 0.8,
    (m.jaw / 2 / L) * 0.35,
  ];
  return half;
}

// Head pose from 2D landmarks. Returns radians.
//  roll  : tilt of the eye line
//  yaw   : nose sideways offset from the face centre
//  pitch : nose vertical offset relative to eyes and chin
export function estimateHeadPose(pts) {
  const a = pts[LM.EYE_OUTER_A];
  const b = pts[LM.EYE_OUTER_B];
  const left = a.x <= b.x ? a : b;
  const right = a.x <= b.x ? b : a;
  // Three.js has y up, so flip the image's y sign.
  const roll = Math.atan2(-(right.y - left.y), right.x - left.x);

  const cheekL = pts[LM.CHEEK_L];
  const cheekR = pts[LM.CHEEK_R];
  const cx = (cheekL.x + cheekR.x) / 2;
  const halfW = Math.max(Math.abs(cheekR.x - cheekL.x) / 2, 1e-6);
  const nx = (pts[LM.NOSE_TIP].x - cx) / halfW;
  const yaw = Math.asin(clamp(nx, -1, 1)) * 0.9;

  const eyeY = (pts[LM.EYE_LEFT_CENTER].y + pts[LM.EYE_RIGHT_CENTER].y) / 2;
  const chinY = pts[LM.CHIN].y;
  const noseRatio = (pts[LM.NOSE_TIP].y - eyeY) / Math.max(chinY - eyeY, 1e-6);
  // ~0.42 is a typical resting nose position; deviations become pitch.
  const pitch = clamp((noseRatio - 0.42) * 2.2, -0.6, 0.6);

  return { roll, yaw, pitch };
}

// Map MediaPipe blendshapes to avatar controls.
// The face is mirrored on screen, so the subject's RIGHT eye is on the character's LEFT.
export function mapExpression(bs) {
  const g = (k) => bs[k] || 0;
  return {
    blinkLeft: g("eyeBlinkRight"),   // character's screen-left eye
    blinkRight: g("eyeBlinkLeft"),   // character's screen-right eye
    jaw: g("jawOpen"),
    smile: (g("mouthSmileLeft") + g("mouthSmileRight")) / 2,
    frown: (g("mouthFrownLeft") + g("mouthFrownRight")) / 2,
    brow: g("browInnerUp"),
    lookX: g("eyeLookInLeft") - g("eyeLookOutLeft"),
    lookY: g("eyeLookDownLeft") - g("eyeLookUpLeft"),
  };
}

// Direction of a bone in display space, as [x, y] unit vector (y up for 3D).
// Returns null if the bone is too short to trust (arm pointing at the camera etc.).
export function boneDirection(a, b, aspect) {
  if (!a || !b) return null;
  const dx = (b.x - a.x) * aspect;
  const dy = -(b.y - a.y);
  const len = Math.hypot(dx, dy);
  if (len < 0.02) return null;
  return [dx / len, dy / len];
}
