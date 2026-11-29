// Wardrobe catalogue and procedural fabric textures for the 3D character.

import * as THREE from "three";

// A garment: type decides shape (sleeves / trousers / shorts), color is the base colour,
// pattern (optional) is drawn with color2 over the base.
export const TOPS = [
  { id: "tee-navy", name: "Navy tee", kind: "top", type: "t-shirt", color: "#1f3a5f" },
  { id: "tee-stripe", name: "Striped tee", kind: "top", type: "t-shirt", color: "#e9e4d8", pattern: "stripes", color2: "#2d4a3e" },
  { id: "shirt-white", name: "White shirt", kind: "top", type: "shirt", color: "#f4f4f2" },
  { id: "shirt-check", name: "Check shirt", kind: "top", type: "shirt", color: "#8b5e3c", pattern: "plaid", color2: "#e8dcc4" },
  { id: "hoodie-grey", name: "Grey hoodie", kind: "top", type: "hoodie", color: "#6b7280" },
  { id: "jacket-red", name: "Red jacket", kind: "top", type: "jacket", color: "#b42a2a" },
  { id: "sweater-dots", name: "Dotted sweater", kind: "top", type: "sweater", color: "#3d5a80", pattern: "dots", color2: "#f2e9dc" },
];

export const BOTTOMS = [
  { id: "jeans-blue", name: "Blue jeans", kind: "bottom", type: "jeans", color: "#2f4f7a" },
  { id: "jeans-black", name: "Black jeans", kind: "bottom", type: "jeans", color: "#202228" },
  { id: "trousers-khaki", name: "Khaki trousers", kind: "bottom", type: "trousers", color: "#b9a27a" },
  { id: "shorts-stone", name: "Stone shorts", kind: "bottom", type: "shorts", color: "#cfc6b2" },
];

const cache = new Map();

// Returns a THREE.CanvasTexture for patterned garments, or null for plain colours.
export function fabricTexture(item) {
  if (!item || !item.pattern) return null;
  if (cache.has(item.id)) return cache.get(item.id);

  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const g = canvas.getContext("2d");
  g.fillStyle = item.color;
  g.fillRect(0, 0, size, size);
  g.fillStyle = item.color2 || "#ffffff";

  if (item.pattern === "stripes") {
    for (let y = 0; y < size; y += 64) g.fillRect(0, y, size, 28);
  } else if (item.pattern === "plaid") {
    g.globalAlpha = 0.55;
    for (let x = 0; x < size; x += 64) g.fillRect(x, 0, 22, size);
    for (let y = 0; y < size; y += 64) g.fillRect(0, y, size, 22);
    g.globalAlpha = 1;
  } else if (item.pattern === "dots") {
    for (let y = 16; y < size; y += 48) {
      for (let x = (y / 48) % 2 ? 24 : 0; x < size + 24; x += 48) {
        g.beginPath();
        g.arc(x, y, 9, 0, Math.PI * 2);
        g.fill();
      }
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(2, 2);
  texture.colorSpace = THREE.SRGBColorSpace;
  cache.set(item.id, texture);
  return texture;
}
