// Copy the MediaPipe wasm bundle into public/ so the app runs offline from the
// same origin (no CDN, no raw video leaves the browser).
import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const src = resolve(root, "node_modules/@mediapipe/tasks-vision/wasm");
const dest = resolve(root, "public/mediapipe/wasm");

if (!existsSync(src)) {
  console.warn("[mediapipe] wasm source not found, skipping copy:", src);
  process.exit(0);
}
mkdirSync(dest, { recursive: true });
cpSync(src, dest, { recursive: true });
console.log("[mediapipe] copied wasm ->", dest);
