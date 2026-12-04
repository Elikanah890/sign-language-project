import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import type { FrameLandmarks, Landmark } from "../types";
import type { Landmarkers } from "./landmarkers";

export interface HandSlots {
  left: Landmark[] | null;
  right: Landmark[] | null;
  leftConf: number;
  rightConf: number;
}

export interface CropRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function toLandmark(p: NormalizedLandmark): Landmark {
  return { x: p.x, y: p.y, z: p.z ?? 0, visibility: p.visibility ?? 1 };
}

export function pickHands(result: any, rect?: CropRect): HandSlots {
  const hands: NormalizedLandmark[][] = result?.handLandmarks ?? result?.landmarks ?? [];
  const handedness: any[][] = result?.handednesses ?? result?.handedness ?? [];
  const out: HandSlots = { left: null, right: null, leftConf: 0, rightConf: 0 };
  hands.forEach((lm, i) => {
    const cat = handedness[i]?.[0];
    const label = String(cat?.categoryName ?? cat?.displayName ?? "").toLowerCase();
    const score = Number(cat?.score ?? 1);
    const mapped = lm.map((p) =>
      rect
        ? { x: rect.x + p.x * rect.w, y: rect.y + p.y * rect.h, z: p.z ?? 0, visibility: 1 }
        : toLandmark(p),
    );
    if (label.startsWith("l")) {
      if (!out.left || score >= out.leftConf) {
        out.left = mapped;
        out.leftConf = score;
      }
    } else if (!out.right || score >= out.rightConf) {
      out.right = mapped;
      out.rightConf = score;
    }
  });
  return out;
}

export function upperBodyCrop(pose: Landmark[]): CropRect {
  const idx = [11, 12, 13, 14, 23, 24];
  const xs = idx.map((i) => pose[i]?.x ?? 0.5);
  const ys = idx.map((i) => pose[i]?.y ?? 0.5);
  let x0 = Math.min(...xs);
  let x1 = Math.max(...xs);
  let y0 = Math.min(...ys);
  let y1 = Math.max(...ys);
  const w = Math.max(x1 - x0, 0.15);
  const h = Math.max(y1 - y0, 0.2);
  x0 = Math.max(0, x0 - 0.2 * w);
  x1 = Math.min(1, x1 + 0.2 * w);
  y0 = Math.max(0, y0 - 0.35 * h);
  y1 = Math.min(1, y1 + 0.25 * h);
  return { x: x0, y: y0, w: Math.max(0.1, x1 - x0), h: Math.max(0.1, y1 - y0) };
}

let cropCanvas: HTMLCanvasElement | null = null;

export function detectFrame(
  source: HTMLVideoElement | HTMLCanvasElement,
  width: number,
  height: number,
  lm: Landmarkers,
  nextTs: () => number,
): FrameLandmarks | null {
  if (!lm.pose || !lm.hand) return null;
  const poseResult = lm.pose.detectForVideo(source as any, nextTs());
  const pose: Landmark[] | null = poseResult?.landmarks?.[0]
    ? poseResult.landmarks[0].map(toLandmark)
    : null;
  const faceResult = lm.face?.detectForVideo(source as any, nextTs());
  const face: Landmark[] | null = faceResult?.faceLandmarks?.[0]
    ? faceResult.faceLandmarks[0].map(toLandmark)
    : null;
  let hands = pickHands(lm.hand.detectForVideo(source as any, nextTs()));

  // Fallback: if the full frame missed the hands, crop the upper body and
  // upscale it. This is the same recovery rule used during training.
  if (!hands.left && !hands.right && pose) {
    const rect = upperBodyCrop(pose);
    if (!cropCanvas) cropCanvas = document.createElement("canvas");
    const canvas = cropCanvas;
    const cw = Math.max(320, Math.round(rect.w * width));
    const ch = Math.max(180, Math.round(rect.h * height));
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.drawImage(
        source as any,
        Math.round(rect.x * width),
        Math.round(rect.y * height),
        Math.max(2, Math.round(rect.w * width)),
        Math.max(2, Math.round(rect.h * height)),
        0,
        0,
        cw,
        ch,
      );
      const cropResult = lm.hand.detectForVideo(canvas, nextTs());
      const mapped = pickHands(cropResult, rect);
      if (mapped.left || mapped.right) hands = mapped;
    }
  }

  if (!pose && !face && !hands.left && !hands.right) return null;
  return {
    pose,
    face,
    left_hand: hands.left,
    right_hand: hands.right,
    left_conf: hands.leftConf,
    right_conf: hands.rightConf,
  };
}
