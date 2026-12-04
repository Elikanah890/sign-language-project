import type { FrameLandmarks, Landmark } from "../types";

/**
 * Standard MediaPipe hand topology (21 landmarks).
 * Wrist 0; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20.
 * Palm edges: 0-5, 5-9, 9-13, 13-17, 0-17.
 */
export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  // thumb
  [0, 1], [1, 2], [2, 3], [3, 4],
  // index
  [0, 5], [5, 6], [6, 7], [7, 8],
  // middle
  [5, 9], [9, 10], [10, 11], [11, 12],
  // ring
  [9, 13], [13, 14], [14, 15], [15, 16],
  // pinky
  [13, 17], [17, 18], [18, 19], [19, 20],
  // palm base
  [0, 17],
];

export const HAND_TIPS = new Set([4, 8, 12, 16, 20]);

/** Standard MediaPipe Pose connections (upper body + legs). */
export const POSE_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 29], [29, 31], [27, 31],
  [24, 26], [26, 28], [28, 30], [30, 32], [28, 32],
];

/** MediaPipe face oval outline (36 points). */
export const FACE_OVAL: readonly number[] = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
];

export const COLORS = {
  pose: "#34d399",
  left: "#22d3ee",
  right: "#a78bfa",
  outline: "rgba(2, 6, 23, 0.72)",
  face: "#e2e8f0",
} as const;

function isFinitePoint(p: Landmark | undefined): p is Landmark {
  return !!p && Number.isFinite(p.x) && Number.isFinite(p.y);
}

export interface DrawOptions {
  lineWidth?: number;
  dotRadius?: number;
  alpha?: number;
}

/** Draw the 21 hand connections: wrist → knuckles → fingertips. */
export function drawConnectors(
  ctx: CanvasRenderingContext2D,
  landmarks: Landmark[],
  width: number,
  height: number,
  color: string,
  options: DrawOptions = {},
): void {
  if (!landmarks || landmarks.length < 21) return;
  const lineWidth = options.lineWidth ?? Math.min(7, Math.max(1.5, width / 340));
  const alpha = options.alpha ?? 0.7;

  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Dark underlay keeps the skeleton readable on any background.
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    const pa = landmarks[a];
    const pb = landmarks[b];
    if (!isFinitePoint(pa) || !isFinitePoint(pb)) continue;
    ctx.moveTo(pa.x * width, pa.y * height);
    ctx.lineTo(pb.x * width, pb.y * height);
  }
  ctx.strokeStyle = COLORS.outline;
  ctx.lineWidth = lineWidth + 2.5;
  ctx.stroke();

  // Colored bones.
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    const pa = landmarks[a];
    const pb = landmarks[b];
    if (!isFinitePoint(pa) || !isFinitePoint(pb)) continue;
    ctx.moveTo(pa.x * width, pa.y * height);
    ctx.lineTo(pb.x * width, pb.y * height);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
  ctx.restore();
}

/** Draw the 21 hand joint dots (fingertips slightly larger). */
export function drawLandmarks(
  ctx: CanvasRenderingContext2D,
  landmarks: Landmark[],
  width: number,
  height: number,
  color: string,
  options: DrawOptions = {},
): void {
  if (!landmarks || landmarks.length < 21) return;
  const dotRadius = options.dotRadius ?? Math.min(7, Math.max(2, width / 400));
  ctx.save();
  ctx.globalAlpha = options.alpha ?? 0.7;
  for (let i = 0; i < 21; i += 1) {
    const p = landmarks[i];
    if (!isFinitePoint(p)) continue;
    const x = p.x * width;
    const y = p.y * height;
    const r = HAND_TIPS.has(i) ? dotRadius * 1.25 : dotRadius;
    ctx.beginPath();
    ctx.arc(x, y, r + 1.2, 0, Math.PI * 2);
    ctx.fillStyle = COLORS.outline;
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }
  ctx.restore();
}

/** Connectors + landmarks, i.e. a full hand skeleton. */
export function drawHandSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: Landmark[],
  width: number,
  height: number,
  color: string,
  options: DrawOptions = {},
): void {
  drawConnectors(ctx, landmarks, width, height, color, options);
  drawLandmarks(ctx, landmarks, width, height, color, options);
}

/** Landmarks only (used when the skeleton toggle is off). */
export function drawHandDots(
  ctx: CanvasRenderingContext2D,
  landmarks: Landmark[],
  width: number,
  height: number,
  color: string,
  options: DrawOptions = {},
): void {
  drawLandmarks(ctx, landmarks, width, height, color, options);
}

/** Draw the full-body pose connectors and joints. */
export function drawPoseSkeleton(
  ctx: CanvasRenderingContext2D,
  pose: Landmark[],
  width: number,
  height: number,
  color = COLORS.pose,
): void {
  if (!pose || pose.length < 25) return;
  const lineWidth = Math.min(6, Math.max(1.5, width / 460));
  const dot = Math.max(2, width / 520);
  ctx.save();
  ctx.globalAlpha = 0.5;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  ctx.beginPath();
  for (const [a, b] of POSE_CONNECTIONS) {
    const pa = pose[a];
    const pb = pose[b];
    if (!isFinitePoint(pa) || !isFinitePoint(pb)) continue;
    ctx.moveTo(pa.x * width, pa.y * height);
    ctx.lineTo(pb.x * width, pb.y * height);
  }
  ctx.strokeStyle = COLORS.outline;
  ctx.lineWidth = lineWidth + 2;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.stroke();

  for (const i of [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]) {
    const p = pose[i];
    if (!isFinitePoint(p)) continue;
    ctx.beginPath();
    ctx.arc(p.x * width, p.y * height, dot, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }
  ctx.restore();
}

/** Light face oval outline (optional, subtle). */
export function drawFaceOutline(
  ctx: CanvasRenderingContext2D,
  face: Landmark[],
  width: number,
  height: number,
  color = COLORS.face,
): void {
  if (!face || face.length < 468) return;
  ctx.save();
  ctx.globalAlpha = 0.32;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1, width / 1000);
  ctx.beginPath();
  FACE_OVAL.forEach((idx, i) => {
    const p = face[idx];
    if (!isFinitePoint(p)) return;
    if (i === 0) ctx.moveTo(p.x * width, p.y * height);
    else ctx.lineTo(p.x * width, p.y * height);
  });
  ctx.stroke();
  ctx.restore();
}

/** Clear a canvas and render pose dots + both hand skeletons. */
export interface FrameDrawOptions {
  showSkeleton?: boolean;
}

export function drawSkeletonFrame(
  canvas: HTMLCanvasElement,
  frame: FrameLandmarks,
  videoWidth: number,
  videoHeight: number,
  options: FrameDrawOptions = {},
): void {
  const showSkeleton = options.showSkeleton !== false;
  const width = Math.max(1, Math.round(videoWidth || canvas.width || 1));
  const height = Math.max(1, Math.round(videoHeight || canvas.height || 1));
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, width, height);

  const showLeft = !!frame.left_hand && (frame.left_conf ?? 0) > 0.6;
  const showRight = !!frame.right_hand && (frame.right_conf ?? 0) > 0.6;

  if (showSkeleton) {
    if (frame.pose) drawPoseSkeleton(ctx, frame.pose, width, height);
    if (frame.face) drawFaceOutline(ctx, frame.face, width, height);
    if (showLeft) {
      drawHandSkeleton(ctx, frame.left_hand!, width, height, COLORS.left);
    }
    if (showRight) {
      drawHandSkeleton(ctx, frame.right_hand!, width, height, COLORS.right);
    }
  } else {
    if (frame.pose) {
      const r = Math.min(5, Math.max(2, width / 480));
      ctx.save();
      ctx.globalAlpha = 0.4;
      ctx.fillStyle = COLORS.pose;
      for (let i = 11; i < frame.pose.length; i += 1) {
        const p = frame.pose[i];
        if (!isFinitePoint(p)) continue;
        ctx.beginPath();
        ctx.arc(p.x * width, p.y * height, r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
    if (showLeft) {
      drawHandDots(ctx, frame.left_hand!, width, height, COLORS.left);
    }
    if (showRight) {
      drawHandDots(ctx, frame.right_hand!, width, height, COLORS.right);
    }
  }
}
