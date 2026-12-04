import { describe, expect, it, vi } from "vitest";
import {
  FACE_OVAL,
  HAND_CONNECTIONS,
  HAND_TIPS,
  POSE_CONNECTIONS,
  drawConnectors,
  drawFaceOutline,
  drawHandSkeleton,
  drawLandmarks,
  drawPoseSkeleton,
  drawSkeletonFrame,
} from "./skeleton";
import type { FrameLandmarks, Landmark } from "../types";

function makeHand(): Landmark[] {
  return Array.from({ length: 21 }, (_, i) => ({
    x: 0.2 + (i % 5) * 0.1,
    y: 0.3 + Math.floor(i / 5) * 0.1,
    z: 0,
  }));
}

function makeCtx() {
  const calls: string[] = [];
  const ctx = {
    save: vi.fn(),
    restore: vi.fn(),
    clearRect: vi.fn(),
    beginPath: vi.fn(() => calls.push("beginPath")),
    moveTo: vi.fn(() => calls.push("moveTo")),
    lineTo: vi.fn(() => calls.push("lineTo")),
    stroke: vi.fn(() => calls.push("stroke")),
    arc: vi.fn(() => calls.push("arc")),
    fill: vi.fn(() => calls.push("fill")),
    lineWidth: 0,
    strokeStyle: "",
    fillStyle: "",
    globalAlpha: 1,
    lineCap: "",
    lineJoin: "",
  } as unknown as CanvasRenderingContext2D;
  return { ctx, calls };
}

describe("MediaPipe hand skeleton", () => {
  it("uses the standard 21 connections covering all landmarks", () => {
    expect(HAND_CONNECTIONS).toHaveLength(21);
    const touched = new Set<number>();
    for (const [a, b] of HAND_CONNECTIONS) {
      touched.add(a);
      touched.add(b);
    }
    expect(touched.size).toBe(21);
    expect([...HAND_TIPS].sort((a, b) => a - b)).toEqual([4, 8, 12, 16, 20]);
  });

  it("drawConnectors draws only bones, drawLandmarks only joints", () => {
    const first = makeCtx();
    drawConnectors(first.ctx, makeHand(), 640, 480, "#22d3ee");
    expect(first.calls.filter((c) => c === "lineTo").length).toBeGreaterThanOrEqual(42);
    expect(first.calls.filter((c) => c === "arc").length).toBe(0);

    const second = makeCtx();
    drawLandmarks(second.ctx, makeHand(), 640, 480, "#22d3ee");
    expect(second.calls.filter((c) => c === "lineTo").length).toBe(0);
    expect(second.calls.filter((c) => c === "arc").length).toBe(42);
  });

  it("draws bones and joints for a hand", () => {
    const { ctx, calls } = makeCtx();
    drawHandSkeleton(ctx, makeHand(), 640, 480, "#22d3ee");
    // underlay + colored bones
    expect(calls.filter((c) => c === "lineTo").length).toBeGreaterThanOrEqual(
      HAND_CONNECTIONS.length * 2,
    );
    expect(calls.filter((c) => c === "stroke").length).toBe(2);
    expect(calls.filter((c) => c === "arc").length).toBeGreaterThanOrEqual(21);
  });

  it("exposes standard pose and face topologies", () => {
    expect(POSE_CONNECTIONS.length).toBe(18);
    expect(FACE_OVAL[0]).toBe(10);
    expect(FACE_OVAL[FACE_OVAL.length - 1]).toBe(10);
    expect(FACE_OVAL.length).toBeGreaterThan(30);
  });

  it("draws pose, face and both hands into a canvas", () => {
    const { ctx, calls } = makeCtx();
    const canvas = {
      width: 0,
      height: 0,
      getContext: () => ctx,
    } as unknown as HTMLCanvasElement;
    const frame: FrameLandmarks = {
      pose: Array.from({ length: 33 }, (_, i) => ({ x: 0.3 + (i % 5) * 0.1, y: 0.2 + (i % 7) * 0.08, z: 0, visibility: 1 })),
      face: Array.from({ length: 468 }, (_, i) => ({ x: 0.5 + (i % 10) * 0.01, y: 0.35 + (i % 9) * 0.01, z: 0 })),
      left_hand: makeHand(),
      right_hand: makeHand(),
      left_conf: 1,
      right_conf: 1,
    };
    drawSkeletonFrame(canvas, frame, 640, 480);
    expect(canvas.width).toBe(640);
    expect(canvas.height).toBe(480);
    expect(ctx.clearRect).toHaveBeenCalledWith(0, 0, 640, 480);
    // pose (underlay+color) + face oval + two hands × (underlay+color)
    expect(ctx.stroke).toHaveBeenCalledTimes(7);
    expect(calls.filter((c) => c === "lineTo").length).toBeGreaterThan(FACE_OVAL.length);
  });

  it("draws dots only when the skeleton toggle is off", () => {
    const { ctx, calls } = makeCtx();
    const canvas = {
      width: 0,
      height: 0,
      getContext: () => ctx,
    } as unknown as HTMLCanvasElement;
    const frame: FrameLandmarks = {
      pose: null,
      face: null,
      left_hand: makeHand(),
      right_hand: makeHand(),
      left_conf: 1,
      right_conf: 1,
    };
    drawSkeletonFrame(canvas, frame, 640, 480, { showSkeleton: false });
    expect(calls.filter((c) => c === "lineTo")).toHaveLength(0);
    expect(ctx.stroke).not.toHaveBeenCalled();
    // two hands × 21 joints × outline + fill
    expect(calls.filter((c) => c === "arc").length).toBe(84);
  });

  it("drawPoseSkeleton and drawFaceOutline emit connectors", () => {
    const pose = makeCtx();
    drawPoseSkeleton(pose.ctx, Array.from({ length: 33 }, (_, i) => ({ x: 0.1 + i * 0.01, y: 0.3, z: 0 })), 640, 480);
    expect(pose.calls.filter((c) => c === "lineTo").length).toBe(POSE_CONNECTIONS.length);

    const face = makeCtx();
    drawFaceOutline(face.ctx, Array.from({ length: 468 }, (_, i) => ({ x: 0.4 + (i % 10) * 0.01, y: 0.4, z: 0 })), 640, 480);
    expect(face.calls.filter((c) => c === "lineTo").length).toBe(FACE_OVAL.length - 1);
  });

  it("ignores an incomplete hand", () => {
    const { ctx, calls } = makeCtx();
    drawHandSkeleton(ctx, makeHand().slice(0, 10), 640, 480, "#fff");
    expect(calls.length).toBe(0);
  });
});
