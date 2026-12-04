import { useEffect, type RefObject } from "react";
import { ensureLandmarkers, getLandmarkers, landmarkersReady, nextMediaPipeTs } from "../lib/landmarkers";
import { detectFrame } from "../lib/detect";
import { drawSkeletonFrame } from "../lib/skeleton";
import type { FrameLandmarks } from "../types";

const DETECT_INTERVAL_MS = 100;

export function useLandmarkOverlay(
  videoRef: RefObject<HTMLVideoElement>,
  canvasRef: RefObject<HTMLCanvasElement>,
  enabled: boolean,
): void {
  useEffect(() => {
    if (!enabled) {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      if (canvas && ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    let raf = 0;
    let cancelled = false;
    let lastDetect = 0;
    let latest: FrameLandmarks | null = null;

    const loop = () => {
      if (cancelled) return;
      raf = requestAnimationFrame(loop);
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas) return;
      const width = video.videoWidth;
      const height = video.videoHeight;
      if (!width || !height || video.readyState < 2) {
        const ctx = canvas.getContext("2d");
        ctx?.clearRect(0, 0, canvas.width, canvas.height);
        return;
      }

      const now = performance.now();
      if (landmarkersReady() && now - lastDetect > DETECT_INTERVAL_MS) {
        lastDetect = now;
        try {
          latest = detectFrame(video, width, height, getLandmarkers(), nextMediaPipeTs);
        } catch {
          // A single failed detection is non-fatal; keep the last good frame.
        }
      }

      if (latest) {
        drawSkeletonFrame(canvas, latest, width, height, { showSkeleton: true });
      } else {
        const ctx = canvas.getContext("2d");
        if (ctx) {
          if (canvas.width !== width) canvas.width = width;
          if (canvas.height !== height) canvas.height = height;
          ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
      }
    };

    void ensureLandmarkers();
    raf = requestAnimationFrame(loop);
    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      if (canvas && ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    };
  }, [enabled, videoRef, canvasRef]);
}
