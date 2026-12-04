import type { RecognitionStatus } from "../types";

export function statusCopy(status: RecognitionStatus): string {
  switch (status) {
    case "idle":
      return "Camera off";
    case "loading":
      return "Starting camera…";
    case "ready":
      return "Ready — make a sign";
    case "no_hand":
      return "No hand detected";
    case "processing":
      return "Recognizing…";
    case "known":
      return "Sign recognized";
    case "unknown":
      return "Unknown sign";
    case "offline":
      return "Backend offline";
    case "error":
      return "Camera error";
    default:
      return "Idle";
  }
}

export function confidencePercent(value: number): string {
  const clamped = Math.max(0, Math.min(1, value));
  return `${Math.round(clamped * 100)}%`;
}

export function confidenceTone(value: number): "low" | "medium" | "high" {
  if (value >= 0.8) return "high";
  if (value >= 0.55) return "medium";
  return "low";
}

export function formatLatency(ms: number | null): string {
  if (ms === null || Number.isNaN(ms)) return "—";
  return `${Math.round(ms)} ms`;
}

export function relativeTime(ts: number, now = Date.now()): string {
  const seconds = Math.max(0, Math.floor((now - ts) / 1000));
  if (seconds < 10) return "just now";
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  return new Date(ts).toLocaleDateString();
}

export function historyText(items: { sw: string }[]): string {
  return items
    .slice()
    .reverse()
    .map((i) => i.sw)
    .join(" ");
}
