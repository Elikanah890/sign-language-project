import { useEffect, useRef, useState } from "react";
import clsx from "clsx";
import {
  CheckCircle2,
  CircleAlert,
  FileVideo,
  Loader2,
  PlusCircle,
  ScanEye,
  Upload,
  Waves,
} from "lucide-react";
import type { EnrollResult, Recognition } from "../types";
import { useLandmarkOverlay } from "../hooks/useLandmarkOverlay";

interface Props {
  disabled: boolean;
  isAnalyzing: boolean;
  analysisError: string | null;
  onAnalyze: (
    file: File,
    mode: "recognize" | "enroll",
    sw?: string,
    en?: string,
    preview?: { video: HTMLVideoElement; canvas: HTMLCanvasElement },
  ) => Promise<Recognition | EnrollResult>;
}

export function UploadPanel({ disabled, isAnalyzing, analysisError, onAnalyze }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [sw, setSw] = useState("");
  const [en, setEn] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);
  const [enrolled, setEnrolled] = useState<string | null>(null);
  const [showLandmarks, setShowLandmarks] = useState(true);
  const [lastResult, setLastResult] = useState<Recognition | null>(null);

  useLandmarkOverlay(videoRef, canvasRef, showLandmarks && !!file && !isAnalyzing);

  // Load the chosen file into the visible preview and release the old URL.
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (!file) {
      video.removeAttribute("src");
      video.load();
      return;
    }
    const url = URL.createObjectURL(file);
    video.src = url;
    video.load();
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (canvas && ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    return () => {
      video.removeAttribute("src");
      URL.revokeObjectURL(url);
    };
  }, [file]);

  const choose = (f: File | null) => {
    setFile(f);
    setLocalError(null);
    setEnrolled(null);
    setLastResult(null);
  };

  const run = async (mode: "recognize" | "enroll") => {
    setLocalError(null);
    setEnrolled(null);
    if (!file) {
      setLocalError("Choose a video file first.");
      return;
    }
    try {
      const preview =
        videoRef.current && canvasRef.current
          ? { video: videoRef.current, canvas: canvasRef.current }
          : undefined;
      const res = await onAnalyze(file, mode, sw, en, preview);
      if (mode === "enroll" && "n_classes" in res) {
        setEnrolled(`Enrolled “${res.sw}” — vocabulary now ${res.n_classes} signs.`);
        setSw("");
        setEn("");
      }
      if (mode === "recognize" && "window_frames" in res) {
        setLastResult(res as Recognition);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : "Analysis failed";
      setLocalError(message.length > 220 ? `${message.slice(0, 220)}…` : message);
    }
  };

  const error = localError || analysisError;

  return (
    <section id="upload" className="card scroll-mt-6 p-5" aria-label="Analyze an uploaded video">
      <div className="flex items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-400">
            <Upload className="h-4 w-4 text-emerald-400" aria-hidden="true" />
            Analyze a video
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Upload a short clip to recognize it, or enroll your own version of a sign.
          </p>
        </div>
      </div>

      <div className="mt-3 rounded-lg border border-amber-500/25 bg-amber-500/10 px-3 py-2 text-xs leading-relaxed text-amber-200">
        <strong className="font-semibold">Full dictionary mode:</strong> uploads are analyzed by
        the local recognizer on this machine — nothing leaves this device. Your enrollments are
        checked before the dictionary, so your own version of a sign always wins.
      </div>

      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        disabled={disabled || isAnalyzing}
        className="mt-4 flex w-full items-center gap-3 rounded-xl border border-dashed border-white/15 bg-white/[0.02] px-4 py-4 text-left transition hover:border-emerald-400/40 hover:bg-emerald-500/5 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-300 disabled:opacity-50"
      >
        <span className="rounded-lg bg-emerald-500/10 p-2">
          <FileVideo className="h-5 w-5 text-emerald-400" aria-hidden="true" />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm font-medium text-slate-200">
            {file ? file.name : "Choose a video (MP4 / WebM)…"}
          </span>
          <span className="block text-xs text-slate-500">
            {file ? `${(file.size / (1024 * 1024)).toFixed(1)} MB` : "2–8 seconds of a single sign works best"}
          </span>
        </span>
        <span className="rounded-lg border border-white/15 px-2.5 py-1 text-xs text-slate-300">Browse</span>
      </button>
      <input
        ref={inputRef}
        type="file"
        accept="video/mp4,video/webm,video/quicktime,video/x-matroska"
        className="sr-only"
        onChange={(e) => choose(e.target.files?.[0] ?? null)}
        aria-label="Video file"
      />

      {file && (
        <div className="mt-4">
          <div className="relative overflow-hidden rounded-xl border border-white/10 bg-black shadow-[0_16px_48px_-20px_rgba(0,0,0,0.9)]">
            <video
              ref={videoRef}
              className="block h-auto w-full"
              muted
              playsInline
              controls
              autoPlay
              loop
              preload="auto"
              aria-label="Uploaded video preview with live landmark overlay"
            />
            <canvas
              ref={canvasRef}
              className="pointer-events-none absolute inset-0 h-full w-full"
              aria-hidden="true"
            />
            <span className="pointer-events-none absolute left-2 top-2 inline-flex items-center gap-1 rounded-md border border-teal-500/25 bg-slate-950/60 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-teal-300 backdrop-blur">
              <span className="h-1.5 w-1.5 rounded-full bg-teal-400 animate-pulseSoft" aria-hidden="true" />
              Preview · live skeleton
            </span>
          </div>
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              role="switch"
              aria-checked={showLandmarks}
              onClick={() => setShowLandmarks((v) => !v)}
              className={clsx(
                "inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-400",
                showLandmarks
                  ? "border-teal-400/40 bg-teal-500/15 text-teal-200 hover:bg-teal-500/25"
                  : "border-slate-700/80 bg-slate-900/60 text-slate-300 hover:bg-slate-800",
              )}
            >
              <ScanEye className="h-4 w-4" aria-hidden="true" />
              Show landmarks during playback
              <span
                className={clsx(
                  "relative h-4 w-7 rounded-full transition-colors",
                  showLandmarks ? "bg-teal-400/80" : "bg-slate-700",
                )}
                aria-hidden="true"
              >
                <span
                  className={clsx(
                    "absolute top-0.5 h-3 w-3 rounded-full bg-white shadow transition-all",
                    showLandmarks ? "left-3.5" : "left-0.5",
                  )}
                />
              </span>
            </button>
            <span className="text-[10px] font-medium uppercase tracking-wider text-slate-600">
              Display only — recognition runs on the local backend
            </span>
          </div>
          {lastResult && (
            <div
              className={clsx(
                "mt-3 flex items-center gap-3 rounded-xl border px-3 py-2.5",
                lastResult.status === "known"
                  ? "border-teal-500/30 bg-teal-500/10"
                  : "border-amber-500/25 bg-amber-500/10",
              )}
              role="status"
            >
              {lastResult.status === "known" ? (
                <CheckCircle2 className="h-5 w-5 shrink-0 text-teal-400" aria-hidden="true" />
              ) : (
                <CircleAlert className="h-5 w-5 shrink-0 text-amber-400" aria-hidden="true" />
              )}
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-semibold text-slate-100">
                  {lastResult.sw ?? "Unknown sign"}
                  {lastResult.en ? <span className="font-normal text-slate-400"> · {lastResult.en}</span> : null}
                </p>
                <p className="text-[11px] text-slate-500">
                  {lastResult.status === "known" ? "Recognized by the local backend" : "Not in the dictionary"}
                  {" · "}similarity {Math.round(lastResult.confidence * 100)}%
                </p>
              </div>
              <span
                className={clsx(
                  "shrink-0 rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold",
                  lastResult.status === "known" ? "bg-teal-500/20 text-teal-300" : "bg-amber-500/15 text-amber-300",
                )}
              >
                {Math.round(lastResult.confidence * 100)}%
              </span>
            </div>
          )}
        </div>
      )}

      <div className="mt-4 grid gap-2 sm:grid-cols-2">
        <label className="block">
          <span className="mb-1 block text-xs font-medium text-slate-400">Swahili label (for enrollment)</span>
          <input
            value={sw}
            onChange={(e) => setSw(e.target.value)}
            placeholder="e.g. asante"
            className="w-full rounded-lg border border-white/10 bg-black/30 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-emerald-400/50 focus:outline-none focus:ring-1 focus:ring-emerald-400/40"
          />
        </label>
        <label className="block">
          <span className="mb-1 block text-xs font-medium text-slate-400">English meaning</span>
          <input
            value={en}
            onChange={(e) => setEn(e.target.value)}
            placeholder="thank you"
            className="w-full rounded-lg border border-white/10 bg-black/30 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-emerald-400/50 focus:outline-none focus:ring-1 focus:ring-emerald-400/40"
          />
        </label>
      </div>

      <div className="mt-4 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => run("recognize")}
          disabled={disabled || isAnalyzing}
          className="btn-primary"
        >
          {isAnalyzing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Waves className="h-4 w-4" />}
          {isAnalyzing ? "Analyzing…" : "Recognize video"}
        </button>
        <button
          type="button"
          onClick={() => run("enroll")}
          disabled={disabled || isAnalyzing || !sw.trim()}
          className="inline-flex items-center gap-2 rounded-lg border border-emerald-400/50 bg-emerald-500/10 px-4 py-2 text-sm font-semibold text-emerald-200 transition hover:bg-emerald-500/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-300 disabled:opacity-50"
        >
          <PlusCircle className="h-4 w-4" aria-hidden="true" />
          Enroll this sign
        </button>
      </div>

      {disabled && (
        <p className="mt-3 text-xs text-amber-300/90">Stop the live camera before analyzing an uploaded file.</p>
      )}
      {error && <p className="mt-3 text-xs text-rose-300">{error}</p>}
      {enrolled && (
        <p className="mt-3 flex items-center gap-1.5 text-xs text-emerald-300">
          <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
          {enrolled}
        </p>
      )}
      <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
        Enrollment stores your landmark sequence on this device and it is checked before the
        dictionary on every upload — no retraining. The video is processed in memory and discarded;
        only landmarks are kept.
      </p>
    </section>
  );
}
