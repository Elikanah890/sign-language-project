import clsx from "clsx";
import { useRef, useState } from "react";
import type { DragEvent, RefObject } from "react";
import { Camera, CameraOff, CloudUpload, FileVideo, Loader2, ShieldCheck } from "lucide-react";
import type { RecognitionStatus } from "../types";
import { StatusBadge } from "./StatusBadge";

interface Props {
  videoRef: RefObject<HTMLVideoElement>;
  canvasRef: RefObject<HTMLCanvasElement>;
  active: boolean;
  status: RecognitionStatus;
  error: string | null;
  onStart: () => void;
  onStop: () => void;
  fullVocab?: boolean;
  onQuickUpload?: (file: File) => void;
  isAnalyzing?: boolean;
}

export function CameraPanel({ videoRef, canvasRef, active, status, error, onStart, onStop, fullVocab = false, onQuickUpload, isAnalyzing = false }: Props) {
  const busy = status === "loading";
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFiles = (files: FileList | null) => {
    const file = files?.[0];
    if (file && onQuickUpload) onQuickUpload(file);
  };
  const handleDrop = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault();
    setDragOver(false);
    handleFiles(event.dataTransfer.files);
  };
  return (
    <section className="card overflow-hidden" aria-label="Camera">
      <div className="relative aspect-video w-full bg-black">
        <video
          ref={videoRef}
          className={clsx("h-full w-full object-cover", !active && "opacity-0")}
          playsInline
          muted
          aria-label="Live camera preview"
        />
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden="true" />

        {!fullVocab && (
          <div className="absolute left-3 top-3">
            <StatusBadge status={status} />
          </div>
        )}
        {!fullVocab && (
          <div className="absolute right-3 top-3 hidden items-center gap-1.5 rounded-full border border-teal-500/25 bg-slate-950/60 px-2.5 py-1 text-[11px] text-teal-200/90 backdrop-blur sm:flex">
            <ShieldCheck className="h-3.5 w-3.5 text-teal-400" aria-hidden="true" />
            Video stays on this device
          </div>
        )}

        {!active && fullVocab && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-gradient-to-b from-slate-950/80 via-slate-950/60 to-slate-950/90 p-6">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={handleDrop}
              disabled={isAnalyzing}
              className={clsx(
                "group flex h-full w-full flex-col items-center justify-center gap-4 rounded-2xl border-2 border-dashed p-6 text-center transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-400",
                dragOver
                  ? "border-teal-400/70 bg-teal-500/10 shadow-[inset_0_0_60px_rgba(45,212,191,0.15)]"
                  : "border-slate-700 bg-slate-900/40 hover:border-teal-500/50 hover:bg-slate-900/70",
              )}
              aria-label="Upload a TSL video to recognize"
            >
              <span
                className={clsx(
                  "flex h-16 w-16 items-center justify-center rounded-2xl ring-1 transition-all duration-200",
                  dragOver
                    ? "scale-110 bg-teal-400/20 ring-teal-400/50"
                    : "bg-slate-800 ring-slate-700 group-hover:bg-teal-500/10 group-hover:ring-teal-500/40",
                )}
              >
                {isAnalyzing ? (
                  <Loader2 className="h-8 w-8 animate-spin text-teal-300" aria-hidden="true" />
                ) : (
                  <CloudUpload
                    className={clsx(
                      "h-8 w-8 transition-colors",
                      dragOver ? "text-teal-300" : "text-slate-400 group-hover:text-teal-300",
                    )}
                    aria-hidden="true"
                  />
                )}
              </span>
              <span>
                <span className="block text-base font-semibold text-slate-100">
                  {isAnalyzing ? "Analyzing video…" : "Drop a TSL video here"}
                </span>
                <span className="mt-1 block text-sm text-slate-400">
                  Drag &amp; drop a TSL video here, or click to browse.
                </span>
                <span className="mt-2 block text-xs text-teal-300/80">
                  Live camera is optimized for the 50-word demo.
                </span>
              </span>
              <span className="inline-flex items-center gap-2 rounded-full border border-slate-700/80 bg-slate-950/60 px-3 py-1 text-[10px] uppercase tracking-wide text-slate-500">
                <FileVideo className="h-3 w-3" aria-hidden="true" />
                MP4 · WebM · 2–8 s
              </span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="video/mp4,video/webm,video/quicktime,video/x-matroska"
              className="hidden"
              onChange={(e) => {
                handleFiles(e.target.files);
                e.target.value = "";
              }}
              aria-label="Video file"
            />
          </div>
        )}
        {!active && !fullVocab && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-gradient-to-b from-slate-950/70 to-black/80 p-6 text-center">
            <div className="rounded-2xl border border-white/10 bg-white/5 p-4">
              <Camera className="h-8 w-8 text-emerald-400" aria-hidden="true" />
            </div>
            <div>
              <p className="text-base font-semibold text-white">Camera is off</p>
              <p className="mt-1 max-w-sm text-sm text-slate-400">
                Enable your camera to start recognizing Tanzanian Sign Language. Only landmark
                coordinates are sent to the recognizer.
              </p>
            </div>
            <button
              type="button"
              onClick={onStart}
              disabled={busy}
              className="btn-primary"
            >
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Camera className="h-4 w-4" />}
              {busy ? "Starting…" : "Enable camera"}
            </button>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/10 px-4 py-3">
        <p className="text-xs text-slate-400">
          {error ? <span className="text-rose-300">{error}</span> : fullVocab ? "Upload a video or enroll a sign below." : "Hold a sign for about 1–2 seconds inside the window."}
        </p>
        {active ? (
          <button
            type="button"
            onClick={onStop}
            className="inline-flex items-center gap-2 rounded-lg border border-white/15 bg-white/5 px-3.5 py-2 text-sm font-medium text-slate-200 transition hover:bg-white/10 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-300"
          >
            <CameraOff className="h-4 w-4" aria-hidden="true" />
            Stop camera
          </button>
        ) : fullVocab ? (
          <button
            type="button"
            disabled
            className="inline-flex cursor-not-allowed items-center gap-2 rounded-lg bg-white/5 px-3.5 py-2 text-sm font-semibold text-slate-500"
          >
            <CameraOff className="h-4 w-4" aria-hidden="true" />
            Start camera
          </button>
        ) : (
          <button
            type="button"
            onClick={onStart}
            disabled={busy}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-teal-400 to-cyan-400 px-4 py-2 text-sm font-semibold text-slate-950 shadow-lg shadow-teal-500/20 transition hover:from-teal-300 hover:to-cyan-300 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-300 disabled:opacity-60"
          >
            <Camera className="h-4 w-4" aria-hidden="true" />
            Start camera
          </button>
        )}
      </div>
    </section>
  );
}
