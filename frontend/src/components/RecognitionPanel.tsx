import clsx from "clsx";
import type { ReactNode } from "react";
import { AlertTriangle, Info, Sparkles, WifiOff } from "lucide-react";
import type { Recognition, RecognitionStatus } from "../types";
import { ConfidenceBar } from "./ConfidenceBar";
import { StatusBadge } from "./StatusBadge";

interface Props {
  prediction: Recognition | null;
  status: RecognitionStatus;
  latency: number | null;
  classes: number;
  thresholds: { sim: number; margin: number } | null;
}

export function RecognitionPanel({ prediction, status, latency, classes, thresholds }: Props) {
  const known = status === "known" && prediction?.status === "known";
  const word = known ? prediction?.sw : null;
  const gloss = known ? prediction?.en : null;

  return (
    <section className="card flex flex-col p-5" aria-label="Recognition result">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">Live translation</h2>
        <StatusBadge status={status} compact />
      </div>

      <div className="mt-5 min-h-[150px]">
        <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Swahili</p>
        <p
          aria-live="polite"
          className={clsx(
            "mt-1 break-words text-4xl font-extrabold leading-tight",
            known ? "text-white animate-rise" : "text-slate-600",
          )}
        >
          {word ?? (status === "unknown" ? "Unknown sign" : "—")}
        </p>
        <p className="mt-2 min-h-[24px] text-base text-emerald-300/90">{gloss ?? ""}</p>
      </div>

      <div className="mt-4">
        <ConfidenceBar value={prediction?.confidence ?? 0} />
        <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
          Cosine similarity, not a probability.{" "}
          {thresholds
            ? `Accepted when similarity ≥ ${thresholds.sim.toFixed(2)} and margin ≥ ${thresholds.margin.toFixed(2)}.`
            : "Acceptance thresholds load from the backend."}
        </p>
      </div>

      <dl className="mt-4 grid grid-cols-3 gap-2 text-center">
        <div className="rounded-lg bg-white/5 px-2 py-2">
          <dt className="text-[10px] uppercase tracking-wide text-slate-500">Latency</dt>
          <dd className="mt-0.5 font-mono text-sm text-slate-200">
            {latency === null ? "—" : `${Math.round(latency)} ms`}
          </dd>
        </div>
        <div className="rounded-lg bg-white/5 px-2 py-2">
          <dt className="text-[10px] uppercase tracking-wide text-slate-500">Margin</dt>
          <dd className="mt-0.5 font-mono text-sm text-slate-200">
            {prediction ? prediction.margin.toFixed(2) : "—"}
          </dd>
        </div>
        <div className="rounded-lg bg-white/5 px-2 py-2">
          <dt className="text-[10px] uppercase tracking-wide text-slate-500">Window</dt>
          <dd className="mt-0.5 font-mono text-sm text-slate-200">
            {prediction ? `${prediction.window_frames}f` : "—"}
          </dd>
        </div>
      </dl>

      {prediction && prediction.top_k.length > 1 && (
        <div className="mt-4">
          <p className="mb-2 text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Closest matches (similarity)
          </p>
          <ul className="space-y-1.5">
            {prediction.top_k.slice(0, 5).map((c) => (
              <li key={`${c.index}-${c.class_key}`} className="flex items-center justify-between gap-2 text-sm">
                <span className="truncate text-slate-300">
                  {c.sw} <span className="text-slate-500">· {c.en}</span>
                </span>
                <span className="shrink-0 font-mono text-xs text-slate-400">
                  {Math.round(c.confidence * 100)}%
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="mt-auto pt-4">
        {status === "offline" && (
          <Callout icon={<WifiOff className="h-4 w-4" />} tone="rose">
            Recognition backend is not reachable. Start it with <code>make serve</code>.
          </Callout>
        )}
        {status === "unknown" && (
          <div className="space-y-2">
            <Callout icon={<AlertTriangle className="h-4 w-4" />} tone="amber">
              Sign not recognized. It may be outside the supported dictionary, or your hand
              shape did not match closely enough. Use Enroll from the upload panel to add your
              own recording.
            </Callout>
            {prediction?.top_k?.[0] && (
              <p className="px-1 text-[11px] text-slate-400">
                Closest: <span className="text-slate-200">{prediction.top_k[0].sw}</span>{" "}
                ({Math.round(prediction.top_k[0].confidence * 100)}% similarity) — below the{" "}
                {thresholds ? thresholds.sim.toFixed(2) : "0.90"} acceptance threshold.
              </p>
            )}
          </div>
        )}
        {status === "no_hand" && (
          <Callout icon={<Info className="h-4 w-4" />} tone="slate">
            No hands detected. Move into frame with good lighting.
          </Callout>
        )}
        {status === "known" && (
          <Callout icon={<Sparkles className="h-4 w-4" />} tone="emerald">
            Recognized from {classes} supported signs.
          </Callout>
        )}
      </div>
    </section>
  );
}

function Callout({
  icon,
  tone,
  children,
}: {
  icon: ReactNode;
  tone: "rose" | "amber" | "slate" | "emerald";
  children: ReactNode;
}) {
  const tones = {
    rose: "border-rose-500/25 bg-rose-500/10 text-rose-200",
    amber: "border-amber-500/25 bg-amber-500/10 text-amber-200",
    slate: "border-white/10 bg-white/5 text-slate-300",
    emerald: "border-emerald-500/25 bg-emerald-500/10 text-emerald-200",
  } as const;
  return (
    <div className={clsx("flex items-start gap-2 rounded-lg border px-3 py-2 text-xs leading-relaxed", tones[tone])}>
      <span className="mt-0.5 shrink-0">{icon}</span>
      <span>{children}</span>
    </div>
  );
}
