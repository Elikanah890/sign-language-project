import clsx from "clsx";
import { confidencePercent, confidenceTone } from "../lib/format";

const FILL = {
  high: "bg-gradient-to-r from-teal-400 via-cyan-400 to-sky-500 shadow-[0_0_12px_rgba(45,212,191,0.45)]",
  medium: "bg-gradient-to-r from-amber-400 to-orange-400 shadow-[0_0_10px_rgba(251,191,36,0.35)]",
  low: "bg-gradient-to-r from-rose-500 to-red-400",
};

export function ConfidenceBar({ value, label = "Similarity score" }: { value: number; label?: string }) {
  const pct = Math.max(0, Math.min(1, value));
  const tone = confidenceTone(pct);
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between text-xs">
        <span className="font-medium uppercase tracking-wider text-slate-500">{label}</span>
        <span className="font-mono text-sm font-semibold text-teal-300">{confidencePercent(pct)}</span>
      </div>
      <div
        className="h-2.5 w-full overflow-hidden rounded-full border border-slate-800 bg-slate-950/80"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pct * 100)}
        aria-label={label}
      >
        <div
          className={clsx("h-full rounded-full transition-all duration-500", FILL[tone])}
          style={{ width: `${pct * 100}%` }}
        />
      </div>
    </div>
  );
}
