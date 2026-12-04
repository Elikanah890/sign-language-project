import clsx from "clsx";
import { Loader2 } from "lucide-react";
import type { RecognitionStatus } from "../types";
import { statusCopy } from "../lib/format";

const TONES: Record<string, string> = {
  known: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  ready: "bg-emerald-500/10 text-emerald-300 border-emerald-500/25",
  unknown: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  no_hand: "bg-slate-500/15 text-slate-300 border-slate-500/30",
  processing: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  loading: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  offline: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  error: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  idle: "bg-slate-500/10 text-slate-400 border-slate-500/25",
};

export function StatusBadge({ status, compact = false }: { status: RecognitionStatus; compact?: boolean }) {
  const busy = status === "loading" || status === "processing";
  return (
    <span
      role="status"
      aria-live="polite"
      className={clsx(
        "inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium",
        TONES[status] ?? TONES.idle,
        compact && "px-2.5 py-0.5",
      )}
    >
      {busy ? (
        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
      ) : (
        <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />
      )}
      {statusCopy(status)}
    </span>
  );
}
