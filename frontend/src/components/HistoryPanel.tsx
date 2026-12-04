import { useState } from "react";
import { Check, Copy, Hand, Trash2, Ghost } from "lucide-react";
import type { HistoryItem } from "../types";
import { historyText, relativeTime } from "../lib/format";

export function HistoryPanel({
  items,
  onClear,
  fullVocab = false,
}: {
  items: HistoryItem[];
  onClear: () => void;
  fullVocab?: boolean;
}) {
  const [copied, setCopied] = useState(false);
  const latestFirst = [...items].reverse();

  const copy = async () => {
    if (!items.length) return;
    try {
      await navigator.clipboard.writeText(historyText(items));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <section className="card p-5" aria-label="Recognition history">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-teal-500/25 bg-teal-500/10">
            <Hand className="h-4 w-4 text-teal-300" aria-hidden="true" />
          </span>
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">History</h2>
            <p className="mt-0.5 text-xs text-slate-500">Newest recognitions, most recent first.</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={copy}
            disabled={!items.length}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900/60 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-teal-500/40 hover:text-teal-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 disabled:opacity-40"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-teal-300" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "Copied" : "Copy all"}
          </button>
          <button
            type="button"
            onClick={onClear}
            disabled={!items.length}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900/60 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-rose-500/40 hover:text-rose-300 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      {items.length === 0 ? (
        <div className="mt-4 flex flex-col items-center justify-center gap-3 rounded-2xl border border-dashed border-slate-800 bg-slate-950/40 py-10 text-center">
          <Ghost className="h-10 w-10 text-slate-700" strokeWidth={1.5} aria-hidden="true" />
          <div>
            <p className="text-sm font-medium text-slate-300">No signs recognized yet.</p>
            <p className="mt-1 text-xs text-slate-500">
              {fullVocab
                ? "Upload a video or enroll a sign to see it here."
                : "Try signing in front of the camera."}
            </p>
          </div>
        </div>
      ) : (
        <ul className="mt-4 grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
          {latestFirst.map((item) => {
            const pct = Math.round(item.confidence * 100);
            const high = pct >= 85;
            return (
              <li
                key={item.id}
                className="group relative overflow-hidden rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-3.5 pl-4 shadow-sm transition hover:border-teal-500/30"
              >
                <span className="absolute left-0 top-0 h-full w-1 bg-gradient-to-b from-teal-400/70 to-cyan-500/30" aria-hidden="true" />
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <p className="truncate text-base font-semibold leading-snug text-slate-100">
                      {item.sw}
                    </p>
                    <p className="mt-0.5 truncate text-xs text-slate-500">{item.en || "—"}</p>
                  </div>
                  <span
                    className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold ring-1 ring-inset ${
                      high
                        ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30"
                        : "bg-sky-500/15 text-sky-300 ring-sky-500/30"
                    }`}
                  >
                    {pct}%
                  </span>
                </div>
                <p className="mt-2 text-[10px] font-medium uppercase tracking-wider text-slate-600">
                  {relativeTime(item.at)}
                </p>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
