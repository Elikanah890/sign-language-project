import { useState } from "react";
import { Hand, Loader2, Trash2, UsersRound } from "lucide-react";
import type { EnrollmentItem } from "../types";

interface Props {
  items: EnrollmentItem[];
  onRemove: (classKey: string) => Promise<void>;
}

export function ManageEnrollments({ items, onRemove }: Props) {
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const remove = async (key: string) => {
    setPending(key);
    setError(null);
    try {
      await onRemove(key);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete enrollment");
    } finally {
      setPending(null);
    }
  };

  return (
    <section className="card p-5" aria-label="Manage enrollments">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-teal-500/25 bg-teal-500/10">
            <UsersRound className="h-4 w-4 text-teal-300" aria-hidden="true" />
          </span>
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
              Your enrolled signs
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Checked before the dictionary on every upload. Stored on this device only.
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-500/30 bg-teal-500/10 px-2.5 py-1 text-[11px] font-semibold text-teal-300">
          <span className="h-1.5 w-1.5 rounded-full bg-teal-400" aria-hidden="true" />
          {items.length} enrolled
        </span>
      </div>

      {error && <p className="mt-3 text-xs text-rose-300">{error}</p>}

      {items.length === 0 ? (
        <div className="mt-4 rounded-2xl border border-dashed border-slate-800 bg-slate-950/40 px-4 py-6 text-center">
          <p className="text-sm font-medium text-slate-300">Nothing enrolled yet.</p>
          <p className="mx-auto mt-1 max-w-md text-xs leading-relaxed text-slate-500">
            Upload a clip of a sign, enter a label, and click{" "}
            <span className="font-semibold text-teal-300">Enroll this sign</span> — it is
            remembered across restarts.
          </p>
        </div>
      ) : (
        <ul className="mt-4 grid gap-2 sm:grid-cols-2">
          {items.map((item) => (
            <li
              key={item.class_key}
              className="group flex items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-3.5 pl-4 transition hover:border-teal-500/30"
            >
              <div className="flex min-w-0 items-center gap-3">
                <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-teal-500/25 to-cyan-500/10 ring-1 ring-inset ring-teal-400/20">
                  <Hand className="h-5 w-5 text-teal-300" aria-hidden="true" />
                </span>
                <div className="min-w-0">
                  <p className="truncate text-base font-semibold leading-snug text-slate-100">
                    {item.sw}
                  </p>
                  {item.en && <p className="truncate text-xs text-slate-500">{item.en}</p>}
                  <p className="mt-0.5 text-[10px] font-medium uppercase tracking-wide text-slate-600">
                    {item.n_frames} frames · dim {item.feature_dim}
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => void remove(item.class_key)}
                disabled={pending === item.class_key}
                aria-label={`Delete enrolled sign ${item.sw}`}
                title={`Delete ${item.sw}`}
                className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-transparent text-slate-600 transition-all hover:border-rose-500/30 hover:bg-rose-500/10 hover:text-rose-400 focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-400/60 disabled:opacity-50 sm:text-slate-600"
              >
                {pending === item.class_key ? (
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                ) : (
                  <Trash2 className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
                )}
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
