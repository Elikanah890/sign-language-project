import { useEffect, useMemo, useState } from "react";
import { BookOpen, Search } from "lucide-react";
import type { SignClass } from "../types";

export function VocabularyPanel({ items }: { items: SignClass[] }) {
  const [query, setQuery] = useState("");
  const [visible, setVisible] = useState(200);
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (i) => i.sw.toLowerCase().includes(q) || i.en.toLowerCase().includes(q),
    );
  }, [items, query]);
  useEffect(() => setVisible(200), [query]);
  const shown = filtered.slice(0, visible);

  return (
    <section id="vocabulary" className="card scroll-mt-6 p-5" aria-label="Supported vocabulary">
      <div className="flex items-center justify-between gap-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-400">
          <BookOpen className="h-4 w-4 text-emerald-400" aria-hidden="true" />
          Supported vocabulary
        </h2>
        <span className="rounded-full border border-white/10 bg-white/5 px-2 py-0.5 text-xs text-slate-300">
          {items.length}
        </span>
      </div>
      <div className="mt-3 rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-3 py-2 text-xs leading-relaxed text-emerald-200">
        <strong className="font-semibold">Full dictionary ({items.length.toLocaleString()} signs).</strong>{" "}
        Words outside this list return <span className="font-semibold">Unknown</span>. The corpus is
        one-shot, so enroll your own recording from the upload panel if your hand shape is not
        recognized.
      </div>
      <p className="mt-2 text-xs text-slate-500">
        Search the dictionary. {visible < filtered.length ? "Showing a filtered page." : ""}
      </p>
      <label className="relative mt-3 block">
        <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" aria-hidden="true" />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search Swahili or English…"
          className="w-full rounded-lg border border-white/10 bg-black/30 py-2 pl-9 pr-3 text-sm text-slate-100 placeholder:text-slate-600 focus:border-emerald-400/50 focus:outline-none focus:ring-1 focus:ring-emerald-400/40"
        />
      </label>
      <div className="mt-3 max-h-64 overflow-y-auto pr-1">
        {filtered.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">No matching sign.</p>
        ) : (
          <ul className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
            {shown.map((item) => (
              <li
                key={item.class_key}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5"
              >
                <span className="truncate text-sm text-slate-200">{item.sw}</span>
                <span className="truncate text-[11px] text-slate-500">{item.en || "—"}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
      <div className="mt-3 flex items-center justify-between gap-2 text-[11px] text-slate-500">
        <span>
          Showing {shown.length.toLocaleString()} of {filtered.length.toLocaleString()}
          {filtered.length !== items.length ? ` matches (${items.length.toLocaleString()} total)` : ""}
        </span>
        {visible < filtered.length && (
          <button
            type="button"
            onClick={() => setVisible((v) => v + 200)}
            className="rounded-md border border-white/15 bg-white/5 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:bg-white/10 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-300"
          >
            Load 200 more
          </button>
        )}
      </div>
    </section>
  );
}
