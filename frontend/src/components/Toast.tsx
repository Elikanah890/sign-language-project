import { CheckCircle2, Info, X } from "lucide-react";

export interface ToastData {
  message: string;
  variant: "success" | "info";
}

export function Toast({ toast, onDismiss }: { toast: ToastData; onDismiss: () => void }) {
  const success = toast.variant === "success";
  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed bottom-6 right-4 z-50 flex max-w-sm items-center gap-3 rounded-2xl border border-teal-400/40 bg-gradient-to-br from-teal-600 to-emerald-700 p-4 pr-2 shadow-2xl shadow-teal-950/60 ring-1 ring-teal-300/30 backdrop-blur animate-toastIn sm:bottom-8 sm:right-8"
    >
      <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-white/15">
        {success ? (
          <CheckCircle2 className="h-5 w-5 text-teal-50" aria-hidden="true" />
        ) : (
          <Info className="h-5 w-5 text-teal-50" aria-hidden="true" />
        )}
      </span>
      <p className="min-w-0 text-sm font-semibold leading-snug text-white">{toast.message}</p>
      <button
        type="button"
        onClick={onDismiss}
        aria-label="Dismiss notification"
        className="shrink-0 rounded-lg p-1.5 text-teal-50/80 transition hover:bg-white/15 hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-white/70"
      >
        <X className="h-4 w-4" aria-hidden="true" />
      </button>
    </div>
  );
}
