import type { ReactNode } from "react";
import { Eye, EyeOff, Hand, Info, ShieldCheck, WifiOff } from "lucide-react";
import { CameraPanel } from "./components/CameraPanel";
import { Toast } from "./components/Toast";
import { HistoryPanel } from "./components/HistoryPanel";
import { ManageEnrollments } from "./components/ManageEnrollments";
import { RecognitionPanel } from "./components/RecognitionPanel";
import { UploadPanel } from "./components/UploadPanel";
import { VocabularyPanel } from "./components/VocabularyPanel";
import { useSignRecognition } from "./hooks/useSignRecognition";

export default function App() {
  const r = useSignRecognition();

  return (
    <div className="min-h-screen text-slate-100">
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(75%_55%_at_50%_-10%,rgba(20,184,166,0.12),transparent_70%)]" />
      <div className="relative mx-auto max-w-7xl px-4 pb-14 pt-6 sm:px-6 lg:px-8">
        <header className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-teal-400 to-cyan-500 shadow-lg shadow-teal-500/25 ring-1 ring-teal-300/40">
              <Hand className="h-6 w-6 text-slate-950" strokeWidth={2.25} aria-hidden="true" />
            </div>
            <div>
              <h1 className="text-xl font-extrabold tracking-tight text-white">TSL Vision</h1>
              <p className="text-xs text-slate-400">Tanzanian Sign Language → text, on your device</p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={
                r.fullVocab
                  ? "inline-flex items-center gap-1.5 rounded-full border border-sky-400/40 bg-sky-500/15 px-3 py-1 text-xs font-semibold text-sky-300 shadow-[0_0_18px_-6px_rgba(56,189,248,0.6)]"
                  : "inline-flex items-center gap-1.5 rounded-full border border-emerald-400/40 bg-emerald-500/15 px-3 py-1 text-xs font-semibold text-emerald-300 shadow-[0_0_18px_-6px_rgba(52,211,153,0.6)]"
              }
            >
              {r.fullVocab ? "🔵 Full Dictionary Mode (Upload Only)" : "🟢 Live Demo Mode (50 words)"}
            </span>
            <button
              type="button"
              onClick={r.toggleSkeleton}
              aria-pressed={r.showSkeleton}
              className={
                r.showSkeleton
                  ? "inline-flex items-center gap-1.5 rounded-full border border-teal-400/40 bg-teal-500/15 px-3 py-1 text-xs font-medium text-teal-300 transition hover:bg-teal-500/25"
                  : "inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900/60 px-3 py-1 text-xs font-medium text-slate-300 transition hover:bg-slate-800"
              }
            >
              {r.showSkeleton ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              Show skeleton
            </button>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-500/25 bg-teal-500/10 px-3 py-1 text-xs font-medium text-teal-200/90">
              <ShieldCheck className="h-3.5 w-3.5 text-teal-400" aria-hidden="true" />
              {r.fullVocab ? "Analyzed on-device" : "Landmarks only"}
            </span>
            <span
              className={
                r.backendOnline
                  ? "inline-flex items-center gap-1.5 rounded-full border border-teal-500/25 bg-teal-500/10 px-3 py-1 text-xs font-medium text-teal-300"
                  : "inline-flex items-center gap-1.5 rounded-full border border-rose-500/30 bg-rose-500/10 px-3 py-1 text-xs font-medium text-rose-300"
              }
            >
              {r.backendOnline ? (
                <>
                  <span className="h-2 w-2 rounded-full bg-teal-400 animate-pulseSoft" aria-hidden="true" />
                  {`${r.classes.toLocaleString()}-word dictionary ready`}
                </>
              ) : (
                <>
                  <WifiOff className="h-3.5 w-3.5" />
                  Backend offline
                </>
              )}
            </span>
          </div>
        </header>

        <div className="mt-4 flex items-start gap-2 rounded-xl border border-amber-500/25 bg-amber-500/10 px-4 py-3 text-xs leading-relaxed text-amber-200">
          <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <p>
            {r.fullVocab ? (
              <>
                <strong className="font-semibold">Full dictionary ({r.classes.toLocaleString()} signs).</strong>{" "}
                Live camera is disabled for this dictionary size; uploads are analyzed by the
                local recognizer on this machine.{" "}
                <a href="#upload" className="font-medium underline decoration-amber-300/50 underline-offset-2 hover:text-amber-100">
                  Upload a video
                </a>{" "}
                to recognize it, or{" "}
                <a href="#upload" className="font-medium underline decoration-amber-300/50 underline-offset-2 hover:text-amber-100">
                  enroll your own sign
                </a>
                — your version is checked first on every upload.
              </>
            ) : (
              <>
                <strong className="font-semibold">Live demo dictionary ({r.classes ? r.classes.toLocaleString() : "50"} words).</strong>{" "}
                Signs outside the demo return “Unknown”. Because most signs have one reference
                recording, if the live camera does not recognize you, record a clip and{" "}
                <a href="#upload" className="font-medium underline decoration-amber-300/50 underline-offset-2 hover:text-amber-100">
                  click Enroll this sign
                </a>
                .
              </>
            )}
          </p>
        </div>

        <main className="mt-6 grid gap-5 lg:grid-cols-[1.55fr_1fr]">
          <CameraPanel
            videoRef={r.videoRef}
            canvasRef={r.canvasRef}
            active={r.active}
            status={r.status}
            error={r.error}
            onStart={r.start}
            onStop={r.stop}
            fullVocab={r.fullVocab}
            onQuickUpload={(file) => void r.analyzeVideo(file, "recognize")}
            isAnalyzing={r.isAnalyzing}
          />
          <RecognitionPanel
            prediction={r.prediction}
            status={r.status}
            latency={r.latency}
            classes={r.classes}
            thresholds={r.thresholds}
          />
          <div className="lg:col-span-2">
            <HistoryPanel items={r.history} onClear={r.clearHistory} fullVocab={r.fullVocab} />
          </div>
          <UploadPanel
            disabled={r.active}
            isAnalyzing={r.isAnalyzing}
            analysisError={r.analysisError}
            onAnalyze={r.analyzeVideo}
          />
          <VocabularyPanel items={r.vocabulary} />
          <div className="lg:col-span-2">
            <ManageEnrollments items={r.enrollments} onRemove={r.removeEnrollment} />
          </div>
        </main>

        <section className="mt-5 grid gap-4 md:grid-cols-3">
          <InfoCard title="How to use" icon={<Info className="h-4 w-4" />}>
            Enable the camera, keep both hands visible, and hold a supported sign for 1–2 seconds.
            The window runs continuously; results debounce to avoid repeats.
          </InfoCard>
          <InfoCard title="Privacy by design" icon={<ShieldCheck className="h-4 w-4" />}>
            MediaPipe runs in the browser for the live camera — only landmarks are posted. In
            full-dictionary mode, uploads are decoded by the local recognizer on this machine; in
            50-word mode, only landmarks leave the browser. Nothing leaves the device.
          </InfoCard>
          <InfoCard title="Honest limits" icon={<Info className="h-4 w-4" />}>
            This build recognizes the vocabulary it was trained on, mostly from one recorded signer.
            It will reject unfamiliar movement as “Unknown sign”; new signers still need new data.
          </InfoCard>
        </section>

        {r.toast && <Toast toast={r.toast} onDismiss={r.dismissToast} />}

        <footer className="mt-8 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-4 text-xs text-slate-500">
          <span>Academic / engineering prototype — not a certified accessibility device.</span>
          <span className="font-mono text-teal-500/80">
            {r.latency === null ? "no inference yet" : `${Math.round(r.latency)} ms backend`}
          </span>
        </footer>
      </div>
    </div>
  );
}

function InfoCard({
  title,
  icon,
  children,
}: {
  title: string;
  icon: ReactNode;
  children: ReactNode;
}) {
  return (
    <article className="card p-4">
      <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-200">
        <span className="text-emerald-400">{icon}</span>
        {title}
      </h3>
      <p className="mt-2 text-xs leading-relaxed text-slate-400">{children}</p>
    </article>
  );
}
