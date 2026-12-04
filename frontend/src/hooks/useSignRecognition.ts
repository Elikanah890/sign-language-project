import { useCallback, useEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import {
  closeLandmarkers,
  ensureLandmarkers,
  getLandmarkers,
  nextMediaPipeTs,
} from "../lib/landmarkers";
import { detectFrame } from "../lib/detect";
import {
  checkHealth,
  deleteEnrollment,
  enrollSign,
  enrollUpload,
  fetchClasses,
  listEnrollments,
  recognize,
  recognizeUpload,
} from "../api";
import { drawSkeletonFrame } from "../lib/skeleton";
import type {
  EnrollmentItem,
  EnrollResult,
  FrameLandmarks,
  HistoryItem,
  Recognition,
  RecognitionStatus,
  SignClass,
} from "../types";

const DETECT_INTERVAL_MS = 100; // ~10 FPS full-body extraction (Pose+Face+Hands)
const MAX_FRAMES = 96;
const MIN_FRAMES = 8;
const UPLOAD_FPS = 10;

interface Options {
  windowSeconds?: number;
  inferIntervalMs?: number;
  cooldownMs?: number;
}

export interface SignRecognitionApi {
  videoRef: RefObject<HTMLVideoElement>;
  canvasRef: RefObject<HTMLCanvasElement>;
  active: boolean;
  status: RecognitionStatus;
  prediction: Recognition | null;
  history: HistoryItem[];
  latency: number | null;
  error: string | null;
  backendOnline: boolean;
  classes: number;
  vocabulary: SignClass[];
  isAnalyzing: boolean;
  analysisError: string | null;
  thresholds: { sim: number; margin: number } | null;
  showSkeleton: boolean;
  fullVocab: boolean;
  toast: { message: string; variant: "success" | "info" } | null;
  dismissToast: () => void;
  enrollments: EnrollmentItem[];
  refreshEnrollments: () => Promise<void>;
  removeEnrollment: (classKey: string) => Promise<void>;
  toggleSkeleton: () => void;
  start: () => Promise<void>;
  stop: () => void;
  clearHistory: () => void;
  refreshClasses: () => Promise<void>;
  analyzeVideo: (
    file: File,
    mode: "recognize" | "enroll",
    sw?: string,
    en?: string,
    preview?: { video: HTMLVideoElement; canvas: HTMLCanvasElement },
  ) => Promise<Recognition | EnrollResult>;
}

function seek(video: HTMLVideoElement, t: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      cleanup();
      reject(new Error("Timed out seeking video"));
    }, 4000);
    const done = () => {
      cleanup();
      resolve();
    };
    const fail = () => {
      cleanup();
      reject(new Error("Could not decode the uploaded video"));
    };
    const cleanup = () => {
      window.clearTimeout(timer);
      video.removeEventListener("seeked", done);
      video.removeEventListener("error", fail);
    };
    video.addEventListener("seeked", done, { once: true });
    video.addEventListener("error", fail, { once: true });
    video.currentTime = t;
  });
}

export function useSignRecognition(options: Options = {}): SignRecognitionApi {
  const { windowSeconds = 3, inferIntervalMs = 400, cooldownMs = 1200 } = options;

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastVideoTimeRef = useRef(-1);
  const lastDetectRef = useRef(0);
  const lastSendRef = useRef(0);
  const inFlightRef = useRef(false);
  const bufferRef = useRef<FrameLandmarks[]>([]);
  const sessionRef = useRef<string>("");
  const lastKnownRef = useRef<{ key: string; at: number } | null>(null);
  const lastHandAtRef = useRef(0);
  const activeRef = useRef(false);

  const [active, setActive] = useState(false);
  const [status, setStatus] = useState<RecognitionStatus>("idle");
  const [prediction, setPrediction] = useState<Recognition | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [latency, setLatency] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [classes, setClasses] = useState(0);
  const [vocabulary, setVocabulary] = useState<SignClass[]>([]);
  const classesLoadedRef = useRef(0);
  const enrollmentsRef = useRef(-1);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [thresholds, setThresholds] = useState<{ sim: number; margin: number } | null>(null);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const showSkeletonRef = useRef(true);
  const [toast, setToast] = useState<{ message: string; variant: "success" | "info" } | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const dismissToast = useCallback(() => {
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = null;
    setToast(null);
  }, []);
  const showToast = useCallback((message: string, variant: "success" | "info" = "success") => {
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    setToast({ message, variant });
    toastTimerRef.current = window.setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, 4500);
  }, []);
  const [fullVocab, setFullVocab] = useState(false);
  const fullVocabRef = useRef(false);
  const [enrollments, setEnrollments] = useState<EnrollmentItem[]>([]);

  const refreshEnrollments = useCallback(async () => {
    try {
      setEnrollments(await listEnrollments());
    } catch {
      // keep previous list when the backend is momentarily unavailable
    }
  }, []);

  const removeEnrollment = useCallback(
    async (classKey: string) => {
      await deleteEnrollment(classKey);
      await refreshEnrollments();
      showToast("Enrollment deleted.", "info");
    },
    [refreshEnrollments, showToast],
  );

  const refreshClasses = useCallback(async () => {
    try {
      const items = await fetchClasses();
      setVocabulary(items);
      setClasses(items.length);
      classesLoadedRef.current = items.length;
    } catch {
      // keep the previous list when the backend is momentarily unavailable
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const h = await checkHealth();
        if (cancelled) return;
        setBackendOnline(h.model_loaded);
        fullVocabRef.current = !!h.full_vocab;
        setFullVocab(!!h.full_vocab);
        if (h.model_loaded) {
          if (h.enrollments != null && h.enrollments !== enrollmentsRef.current) {
            enrollmentsRef.current = h.enrollments;
            void refreshEnrollments();
          }
          if (h.sim_threshold != null) {
            setThresholds({ sim: h.sim_threshold, margin: h.margin_threshold ?? 0.1 });
          }
          if (h.classes !== classesLoadedRef.current) {
            const items = await fetchClasses();
            if (!cancelled) {
              setVocabulary(items);
              setClasses(items.length);
              classesLoadedRef.current = items.length;
            }
          } else if (!cancelled) {
            setClasses(h.classes);
          }
        }
      } catch {
        if (!cancelled) setBackendOnline(false);
      }
    };
    void refreshEnrollments();
    poll();
    const timer = window.setInterval(poll, 6000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  const toggleSkeleton = useCallback(() => {
    setShowSkeleton((value) => {
      const next = !value;
      showSkeletonRef.current = next;
      return next;
    });
  }, []);

  const ensureModels = useCallback(async () => ensureLandmarkers(), []);

  const detect = useCallback(
    (source: HTMLVideoElement | HTMLCanvasElement, width: number, height: number): FrameLandmarks | null =>
      detectFrame(source, width, height, getLandmarkers(), nextMediaPipeTs),
    [],
  );

  const draw = useCallback(
    (frame: FrameLandmarks, canvas: HTMLCanvasElement | null, width: number, height: number) => {
      if (!canvas) return;
      drawSkeletonFrame(canvas, frame, width, height, {
        showSkeleton: showSkeletonRef.current,
      });
    },
    [],
  );

  const pushHistory = useCallback((res: Recognition) => {
    if (res.status !== "known" || !res.sw) return;
    const prev = lastKnownRef.current;
    const withinCooldown = prev && prev.key === res.class_key && Date.now() - prev.at < cooldownMs;
    lastKnownRef.current = { key: res.class_key ?? "", at: Date.now() };
    if (withinCooldown) return;
    setHistory((h) =>
      [
        ...h,
        {
          id: `${Date.now()}-${h.length}`,
          sw: res.sw as string,
          en: res.en ?? "",
          confidence: res.confidence,
          at: Date.now(),
        },
      ].slice(-30),
    );
  }, [cooldownMs]);

  const sendWindow = useCallback(async () => {
    if (inFlightRef.current || !backendOnline) return;
    const frames = bufferRef.current.slice(-MAX_FRAMES);
    if (frames.length < MIN_FRAMES) return;
    const now = performance.now();
    if (now - lastSendRef.current < inferIntervalMs) return;
    lastSendRef.current = now;
    inFlightRef.current = true;
    setStatus((s) => (s === "known" || s === "unknown" ? s : "processing"));
    try {
      const res = await recognize(frames, sessionRef.current);
      setLatency(res.processing_ms);
      setPrediction(res);
      if (res.status === "known") {
        setStatus("known");
        pushHistory(res);
      } else {
        setStatus("unknown");
      }
    } catch {
      setBackendOnline(false);
      setStatus("offline");
    } finally {
      inFlightRef.current = false;
    }
  }, [backendOnline, inferIntervalMs, pushHistory]);

  const tick = useCallback(() => {
    if (!activeRef.current) return;
    rafRef.current = requestAnimationFrame(tick);
    const video = videoRef.current;
    if (!video || video.readyState < 2) return;

    const now = performance.now();
    if (now - lastDetectRef.current < DETECT_INTERVAL_MS) return;
    if (video.currentTime === lastVideoTimeRef.current) return;
    lastVideoTimeRef.current = video.currentTime;
    lastDetectRef.current = now;

    try {
      const frame = detect(video, video.videoWidth, video.videoHeight);
      if (!frame) {
        if (Date.now() - lastHandAtRef.current > 1200) {
          bufferRef.current = [];
          setStatus((s) => (s === "loading" || s === "idle" || s === "offline" ? s : "no_hand"));
        }
        return;
      }
      draw(frame, canvasRef.current, video.videoWidth, video.videoHeight);
      lastHandAtRef.current = Date.now();
      const maxByTime = Math.max(MIN_FRAMES, Math.round((windowSeconds * 1000) / DETECT_INTERVAL_MS));
      bufferRef.current = [...bufferRef.current, frame].slice(-Math.min(MAX_FRAMES, maxByTime));
      void sendWindow();
    } catch {
      // A single frame failure is non-fatal; MediaPipe recovers next frame.
    }
  }, [detect, draw, sendWindow, windowSeconds]);

  const start = useCallback(async () => {
    if (activeRef.current) return;
    if (fullVocabRef.current) {
      setError("Live camera disabled for the 6,962-word dictionary. Please upload a video or enroll a sign.");
      setStatus("idle");
      return;
    }
    setError(null);
    setStatus("loading");
    sessionRef.current = crypto.randomUUID();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      const video = videoRef.current;
      if (!video) throw new Error("video element missing");
      streamRef.current = stream;
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();
      await ensureModels();

      activeRef.current = true;
      setActive(true);
      setStatus("ready");
      lastDetectRef.current = 0;
      lastVideoTimeRef.current = -1;
      lastHandAtRef.current = Date.now();
      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not start camera";
      setError(message);
      setStatus("error");
      activeRef.current = false;
      setActive(false);
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  }, [ensureModels, tick]);

  const stop = useCallback(() => {
    activeRef.current = false;
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    closeLandmarkers();
    bufferRef.current = [];
    setActive(false);
    setStatus("idle");
    setPrediction(null);
  }, []);

  const analyzeVideo = useCallback(
    async (
      file: File,
      mode: "recognize" | "enroll",
      sw = "",
      en = "",
      preview?: { video: HTMLVideoElement; canvas: HTMLCanvasElement },
    ) => {
      if (activeRef.current) throw new Error("Stop the camera before analyzing a file.");
      setIsAnalyzing(true);
      setAnalysisError(null);

      if (fullVocabRef.current) {
        try {
          if (mode === "enroll") {
            if (!sw.trim()) throw new Error("Enter a Swahili label before enrolling.");
            const res = await enrollUpload(file, sw.trim(), en.trim());
            await Promise.all([refreshClasses(), refreshEnrollments()]);
            showToast("✅ Sign enrolled successfully!");
            return res;
          }
          const res = await recognizeUpload(file, `upload-${Date.now()}`);
          setPrediction(res);
          setLatency(res.processing_ms);
          setStatus(res.status === "known" ? "known" : "unknown");
          if (res.status === "known") pushHistory(res);
          return res;
        } catch (err) {
          const message = err instanceof Error ? err.message : "Upload analysis failed";
          setAnalysisError(message);
          throw err;
        } finally {
          setIsAnalyzing(false);
        }
      }
      let createdUrl: string | null = null;
      const video = preview?.video ?? document.createElement("video");
      video.muted = true;
      video.playsInline = true;
      video.preload = "auto";
      if (!preview || !video.src) {
        createdUrl = URL.createObjectURL(file);
        video.src = createdUrl;
      }
      try {
        await ensureModels();
        if (video.readyState < 1) {
          await new Promise<void>((resolve, reject) => {
            const done = () => {
              cleanup();
              resolve();
            };
            const fail = () => {
              cleanup();
              reject(new Error("Unsupported or unreadable video"));
            };
            const cleanup = () => {
              video.removeEventListener("loadedmetadata", done);
              video.removeEventListener("error", fail);
            };
            video.addEventListener("loadedmetadata", done, { once: true });
            video.addEventListener("error", fail, { once: true });
          });
        }
        const duration = video.duration;
        if (!Number.isFinite(duration) || duration <= 0) {
          throw new Error("Could not read the video duration");
        }
        const start = duration > 10 ? Math.max(0, (duration - 8) / 2) : 0;
        const end = duration > 10 ? start + 8 : duration;
        const n = Math.min(64, Math.max(10, Math.round((end - start) * UPLOAD_FPS)));
        const frames: FrameLandmarks[] = [];
        for (let i = 0; i < n; i += 1) {
          const t = start + ((end - start) * i) / Math.max(1, n - 1);
          await seek(video, Math.min(t, Math.max(0, duration - 0.05)));
          const frame = detect(video, video.videoWidth, video.videoHeight);
          if (frame && (frame.pose || frame.face || frame.left_hand || frame.right_hand)) {
            frames.push(frame);
            if (preview) draw(frame, preview.canvas, video.videoWidth, video.videoHeight);
          } else if (preview) {
            const ctx = preview.canvas.getContext("2d");
            ctx?.clearRect(0, 0, preview.canvas.width, preview.canvas.height);
          }
        }
        if (frames.length < 4) {
          throw new Error("Not enough hands/pose detected in this video. Try a brighter, closer clip.");
        }

        if (mode === "enroll") {
          if (!sw.trim()) throw new Error("Enter a Swahili label before enrolling.");
          const res = await enrollSign(frames, sw.trim(), en.trim());
          await Promise.all([refreshClasses(), refreshEnrollments()]);
          showToast("✅ Sign enrolled successfully!");
          return res;
        }

        const res = await recognize(frames, `upload-${Date.now()}`);
        setPrediction(res);
        setLatency(res.processing_ms);
        setStatus(res.status === "known" ? "known" : "unknown");
        if (res.status === "known") pushHistory(res);
        return res;
      } catch (err) {
        const message = err instanceof Error ? err.message : "Analysis failed";
        setAnalysisError(message);
        throw err;
      } finally {
        if (createdUrl) URL.revokeObjectURL(createdUrl);
        setIsAnalyzing(false);
      }
    },
    [detect, draw, ensureModels, pushHistory, refreshClasses, refreshEnrollments],
  );

  useEffect(() => () => stop(), [stop]);

  return {
    videoRef,
    canvasRef,
    active,
    status,
    prediction,
    history,
    latency,
    error,
    backendOnline,
    classes,
    vocabulary,
    isAnalyzing,
    analysisError,
    thresholds,
    showSkeleton,
    fullVocab,
    toast,
    dismissToast,
    enrollments,
    refreshEnrollments,
    removeEnrollment,
    toggleSkeleton,
    start,
    stop,
    clearHistory: () => setHistory([]),
    refreshClasses,
    analyzeVideo,
  };
}
