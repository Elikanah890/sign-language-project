import type {
  EnrollmentItem,
  EnrollResult,
  FrameLandmarks,
  Health,
  Recognition,
  SignClass,
} from "./types";

export const BACKEND_URL = (
  import.meta.env.VITE_BACKEND_URL ||
  `http://${window.location.hostname}:8000`
).replace(/\/$/, "");

async function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await promise;
  } finally {
    clearTimeout(timer);
  }
}

export async function checkHealth(): Promise<Health> {
  const res = await withTimeout(fetch(`${BACKEND_URL}/health`), 2500);
  if (!res.ok) throw new Error(`health ${res.status}`);
  return (await res.json()) as Health;
}

export async function recognize(
  frames: FrameLandmarks[],
  sessionId: string,
): Promise<Recognition> {
  const res = await withTimeout(
    fetch(`${BACKEND_URL}/recognize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames, session_id: sessionId }),
    }),
    8000,
  );
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`recognize ${res.status}: ${detail.slice(0, 120)}`);
  }
  return (await res.json()) as Recognition;
}

export async function fetchClasses(): Promise<SignClass[]> {
  const res = await withTimeout(fetch(`${BACKEND_URL}/classes`), 3000);
  if (!res.ok) throw new Error(`classes ${res.status}`);
  const body = (await res.json()) as { classes: SignClass[] };
  return body.classes;
}

export async function listEnrollments(): Promise<EnrollmentItem[]> {
  const res = await withTimeout(fetch(`${BACKEND_URL}/enrollments`), 3000);
  if (!res.ok) throw new Error(`enrollments ${res.status}`);
  const body = (await res.json()) as { items: EnrollmentItem[] };
  return body.items;
}

export async function deleteEnrollment(classKey: string): Promise<void> {
  const res = await withTimeout(
    fetch(`${BACKEND_URL}/enrollments/${encodeURIComponent(classKey)}`, { method: "DELETE" }),
    4000,
  );
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`delete ${res.status}: ${detail.slice(0, 120)}`);
  }
}

export async function recognizeUpload(file: File, sessionId?: string): Promise<Recognition> {
  const fd = new FormData();
  fd.append("file", file);
  const q = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const res = await withTimeout(
    fetch(`${BACKEND_URL}/recognize/upload${q}`, { method: "POST", body: fd }),
    60000,
  );
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`upload recognize ${res.status}: ${detail.slice(0, 160)}`);
  }
  return (await res.json()) as Recognition;
}

export async function enrollUpload(file: File, sw: string, en: string): Promise<EnrollResult> {
  const fd = new FormData();
  fd.append("file", file);
  const q = `?sw=${encodeURIComponent(sw)}&en=${encodeURIComponent(en)}`;
  const res = await withTimeout(
    fetch(`${BACKEND_URL}/enroll/upload${q}`, { method: "POST", body: fd }),
    60000,
  );
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`upload enroll ${res.status}: ${detail.slice(0, 160)}`);
  }
  return (await res.json()) as EnrollResult;
}

export async function enrollSign(
  frames: FrameLandmarks[],
  sw: string,
  en: string,
): Promise<EnrollResult> {
  const res = await withTimeout(
    fetch(`${BACKEND_URL}/enroll`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames, sw, en }),
    }),
    12000,
  );
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`enroll ${res.status}: ${detail.slice(0, 160)}`);
  }
  return (await res.json()) as EnrollResult;
}
