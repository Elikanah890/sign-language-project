export type RecognitionStatus =
  | "idle"
  | "loading"
  | "ready"
  | "no_hand"
  | "processing"
  | "known"
  | "unknown"
  | "offline"
  | "error";

export interface Landmark {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface FrameLandmarks {
  pose: Landmark[] | null;
  face: Landmark[] | null;
  left_hand: Landmark[] | null;
  right_hand: Landmark[] | null;
  left_conf: number;
  right_conf: number;
}

export interface Candidate {
  index: number;
  class_key: string;
  label_id: string;
  sw: string;
  en: string;
  confidence: number;
}

export interface Recognition {
  status: "known" | "unknown";
  sw: string | null;
  en: string | null;
  class_key: string | null;
  confidence: number;
  margin: number;
  entropy: number;
  debounced: boolean;
  processing_ms: number;
  window_frames: number;
  top_k: Candidate[];
}

export interface HistoryItem {
  id: string;
  sw: string;
  en: string;
  confidence: number;
  at: number;
}

export interface Health {
  status: string;
  model_loaded: boolean;
  version: string | null;
  classes: number;
  seq_len: number;
  feature_dim: number;
  sim_threshold: number | null;
  margin_threshold: number | null;
  uptime_s: number;
  error: string | null;
  full_vocab?: boolean;
  direct_match?: boolean;
  enrollments?: number;
}

export interface EnrollmentItem {
  class_key: string;
  sw: string;
  en: string;
  feature_dim: number;
  n_frames: number;
  created_at: number;
}

export interface SignClass {
  index: number;
  class_key: string;
  label_id: string;
  sw: string;
  en: string;
}

export interface EnrollResult {
  status: string;
  class_key: string;
  sw: string;
  en: string;
  n_gallery: number;
  n_classes: number;
}
