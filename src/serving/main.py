"""FastAPI backend: accepts browser landmarks, returns a TSL prediction.

Privacy: raw video never leaves the browser. Only MediaPipe landmarks are POSTed.
Parity: normalization is the same Python code used during feature extraction.
"""
from __future__ import annotations

import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.config import load_config
from src.custom_enrollments import CustomEnrollmentStore
from src.direct_match import DirectMatcher
from src.features.full_normalize import FULL_FEATURE_DIM
from src.inference import OnnxSignRecognizer, frames_to_sequence
from src.features.full_normalize import LEFT_PRESENT, RIGHT_PRESENT
from src.serving.schemas import (
    Candidate,
    EnrollRequest,
    EnrollResponse,
    HealthResponse,
    RecognizeRequest,
    RecognizeResponse,
)

START = time.time()
STATE: dict = {"recognizer": None, "error": None, "last": {}, "direct": None, "enroll": None, "holistic": None}

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))


def _get_holistic():
    if STATE["holistic"] is None:
        import mediapipe as mp

        STATE["holistic"] = mp.solutions.holistic.Holistic(
            min_detection_confidence=0.3, min_tracking_confidence=0.3, refine_face_landmarks=True
        )
    return STATE["holistic"]


async def _extract_upload(file: UploadFile) -> "object":
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp = Path(tempfile.mkstemp(suffix=suffix)[1])
    try:
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="video too large")
        tmp.write_bytes(data)
        from src.features.full_extract import extract_video

        holistic = _get_holistic()
        arr, _meta = extract_video(tmp, holistic, 10)
        return arr.astype("float32")
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _predict_features_core(features):
    """Custom enrollments first, then direct dictionary match (full vocab),
    otherwise the ONNX model. Shared by /recognize and /recognize/upload."""
    custom = STATE["enroll"].match(features) if STATE["enroll"] is not None else None
    if custom is not None and custom["confidence"] > CUSTOM_ACCEPT:
        return {
            "prediction": {"index": 0, "class_key": custom["class_key"], "label_id": custom["class_key"],
                          "sw": custom["sw"], "en": custom["en"]},
            "confidence": custom["confidence"],
            "margin": custom["confidence"] - 0.5,
            "entropy": 0.0,
            "status": "known",
            "top_k": [{"index": 0, "class_key": custom["class_key"], "label_id": custom["class_key"],
                       "sw": custom["sw"], "en": custom["en"], "confidence": custom["confidence"]}],
        }
    if STATE["direct"] is not None:
        direct = STATE["direct"].match(features, top_k=5)
        best = direct["similarity"]
        return {
            "prediction": direct["prediction"],
            "confidence": best,
            "margin": direct["margin"],
            "entropy": 0.0,
            "status": "known" if best >= DIRECT_ACCEPT else "unknown",
            "top_k": [{"index": c["index"], "class_key": c["class_key"], "label_id": c["label_id"],
                       "sw": c["sw"], "en": c["en"], "confidence": c["confidence"]}
                      for c in direct["candidates"]],
        }
    rec = STATE["recognizer"]
    return rec.predict_features(features)

DIRECT_ACCEPT = float(os.getenv("DIRECT_ACCEPT", "0.50"))
CUSTOM_ACCEPT = float(os.getenv("CUSTOM_ACCEPT", "0.90"))
ENROLL_DIR = os.getenv("TSL_ENROLL_DIR", "artifacts/custom_enrollments")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    models_dir = cfg.path("paths.models_dir")
    try:
        STATE["recognizer"] = OnnxSignRecognizer(models_dir)
        STATE["error"] = None
        print(f"[serving] loaded model: {STATE['recognizer'].meta.get('n_classes')} classes")
    except Exception as exc:  # noqa: BLE001
        STATE["recognizer"] = None
        STATE["error"] = str(exc)
        print(f"[serving] model not loaded: {exc}")
    try:
        models_dir = cfg.path("paths.models_full")
        if STATE["recognizer"] is not None and STATE["recognizer"].feature_dim == FULL_FEATURE_DIM:
            STATE["direct"] = DirectMatcher(models_dir)
            print(f"[serving] direct matcher loaded: {len(STATE['direct'].meta)} clips")
    except Exception as exc:  # noqa: BLE001
        STATE["direct"] = None
        STATE["error"] = f"direct matcher: {exc}"
        print(f"[serving] direct matcher not loaded: {exc}")
    try:
        STATE["enroll"] = CustomEnrollmentStore(ENROLL_DIR)
        print(f"[serving] enrollments loaded: {len(STATE['enroll'].list())}")
    except Exception as exc:  # noqa: BLE001
        STATE["enroll"] = None
        print(f"[serving] enrollment store not loaded: {exc}")
    yield


app = FastAPI(title="TSL Recognition API", version="1.0.0", lifespan=lifespan)

_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def _recognizer():
    rec = STATE["recognizer"]
    if rec is None:
        raise HTTPException(status_code=503, detail=f"model not loaded: {STATE['error']}")
    return rec


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    rec = STATE["recognizer"]
    return HealthResponse(
        status="ok" if rec is not None else "degraded",
        model_loaded=rec is not None,
        version=None if rec is None else rec.version,
        classes=0 if rec is None else (len(rec.class_meta) if rec.mode == "retrieval" else len(rec.labels)) + (0 if STATE["enroll"] is None else len(STATE["enroll"].list())),
        full_vocab=True if rec is not None and rec.feature_dim == FULL_FEATURE_DIM else False,
        direct_match=STATE["direct"] is not None,
        enrollments=0 if STATE["enroll"] is None else len(STATE["enroll"].list()),
        seq_len=0 if rec is None else rec.seq_len,
        feature_dim=0 if rec is None else rec.feature_dim,
        sim_threshold=None if rec is None or rec.mode != "retrieval" else rec.sim_threshold,
        margin_threshold=None if rec is None or rec.mode != "retrieval" else getattr(rec, "margin_threshold", None),
        uptime_s=round(time.time() - START, 2),
        error=STATE["error"],
    )


@app.get("/classes")
def classes():
    rec = _recognizer()
    if rec.mode == "retrieval":
        items = sorted(rec.class_meta.values(), key=lambda c: c["sw"].lower())
        return {"n_classes": len(items), "classes": items}
    return {"n_classes": len(rec.labels), "classes": rec.labels}


@app.post("/recognize/upload", response_model=RecognizeResponse)
async def recognize_upload(file: UploadFile):
    rec = _recognizer()
    if rec.feature_dim != FULL_FEATURE_DIM:
        raise HTTPException(status_code=409, detail="upload recognition requires full-vocabulary mode")
    t0 = time.perf_counter()
    try:
        features = await _extract_upload(file)
        result = _predict_features_core(features)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"inference failed: {exc}") from exc
    elapsed = (time.perf_counter() - t0) * 1000.0
    return _respond(result, elapsed, False, int(len(features)))


@app.post("/enroll/upload")
async def enroll_upload(file: UploadFile, sw: str, en: str = ""):
    rec = _recognizer()
    if STATE["enroll"] is None:
        raise HTTPException(status_code=503, detail="enrollment store not available")
    if rec.feature_dim != FULL_FEATURE_DIM:
        raise HTTPException(status_code=409, detail="upload enrollment requires full-vocabulary mode")
    sw = sw.strip()
    if not sw:
        raise HTTPException(status_code=422, detail="label is required")
    try:
        features = await _extract_upload(file)
        item = STATE["enroll"].enroll(features, sw, en)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"enrollment failed: {exc}") from exc
    base = len(rec.class_meta) if rec.mode == "retrieval" else len(rec.labels)
    n_custom = len(STATE["enroll"].list())
    return EnrollResponse(
        status="enrolled",
        class_key=item["class_key"],
        sw=item["sw"],
        en=item["en"],
        n_gallery=int((len(rec.gallery) if rec.gallery is not None else base) + n_custom),
        n_classes=int(base + n_custom),
    )


@app.post("/enroll", response_model=EnrollResponse)
def enroll(req: EnrollRequest) -> EnrollResponse:
    if len(req.frames) < 4:
        raise HTTPException(status_code=422, detail="need at least 4 frames")
    rec = _recognizer()
    if STATE["enroll"] is None:
        raise HTTPException(status_code=503, detail="enrollment store not available")
    try:
        features = frames_to_sequence([f.model_dump() for f in req.frames], rec.feature_dim)
        item = STATE["enroll"].enroll(features, req.sw, req.en, req.class_key)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"enrollment failed: {exc}") from exc
    base = len(rec.class_meta) if rec.mode == "retrieval" else len(rec.labels)
    n_custom = len(STATE["enroll"].list())
    return EnrollResponse(
        status="enrolled",
        class_key=item["class_key"],
        sw=item["sw"],
        en=item["en"],
        n_gallery=int((len(rec.gallery) if rec.gallery is not None else base) + n_custom),
        n_classes=int(base + n_custom),
    )


@app.get("/enrollments")
def list_enrollments():
    if STATE["enroll"] is None:
        raise HTTPException(status_code=503, detail="enrollment store not available")
    return {"items": STATE["enroll"].list()}


@app.delete("/enrollments/{class_key}")
def delete_enrollment(class_key: str):
    if STATE["enroll"] is None:
        raise HTTPException(status_code=503, detail="enrollment store not available")
    if not STATE["enroll"].delete(class_key):
        raise HTTPException(status_code=404, detail="enrollment not found")
    return {"status": "deleted", "class_key": class_key}


@app.get("/")
def root():
    return {
        "service": "TSL Recognition API",
        "endpoints": ["/health", "/classes", "/recognize", "/docs"],
        "privacy": "Send landmarks only; never send video frames.",
    }


@app.post("/recognize", response_model=RecognizeResponse)
def recognize(req: RecognizeRequest) -> RecognizeResponse:
    if len(req.frames) < 4:
        raise HTTPException(status_code=422, detail="need at least 4 frames")
    rec = _recognizer()

    t0 = time.perf_counter()
    try:
        features = frames_to_sequence([f.model_dump() for f in req.frames], rec.feature_dim)
        result = _predict_features_core(features)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"inference failed: {exc}") from exc
    elapsed = (time.perf_counter() - t0) * 1000.0

    debounced = False
    if req.session_id:
        now = time.time()
        cooldown = float(os.getenv("PREDICTION_COOLDOWN_S", "1.2"))
        prev = STATE["last"].get(req.session_id)
        if prev and prev["class_key"] == result["prediction"]["class_key"] and (now - prev["t"]) < cooldown:
            debounced = True
        STATE["last"][req.session_id] = {
            "t": now,
            "class_key": result["prediction"]["class_key"],
        }

    return _respond(result, elapsed, debounced, len(req.frames))


def _respond(result, elapsed: float, debounced: bool, window_frames: int) -> RecognizeResponse:
    top_k = [
        Candidate(
            index=int(c["index"]),
            class_key=c["class_key"],
            label_id=c["label_id"],
            sw=c["sw"],
            en=c["en"],
            confidence=float(c["confidence"]),
        )
        for c in result["top_k"]
    ]

    if result["status"] != "known":
        return RecognizeResponse(
            status="unknown",
            sw=None,
            en=None,
            class_key=None,
            confidence=float(result["confidence"]),
            margin=float(result["margin"]),
            entropy=float(result["entropy"]),
            debounced=debounced,
            processing_ms=round(elapsed, 2),
            window_frames=window_frames,
            top_k=top_k,
        )

    pred = result["prediction"]
    return RecognizeResponse(
        status="known",
        sw=pred["sw"],
        en=pred["en"],
        class_key=pred["class_key"],
        confidence=float(result["confidence"]),
        margin=float(result["margin"]),
        entropy=float(result["entropy"]),
        debounced=debounced,
        processing_ms=round(elapsed, 2),
        window_frames=window_frames,
        top_k=top_k,
    )
