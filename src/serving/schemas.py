"""Pydantic API contracts for the landmark-only recognition service."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Landmark(BaseModel):
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


class FrameLandmarks(BaseModel):
    pose: list[Landmark] | None = None
    face: list[Landmark] | None = None
    left_hand: list[Landmark] | None = None
    right_hand: list[Landmark] | None = None
    left_conf: float = 1.0
    right_conf: float = 1.0


class RecognizeRequest(BaseModel):
    frames: list[FrameLandmarks] = Field(..., min_length=1, max_length=300)
    session_id: str | None = None


class Candidate(BaseModel):
    index: int
    class_key: str
    label_id: str
    sw: str
    en: str
    confidence: float


class RecognizeResponse(BaseModel):
    status: str
    sw: str | None = None
    en: str | None = None
    class_key: str | None = None
    confidence: float
    margin: float
    entropy: float
    debounced: bool = False
    processing_ms: float
    window_frames: int
    top_k: list[Candidate] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str | None = None
    classes: int = 0
    full_vocab: bool = False
    direct_match: bool = False
    enrollments: int = 0
    seq_len: int = 0
    feature_dim: int = 0
    sim_threshold: float | None = None
    margin_threshold: float | None = None
    uptime_s: float = 0.0
    error: str | None = None


class EnrollRequest(BaseModel):
    frames: list[FrameLandmarks] = Field(..., min_length=4, max_length=300)
    sw: str = Field(..., min_length=1, max_length=80)
    en: str = Field(default="", max_length=160)
    class_key: str | None = None


class EnrollResponse(BaseModel):
    status: str
    class_key: str
    sw: str
    en: str
    n_gallery: int
    n_classes: int
