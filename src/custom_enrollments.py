"""Persistent custom sign enrollments.

Enrollments live in `artifacts/custom_enrollments/` — completely independent
of the ONNX gallery so they survive backend restarts and model swaps
(v1 50-word / v2 full-vocabulary).

Format:
  artifacts/custom_enrollments/<safe-key>_<uuid>.npy   raw normalized landmarks
  artifacts/custom_enrollments/enrollments.json        label metadata

Matching uses cosine similarity between mean-pooled, L2-normalised raw
features (same scale the 0.90 threshold in the /recognize endpoint expects).
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

import numpy as np


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("_") or "enroll"


class CustomEnrollmentStore:
    JSON_NAME = "enrollments.json"

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.items: list[dict] = []
        self._load()

    def _load(self) -> None:
        path = self.root / self.JSON_NAME
        if not path.exists():
            self.items = []
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.items = list(data.get("items", []))
        except Exception:  # noqa: BLE001 - corrupted bookkeeping must not crash serving
            self.items = []

    def _save(self) -> None:
        (self.root / self.JSON_NAME).write_text(
            json.dumps({"version": 1, "items": self.items}, indent=2), encoding="utf-8"
        )

    def list(self) -> list[dict]:
        return [
            {
                "class_key": it["class_key"],
                "sw": it["sw"],
                "en": it.get("en", ""),
                "feature_dim": int(it.get("feature_dim", 0)),
                "n_frames": int(it.get("n_frames", 0)),
                "created_at": it.get("created_at", 0),
            }
            for it in self.items
        ]

    def enroll(self, features: np.ndarray, sw: str, en: str = "", class_key: str | None = None) -> dict:
        sw = sw.strip()
        if not sw:
            raise ValueError("label is required")
        class_key = class_key or f"user|{_safe(sw.lower())}-{uuid.uuid4().hex[:6]}"
        feats = np.asarray(features, dtype=np.float32)
        file_name = f"{_safe(class_key)}_{uuid.uuid4().hex[:8]}.npy"
        np.save(self.root / file_name, feats)
        item = {
            "class_key": class_key,
            "sw": sw,
            "en": en.strip(),
            "feature_dim": int(feats.shape[1]),
            "n_frames": int(feats.shape[0]),
            "file": file_name,
            "created_at": round(time.time(), 3),
        }
        self.items = [it for it in self.items if it.get("class_key") != class_key] + [item]
        self._save()
        return item

    def delete(self, class_key: str) -> bool:
        keep, removed = [], []
        for it in self.items:
            if it.get("class_key") == class_key:
                removed.append(it)
            else:
                keep.append(it)
        self.items = keep
        for it in removed:
            f = self.root / it.get("file", "")
            try:
                if f.is_file() and f.parent == self.root:
                    f.unlink()
            except OSError:
                pass
        if removed:
            self._save()
        return bool(removed)

    def _vector(self, features: np.ndarray) -> np.ndarray:
        return _unit(np.asarray(features, dtype=np.float32).mean(axis=0, keepdims=True))[0]

    def match(self, features: np.ndarray) -> dict | None:
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim != 2 or feats.shape[1] == 0:
            return None
        qv = self._vector(feats)
        dim = feats.shape[1]
        best = None
        for it in self.items:
            if int(it.get("feature_dim", dim)) != dim:
                continue
            path = self.root / it.get("file", "")
            if not path.is_file():
                continue
            try:
                ref = np.load(path)
            except Exception:  # noqa: BLE001
                continue
            if ref.ndim != 2:
                continue
            rv = self._vector(ref)
            sim = float(np.dot(qv, rv))
            cand = {"class_key": it["class_key"], "sw": it["sw"], "en": it.get("en", ""), "confidence": max(0.0, sim)}
            if best is None or cand["confidence"] > best["confidence"]:
                best = cand
        return best
