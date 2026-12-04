"""Direct feature matching for the full-vocabulary TSL dictionary.

The 6,962-class BiGRU embedding collapses (gallery pairwise cosine ~0.997),
so uploads cannot use it. Instead, match the query's normalized hand
landmarks directly against every dataset clip:

* Features: [T, 1674] normalized landmarks (same code path as training).
* Per hand side, cosine between the query's present frames and the
  candidate's same frames (wrist-relative + wrist-body, 65 dims), skipping
  frames where neither side has that hand.
* Overall similarity = mean of the sides present in the query.
* No hands in query anywhere -> fall back to per-frame cosine over the full
  feature vector.

Measured with an identical pipeline: self = 1.0, most cross-sign < 1.0.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.full_normalize import (
    FACE_PRESENT,
    INTER_HAND,
    LEFT_LOCAL,
    LEFT_PRESENT,
    LEFT_WRIST_BODY,
    RIGHT_LOCAL,
    RIGHT_PRESENT,
    RIGHT_WRIST_BODY,
)

_SIDE = {
    "left": (
        np.array(list(range(LEFT_LOCAL.start, LEFT_LOCAL.stop)) + list(range(LEFT_WRIST_BODY.start, LEFT_WRIST_BODY.stop))),
        LEFT_PRESENT,
    ),
    "right": (
        np.array(list(range(RIGHT_LOCAL.start, RIGHT_LOCAL.stop)) + list(range(RIGHT_WRIST_BODY.start, RIGHT_WRIST_BODY.stop))),
        RIGHT_PRESENT,
    ),
}
_FULL = np.arange(1674, dtype=np.int64)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


# Compact index layout for the hands-only artifact (132 dims per frame):
#   [0:63]   left_local    [63:65] left_wrist_body   [65] left_present
#   [66:129] right_local   [129:131] right_wrist_body [131] right_present
HANDS_SEQ_FILE = "full_direct_seq_hands.npy"
FULL_SEQ_FILE = "full_direct_seq.npy"


class DirectMatcher:
    def __init__(self, models_dir: str | Path):
        self.dir = Path(models_dir)
        self.meta = pd.read_csv(self.dir / "full_direct_meta.csv")
        full_path = self.dir / FULL_SEQ_FILE
        hands_path = self.dir / HANDS_SEQ_FILE
        if full_path.exists():
            self.seq = np.load(full_path)  # [N, T, 1674] float16
            self.hands = None
        elif hands_path.exists():
            self.seq = None
            self.hands = np.load(hands_path)  # [N, T, 132] float16
        else:
            raise FileNotFoundError(
                f"need {FULL_SEQ_FILE} or {HANDS_SEQ_FILE} in {self.dir}; "
                "run python -m src.direct_match (or DirectMatcher.build) to create them"
            )
        source = self.seq if self.seq is not None else self.hands
        self.n_frames = source.shape[1]

    @classmethod
    def build(cls, models_dir: str | Path, feats_dir: str | Path, cfg_sim: float | None = None) -> "DirectMatcher":
        """Build the direct-match assets from artifacts/landmarks_full."""
        import faiss  # local import: only needed at build time

        models_dir = Path(models_dir)
        feats_dir = Path(feats_dir)
        idx = pd.read_csv(feats_dir / "features_index.csv")
        idx = idx[idx["status"] == "ok"].drop_duplicates(subset=["sign_key"]).reset_index(drop=True)
        t_max = int(idx["n_frames"].max())
        seq = np.zeros((len(idx), t_max, 1674), dtype=np.float32)
        for i, p in enumerate(idx["feature_path"]):
            a = np.load(feats_dir / p).astype(np.float32)
            t = a.shape[0]
            seq[i, :t] = a
        # FAISS index over mean-pooled unit vectors (spec: raw normalized landmarks).
        pooled = _unit(seq.mean(axis=1)).astype(np.float32)
        index = faiss.IndexFlatIP(1674)
        index.add(pooled)
        faiss.write_index(index, str(models_dir / "full_direct.faiss"))
        seq16 = seq.astype(np.float16)
        # Compact hands-only artifact (~18 MB) — the matching signal, safe for git.
        hand_cols = (
            list(range(LEFT_LOCAL.start, LEFT_LOCAL.stop))
            + list(range(LEFT_WRIST_BODY.start, LEFT_WRIST_BODY.stop))
            + [LEFT_PRESENT]
            + list(range(RIGHT_LOCAL.start, RIGHT_LOCAL.stop))
            + list(range(RIGHT_WRIST_BODY.start, RIGHT_WRIST_BODY.stop))
            + [RIGHT_PRESENT]
        )
        np.save(models_dir / HANDS_SEQ_FILE, seq16[:, :, hand_cols])
        # The 233 MB full sequence exceeds GitHub's 100 MB file limit; keep it
        # only when explicitly requested (local rebuilds / evaluation).
        if os.getenv("TSL_WRITE_FULL_SEQ") == "1":
            np.save(models_dir / FULL_SEQ_FILE, seq16)
        idx[["sign_key", "label_id", "display_sw", "display_en", "filename", "feature_path"]].to_csv(
            models_dir / "full_direct_meta.csv", index=False
        )
        (models_dir / "full_direct_config.json").write_text(
            json.dumps({"n_clips": int(len(idx)), "seq_len": t_max, "dim": 1674, "index": "faiss.IndexFlatIP",
                        "match": "presence-aligned per-hand cosine; see src/direct_match.py"}, indent=2),
            encoding="utf-8",
        )
        return cls(models_dir)

    def _side_scores(self, q: np.ndarray, side: str) -> np.ndarray | None:
        cols, present = _SIDE[side]
        qs = q[:, cols]
        qp = q[:, present]
        if qp.sum() == 0:
            return None
        n = min(q.shape[0], self.n_frames)
        ph = _unit(qs)[:n]                                    # [n, 65]
        qpf = qp[:n] > 0.5                                     # [n]
        if qpf.sum() == 0:
            return None
        if self.hands is not None:
            lo, hi, pres = (0, 65, 65) if side == "left" else (66, 131, 131)
            A = _unit(self.hands.astype(np.float32)[:, :n, lo:hi])
            cpf = self.hands[:, :n, pres] > 0.5
        else:
            A = _unit(self.seq.astype(np.float32)[:, :n][:, :, cols])
            cpf = self.seq[:, :n, present] > 0.5
        cos = (A * ph[None, :, :]).sum(2)                        # [N, n]
        cos = np.where(cpf, cos, 0.0)
        return cos[:, qpf].sum(1) / float(qpf.sum())

    def match(self, features: np.ndarray, top_k: int = 5) -> dict:
        q = np.asarray(features, dtype=np.float32)
        if q.ndim != 2 or q.shape[0] < 4:
            raise ValueError("need at least 4 frames")
        scores: np.ndarray | None = None
        used_hands = 0
        for side in ("left", "right"):
            s = self._side_scores(q, side)
            if s is not None:
                scores = s if scores is None else (scores + s) / 2.0
                used_hands += 1
        if scores is None:
            if self.seq is not None:
                # Fallback: per-frame full-vector cosine.
                n = min(q.shape[0], self.n_frames)
                qd = _unit(q)[:n]
                A = _unit(self.seq.astype(np.float32)[:, :n])
                cos = (A * qd[None, :, :]).sum(2)
                scores = cos.mean(1)
            else:
                # No hands anywhere in the query; with the hands-only index
                # there is no matching signal -> report an all-unknown result.
                scores = np.zeros(len(self.meta), dtype=np.float64)
        order = np.argsort(-scores)[:top_k]
        out = []
        for i in order:
            r = self.meta.iloc[int(i)]
            out.append({
                "index": int(i),
                "class_key": str(r["sign_key"]),
                "label_id": str(r["label_id"]),
                "sw": str(r["display_sw"]),
                "en": "" if pd.isna(r["display_en"]) else str(r["display_en"]),
                "confidence": float(max(0.0, scores[i])),
            })
        best, second = (out[0]["confidence"], out[1]["confidence"] if len(out) > 1 else -1.0)
        return {
            "prediction": {"index": out[0]["index"], "class_key": out[0]["class_key"],
                           "label_id": out[0]["label_id"], "sw": out[0]["sw"], "en": out[0]["en"]},
            "candidates": out,
            "similarity": float(best),
            "margin": float(best - second),
            "used_hands": used_hands,
        }
