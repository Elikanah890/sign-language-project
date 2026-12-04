"""Shared inference utilities: landmark frames -> features -> ONNX -> decision.

Used by the FastAPI backend and by the evaluation scripts, so the decision rule
(config thresholds, margin, entropy) is identical everywhere.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.full_normalize import FULL_FEATURE_DIM, frame_to_features_full
from src.features.normalize import FEATURE_DIM, frame_to_features, resample_sequence


def _to_array(points, min_len: int) -> np.ndarray | None:
    if points is None:
        return None
    if isinstance(points, dict):
        points = points.get("landmarks", points.get("points"))
    arr = []
    for p in points:
        if isinstance(p, dict):
            arr.append([p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0), p.get("visibility", 1.0)])
        else:
            vals = list(p)
            while len(vals) < 4:
                vals.append(1.0)
            arr.append(vals[:4])
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < min_len:
        return None
    return arr


def frames_to_sequence(frames: list[dict[str, Any]], feature_dim: int = FEATURE_DIM) -> np.ndarray:
    """Convert API/browser frames into the exact training feature sequence."""
    feats = []
    last_origin = None
    last_scale = None
    full = feature_dim == FULL_FEATURE_DIM
    for fr in frames:
        pose = _to_array(fr.get("pose"), 25)
        left = _to_array(fr.get("left_hand"), 21)
        right = _to_array(fr.get("right_hand"), 21)
        face = _to_array(fr.get("face"), 468) if full else None
        left_conf = float(fr.get("left_conf", 1.0 if left is not None else 0.0))
        right_conf = float(fr.get("right_conf", 1.0 if right is not None else 0.0))
        if full:
            vec = frame_to_features_full(
                pose,
                None if face is None else face[:, :3],
                None if left is None else left[:, :3],
                None if right is None else right[:, :3],
                left_conf, right_conf,
                fallback_origin=last_origin, fallback_scale=last_scale,
            )
        else:
            vec = frame_to_features(
                pose,
                None if left is None else left[:, :3],
                None if right is None else right[:, :3],
                left_conf, right_conf,
                fallback_origin=last_origin, fallback_scale=last_scale,
            )
        if pose is not None:
            body = pose[[11, 12, 23, 24], :2]
            shoulder = float(np.linalg.norm(body[1] - body[0]))
            mid = ((body[0] + body[1]) / 2.0).astype(np.float32)
            if full:
                hips = pose[[23, 24], :2]
                torso = float(np.linalg.norm(((hips[0] + hips[1]) / 2.0) - mid))
                scale = max(torso, shoulder * 1.3)
            else:
                scale = shoulder
            if scale > 0.08:
                last_origin, last_scale = mid, scale
        feats.append(vec)
    if not feats:
        raise ValueError("empty frame list")
    return np.stack(feats).astype(np.float32)


def decide(probs: np.ndarray, thresholds: dict[str, float]) -> dict[str, Any]:
    order = np.argsort(probs)[::-1]
    top1, top2 = int(order[0]), int(order[1]) if probs.shape[0] > 1 else int(order[0])
    conf = float(probs[top1])
    margin = float(probs[top1] - probs[top2])
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0))))
    ok = (
        conf >= float(thresholds.get("min_confidence", 0.0))
        and margin >= float(thresholds.get("min_margin", 0.0))
        and entropy <= float(thresholds.get("max_entropy", 99.0))
    )
    return {
        "index": top1,
        "confidence": conf,
        "margin": margin,
        "entropy": entropy,
        "accepted": bool(ok),
        "order": order,
    }


class OnnxSignRecognizer:
    def __init__(self, models_dir: str | Path, model_file: str = "sign_model.onnx"):
        import onnxruntime as ort

        self.models_dir = Path(models_dir)
        self.meta = json.loads((self.models_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.labels: list[dict] = self.meta["labels"]
        self.seq_len = int(self.meta["seq_len"])
        self.feature_dim = int(self.meta["feature_dim"])
        if self.feature_dim not in (FEATURE_DIM, FULL_FEATURE_DIM):
            raise ValueError(f"unsupported model feature_dim={self.feature_dim}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.models_dir / model_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.thresholds = self.meta.get("thresholds", {})
        self.temperature = float(
            self.meta.get("temperature", self.thresholds.get("temperature", 1.0))
        )
        self.version = self.meta.get("version", "1")

        # Retrieval mode: one recording per sign makes similarity matching more
        # honest than forcing a closed-set classifier decision.
        self.mode = "classifier"
        self.gallery = None
        self.gallery_meta = None
        self.sim_threshold = None
        self.margin_threshold = 0.0
        self.faiss_index = None
        self.class_meta: dict[str, dict] = {}
        gal_path = self.models_dir / "gallery_embeddings.npy"
        gal_meta_path = self.models_dir / "gallery_meta.csv"
        gal_cfg_path = self.models_dir / "gallery_config.json"
        if gal_path.exists() and gal_meta_path.exists():
            self.gallery = np.load(gal_path).astype(np.float32)
            self.gallery_meta = pd.read_csv(gal_meta_path)
            if gal_cfg_path.exists():
                _gal_cfg = json.loads(gal_cfg_path.read_text(encoding="utf-8"))
                self.sim_threshold = float(_gal_cfg.get("sim_threshold", 0.95))
                self.margin_threshold = float(_gal_cfg.get("margin_threshold", 0.0))
            else:
                self.sim_threshold = 0.95
                self.margin_threshold = 0.0
            label_index = {str(l.get("sign_key", l["class_key"])): int(l["index"]) for l in self.labels}
            has_sign = "sign_key" in self.gallery_meta.columns
            for i, r in enumerate(self.gallery_meta.itertuples()):
                key = str(r.sign_key) if has_sign and pd.notna(getattr(r, "sign_key", None)) else str(r.class_key)
                self.class_meta[key] = {
                    "index": int(label_index.get(key, i)),
                    "class_key": key,
                    "label_id": str(r.label_id),
                    "sw": str(r.display_sw),
                    "en": "" if pd.isna(r.display_en) else str(r.display_en),
                }
            self.mode = "retrieval"
            faiss_path = self.models_dir / "faiss.index"
            if faiss_path.exists():
                try:
                    import faiss
                    self.faiss_index = faiss.read_index(str(faiss_path))
                    if self.faiss_index.ntotal != len(self.gallery_meta):
                        self.faiss_index = None
                except Exception:  # noqa: BLE001
                    self.faiss_index = None

        # Per-class thresholds: enrolled signs are accepted a little more
        # permissively than the global open-set threshold.
        self.class_thresholds: dict[str, float] = {}
        if gal_cfg_path.exists():
            cfg_data = json.loads(gal_cfg_path.read_text(encoding="utf-8"))
            self.class_thresholds = {
                str(k): float(v) for k, v in cfg_data.get("class_thresholds", {}).items()
            }

    def embed_features(self, features: np.ndarray) -> np.ndarray:
        seq = resample_sequence(features, self.seq_len, self.feature_dim)
        batch = seq[None, :, :].astype(np.float32)
        out = self.session.run(None, {self.input_name: batch})
        if "embedding" in self.output_names:
            emb = np.asarray(out[self.output_names.index("embedding")])[0]
        else:
            emb = np.asarray(out[-1])[0]
        return emb / max(float(np.linalg.norm(emb)), 1e-8)

    def enroll(self, features: np.ndarray, sw: str, en: str = "", class_key: str | None = None) -> dict[str, Any]:
        if self.mode != "retrieval":
            raise RuntimeError("enrollment requires retrieval mode")
        sw = sw.strip()
        if not sw:
            raise ValueError("label is required")
        if class_key is None:
            slug = re.sub(r"[^a-z0-9]+", "-", sw.lower()).strip("-") or "sign"
            class_key = f"user|{slug}-{uuid.uuid4().hex[:6]}"
        emb = self.embed_features(features)
        self.gallery = np.vstack([self.gallery, emb[None, :]])
        row = {
            "video_path": f"enrolled/{uuid.uuid4().hex}.npy",
            "filename": f"enrolled:{sw}",
            "sign_key": class_key,
            "sign_id": f"user-{uuid.uuid4().hex[:8]}",
            "class_key": class_key,
            "label_id": f"user-{uuid.uuid4().hex[:8]}",
            "display_sw": sw,
            "display_en": en,
            "feature_path": "",
        }
        self.gallery_meta = pd.concat([self.gallery_meta, pd.DataFrame([row])], ignore_index=True)
        if class_key not in self.class_meta:
            self.class_meta[class_key] = {
                "index": len(self.class_meta),
                "class_key": class_key,
                "label_id": row["label_id"],
                "sw": sw,
                "en": en,
            }
        self.class_thresholds[class_key] = min(
            float(self.sim_threshold or 0.95), 0.90
        )
        np.save(self.models_dir / "gallery_embeddings.npy", self.gallery)
        self.gallery_meta.to_csv(self.models_dir / "gallery_meta.csv", index=False)
        if self.faiss_index is not None:
            self.faiss_index.add(emb[None, :].astype(np.float32))
            import faiss
            faiss.write_index(self.faiss_index, str(self.models_dir / "faiss.index"))
        cfg_path = self.models_dir / "gallery_config.json"
        if cfg_path.exists():
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            cfg_data = {}
        cfg_data.update({
            "n_gallery": int(len(self.gallery_meta)),
            "n_classes": int(self.gallery_meta["sign_key"].nunique()) if "sign_key" in self.gallery_meta.columns else int(self.gallery_meta["class_key"].nunique()),
            "margin_threshold": float(getattr(self, "margin_threshold", 0.10)),
            "class_thresholds": self.class_thresholds,
        })
        cfg_path.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
        return {
            "class_key": class_key,
            "sw": sw,
            "en": en,
            "n_gallery": int(len(self.gallery_meta)),
            "n_classes": int(self.gallery_meta["sign_key"].nunique()) if "sign_key" in self.gallery_meta.columns else int(self.gallery_meta["class_key"].nunique()),
        }

    def _retrieval(self, out: list[np.ndarray]) -> dict[str, Any]:
        if "embedding" in self.output_names:
            emb = np.asarray(out[self.output_names.index("embedding")])[0]
        else:
            emb = np.asarray(out[-1])[0]
        emb = emb / max(float(np.linalg.norm(emb)), 1e-8)
        n = len(self.gallery_meta)
        cand: list[tuple[float, int]] = []
        if self.faiss_index is not None:
            k = min(20, n)
            D, I = self.faiss_index.search(emb[None, :].astype(np.float32), k)
            cand = [(float(D[0][j]), int(I[0][j])) for j in range(k) if I[0][j] >= 0]
        else:
            sims = self.gallery @ emb.astype(np.float32)
            order = np.argsort(sims)[::-1][: min(20, n)]
            cand = [(float(sims[int(i)]), int(i)) for i in order]

        has_sign = "sign_key" in self.gallery_meta.columns
        best: dict[str, float] = {}
        for sim, idx in cand:
            r = self.gallery_meta.iloc[idx]
            key = str(r["sign_key"]) if has_sign and pd.notna(r["sign_key"]) else str(r["class_key"])
            if sim > best.get(key, -np.inf):
                best[key] = sim
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            return {
                "prediction": {"index": 0, "class_key": "unknown", "label_id": "unknown", "sw": "Unknown", "en": ""},
                "confidence": 0.0, "margin": 0.0, "entropy": 0.0, "status": "unknown", "top_k": [],
            }
        top_key, top_sim = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        threshold = float(self.class_thresholds.get(top_key, self.sim_threshold or 0.95))
        margin_ok = (top_sim - second) >= float(getattr(self, "margin_threshold", 0.0))
        accepted = (top_sim >= threshold) and margin_ok
        top = ranked[:5]
        pred = self.class_meta.get(top_key) or {
            "index": 0, "class_key": top_key, "label_id": top_key, "sw": top_key, "en": "",
        }
        return {
            "prediction": pred,
            "confidence": float(max(0.0, top_sim)),
            "margin": float(top_sim - second),
            "entropy": 0.0,
            "status": "known" if accepted else "unknown",
            "top_k": [
                {**(self.class_meta.get(k) or {"index": 0, "class_key": k, "label_id": k, "sw": k, "en": ""}),
                 "confidence": float(max(0.0, s))}
                for k, s in top
            ],
        }

    def predict_features(self, features: np.ndarray) -> dict[str, Any]:
        seq = resample_sequence(features, self.seq_len, self.feature_dim)
        batch = seq[None, :, :].astype(np.float32)
        out = self.session.run(None, {self.input_name: batch})
        if self.mode == "retrieval":
            return self._retrieval(out)
        logits = np.asarray(out[0])[0] / max(self.temperature, 1e-6)
        logits = logits - logits.max()
        probs = np.exp(logits)
        probs = probs / probs.sum()
        decision = decide(probs, self.thresholds)
        top = decision["order"][:5]
        return {
            "prediction": self.labels[decision["index"]],
            "confidence": decision["confidence"],
            "margin": decision["margin"],
            "entropy": decision["entropy"],
            "status": "known" if decision["accepted"] else "unknown",
            "top_k": [
                {**self.labels[int(i)], "confidence": float(probs[int(i)])} for i in top
            ],
        }

    def predict_frames(self, frames: list[dict[str, Any]]) -> dict[str, Any]:
        return self.predict_features(frames_to_sequence(frames, self.feature_dim))
