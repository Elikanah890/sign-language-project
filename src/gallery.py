"""Embedding gallery + retrieval for the served recognizer.

The corpus has one recording per distinct sign, so classification is not the
right decision rule. We instead embed a query sign and compare it with reference
signs (gallery) by cosine similarity, rejecting when the best match is too weak.

This module builds the gallery and provides the shared retrieval decision used
by the backend and the evaluation scripts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.export_onnx import load_checkpoint
from src.features.normalize import resample_sequence


def embed_sequences(model, sequences: list[np.ndarray], seq_len: int, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(sequences), batch):
            chunk = [resample_sequence(s, seq_len) for s in sequences[i:i + batch]]
            x = torch.from_numpy(np.stack(chunk)).float()
            _, emb = model(x)
            out.append(emb.numpy())
    return np.concatenate(out).astype(np.float32)


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def retrieval_scores(query: np.ndarray, gallery: np.ndarray, meta: pd.DataFrame,
                     exclude_video: str | None = None) -> list[tuple[str, float]]:
    sims = gallery @ query
    if exclude_video is not None:
        mask = (meta["video_path"].astype(str) != str(exclude_video)).to_numpy()
        sims = np.where(mask, sims, -np.inf)
    best: dict[str, float] = {}
    for sim, class_key in zip(sims, meta["class_key"].astype(str)):
        if not np.isfinite(sim):
            continue
        if sim > best.get(class_key, -np.inf):
            best[class_key] = float(sim)
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)


def build(args) -> int:
    cfg = load_config(args.config)
    feats_dir = cfg.path("paths.features_dir")
    models_dir = cfg.path("paths.models_dir")
    ckpt_path = Path(args.checkpoint) if args.checkpoint else models_dir / "best.pt"
    model, ckpt = load_checkpoint(ckpt_path)
    seq_len = int(ckpt["seq_len"])

    index = pd.read_csv(feats_dir / "features_index.csv")
    index = index[index["status"] == "ok"].copy()

    if args.classes_file:
        wanted = {ln.strip() for ln in Path(args.classes_file).read_text().splitlines() if ln.strip()}
        keep = set(index.loc[index["label_id"].isin(wanted), "class_key"])
    else:
        keep = set(index["class_key"].unique())
    gallery_df = index[index["class_key"].isin(keep)].reset_index(drop=True)
    if gallery_df.empty:
        print("[gallery] no rows selected")
        return 1

    seqs = [np.load(feats_dir / p).astype(np.float32) for p in gallery_df["feature_path"]]
    emb = _normalize(embed_sequences(model, seqs, seq_len))

    np.save(models_dir / "gallery_embeddings.npy", emb)
    gallery_df[["video_path", "filename", "class_key", "label_id", "display_sw",
                "display_en", "take_rank", "feature_path"]].to_csv(
        models_dir / "gallery_meta.csv", index=False)

    # Threshold: class-level similarity AND margin. Aggregation is per class
    # (max over its variants); row-level margins are meaningless here because
    # variants of the same class are nearly identical.
    keys = gallery_df["class_key"].astype(str).tolist()

    def class_top2(score_row: np.ndarray) -> tuple[float, float]:
        best: dict[str, float] = {}
        for sim, k in zip(score_row, keys):
            if np.isfinite(sim) and sim > best.get(k, -np.inf):
                best[k] = float(sim)
        ranked = sorted(best.values(), reverse=True)
        return (ranked[0], ranked[1] if len(ranked) > 1 else -np.inf)

    sim_threshold = float(args.sim_threshold)
    margin_threshold = float(args.margin_threshold)

    sims_full = emb @ emb.T
    np.fill_diagonal(sims_full, -np.inf)
    known = np.array([class_top2(sims_full[i]) for i in range(len(emb))]) if len(emb) else np.empty((0, 2))

    oov_emb = np.empty((0, emb.shape[1]), dtype=np.float32)
    oov = np.empty((0, 2))
    oov_rows = index[~index["class_key"].isin(keep)]
    if len(oov_rows):
        sample = oov_rows.sample(min(args.oov_sample, len(oov_rows)), random_state=42)
        oov_seqs = [np.load(feats_dir / p).astype(np.float32) for p in sample["feature_path"]]
        oov_emb = _normalize(embed_sequences(model, oov_seqs, seq_len))
        O = oov_emb @ emb.T
        oov = np.array([class_top2(O[i]) for i in range(len(O))])

    known_ok = (known[:, 0] >= sim_threshold) & ((known[:, 0] - known[:, 1]) >= margin_threshold)
    oov_ok = (oov[:, 0] >= sim_threshold) & ((oov[:, 0] - oov[:, 1]) >= margin_threshold)

    cfg_out = {
        "n_gallery": int(len(gallery_df)),
        "n_classes": int(gallery_df["class_key"].nunique()),
        "embedding_dim": int(emb.shape[1]),
        "sim_threshold": sim_threshold,
        "margin_threshold": margin_threshold,
        "known_loo_accept_at_threshold": float(np.mean(known_ok)) if len(known_ok) else 0.0,
        "oov_far_at_threshold": float(np.mean(oov_ok)) if len(oov_ok) else 0.0,
        "oov_sample": int(len(oov)),
        "note": "class-level cosine; accept only if sim >= sim_threshold AND margin >= margin_threshold",
    }
    (models_dir / "gallery_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
    print(json.dumps(cfg_out, indent=2))
    print(f"[gallery] {models_dir / 'gallery_embeddings.npy'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the retrieval gallery")
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--classes-file", default="artifacts/selected_classes.txt")
    ap.add_argument("--oov-sample", type=int, default=300)
    ap.add_argument("--sim-threshold", type=float, default=0.90)
    ap.add_argument("--margin-threshold", type=float, default=0.10)
    return build(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
