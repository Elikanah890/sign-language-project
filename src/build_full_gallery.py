"""Build the 6,975-sign FAISS gallery from the full-body encoder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config, ensure_dirs
from src.features.full_normalize import FULL_FEATURE_DIM
from src.training.full_model import FullSignNet
from src.train_full import embed_df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--sim-threshold", type=float, default=0.95)
    ap.add_argument("--margin-threshold", type=float, default=0.0)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    feats_dir = cfg.path("paths.features_full")
    models_dir = cfg.path("paths.models_full")
    models_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(models_dir / "best.pt", map_location="cpu", weights_only=False)
    model = FullSignNet(n_classes=int(ckpt["n_classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    seq_len = int(ckpt["seq_len"])

    index = pd.read_csv(feats_dir / "features_index.csv")
    index = index[index["status"] == "ok"].copy()
    index = index.drop_duplicates("sign_key").reset_index(drop=True)
    print(f"[full-gallery] embedding {len(index)} signs")

    emb = embed_df(model, index, feats_dir, seq_len)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)

    np.save(models_dir / "gallery_embeddings.npy", emb.astype(np.float32))
    index[[
        "video_path", "filename", "sign_key", "sign_id", "class_key", "label_id",
        "display_sw", "display_en", "feature_path",
    ]].to_csv(models_dir / "gallery_meta.csv", index=False)

    import faiss
    faiss_index = faiss.IndexFlatIP(emb.shape[1])
    faiss_index.add(emb.astype(np.float32))
    faiss.write_index(faiss_index, str(models_dir / "faiss.index"))
    print(f"[full-gallery] faiss ntotal={faiss_index.ntotal} dim={emb.shape[1]}")

    cfg_out = {
        "n_gallery": int(len(index)),
        "n_classes": int(index["sign_key"].nunique()),
        "embedding_dim": int(emb.shape[1]),
        "sim_threshold": float(args.sim_threshold),
        "margin_threshold": float(args.margin_threshold),
        "metric": "cosine",
        "index": "faiss.IndexFlatIP",
        "note": "full dictionary; one reference per sign; stricter 0.95 similarity threshold",
    }
    (models_dir / "gallery_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
    print(json.dumps(cfg_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
