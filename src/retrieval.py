"""Visual sign retrieval for the dictionary (single-take entries included).

This is *visual* retrieval, not text RAG: a query sign is embedded with the same
trained encoder and matched against reference sign embeddings by cosine
similarity. Useful for dictionary lookup and for classes that cannot be trained
because they have only one recording.

Build (after caching features):
  python -m src.retrieval build --subset all
Query:
  python -m src.retrieval query --feature artifacts/landmarks_norm/<...>.npy --topk 5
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


def _embed(model, sequences: list[np.ndarray], seq_len: int, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(sequences), batch):
            chunk = [resample_sequence(s, seq_len) for s in sequences[i:i + batch]]
            x = torch.from_numpy(np.stack(chunk)).float()
            _, emb = model(x)
            out.append(emb.numpy())
    return np.concatenate(out).astype(np.float32)


def build(args) -> int:
    cfg = load_config(args.config)
    feats_dir = cfg.path("paths.features_dir")
    models_dir = cfg.path("paths.models_dir")
    index = pd.read_csv(feats_dir / "features_index.csv")
    index = index[index["status"] == "ok"].copy()
    if args.subset != "all":
        index = index[index["subset"] == args.subset]
    if index.empty:
        print("[retrieval] no cached features for the requested subset")
        return 1

    model, ckpt = load_checkpoint(Path(args.checkpoint) if args.checkpoint else models_dir / "best.pt")
    seq_len = int(ckpt["seq_len"])
    seqs = [np.load(feats_dir / p).astype(np.float32) for p in index["feature_path"]]
    emb = _embed(model, seqs, seq_len)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)

    np.save(models_dir / "retrieval_embeddings.npy", emb)
    index[["video_path", "filename", "class_key", "label_id", "display_sw", "display_en",
           "subset", "feature_path"]].to_csv(models_dir / "retrieval_meta.csv", index=False)
    (models_dir / "retrieval_config.json").write_text(json.dumps({
        "n_items": int(len(index)), "embedding_dim": int(emb.shape[1]), "seq_len": seq_len,
        "subset": args.subset, "note": "cosine similarity over cached sign features",
    }, indent=2), encoding="utf-8")
    print(f"[retrieval] indexed {len(index)} clips -> {models_dir / 'retrieval_embeddings.npy'}")
    return 0


def query(args) -> int:
    cfg = load_config(args.config)
    models_dir = cfg.path("paths.models_dir")
    emb_path = models_dir / "retrieval_embeddings.npy"
    meta_path = models_dir / "retrieval_meta.csv"
    if not emb_path.exists():
        print("[retrieval] index missing; run `python -m src.retrieval build`")
        return 1
    meta = pd.read_csv(meta_path)
    gallery = np.load(emb_path)
    model, ckpt = load_checkpoint(models_dir / "best.pt")
    q = np.load(args.feature).astype(np.float32)
    qemb = _embed(model, [q], int(ckpt["seq_len"]))[0]
    qemb = qemb / max(float(np.linalg.norm(qemb)), 1e-8)
    sims = gallery @ qemb
    order = np.argsort(sims)[::-1][: args.topk]
    print(f"[retrieval] query={args.feature}")
    for rank, i in enumerate(order, 1):
        r = meta.iloc[int(i)]
        print(f"  {rank}. {sims[int(i)]:.3f}  {r.display_sw}  |  {r.display_en}  [{r.subset}]")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Visual sign retrieval")
    ap.add_argument("mode", choices=["build", "query"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--subset", default="all", choices=["all", "multi_take", "single_take", "alphabet"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--feature", default=None)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()
    return build(args) if args.mode == "build" else query(args)


if __name__ == "__main__":
    raise SystemExit(main())
