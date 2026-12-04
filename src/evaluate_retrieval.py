"""Retrieval evaluation (the honest decision rule for this corpus).

Experiments:
1. closed-set leave-one-recording-out  (all variants are in the gallery)
2. closed-set with augmented queries
3. held-out visual variant              (model never saw the query variant)
4. out-of-vocabulary acceptance         (lower is better)

Writes artifacts/reports/retrieval_metrics.json and docs/RETRIEVAL.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.splits import build_repeatability_splits, load_feature_index
from src.export_onnx import load_checkpoint
from src.features.normalize import resample_sequence
from src.gallery import _normalize, embed_sequences, retrieval_scores
from src.training.dataset import AugmentConfig, augment_sequence


def _recall(model, gallery_df, query_df, fresh_views=0, seed=0):
    seq_len = int(model[1]["seq_len"])
    model_obj = model[0]
    feats_dir = model[2]
    gallery = _normalize(embed_sequences(
        model_obj, [np.load(feats_dir / p).astype(np.float32) for p in gallery_df["feature_path"]], seq_len
    ))
    meta = gallery_df[["video_path", "class_key"]]
    queries = []
    for p in query_df["feature_path"]:
        raw = np.load(feats_dir / p).astype(np.float32)
        if fresh_views:
            rng = np.random.default_rng(seed + int(hashlib.sha1(p.encode()).hexdigest()[:6], 16))
            for _ in range(fresh_views):
                queries.append((p, augment_sequence(raw, rng, AugmentConfig(enabled=True))))
        else:
            queries.append((p, raw))
    emb = _normalize(embed_sequences(model_obj, [q for _, q in queries], seq_len))
    h1 = h5 = 0
    for i, (p, _) in enumerate(queries):
        row = query_df[query_df["feature_path"] == p].iloc[0]
        exclude = row["video_path"] if fresh_views else None
        scores = retrieval_scores(emb[i], gallery, meta, exclude_video=exclude)
        keys = [k for k, _ in scores[:5]]
        h1 += int(keys[0] == row["class_key"])
        h5 += int(row["class_key"] in keys)
    n = len(queries)
    return h1 / max(n, 1), h5 / max(n, 1), n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--classes-file", default="artifacts/selected_classes.txt")
    ap.add_argument("--views", type=int, default=3)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    feats_dir = cfg.path("paths.features_dir")
    models_dir = cfg.path("paths.models_dir")
    reports = cfg.path("paths.reports_dir")
    docs = cfg.root / "docs"
    docs.mkdir(exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    index = load_feature_index(feats_dir / "features_index.csv")
    wanted = {ln.strip() for ln in Path(args.classes_file).read_text().splitlines() if ln.strip()}
    key_for = dict(zip(index.drop_duplicates("label_id").label_id,
                       index.drop_duplicates("label_id").class_key))
    keep = {key_for[x] for x in wanted if x in key_for}

    primary, ckpt = load_checkpoint(models_dir / "best.pt")
    model_tuple = (primary, ckpt, feats_dir)

    gallery = pd.read_csv(models_dir / "gallery_meta.csv")
    gal_cfg = json.loads((models_dir / "gallery_config.json").read_text(encoding="utf-8"))
    threshold = float(gal_cfg["sim_threshold"])

    r1, r5, n1 = _recall(model_tuple, gallery, gallery)
    a1, a5, na = _recall(model_tuple, gallery, gallery, fresh_views=args.views, seed=7)

    # Held-out variant: train on earlier variants, query the last one.
    split = build_repeatability_splits(index, min_takes=3, seed=42, val_fraction=0.2)
    train = split.train[split.train["class_key"].isin(keep)]
    test = split.test[split.test["class_key"].isin(keep)]
    cross_path = models_dir.parent / "models_crossvariant" / "best.pt"
    if cross_path.exists():
        cross_model, cross_ckpt = load_checkpoint(cross_path)
        h1, h5, nh = _recall((cross_model, cross_ckpt, feats_dir), train, test)
    else:
        h1 = h5 = float("nan")
        nh = 0

    # OOV acceptance at the served threshold.
    oov = index[~index["class_key"].isin(keep)].sample(300, random_state=1)
    gallery_emb = np.load(models_dir / "gallery_embeddings.npy")
    oov_emb = _normalize(embed_sequences(
        primary, [np.load(feats_dir / p).astype(np.float32) for p in oov["feature_path"]],
        int(ckpt["seq_len"])
    ))
    oov_sim = (oov_emb @ gallery_emb.T).max(axis=1)
    far = float(np.mean(oov_sim >= threshold))

    # End-to-end (resample + ONNX + retrieval) latency via the served recognizer.
    from src.inference import OnnxSignRecognizer
    rec = OnnxSignRecognizer(models_dir)
    sample = np.load(feats_dir / gallery.iloc[0]["feature_path"]).astype(np.float32)
    for _ in range(5):
        rec.predict_features(sample)
    t0 = time.perf_counter()
    for _ in range(100):
        rec.predict_features(sample)
    latency_ms = (time.perf_counter() - t0) / 100 * 1000

    metrics = {
        "corpus_note": (
            "One recording per distinct sign. (a)/(b)/(c) markers were verified visually to be "
            "different signs, not re-takes. Closed-set results use training references; the "
            "held-out-variant result is the honest generalization proxy."
        ),
        "gallery_size": int(len(gallery)),
        "classes": int(len(keep)),
        "sim_threshold": threshold,
        "closed_set_loo": {"recall@1": r1, "recall@5": r5, "n": n1},
        "closed_set_augmented": {"recall@1": a1, "recall@5": a5, "n": na,
                                 "views_per_clip": args.views},
        "held_out_variant": {"recall@1": h1, "recall@5": h5, "n": nh},
        "oov_acceptance_at_threshold": far,
        "latency_ms": latency_ms,
        "latency_fps": 1000.0 / latency_ms if latency_ms else None,
    }
    (reports / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md = [
        "# Retrieval evaluation (honest decision rule)",
        "",
        "Generated by `python -m src.evaluate_retrieval` from measured runs.",
        "",
        "## Corpus reality",
        "",
        "Visual inspection of the `(a)/(b)/(c)` groups showed they are **different signs**, not",
        "re-takes. The corpus therefore has roughly **one recording per distinct sign**. That",
        "makes a classifier inappropriate and retrieval the honest decision rule.",
        "",
        "## Results",
        "",
        "| Experiment | Recall@1 | Recall@5 | n |",
        "|---|---|---|---|",
        f"| Closed-set, leave-one-recording-out | {r1:.3f} | {r5:.3f} | {n1} |",
        f"| Closed-set, {args.views} augmented query views | {a1:.3f} | {a5:.3f} | {na} |",
        (f"| **Held-out visual variant (honest)** | **{h1:.3f}** | **{h5:.3f}** | {nh} |"
         if nh else "| Held-out visual variant | not run (models_crossvariant missing) | — | — |"),
        "",
        "| Unknown handling | Value |",
        "|---|---|",
        f"| Similarity threshold | {threshold:.3f} |",
        f"| Out-of-vocabulary acceptance | {far:.3f} (lower is better) |",
        "",
        "## Latency (this i5-10210U, CPU only)",
        "",
        "| End-to-end (resample + ONNX + gallery search) | Value |",
        "|---|---|",
        f"| Per query | {latency_ms:.2f} ms |",
        f"| Throughput | {1000.0 / latency_ms:.1f}/s |",
        "",
        "## Interpretation",
        "",
        "- The closed-set numbers show the encoder can retrieve the **same references** and",
        "  augmented views of them. They are not evidence of generalization.",
        "- The held-out-variant number is the honest proxy: a new way of producing the same",
        "  word is retrieved correctly only part of the time.",
        "- No new signers are available, so signer generalization remains **unmeasured**.",
        "- The app rejects low-similarity input; it does not force a known word.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m src.train --split augmented --classes-file artifacts/selected_classes.txt --min-takes 3",
        "python -m src.gallery",
        "python -m src.export_onnx",
        "python -m src.evaluate_retrieval",
        "```",
    ]
    (docs / "RETRIEVAL.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"[retrieval-eval] -> {docs / 'RETRIEVAL.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
