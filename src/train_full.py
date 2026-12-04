"""Train the full-body encoder on all 6,975 signs with P-K sampling + ArcFace.

Because ~99.8% of signs have one recording, each step samples P classes and K
random augmentations of each class's single clip. A 57-word multi-variant subset
is held out one variant per word for early stopping (cross-variant retrieval).
After selecting the best epoch, one short pass over every class (including the
held-out variants) produces the final model used for the gallery.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import load_config, ensure_dirs
from src.features.full_normalize import FULL_FEATURE_DIM
from src.features.normalize import resample_sequence
from src.training.full_dataset import FullAugmentConfig, FullFeatureDataset, PKBatchSampler
from src.training.full_model import FullSignNet, count_parameters, soft_cross_entropy


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def embed_df(model, df: pd.DataFrame, features_dir: Path, seq_len: int, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(df), batch):
        chunk = df.iloc[i:i + batch]
        seqs = [
            resample_sequence(
                np.load(features_dir / p).astype(np.float32), seq_len, FULL_FEATURE_DIM
            )
            for p in chunk["feature_path"]
        ]
        out.append(model.encode(torch.from_numpy(np.stack(seqs)).float()).numpy())
    return np.concatenate(out) if out else np.empty((0, 128))


def retrieval_accuracy(model, heldout: pd.DataFrame, gallery: pd.DataFrame,
                       features_dir: Path, seq_len: int) -> tuple[float, float]:
    if heldout.empty or gallery.empty:
        return 0.0, 0.0
    q = embed_df(model, heldout, features_dir, seq_len)
    g = embed_df(model, gallery, features_dir, seq_len)
    sims = q @ g.T
    gkeys = gallery["class_key"].astype(str).tolist()
    h1 = h5 = 0
    for i, (_, row) in enumerate(heldout.iterrows()):
        best: dict[str, float] = {}
        for j, key in enumerate(gkeys):
            if sims[i, j] > best.get(key, -np.inf):
                best[key] = float(sims[i, j])
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        keys = [k for k, _ in ranked[:5]]
        h1 += int(row["class_key"] in keys[:1])
        h5 += int(row["class_key"] in keys)
    n = len(heldout)
    return h1 / n, h5 / n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train full-body 6,975-class encoder")
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mixup-prob", type=float, default=0.30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-finetune", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    feats_dir = cfg.path("paths.features_full")
    index = pd.read_csv(feats_dir / "features_index.csv")
    index = index[index["status"] == "ok"].copy()
    if len(index) < 100:
        raise SystemExit("full features are not ready; run src.features.full_extract")
    print(f"[full-train] cached signs={len(index)}")

    out_dir = Path(args.out) if args.out else cfg.path("paths.models_full")
    out_dir.mkdir(parents=True, exist_ok=True)

    # One held-out variant per word-level group with >= 3 variants.
    groups = index.groupby("class_key")
    heldout_rows = []
    for class_key, g in groups:
        if len(g) >= 3:
            g = g.sort_values("sign_key")
            heldout_rows.append(g.iloc[-1])
    heldout = (
        pd.DataFrame(heldout_rows).reset_index(drop=True)
        if heldout_rows else index.iloc[0:0].copy()
    )
    heldout_keys = set(heldout["sign_key"].astype(str))
    gallery_rows = index[
        index["class_key"].isin(set(heldout["class_key"])) &
        ~index["sign_key"].isin(heldout_keys)
    ].reset_index(drop=True)
    train_df = index[~index["sign_key"].isin(heldout_keys)].reset_index(drop=True)
    print(f"[full-train] held-out variants={len(heldout)} gallery={len(gallery_rows)} "
          f"training rows={len(train_df)}")

    all_classes = sorted(index["sign_key"].astype(str).unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(all_classes)}
    train_class_rows: dict[int, int] = {}
    for row_idx, row in train_df.iterrows():
        train_class_rows[class_to_idx[str(row["sign_key"])]] = row_idx

    aug = FullAugmentConfig(
        translate=0.03, scale=0.06, rotate_deg=8.0, noise=0.006,
        frame_dropout=0.12, time_warp=0.20, pose_dropout=0.15,
        hand_dropout=0.08, face_dropout=0.08, enabled=True,
    )
    train_ds = FullFeatureDataset(
        train_df, all_classes, feats_dir, args.seq_len,
        training=True, aug=aug, seed=args.seed,
    )
    sampler = PKBatchSampler(train_class_rows, args.p, args.k, args.steps, args.seed)
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)

    model = FullSignNet(n_classes=len(all_classes), in_dim=FULL_FEATURE_DIM)
    print(f"[full-train] classes={len(all_classes)} params={count_parameters(model):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss()

    best_recall, best_epoch, bad = -1.0, -1, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for step, (x, y) in enumerate(loader):
            x, y = x.float(), y.long()
            use_mix = np.random.rand() < args.mixup_prob
            if use_mix and x.size(0) > 1:
                perm = torch.randperm(x.size(0))
                lam = float(np.random.beta(0.4, 0.4))
                x = lam * x + (1.0 - lam) * x[perm]
                emb = model.encode(x)
                logits = model.arc(emb, None)
                one = F.one_hot(y, num_classes=len(all_classes)).float()
                one_p = F.one_hot(y[perm], num_classes=len(all_classes)).float()
                loss = soft_cross_entropy(logits, lam * one + (1.0 - lam) * one_p)
            else:
                emb = model.encode(x)
                logits = model.arc(emb, y)
                loss = ce(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss)
            n += 1
        scheduler.step()
        r1, r5 = retrieval_accuracy(model, heldout, gallery_rows, feats_dir, args.seq_len)
        history.append({"epoch": epoch, "loss": total / max(1, n), "val_r1": r1, "val_r5": r5})
        print(f"[{epoch:02d}] loss={total/max(1,n):.3f} heldout-variant R@1={r1:.3f} R@5={r5:.3f}")
        torch.save({
            "model_state": model.state_dict(),
            "classes": all_classes,
            "n_classes": len(all_classes),
            "feature_dim": FULL_FEATURE_DIM,
            "seq_len": args.seq_len,
            "arch": "full",
            "epoch": epoch,
            "val_r1": r1,
            "val_r5": r5,
            "heldout_epoch": True,
        }, out_dir / "best_heldout.pt")
        if r1 > best_recall + 1e-4:
            best_recall, best_epoch, bad = r1, epoch, 0
            torch.save(torch.load(out_dir / "best_heldout.pt", weights_only=False), out_dir / "best.pt")
        else:
            bad += 1
            if bad >= 6:
                print(f"[full-train] early stop at {epoch} (best {best_epoch})")
                break

    # One final pass over every class, including the held-out variants.
    ckpt = torch.load(out_dir / "best.pt", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if not args.skip_finetune:
        all_rows = index.reset_index(drop=True)
        all_class_rows = {class_to_idx[str(r["sign_key"])]: i for i, r in all_rows.iterrows()}
        ds_all = FullFeatureDataset(all_rows, all_classes, feats_dir, args.seq_len,
                                     training=True, aug=aug, seed=args.seed + 1)
        sampler_all = PKBatchSampler(all_class_rows, args.p, args.k, args.steps, args.seed + 1)
        loader_all = DataLoader(ds_all, batch_sampler=sampler_all, num_workers=0)
        model.train()
        for p in optimizer.param_groups:
            p["lr"] = 2e-4
        for x, y in loader_all:
            x, y = x.float(), y.long()
            emb = model.encode(x)
            loss = ce(model.arc(emb, y), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print("[full-train] final all-class pass complete")
        torch.save({
            "model_state": model.state_dict(),
            "classes": all_classes,
            "n_classes": len(all_classes),
            "feature_dim": FULL_FEATURE_DIM,
            "seq_len": args.seq_len,
            "arch": "full",
            "epoch": "finetune_all",
            "val_r1": best_recall,
            "val_r5": history[-1]["val_r5"] if history else 0.0,
        }, out_dir / "best.pt")

    # Label metadata for serving.
    meta = index.drop_duplicates("sign_key").set_index("sign_key")
    labels = []
    for i, key in enumerate(all_classes):
        r = meta.loc[key]
        labels.append({
            "index": i,
            "sign_key": key,
            "sign_id": r["sign_id"],
            "class_key": r["class_key"],
            "label_id": r["label_id"],
            "sw": r["display_sw"],
            "en": "" if pd.isna(r["display_en"]) else str(r["display_en"]),
        })
    (out_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "train_config.json").write_text(json.dumps({
        "n_classes": len(all_classes),
        "training_rows": len(train_df),
        "heldout_variants": len(heldout),
        "best_epoch": best_epoch,
        "best_heldout_r1": best_recall,
        "steps_per_epoch": args.steps,
        "p": args.p, "k": args.k, "seq_len": args.seq_len,
        "feature_dim": FULL_FEATURE_DIM,
        "elapsed_min": round((time.perf_counter() - t0) / 60, 1),
        "history": history,
        "notes": "P-K sampler with on-the-fly augmentation; ArcFace; one-shot corpus.",
    }, indent=2), encoding="utf-8")
    print(f"[full-train] done in {(time.perf_counter()-t0)/60:.1f} min -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
