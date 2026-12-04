"""Phase 7-8: reproducible CPU training for the landmark sign classifier."""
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
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import load_config, ensure_dirs
from src.data.splits import (
    build_augmented_view_splits,
    build_repeatability_splits,
    build_signer_splits,
    load_feature_index,
)
from src.training.dataset import AugmentConfig, FeatureDataset
from src.training.model import SignNet, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(df, classes, feats_dir, seq_len, training, aug, seed, batch_size, eval_augment=False):
    ds = FeatureDataset(df, classes, feats_dir, seq_len, training, aug, seed, eval_augment=eval_augment)
    if training:
        weights = ds.sample_weights()
        sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    logits_all, labels_all = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += float(loss) * len(y)
            n += len(y)
            logits_all.append(logits.detach().cpu())
            labels_all.append(y.cpu())
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    pred = logits.argmax(1).numpy()
    labels_np = labels.numpy()
    top3 = torch.topk(logits, k=min(3, logits.shape[1]), dim=1).indices.numpy()
    return {
        "loss": total_loss / max(1, n),
        "acc": float(accuracy_score(labels_np, pred)),
        "macro_f1": float(f1_score(labels_np, pred, average="macro", zero_division=0)),
        "top3": float(np.mean([labels_np[i] in top3[i] for i in range(len(labels_np))])),
        "probs": torch.softmax(logits, dim=1).numpy(),
        "logits": logits.numpy(),
        "labels": labels_np,
        "preds": pred,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the TSL landmark classifier")
    parser.add_argument("--config", default=None)
    parser.add_argument("--features-index", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--min-takes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--backbone", default=None, choices=["cnn_bigru", "bigru", "cnn"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--split", default="repeatability", choices=["repeatability", "augmented"])
    parser.add_argument("--views-per-clip", type=int, default=12)
    parser.add_argument("--max-classes", type=int, default=0, help="debug: random class subset")
    parser.add_argument("--classes-file", default=None, help="newline list of label_id values")
    parser.add_argument("--signer-split", default=None, help="held-out signer id (needs signer_labels.csv)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    seed = args.seed if args.seed is not None else int(cfg.get("training.seed", 42))
    set_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    feats_dir = cfg.path("paths.features_dir")
    index_path = Path(args.features_index) if args.features_index else feats_dir / "features_index.csv"
    index = load_feature_index(index_path)
    min_takes = args.min_takes if args.min_takes is not None else int(cfg.get("training.min_takes", 2))

    if args.split == "augmented" and not args.classes_file:
        raise SystemExit("--split augmented requires --classes-file (closed-set vocabulary)")
    if args.signer_split:
        signer_csv = cfg.root / "data" / "signer_labels.csv"
        if not signer_csv.exists():
            raise SystemExit("signer split requested but data/signer_labels.csv is missing")
        sdf = pd.read_csv(signer_csv)
        smap = {str(r.filename): str(r.signer_id) for r in sdf.itertuples()}
        split = build_signer_splits(index, smap, args.signer_split, min_takes)
        if split is None:
            raise SystemExit("not enough cross-signer data for a signer split")
    else:
        split = build_repeatability_splits(index, min_takes=min_takes, seed=seed,
                                           val_fraction=args.val_fraction)

    classes = split.classes
    if args.classes_file:
        wanted_ids = {ln.strip() for ln in Path(args.classes_file).read_text().splitlines() if ln.strip()}
        keep_keys = set(index.loc[index["label_id"].isin(wanted_ids), "class_key"])
        classes = [c for c in classes if c in keep_keys]
        split.train = split.train[split.train["class_key"].isin(classes)].reset_index(drop=True)
        split.val = split.val[split.val["class_key"].isin(classes)].reset_index(drop=True)
        split.test = split.test[split.test["class_key"].isin(classes)].reset_index(drop=True)
    if args.split == "augmented":
        split = build_augmented_view_splits(
            index, classes, views_per_clip=args.views_per_clip, seed=seed
        )
    if args.max_classes and args.max_classes < len(classes):
        rng = np.random.default_rng(seed)
        classes = sorted(rng.choice(classes, size=args.max_classes, replace=False).tolist())
        split.train = split.train[split.train["class_key"].isin(classes)]
        split.val = split.val[split.val["class_key"].isin(classes)]
        split.test = split.test[split.test["class_key"].isin(classes)]

    seq_len = int(cfg.get("features.seq_len", 64))
    batch_size = int(cfg.get("training.batch_size", 32))
    aug = AugmentConfig(
        translate=float(cfg.get("training.aug_translate", 0.03)),
        scale=float(cfg.get("training.aug_scale", 0.05)),
        rotate_deg=float(cfg.get("training.aug_rotate_deg", 8.0)),
        noise=float(cfg.get("training.aug_noise", 0.006)),
        frame_dropout=float(cfg.get("training.aug_frame_dropout", 0.10)),
        time_warp=float(cfg.get("training.aug_time_warp", 0.15)),
        pose_dropout=float(cfg.get("training.aug_pose_dropout", 0.15)),
        hand_dropout=float(cfg.get("training.aug_hand_dropout", 0.05)),
        enabled=True,
    )

    train_loader = make_loader(split.train, classes, feats_dir, seq_len, True, aug, seed, batch_size)
    eval_aug = args.split == "augmented"
    val_loader = make_loader(split.val, classes, feats_dir, seq_len, False, aug, seed, batch_size, eval_augment=eval_aug)
    test_loader = make_loader(split.test, classes, feats_dir, seq_len, False, aug, seed, batch_size, eval_augment=eval_aug)

    print(f"[train] classes={len(classes)} train={len(split.train)} "
          f"val={len(split.val)} test={len(split.test)}")
    print(f"[train] note: {split.notes}")

    model = SignNet(
        n_classes=len(classes),
        hidden=int(cfg.get("training.hidden", 128)),
        backbone=args.backbone or cfg.get("training.backbone", "cnn_bigru"),
        dropout=float(cfg.get("training.dropout", 0.35)),
        embedding_dim=int(cfg.get("training.embedding_dim", 128)),
    )
    print(f"[train] backbone={model.backbone} params={count_parameters(model):,}")

    device = torch.device("cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(cfg.get("training.label_smoothing", 0.1))
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("training.lr", 1e-3)),
        weight_decay=float(cfg.get("training.weight_decay", 1e-4)),
    )
    epochs = args.epochs if args.epochs is not None else int(cfg.get("training.epochs", 120))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    patience = int(cfg.get("training.early_stopping_patience", 25))

    out_dir = Path(args.out_dir) if args.out_dir else cfg.path("paths.models_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = cfg.path("paths.reports_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)

    best_f1, best_epoch, bad = -1.0, -1, 0
    history: list[dict] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device, None) if len(split.val) else tr
        scheduler.step()
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr["loss"], "train_acc": tr["acc"], "train_f1": tr["macro_f1"],
            "val_loss": va["loss"], "val_acc": va["acc"], "val_f1": va["macro_f1"], "val_top3": va["top3"],
        }
        history.append(row)
        print(f"[{epoch:03d}] train loss={tr['loss']:.3f} f1={tr['macro_f1']:.3f} | "
              f"val loss={va['loss']:.3f} acc={va['acc']:.3f} f1={va['macro_f1']:.3f}")

        if va["macro_f1"] > best_f1 + 1e-4:
            best_f1, best_epoch, bad = va["macro_f1"], epoch, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "n_classes": len(classes),
                    "classes": classes,
                    "backbone": model.backbone,
                    "hidden": int(cfg.get("training.hidden", 128)),
                    "embedding_dim": int(cfg.get("training.embedding_dim", 128)),
                    "feature_dim": int(index["feature_dim"].iloc[0]),
                    "seq_len": seq_len,
                    "seed": seed,
                    "epoch": epoch,
                    "val_macro_f1": best_f1,
                },
                out_dir / "best.pt",
            )
        else:
            bad += 1
            if bad >= patience:
                print(f"[train] early stopping at epoch {epoch} (best {best_epoch})")
                break

    torch.save({"model_state": model.state_dict(), "classes": classes,
                "n_classes": len(classes), "feature_dim": int(index["feature_dim"].iloc[0]),
                "seq_len": seq_len, "backbone": model.backbone}, out_dir / "last.pt")

    # Final test with the best checkpoint.
    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    te = run_epoch(model, test_loader, criterion, device, None) if len(split.test) else None

    # Class metadata for serving / retrieval.
    meta_by_key = (
        index[index["class_key"].isin(classes)]
        .drop_duplicates("class_key")
        .set_index("class_key")[["label_id", "display_sw", "display_en", "n_takes"]]
        .to_dict("index")
    )
    labels = []
    for i, class_key in enumerate(classes):
        r = meta_by_key[class_key]
        labels.append({
            "index": i,
            "class_key": class_key,
            "label_id": r["label_id"],
            "sw": r["display_sw"],
            "en": r["display_en"],
            "n_takes": int(r["n_takes"]),
        })
    (out_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")

    train_cfg = {
        "classes": len(classes), "train": len(split.train), "val": len(split.val), "test": len(split.test),
        "backbone": model.backbone, "epochs_run": len(history), "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1, "seed": seed, "min_takes": min_takes,
        "seq_len": seq_len, "feature_dim": int(index["feature_dim"].iloc[0]),
        "notes": split.notes, "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "test": None if te is None else {"acc": te["acc"], "macro_f1": te["macro_f1"], "top3": te["top3"]},
    }
    (out_dir / "train_config.json").write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_json(reports_dir / "training_history.json", orient="records", indent=2)
    print(f"[train] best epoch={best_epoch} val_f1={best_f1:.3f}")
    if te is not None:
        print(f"[train] TEST acc={te['acc']:.3f} macro_f1={te['macro_f1']:.3f} top3={te['top3']:.3f}")
    print(f"[train] artifacts -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
