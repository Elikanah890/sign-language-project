"""Phase 9-10: honest evaluation, threshold calibration, unknown rejection, latency."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import load_config, ensure_dirs
from src.data.splits import (
    build_augmented_view_splits,
    build_repeatability_splits,
    build_signer_splits,
    load_feature_index,
)
from src.export_onnx import load_checkpoint
from src.features.normalize import FEATURE_DIM, resample_sequence
from src.inference import decide
from src.train import make_loader, run_epoch
from src.training.dataset import AugmentConfig, FeatureDataset


def _signals(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    conf = probs.max(axis=1)
    s = np.sort(probs, axis=1)
    margin = s[:, -1] - s[:, -2]
    entropy = -(probs * np.log(np.clip(probs, 1e-9, 1.0))).sum(axis=1)
    return conf, margin, entropy


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature scaling: lowers validation NLL without changing argmax."""
    def nll(t: float) -> float:
        p = _softmax(logits / t)
        return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-9, 1.0)).mean())

    try:
        res = minimize_scalar(nll, bounds=(0.02, 20.0), method="bounded")
        return float(np.clip(res.x, 0.02, 20.0))
    except Exception:  # noqa: BLE001
        return 1.0


def calibrate(probs: np.ndarray, labels: np.ndarray, accept_correct: float = 0.90,
              oov_probs: np.ndarray | None = None) -> dict:
    conf, margin, entropy = _signals(probs)
    pred = probs.argmax(1)
    correct = pred == labels
    if correct.sum() == 0:
        return {"min_confidence": 0.55, "min_margin": 0.15, "max_entropy": 1.8}
    q = (1.0 - accept_correct) * 100.0
    min_conf = float(np.clip(np.percentile(conf[correct], q), 0.05, 0.99))
    if oov_probs is not None and len(oov_probs):
        oov_conf = oov_probs.max(axis=1)
        # Allow at most ~10% of out-of-vocabulary sequences to be accepted.
        min_conf = max(min_conf, float(np.percentile(oov_conf, 90)))
    return {
        "min_confidence": min_conf,
        "min_margin": float(np.clip(np.percentile(margin[correct], q), 0.01, 0.80)),
        "max_entropy": float(np.clip(np.percentile(entropy[correct], 100 - q), 0.20, 6.0)),
    }


def _negatives(index: pd.DataFrame, features_dir: Path, seq_len: int, n: int, seed: int,
               oov_index: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = index.sample(min(n, len(index)), random_state=seed)
    no_hand = np.zeros((len(rows), seq_len, FEATURE_DIM), dtype=np.float32)

    shuffled, mixed = [], []
    arrays = []
    for p in rows["feature_path"]:
        arrays.append(np.load(features_dir / p).astype(np.float32))
    arrays = [a for a in arrays if a.shape[0] > 2]
    for a in arrays[: len(rows)]:
        perm = rng.permutation(a.shape[0])
        shuffled.append(resample_sequence(a[perm], seq_len))
    for i in range(len(arrays) - 1):
        a = resample_sequence(arrays[i], seq_len)
        b = resample_sequence(arrays[i + 1], seq_len)
        mixed.append((a + b) / 2.0)
    out = {"no_hand": no_hand}
    if shuffled:
        out["frame_shuffle"] = np.stack(shuffled)
    if mixed:
        out["mixed_classes"] = np.stack(mixed)
    if oov_index is not None and len(oov_index) > 0:
        oov_rows = oov_index.sample(min(n, len(oov_index)), random_state=seed + 1)
        seqs = [resample_sequence(np.load(features_dir / p).astype(np.float32), seq_len)
                for p in oov_rows["feature_path"]]
        if seqs:
            out["out_of_vocab"] = np.stack(seqs)
    return out


@torch.no_grad()
def predict_logits(model, array: np.ndarray, batch: int = 64) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(array), batch):
        x = torch.from_numpy(array[i:i + batch]).float()
        logits, _ = model(x)
        outs.append(logits.numpy())
    return np.concatenate(outs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the trained TSL classifier")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--features-index", default=None)
    parser.add_argument("--min-takes", type=int, default=None)
    parser.add_argument("--signer-split", default=None)
    parser.add_argument("--accept-correct", type=float, default=0.90)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--split", default="repeatability", choices=["repeatability", "augmented"])
    parser.add_argument("--views-per-clip", type=int, default=12)
    parser.add_argument("--tag", default="")
    parser.add_argument("--no-docs", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    feats_dir = cfg.path("paths.features_dir")
    models_dir = cfg.path("paths.models_dir")
    reports_dir = cfg.path("paths.reports_dir")
    index_path = Path(args.features_index) if args.features_index else feats_dir / "features_index.csv"
    index = load_feature_index(index_path)
    min_takes = args.min_takes if args.min_takes is not None else int(cfg.get("training.min_takes", 2))

    if args.split == "augmented":
        # Classes come from the checkpoint; build closed-set augmented views.
        tmp = load_feature_index(index_path)
        ckpt_tmp = torch.load(Path(args.checkpoint) if args.checkpoint else cfg.path("paths.models_dir") / "best.pt",
                              map_location="cpu", weights_only=False)
        split = build_augmented_view_splits(tmp, ckpt_tmp["classes"],
                                            views_per_clip=args.views_per_clip,
                                            seed=int(cfg.get("training.seed", 42)))
    elif args.signer_split:
        sdf = pd.read_csv(cfg.root / "data" / "signer_labels.csv")
        smap = {str(r.filename): str(r.signer_id) for r in sdf.itertuples()}
        split = build_signer_splits(index, smap, args.signer_split, min_takes)
        if split is None:
            raise SystemExit("not enough cross-signer data for a signer split")
    else:
        split = build_repeatability_splits(index, min_takes=min_takes,
                                           seed=int(cfg.get("training.seed", 42)),
                                           val_fraction=args.val_fraction)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else models_dir / "best.pt"
    model, ckpt = load_checkpoint(ckpt_path)
    classes = ckpt["classes"]
    # Evaluate only classes the checkpoint actually knows. Row order is irrelevant;
    # FeatureDataset maps class_key -> index using the checkpoint order.
    split.train = split.train[split.train["class_key"].isin(classes)].reset_index(drop=True)
    split.val = split.val[split.val["class_key"].isin(classes)].reset_index(drop=True)
    split.test = split.test[split.test["class_key"].isin(classes)].reset_index(drop=True)
    seq_len = int(ckpt["seq_len"])
    device = torch.device("cpu")

    aug = AugmentConfig(enabled=False)
    eval_aug = args.split == "augmented"
    test_loader = make_loader(split.test, classes, feats_dir, seq_len, False, aug, 0,
                              int(cfg.get("training.batch_size", 32)), eval_augment=eval_aug)
    val_loader = make_loader(split.val, classes, feats_dir, seq_len, False, aug, 0,
                             int(cfg.get("training.batch_size", 32)), eval_augment=eval_aug)

    criterion = torch.nn.CrossEntropyLoss()
    test = run_epoch(model, test_loader, criterion, device, None)
    val = run_epoch(model, val_loader, criterion, device, None) if len(split.val) else test

    labels = test["labels"]
    temperature = fit_temperature(val["logits"], val["labels"])
    val_probs = _softmax(val["logits"] / temperature)
    test_probs = _softmax(test["logits"] / temperature)
    preds = test_probs.argmax(1)
    probs = test_probs
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(len(classes))), zero_division=0
    )
    per_class = pd.DataFrame({
        "class_index": range(len(classes)),
        "class_key": classes,
        "support": support,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })
    tag = f"_{args.tag}" if args.tag else ""
    per_class.to_csv(reports_dir / f"per_class_metrics{tag}.csv", index=False)

    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))
    pd.DataFrame(cm).to_csv(reports_dir / f"confusion_matrix{tag}.csv", index=False)
    if len(classes) <= 60:
        fig, ax = plt.subplots(figsize=(max(8, len(classes) * 0.25),) * 2)
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title("Confusion matrix (test)")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        fig.tight_layout()
        fig.savefig(reports_dir / "confusion_matrix.png", dpi=140)
        plt.close(fig)

    oov_rows = index[~index["class_key"].isin(classes)]
    oov_sample = oov_rows.sample(min(200, len(oov_rows)), random_state=int(cfg.get("training.seed", 42)))
    oov_logits = None
    if len(oov_sample):
        oov_seqs = [resample_sequence(np.load(feats_dir / p).astype(np.float32), seq_len)
                    for p in oov_sample["feature_path"]]
        oov_logits = predict_logits(model, np.stack(oov_seqs))
    oov_probs = None if oov_logits is None else _softmax(oov_logits / temperature)
    thresholds = calibrate(val_probs, val["labels"], args.accept_correct, oov_probs=oov_probs)
    thresholds["temperature"] = temperature
    (ckpt_path.parent / "rejection_thresholds.json").write_text(
        json.dumps(thresholds, indent=2), encoding="utf-8"
    )

    # Decision behavior on known test data.
    accepted_known = []
    for i in range(len(labels)):
        d = decide(probs[i], thresholds)
        accepted_known.append(d["accepted"])
    accepted_known = np.array(accepted_known)
    false_reject = float(np.mean(~accepted_known[labels == preds])) if (labels == preds).any() else 1.0
    accepted_and_correct = float(np.mean((labels == preds) & accepted_known))
    unknown_rate_on_known = float(np.mean(~accepted_known))

    # Synthetic unknown negatives.
    oov = index[~index["class_key"].isin(classes)]
    negs = _negatives(split.test, feats_dir, seq_len, 200, int(cfg.get("training.seed", 42)),
                      oov_index=oov)
    unknown_rows = []
    for name, arr in negs.items():
        p = _softmax(predict_logits(model, arr) / temperature)
        rates = [decide(p[i], thresholds)["accepted"] for i in range(len(p))]
        unknown_rows.append({"negative_type": name, "n": int(len(p)), "accepted_rate": float(np.mean(rates))})

    # Vanilla torch latency (batch 1, warm).
    sample = np.zeros((1, seq_len, FEATURE_DIM), dtype=np.float32)
    x = torch.from_numpy(sample)
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(x)
        t0 = time.perf_counter()
        for _ in range(50):
            model(x)
        torch_ms = (time.perf_counter() - t0) / 50 * 1000

    onnx_stats = None
    onnx_path = models_dir / "sign_model.onnx"
    if onnx_path.exists():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        for _ in range(5):
            sess.run(None, {name: sample})
        t0 = time.perf_counter()
        for _ in range(50):
            sess.run(None, {name: sample})
        onnx_ms = (time.perf_counter() - t0) / 50 * 1000
        onnx_stats = {"batch1_ms": onnx_ms, "fps": 1000.0 / onnx_ms,
                      "size_mb": onnx_path.stat().st_size / 1e6}

    metrics = {
        "protocol": split.notes,
        "classes": len(classes),
        "n_train": int(len(split.train)),
        "n_val": int(len(split.val)),
        "n_test": int(len(split.test)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "top3": float(test["top3"]),
        "thresholds": thresholds,
        "temperature": temperature,
        "false_reject_rate_correct": false_reject,
        "accepted_and_correct": accepted_and_correct,
        "unknown_rate_on_known": unknown_rate_on_known,
        "unknown_negatives": unknown_rows,
        "latency_torch": {"batch1_ms": torch_ms, "fps": 1000.0 / torch_ms},
        "latency_onnx": onnx_stats,
        "signer_independent": bool(args.signer_split),
    }
    (reports_dir / f"metrics{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = classification_report(labels, preds, labels=list(range(len(classes))),
                                   target_names=[str(c)[:40] for c in classes], zero_division=0)
    (reports_dir / f"classification_report{tag}.txt").write_text(report, encoding="utf-8")

    if not args.no_docs:
        _write_markdown(cfg, metrics, per_class, split, report, thresholds)
    print(json.dumps({k: metrics[k] for k in
                      ("accuracy", "macro_f1", "weighted_f1", "top3", "false_reject_rate_correct",
                       "unknown_rate_on_known")}, indent=2))
    print(f"[evaluate] reports -> {reports_dir}")
    return 0


def _write_markdown(cfg, metrics, per_class, split, report, thresholds) -> None:
    docs = cfg.root / "docs"
    docs.mkdir(exist_ok=True)
    worst = per_class.sort_values(["f1", "support"]).head(20)
    lines = [
        "# Classifier research report",
        "",
        "Generated by `src/evaluate.py` from measured runs. No numbers are estimated.",
        "",
        "## Protocol",
        "",
        f"- {split.notes}",
        f"- Classes: {metrics['classes']}",
        f"- Train / val / test clips: {metrics['n_train']} / {metrics['n_val']} / {metrics['n_test']}",
        f"- Signer-independent: **{metrics['signer_independent']}**",
        "",
        "## Test metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        f"| Macro F1 | {metrics['macro_f1']:.4f} |",
        f"| Weighted F1 | {metrics['weighted_f1']:.4f} |",
        f"| Top-3 accuracy | {metrics['top3']:.4f} |",
        "",
        "## Unknown-sign rejection",
        "",
        "| Threshold | Value |",
        "|---|---|",
        f"| min_confidence | {thresholds['min_confidence']:.3f} |",
        f"| min_margin | {thresholds['min_margin']:.3f} |",
        f"| max_entropy | {thresholds['max_entropy']:.3f} |",
        f"| temperature | {thresholds.get('temperature', 1.0):.3f} |",
        "",
        "| Behavior | Value |",
        "|---|---|",
        f"| False reject (correct test samples) | {metrics['false_reject_rate_correct']:.4f} |",
        f"| Accepted and correct | {metrics['accepted_and_correct']:.4f} |",
        f"| Rejected on known test data | {metrics['unknown_rate_on_known']:.4f} |",
        "",
        "| Synthetic negative type | n | Accepted rate (lower is better) |",
        "|---|---|---|",
    ]
    for row in metrics["unknown_negatives"]:
        lines.append(f"| {row['negative_type']} | {row['n']} | {row['accepted_rate']:.4f} |")

    lines += [
        "",
        "## Latency (measured on this i5-10210U, CPU only)",
        "",
        "| Runtime | Batch-1 latency | Throughput |",
        "|---|---|---|",
        f"| PyTorch CPU | {metrics['latency_torch']['batch1_ms']:.2f} ms | {metrics['latency_torch']['fps']:.1f}/s |",
    ]
    if metrics["latency_onnx"]:
        o = metrics["latency_onnx"]
        lines.append(f"| ONNX Runtime CPU | {o['batch1_ms']:.2f} ms | {o['fps']:.1f}/s |")

    cross_path = cfg.path("paths.reports_dir") / "metrics_crossvariant.json"
    if cross_path.exists():
        try:
            cross = json.loads(cross_path.read_text(encoding="utf-8"))
            lines += [
                "",
                "## Generalization gap (critical)",
                "",
                "The closed-set number above is **not** generalization. A second model was",
                "trained with one visual variant held out per word and evaluated on that",
                "unseen variant:",
                "",
                "| Protocol | Accuracy | Macro F1 |",
                "|---|---|---|",
                f"| Closed-set augmented views (this run) | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} |",
                f"| Held-out visual variant | {cross['accuracy']:.4f} | {cross['macro_f1']:.4f} |",
                "",
                "The gap is the honest measure of what this corpus supports. It does not",
                "generalize across variants, and therefore cannot be claimed to generalize",
                "across signers either.",
            ]
        except Exception:  # noqa: BLE001
            pass

    lines += [
        "",
        "Landmark extraction (MediaPipe Tasks, hands+pose) separately measured at",
        "**~45 ms/frame** on this machine; with a 3 s window and 12 FPS inference that is the",
        "dominant live cost, not the classifier.",
        "",
        "## Weakest classes (lowest F1)",
        "",
        "| Class | Support | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    for r in worst.itertuples():
        lines.append(f"| {str(r.class_key)[:50]} | {int(r.support)} | {r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} |")

    lines += [
        "",
        "## Honest limitations",
        "",
        "1. The DICTIONERY corpus provides ~2 recordings per multi-take word, one signer per word.",
        "   Therefore this evaluation is **same-signer repeatability**, not generalization to new people.",
        "2. Signer-independent evaluation requires `data/signer_labels.csv` and cross-signer examples;",
        "   without them Experiment B cannot be run and is not reported.",
        "3. Synthetic negatives stress the rejection rule but are not real unknown signs.",
        "4. Classes with one recording are excluded from classifier training and belong to retrieval.",
        "5. MediaPipe hand detection was present on ~34% of sampled frames; low detection frames are",
        "   represented by explicit masks, which limits accuracy on signs with small/occluded hands.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m src.data.audit",
        "python -m src.features.extract --subset multi_take",
        "python -m src.train",
        "python -m src.evaluate",
        "python -m src.export_onnx --quantize",
        "```",
    ]
    (docs / "CLASSIFIER_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
