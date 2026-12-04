"""Export the PyTorch checkpoint to ONNX (CPU) and verify numerical parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.training.model import SignNet


def load_checkpoint(ckpt_path: Path) -> tuple[SignNet, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SignNet(
        n_classes=int(ckpt["n_classes"]),
        hidden=int(ckpt.get("hidden", 128)),
        backbone=ckpt.get("backbone", "cnn_bigru"),
        embedding_dim=int(ckpt.get("embedding_dim", 128)),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def _default_thresholds(cfg) -> dict[str, float]:
    return {
        "min_confidence": float(cfg.get("rejection.min_confidence", 0.55)),
        "min_margin": float(cfg.get("rejection.min_margin", 0.15)),
        "max_entropy": float(cfg.get("rejection.max_entropy", 1.8)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export checkpoint to ONNX")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--quantize", action="store_true", help="also write an int8 dynamic-quantized model")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    models_dir = Path(args.out_dir) if args.out_dir else cfg.path("paths.models_dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else models_dir / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")

    model, ckpt = load_checkpoint(ckpt_path)
    seq_len = int(ckpt["seq_len"])
    feature_dim = int(ckpt["feature_dim"])
    dummy = torch.randn(1, seq_len, feature_dim)

    onnx_path = models_dir / "sign_model.onnx"
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["landmarks"],
        output_names=["logits", "embedding"],
        dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ref = model(dummy)[0].detach().numpy()
    out = sess.run(None, {"landmarks": dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - out)))
    print(f"[export] {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) max_abs_diff={diff:.2e}")
    if diff > 1e-4:
        raise SystemExit(f"ONNX parity check failed: {diff}")

    if args.quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q_path = models_dir / "sign_model_int8.onnx"
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QInt8)
        qsess = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"])
        qout = qsess.run(None, {"landmarks": dummy.numpy()})[0]
        qdiff = float(np.max(np.abs(ref - qout)))
        print(f"[export] {q_path} ({q_path.stat().st_size/1e6:.2f} MB) max_abs_diff={qdiff:.2e}")

    labels_path = models_dir / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else []
    thresh_path = models_dir / "rejection_thresholds.json"
    thresholds = (
        json.loads(thresh_path.read_text(encoding="utf-8"))
        if thresh_path.exists() else _default_thresholds(cfg)
    )
    train_cfg_path = models_dir / "train_config.json"
    train_cfg = json.loads(train_cfg_path.read_text(encoding="utf-8")) if train_cfg_path.exists() else {}

    gallery_cfg_path = models_dir / "gallery_config.json"
    gallery_cfg = (
        json.loads(gallery_cfg_path.read_text(encoding="utf-8"))
        if gallery_cfg_path.exists() else None
    )
    meta = {
        "version": "1",
        "feature_version": int(cfg.get("features.version", 1)),
        "seq_len": seq_len,
        "feature_dim": feature_dim,
        "n_classes": int(ckpt["n_classes"]),
        "backbone": ckpt.get("backbone", "cnn_bigru"),
        "labels": labels,
        "thresholds": thresholds,
        "temperature": float(thresholds.get("temperature", 1.0)),
        "train_config": train_cfg,
        "mode": "retrieval" if gallery_cfg is not None else "classifier",
        "gallery_config": gallery_cfg,
        "notes": (
            "Trained on DICTIONERY signer-only clips. Evaluation is same-signer "
            "repeatability unless a signer split was explicitly run."
        ),
    }
    (models_dir / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] meta -> {models_dir / 'model_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
