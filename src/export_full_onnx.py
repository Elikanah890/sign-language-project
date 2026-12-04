"""Export the full-body encoder to ONNX and write serving metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.config import load_config
from src.features.full_normalize import FULL_FEATURE_DIM
from src.training.full_model import FullSignNet


class EncoderOnly(nn.Module):
    def __init__(self, model: FullSignNet):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.encode(x)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    models_dir = cfg.path("paths.models_full")
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(models_dir / "best.pt", map_location="cpu", weights_only=False)
    model = FullSignNet(n_classes=int(ckpt["n_classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    seq_len = int(ckpt["seq_len"])

    wrapper = EncoderOnly(model).eval()
    dummy = torch.randn(1, seq_len, FULL_FEATURE_DIM)
    onnx_path = models_dir / "sign_model.onnx"
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["landmarks"],
        output_names=["embedding"],
        dynamic_axes={"landmarks": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ref = wrapper(dummy).detach().numpy()
    out = sess.run(None, {"landmarks": dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - out)))
    print(f"[full-export] {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) diff={diff:.2e}")
    if diff > 1e-4:
        raise SystemExit("ONNX parity failed")

    labels = json.loads((models_dir / "labels.json").read_text(encoding="utf-8")) if (models_dir / "labels.json").exists() else []
    gal_cfg_path = models_dir / "gallery_config.json"
    gal_cfg = json.loads(gal_cfg_path.read_text(encoding="utf-8")) if gal_cfg_path.exists() else {}
    train_cfg_path = models_dir / "train_config.json"
    train_cfg = json.loads(train_cfg_path.read_text(encoding="utf-8")) if train_cfg_path.exists() else {}

    meta = {
        "version": "2-full",
        "feature_version": 3,
        "seq_len": seq_len,
        "feature_dim": FULL_FEATURE_DIM,
        "n_classes": int(ckpt["n_classes"]),
        "arch": "full",
        "mode": "retrieval",
        "labels": labels,
        "temperature": 1.0,
        "thresholds": {
            "sim_threshold": float(gal_cfg.get("sim_threshold", 0.95)),
            "margin_threshold": float(gal_cfg.get("margin_threshold", 0.0)),
        },
        "gallery_config": gal_cfg,
        "train_config": train_cfg,
        "notes": (
            "Full-body Pose+Face+Hands encoder, P-K/ArcFace trained on the 6,975-sign "
            "one-shot dictionary; FAISS retrieval with a 0.95 similarity threshold."
        ),
    }
    (models_dir / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[full-export] meta -> {models_dir / 'model_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
