#!/usr/bin/env python3
"""Offline end-to-end check: cached feature -> ONNX -> decision.

Also runs a no-hand sample through the same rejection rule. Useful after
`make export` to prove the served artifact works before starting the UI.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.features.normalize import FEATURE_DIM
from src.inference import OnnxSignRecognizer


def main() -> int:
    cfg = load_config()
    models_dir = cfg.path("paths.models_dir")
    rec = OnnxSignRecognizer(models_dir)
    feats_dir = cfg.path("paths.features_full") if rec.feature_dim == 1674 else cfg.path("paths.features_dir")
    index = pd.read_csv(feats_dir / "features_index.csv")
    index = index[index["status"] == "ok"]

    # Pick a few classes present in the model.
    model_keys = {c["class_key"] for c in rec.labels}
    rows = index[index["class_key"].isin(model_keys)].sample(min(5, len(index)), random_state=3)
    if rows.empty:
        print("[e2e] no cached feature overlaps the model classes")
        return 1

    correct = 0
    for _, r in rows.iterrows():
        arr = np.load(feats_dir / r["feature_path"]).astype(np.float32)
        t0 = time.perf_counter()
        out = rec.predict_features(arr)
        ms = (time.perf_counter() - t0) * 1000
        hit = out["prediction"]["class_key"] == r["class_key"]
        correct += int(hit)
        print(f"{r['filename'][:42]:42s} -> {out['prediction']['sw'][:16]:16s} "
              f"{out['status']:7s} conf={out['confidence']:.2f} {ms:.1f} ms "
              f"{'OK' if hit else 'MISS'}")

    no_hand = np.zeros((64, rec.feature_dim), dtype=np.float32)
    out = rec.predict_features(no_hand)
    print(f"no-hand sequence -> status={out['status']} conf={out['confidence']:.2f}")

    meta = json.loads((models_dir / "model_meta.json").read_text(encoding="utf-8"))
    print(f"[e2e] classes={meta['n_classes']} seq_len={meta['seq_len']} "
          f"thresholds={meta['thresholds']}")
    print(f"[e2e] sample accuracy {correct}/{len(rows)} (cached training-clip sanity check)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
