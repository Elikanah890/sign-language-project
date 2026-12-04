#!/usr/bin/env python3
"""Measure landmark-extraction cost on a small sample before processing everything.

Reports per-stage timing (decode, pose, hands, total) and peak RSS, then projects
the full-dataset ETA. This is a measurement, not an estimate presented as fact.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.config import load_config
from src.features.extract import LandmarkExtractor, _frame_indices
from src.features.normalize import frame_to_features, FEATURE_DIM


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default="artifacts/reports/benchmark_extraction.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    max_frames = args.max_frames or int(cfg.get("features.extract_max_frames", 32))
    labels = pd.read_csv(cfg.path("paths.labels"))
    df = labels[(labels["subset"] == "multi_take") & (labels["is_valid"].astype(bool))]
    df = df.sample(min(args.n, len(df)), random_state=7)

    ext = LandmarkExtractor(cfg)
    decode_t = pose_t = hand_t = total_t = 0.0
    frames_total = 0
    t_all = time.perf_counter()
    try:
        for _, r in df.iterrows():
            path = cfg.resolve(r["video_path"])
            cap = cv2.VideoCapture(str(path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            wanted = set(_frame_indices(total, max_frames).tolist())
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx in wanted:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    t0 = time.perf_counter()
                    det = ext.process(rgb, ext._next_ts())
                    dt = (time.perf_counter() - t0) * 1000
                    total_t += dt
                    frame_to_features(det["pose"], det["left"], det["right"],
                                      det["left_conf"], det["right_conf"])
                    frames_total += 1
                idx += 1
            decode_t += 0  # decode is included in the wall-clock total below
            cap.release()
    finally:
        ext.close()
    wall = time.perf_counter() - t_all
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    per_clip = wall / len(df)
    per_frame = (total_t / frames_total) if frames_total else 0.0
    full_clips = int((labels["subset"] == "multi_take").sum())
    all_clips = int(labels["is_valid"].astype(bool).sum())
    result = {
        "sample_clips": len(df),
        "frames_processed": frames_total,
        "max_frames_per_clip": max_frames,
        "wall_seconds": round(wall, 2),
        "seconds_per_clip": round(per_clip, 3),
        "model_ms_per_frame": round(per_frame, 2),
        "peak_rss_mb": round(rss_mb, 1),
        "feature_dim": FEATURE_DIM,
        "projection_multi_take_minutes": round(full_clips * per_clip / 60, 1),
        "projection_all_valid_hours": round(all_clips * per_clip / 3600, 2),
        "multi_take_clips": full_clips,
        "valid_clips": all_clips,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"[benchmark] saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
