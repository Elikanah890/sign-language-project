"""Cached-feature Dataset with meaning-preserving landmark augmentation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.features.normalize import (
    FEATURE_DIM,
    LEFT_CONF,
    LEFT_LOCAL,
    LEFT_PRESENT,
    LEFT_SCALE,
    LEFT_WRIST_BODY,
    POSE_BODY,
    POSE_VIS,
    PRESENCE_INDICES,
    RIGHT_CONF,
    RIGHT_LOCAL,
    RIGHT_PRESENT,
    RIGHT_SCALE,
    RIGHT_WRIST_BODY,
    INTER_HAND,
    resample_sequence,
)


@dataclass
class AugmentConfig:
    translate: float = 0.03
    scale: float = 0.05
    rotate_deg: float = 8.0
    noise: float = 0.006
    frame_dropout: float = 0.10
    time_warp: float = 0.15
    pose_dropout: float = 0.15
    hand_dropout: float = 0.05
    enabled: bool = True


def _rotate_block(seq: np.ndarray, sl: slice, points: int, angle: float) -> None:
    # ``seq[:, sl]`` is a basic-slice view; column assignment writes through.
    block = seq[:, sl]
    c, s = np.cos(angle), np.sin(angle)
    x, y = block[:, 0::3].copy(), block[:, 1::3].copy()
    block[:, 0::3] = c * x - s * y
    block[:, 1::3] = s * x + c * y


def augment_sequence(seq: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig) -> np.ndarray:
    if not cfg.enabled:
        return seq
    out = seq.copy()
    t = out.shape[0]

    # Temporal: random crop + speed jitter, then resample back to seq_len.
    margin = int(cfg.time_warp * t)
    if margin > 1:
        start = int(rng.integers(0, margin))
        end = int(rng.integers(t - margin, t))
        start, end = min(start, t - 2), max(end, start + 2)
        out = out[start:end]
        out = resample_sequence(out, t)

    angle = np.deg2rad(float(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg)))
    scale = float(rng.uniform(1.0 - cfg.scale, 1.0 + cfg.scale))
    shift = rng.normal(0.0, cfg.translate, size=2).astype(np.float32)

    _rotate_block(out, POSE_BODY, 8, angle)
    _rotate_block(out, LEFT_LOCAL, 21, angle)
    _rotate_block(out, RIGHT_LOCAL, 21, angle)
    for sl in (LEFT_WRIST_BODY, RIGHT_WRIST_BODY):
        c, s = np.cos(angle), np.sin(angle)
        x, y = out[:, sl.start].copy(), out[:, sl.start + 1].copy()
        out[:, sl.start] = c * x - s * y
        out[:, sl.start + 1] = s * x + c * y

    out[:, POSE_BODY] *= scale
    out[:, LEFT_WRIST_BODY] *= scale
    out[:, RIGHT_WRIST_BODY] *= scale
    out[:, INTER_HAND] *= scale
    out[:, LEFT_SCALE] *= scale
    out[:, RIGHT_SCALE] *= scale

    body = out[:, POSE_BODY]
    body[:, 0::3] += shift[0]
    body[:, 1::3] += shift[1]
    out[:, LEFT_WRIST_BODY] += shift
    out[:, RIGHT_WRIST_BODY] += shift

    if cfg.noise > 0:
        noise = rng.normal(0.0, cfg.noise, size=out.shape).astype(np.float32)
        noise[:, PRESENCE_INDICES] = 0.0
        out = out + noise

    # Simulate a close-up webcam where shoulders leave the frame or the pose
    # model loses the torso: keep hand shape, drop body-relative context.
    if cfg.pose_dropout > 0 and rng.random() < cfg.pose_dropout:
        out[:, POSE_BODY] = 0.0
        out[:, POSE_VIS] = 0.0
        out[:, LEFT_WRIST_BODY] = 0.0
        out[:, RIGHT_WRIST_BODY] = 0.0
        out[:, INTER_HAND] = 0.0

    # Occasionally simulate one hand being occluded/missed.
    if cfg.hand_dropout > 0 and rng.random() < cfg.hand_dropout:
        if rng.random() < 0.5:
            out[:, LEFT_LOCAL] = 0.0
            out[:, LEFT_PRESENT] = 0.0
            out[:, LEFT_WRIST_BODY] = 0.0
            out[:, LEFT_SCALE] = 0.0
            out[:, LEFT_CONF] = 0.0
        else:
            out[:, RIGHT_LOCAL] = 0.0
            out[:, RIGHT_PRESENT] = 0.0
            out[:, RIGHT_WRIST_BODY] = 0.0
            out[:, RIGHT_SCALE] = 0.0
            out[:, RIGHT_CONF] = 0.0

    if cfg.frame_dropout > 0:
        n_drop = int(round(cfg.frame_dropout * t))
        if n_drop > 0:
            idx = rng.choice(t, size=n_drop, replace=False)
            out[idx, :] = 0.0
            out[np.ix_(idx, PRESENCE_INDICES)] = 0.0

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class FeatureDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        classes: list[str],
        features_dir: Path,
        seq_len: int = 64,
        training: bool = False,
        aug: AugmentConfig | None = None,
        seed: int = 0,
        eval_augment: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.features_dir = Path(features_dir)
        self.seq_len = seq_len
        self.training = training
        self.aug = aug or AugmentConfig(enabled=training)
        self.eval_augment = eval_augment
        if eval_augment:
            self.aug.enabled = True
        self.rng = np.random.default_rng(seed)
        self._check_files()

    def _check_files(self) -> None:
        missing = [p for p in self.df["feature_path"] if not (self.features_dir / p).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} cached feature files are missing, e.g. {missing[0]}. "
                "Run: python -m src.features.extract"
            )

    def __len__(self) -> int:
        return len(self.df)

    def load_raw(self, row) -> np.ndarray:
        arr = np.load(self.features_dir / row["feature_path"]).astype(np.float32)
        if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
            raise ValueError(f"bad feature shape {arr.shape} for {row['feature_path']}")
        return arr

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        seq = self.load_raw(row)
        use_aug = self.training or self.eval_augment
        if use_aug:
            if not self.training and "view_seed" in row.index:
                rng = np.random.default_rng(int(row["view_seed"]))
            else:
                rng = self.rng
            seq = augment_sequence(seq, rng, self.aug)
        seq = resample_sequence(seq, self.seq_len)
        label = self.class_to_idx[row["class_key"]]
        return torch.from_numpy(seq), label

    def sample_weights(self) -> np.ndarray:
        counts = self.df["class_key"].map(self.df["class_key"].value_counts())
        return (1.0 / counts.to_numpy(dtype=np.float64))
