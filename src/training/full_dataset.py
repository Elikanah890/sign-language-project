"""Dataset + heavy augmentation for 6,975-class full-body sign retrieval."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.features.full_normalize import (
    FACE_LOCAL,
    FACE_PRESENT,
    FULL_FEATURE_DIM,
    INTER_HAND,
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
)
from src.features.normalize import resample_sequence


@dataclass
class FullAugmentConfig:
    translate: float = 0.03
    scale: float = 0.06
    rotate_deg: float = 8.0
    noise: float = 0.006
    frame_dropout: float = 0.12
    time_warp: float = 0.20
    pose_dropout: float = 0.15
    hand_dropout: float = 0.08
    face_dropout: float = 0.08
    enabled: bool = True


def _rotate_block(seq: np.ndarray, sl: slice, angle: float) -> None:
    block = seq[:, sl]
    c, s = np.cos(angle), np.sin(angle)
    x, y = block[:, 0::3].copy(), block[:, 1::3].copy()
    block[:, 0::3] = c * x - s * y
    block[:, 1::3] = s * x + c * y


def augment_full(seq: np.ndarray, rng: np.random.Generator, cfg: FullAugmentConfig) -> np.ndarray:
    if not cfg.enabled:
        return seq
    out = seq.copy()
    t = out.shape[0]

    margin = int(cfg.time_warp * t)
    if margin > 1:
        start = int(rng.integers(0, margin))
        end = int(rng.integers(t - margin, t))
        start, end = min(start, t - 2), max(end, start + 2)
        out = resample_sequence(out[start:end], t, FULL_FEATURE_DIM)

    angle = np.deg2rad(float(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg)))
    scale = float(rng.uniform(1.0 - cfg.scale, 1.0 + cfg.scale))
    shift = rng.normal(0.0, cfg.translate, size=2).astype(np.float32)

    _rotate_block(out, POSE_BODY, angle)
    _rotate_block(out, LEFT_LOCAL, angle)
    _rotate_block(out, RIGHT_LOCAL, angle)
    _rotate_block(out, FACE_LOCAL, angle)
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
        out += noise

    # Emulate a close-up camera where the torso leaves the frame.
    if cfg.pose_dropout > 0 and rng.random() < cfg.pose_dropout:
        out[:, POSE_BODY] = 0.0
        out[:, POSE_VIS] = 0.0
        out[:, LEFT_WRIST_BODY] = 0.0
        out[:, RIGHT_WRIST_BODY] = 0.0
        out[:, INTER_HAND] = 0.0

    if cfg.hand_dropout > 0 and rng.random() < cfg.hand_dropout:
        sl = LEFT_LOCAL if rng.random() < 0.5 else RIGHT_LOCAL
        pres = LEFT_PRESENT if sl == LEFT_LOCAL else RIGHT_PRESENT
        wrist = LEFT_WRIST_BODY if sl == LEFT_LOCAL else RIGHT_WRIST_BODY
        sc = LEFT_SCALE if sl == LEFT_LOCAL else RIGHT_SCALE
        conf = LEFT_CONF if sl == LEFT_LOCAL else RIGHT_CONF
        out[:, sl] = 0.0
        out[:, pres] = 0.0
        out[:, wrist] = 0.0
        out[:, sc] = 0.0
        out[:, conf] = 0.0

    if cfg.face_dropout > 0 and rng.random() < cfg.face_dropout:
        out[:, FACE_LOCAL] = 0.0
        out[:, FACE_PRESENT] = 0.0

    if cfg.frame_dropout > 0:
        n_drop = int(round(cfg.frame_dropout * t))
        if n_drop > 0:
            idx = rng.choice(t, size=n_drop, replace=False)
            out[idx, :] = 0.0
            out[np.ix_(idx, PRESENCE_INDICES)] = 0.0

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class FullFeatureDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        classes: list[str],
        features_dir: Path,
        seq_len: int = 32,
        training: bool = False,
        aug: FullAugmentConfig | None = None,
        seed: int = 0,
        eval_augment: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.features_dir = Path(features_dir)
        self.seq_len = seq_len
        self.training = training
        self.eval_augment = eval_augment
        self.aug = aug or FullAugmentConfig(enabled=training)
        if eval_augment:
            self.aug.enabled = True
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        arr = np.load(self.features_dir / row["feature_path"]).astype(np.float32)
        if arr.ndim != 2 or arr.shape[1] != FULL_FEATURE_DIM:
            raise ValueError(f"bad full feature shape {arr.shape} for {row['feature_path']}")
        use_aug = self.training or self.eval_augment
        if use_aug:
            rng = self.rng
            if not self.training and "view_seed" in row.index:
                rng = np.random.default_rng(int(row["view_seed"]))
            arr = augment_full(arr, rng, self.aug)
        seq = resample_sequence(arr, self.seq_len, FULL_FEATURE_DIM)
        label = self.class_to_idx[row["sign_key"]]
        return torch.from_numpy(seq), label


class PKBatchSampler:
    """P classes × K augmented views per step. Works with 1 clip per class."""

    def __init__(self, class_rows: dict[int, int], p: int, k: int, steps: int, seed: int = 42):
        self.classes = list(class_rows.keys())
        self.class_rows = class_rows
        self.p = p
        self.k = k
        self.steps = steps
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            pick = self.rng.choice(self.classes, size=min(self.p, len(self.classes)), replace=False)
            batch: list[int] = []
            for cls in pick:
                batch.extend([self.class_rows[int(cls)]] * self.k)
            yield batch
