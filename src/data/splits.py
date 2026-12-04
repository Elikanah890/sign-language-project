"""Leakage-safe splits for repeatability and (optional) signer-generalization.

Experiment A - repeatability (default):
  For every class with >= min_takes recordings, the LAST take is held out.
  Classes are split (by class, seeded) into val (15%) and test (85%).
  Training uses every earlier take of every class.
  => val and test are different *recordings* of the same signer, never frames
     from the same video. This measures repeatability, NOT generalization.

Experiment B - unseen signer:
  Only possible if data/signer_labels.csv exists. Then all clips of a signer are
  held out together. If the file is missing the function returns None and the
  caller must report that the experiment cannot be run.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    classes: list[str]
    notes: str


def load_feature_index(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["status"] == "ok"].copy()
    df["n_takes"] = df["n_takes"].astype(int)
    df["take_rank"] = df["take_rank"].astype(int)
    return df


def build_repeatability_splits(
    index: pd.DataFrame,
    min_takes: int = 2,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> SplitResult:
    df = index[index["n_takes"] >= min_takes].copy()
    if df.empty:
        raise ValueError(f"no classes with >= {min_takes} takes")

    rng = np.random.default_rng(seed)
    classes = sorted(df["class_key"].unique().tolist())
    rng.shuffle(classes)
    n_val = max(1, int(round(len(classes) * val_fraction)))
    val_classes = set(classes[:n_val])
    test_classes = set(classes[n_val:])

    train_parts, val_parts, test_parts = [], [], []
    for class_key, group in df.groupby("class_key", sort=True):
        group = group.sort_values("take_rank")
        if len(group) < 2:
            continue
        train_parts.append(group.iloc[:-1])
        held = group.iloc[[-1]]
        if class_key in val_classes:
            val_parts.append(held)
        else:
            test_parts.append(held)

    train = pd.concat(train_parts, ignore_index=True)
    val = pd.concat(val_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)

    # Keep only classes that actually have a training recording (guards partial
    # feature extraction runs and any class that failed to cache).
    included = set(train["class_key"].unique())
    classes = [c for c in classes if c in included]
    train = train[train["class_key"].isin(classes)].reset_index(drop=True)
    val = val[val["class_key"].isin(classes)].reset_index(drop=True)
    test = test[test["class_key"].isin(classes)].reset_index(drop=True)

    notes = (
        "Repeatability split: last take held out per class; classes split by class "
        f"into val={n_val} and test={len(classes) - n_val}; same signer; "
        "this is NOT signer-independent generalization."
    )
    return SplitResult(train, val, test, classes, notes)


def build_signer_splits(
    index: pd.DataFrame,
    signer_labels: dict[str, str],
    held_out_signer: str,
    min_takes: int = 2,
) -> SplitResult | None:
    """Leave-one-signer-out. Returns None when there is no cross-signer data."""
    df = index[index["n_takes"] >= min_takes].copy()
    df["signer_id"] = df["filename"].map(signer_labels)
    df = df[df["signer_id"].notna()]
    if df.empty or df["signer_id"].nunique() < 2:
        return None

    test = df[df["signer_id"] == held_out_signer]
    train = df[df["signer_id"] != held_out_signer]
    if test.empty or train.empty:
        return None
    # Use part of the training signers' data as validation (last take per class).
    val_parts, train_parts = [], []
    for _, group in train.groupby("class_key"):
        group = group.sort_values("take_rank")
        train_parts.append(group.iloc[:-1] if len(group) > 1 else group)
        if len(group) > 1:
            val_parts.append(group.iloc[[-1]])
    val = pd.concat(val_parts, ignore_index=True) if val_parts else train.head(1)
    train = pd.concat(train_parts, ignore_index=True)
    classes = sorted(set(train["class_key"]) & set(test["class_key"]))
    train = train[train["class_key"].isin(classes)]
    val = val[val["class_key"].isin(classes)]
    test = test[test["class_key"].isin(classes)]
    notes = (
        f"Leave-one-signer-out: held_out_signer={held_out_signer}. "
        f"Classes with cross-signer examples: {len(classes)} of {df['class_key'].nunique()}."
    )
    return SplitResult(train, val, test, classes, notes)


def build_augmented_view_splits(
    index: pd.DataFrame,
    classes: list[str],
    views_per_clip: int = 12,
    val_views: int = 2,
    test_views: int = 2,
    seed: int = 42,
) -> SplitResult:
    """Closed-set split over deterministic augmented views of the same clips.

    The corpus has one recording per distinct sign, so a held-out *recording* is
    impossible. This split trains and evaluates on different augmentations of the
    same clips. It measures closed-set fit and augmentation robustness ONLY; it
    is not evidence of generalization to new variants, signers or recordings.
    """
    import hashlib

    df = index[index["class_key"].isin(classes)].copy()
    if df.empty:
        raise ValueError("no rows for the requested classes")

    rows = []
    for _, r in df.iterrows():
        for v in range(views_per_clip):
            digest = hashlib.sha1(f"{seed}|{r['video_path']}|{v}".encode()).digest()
            view_seed = int.from_bytes(digest[:4], "little")
            if v >= views_per_clip - test_views:
                part = "test"
            elif v >= views_per_clip - test_views - val_views:
                part = "val"
            else:
                part = "train"
            row = r.to_dict()
            row["view_seed"] = view_seed
            row["split"] = part
            rows.append(row)
    all_rows = pd.DataFrame(rows)
    train = all_rows[all_rows["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    val = all_rows[all_rows["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
    test = all_rows[all_rows["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    notes = (
        f"Closed-set augmented-view split: {views_per_clip} views/clip, "
        f"train/val/test views = {views_per_clip - val_views - test_views}/{val_views}/{test_views}. "
        "Views of the same recording appear in every split: this is NOT generalization."
    )
    return SplitResult(train, val, test, list(classes), notes)
