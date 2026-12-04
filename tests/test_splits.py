import numpy as np
import pandas as pd

from src.data.splits import build_repeatability_splits


def synthetic_index(n_classes=12, takes=2, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_classes):
        for t in range(takes):
            rows.append({
                "video_path": f"data/DICTIONERY/c{c}/t{t}.mp4",
                "filename": f"c{c} (t{t}).mp4",
                "class_key": f"class{c}|",
                "label_id": f"class{c}",
                "display_sw": f"class{c}",
                "display_en": "",
                "take_rank": t,
                "n_takes": takes,
                "subset": "multi_take",
                "feature_path": f"class{c}/{c}_{t}.npy",
                "status": "ok",
                "feature_dim": 169,
            })
    return pd.DataFrame(rows)


def test_no_recording_leakage_between_splits():
    split = build_repeatability_splits(synthetic_index(), min_takes=2)
    train_paths = set(split.train["video_path"])
    val_paths = set(split.val["video_path"])
    test_paths = set(split.test["video_path"])
    assert not (train_paths & test_paths)
    assert not (train_paths & val_paths)
    assert not (val_paths & test_paths)
    assert not (set(split.train["feature_path"]) & set(split.test["feature_path"]))


def test_every_class_has_a_training_recording():
    split = build_repeatability_splits(synthetic_index(), min_takes=2)
    assert set(split.classes) == set(split.train["class_key"])
    for c in split.classes:
        assert (split.train["class_key"] == c).sum() >= 1


def test_val_and_test_are_class_disjoint():
    split = build_repeatability_splits(synthetic_index(), min_takes=2)
    assert not (set(split.val["class_key"]) & set(split.test["class_key"]))
