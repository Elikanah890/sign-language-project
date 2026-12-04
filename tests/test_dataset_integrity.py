from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "artifacts" / "dataset_labels.csv"
FEATURES = ROOT / "artifacts" / "landmarks_norm" / "features_index.csv"


@pytest.fixture(scope="module")
def labels():
    if not LABELS.exists():
        pytest.skip("run `python -m src.data.audit` first")
    return pd.read_csv(LABELS)


def test_only_signer_only_tree_is_used(labels):
    paths = labels["video_path"].astype(str)
    assert paths.str.startswith("data/DICTIONERY/").all()
    assert not paths.str.contains("TSL Dictionary", case=False).any()


def test_alphabet_has_26_letters(labels):
    alpha = labels[labels["subset"] == "alphabet"]
    letters = sorted(alpha["headword"].unique())
    assert letters == [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def test_class_and_label_ids_are_stable(labels):
    m = labels.drop_duplicates("class_key")[["class_key", "label_id"]]
    assert m["class_key"].is_unique
    assert m["label_id"].is_unique
    assert "sign_key" in labels.columns
    assert "sign_id" in labels.columns
    # Marker-preserving identity is finer than the word-level grouping.
    assert labels["sign_key"].nunique() >= labels["class_key"].nunique()


def test_duplicate_pointers_exist(labels):
    filenames = set(labels["filename"])
    dups = labels[labels["duplicate_of"].notna() & (labels["duplicate_of"] != "")]
    for target in dups["duplicate_of"].head(200):
        assert target in filenames


def test_cached_features_match_manifest(labels):
    if not FEATURES.exists():
        pytest.skip("run feature extraction first")
    feats = pd.read_csv(FEATURES)
    assert (feats["feature_dim"] == 169).all()
    assert (feats["feature_version"] == 1).all()
    assert (feats["status"] == "ok").any()
    # Every cached feature must belong to the signer-only tree.
    assert not feats["video_path"].str.contains("TSL Dictionary", case=False).any()
