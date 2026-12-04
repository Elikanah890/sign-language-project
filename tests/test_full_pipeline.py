import json
from pathlib import Path

import numpy as np
import pytest

from src.features.full_normalize import FULL_FEATURE_DIM

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts" / "models_full"


def _landmarks(n, x0, y0, step=0.002):
    return [{"x": x0 + (i % 7) * step, "y": y0 + (i % 5) * step, "z": 0.0, "visibility": 1.0} for i in range(n)]


def _frames(count=12):
    pose = _landmarks(33, 0.35, 0.3)
    face = _landmarks(468, 0.45, 0.25)
    left = _landmarks(21, 0.25, 0.55)
    right = _landmarks(21, 0.75, 0.55)
    return [{"pose": pose, "face": face, "left_hand": left, "right_hand": right,
             "left_conf": 1.0, "right_conf": 1.0} for _ in range(count)]


@pytest.mark.skipif(not (MODELS / "model_meta.json").exists(), reason="full model not built")
def test_full_metadata_and_faiss():
    meta = json.loads((MODELS / "model_meta.json").read_text())
    assert meta["feature_dim"] == FULL_FEATURE_DIM
    assert meta["n_classes"] >= 6000
    assert len(meta["labels"]) == meta["n_classes"]
    import faiss
    index = faiss.read_index(str(MODELS / "faiss.index"))
    assert index.ntotal == len(meta["labels"])
    assert np.load(MODELS / "gallery_embeddings.npy").shape[0] == len(meta["labels"])


@pytest.mark.skipif(not (MODELS / "sign_model.onnx").exists(), reason="full ONNX not exported")
def test_full_onnx_loads_and_recognizes():
    from src.inference import OnnxSignRecognizer
    rec = OnnxSignRecognizer(MODELS)
    assert rec.feature_dim == FULL_FEATURE_DIM
    out = rec.predict_frames(_frames())
    assert out["status"] in {"known", "unknown"}
    assert len(out["top_k"]) == 5
    assert 0.0 <= out["confidence"] <= 1.0
