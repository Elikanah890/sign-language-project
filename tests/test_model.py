import torch

from src.features.normalize import FEATURE_DIM
from src.training.model import SignNet, count_parameters


def test_forward_shapes_all_backbones():
    x = torch.randn(4, 64, FEATURE_DIM)
    for backbone in ("cnn_bigru", "bigru", "cnn"):
        model = SignNet(n_classes=26, backbone=backbone, hidden=64, embedding_dim=32, dropout=0.1)
        logits, emb = model(x)
        assert logits.shape == (4, 26)
        assert emb.shape == (4, 32)
        assert torch.isfinite(logits).all()
        # embeddings are L2 normalized
        norms = emb.norm(dim=1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-4)


def test_model_is_small_enough_for_cpu():
    model = SignNet(n_classes=586, backbone="cnn_bigru")
    assert count_parameters(model) < 2_000_000
