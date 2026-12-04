import numpy as np

from src.features.full_normalize import (
    FACE_PRESENT,
    FULL_FEATURE_DIM,
    LEFT_PRESENT,
    RIGHT_PRESENT,
    frame_to_features_full,
)
from src.features.normalize import resample_sequence


def make_pose():
    p = np.zeros((33, 4), dtype=np.float32)
    p[11] = [0.40, 0.35, 0, 0.99]
    p[12] = [0.60, 0.35, 0, 0.99]
    p[23] = [0.42, 0.75, 0, 0.9]
    p[24] = [0.58, 0.75, 0, 0.9]
    p[13] = [0.35, 0.50, 0, 0.9]
    p[14] = [0.65, 0.50, 0, 0.9]
    p[15] = [0.30, 0.60, 0, 0.9]
    p[16] = [0.70, 0.60, 0, 0.9]
    return p


def make_hand(x):
    hand = np.array([[x + 0.001 * i, 0.55 + 0.002 * i, 0.0] for i in range(21)], dtype=np.float32)
    hand[9] = [x + 0.05, 0.60, 0.0]
    return hand


def make_face():
    f = np.zeros((468, 3), dtype=np.float32)
    for i in range(468):
        f[i] = [0.5 + (i % 12) * 0.002, 0.3 + (i % 9) * 0.002, 0.0]
    f[1] = [0.5, 0.3, 0.0]
    f[33] = [0.47, 0.29, 0.0]
    f[263] = [0.53, 0.29, 0.0]
    return f


def test_full_feature_shape_and_presence():
    v = frame_to_features_full(make_pose(), make_face(), make_hand(0.25), make_hand(0.75))
    assert v.shape == (FULL_FEATURE_DIM,)
    assert np.isfinite(v).all()
    assert v[LEFT_PRESENT] == 1 and v[RIGHT_PRESENT] == 1 and v[FACE_PRESENT] == 1


def test_full_feature_missing_face_and_hands():
    v = frame_to_features_full(make_pose(), None, None, None)
    assert v[FACE_PRESENT] == 0
    assert v[LEFT_PRESENT] == 0 and v[RIGHT_PRESENT] == 0


def test_full_normalization_invariance():
    base = frame_to_features_full(make_pose(), make_face(), make_hand(0.25), make_hand(0.75))
    p, f, l, r = make_pose().copy(), make_face().copy(), make_hand(0.25).copy(), make_hand(0.75).copy()
    scale, ang, shift = 1.6, 0.2, np.array([0.1, -0.04], np.float32)
    c, s = np.cos(ang), np.sin(ang)
    for arr in (p, f, l, r):
        xy = arr[:, :2].copy()
        arr[:, 0] = scale * (c * xy[:, 0] - s * xy[:, 1]) + shift[0]
        arr[:, 1] = scale * (s * xy[:, 0] + c * xy[:, 1]) + shift[1]
    moved = frame_to_features_full(p, f, l, r)
    assert np.allclose(base, moved, atol=3e-3)


def test_full_resample():
    seq = np.random.randn(9, FULL_FEATURE_DIM).astype(np.float32)
    out = resample_sequence(seq, 32, FULL_FEATURE_DIM)
    assert out.shape == (32, FULL_FEATURE_DIM)
    assert np.isfinite(out).all()
