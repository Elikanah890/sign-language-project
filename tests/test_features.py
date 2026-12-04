import numpy as np

from src.features.normalize import (
    FEATURE_DIM,
    LEFT_PRESENT,
    RIGHT_PRESENT,
    frame_to_features,
    resample_sequence,
)


def make_pose():
    pose = np.zeros((33, 4), dtype=np.float32)
    # shoulders, elbows, wrists, hips + visibility
    pose[11] = [0.40, 0.40, 0.0, 0.99]
    pose[12] = [0.60, 0.40, 0.0, 0.99]
    pose[13] = [0.35, 0.55, 0.0, 0.9]
    pose[14] = [0.65, 0.55, 0.0, 0.9]
    pose[15] = [0.30, 0.60, 0.0, 0.9]
    pose[16] = [0.70, 0.60, 0.0, 0.9]
    pose[23] = [0.42, 0.70, 0.0, 0.8]
    pose[24] = [0.58, 0.70, 0.0, 0.8]
    return pose


def make_hand(offset):
    hand = np.zeros((21, 3), dtype=np.float32)
    for i in range(21):
        hand[i] = [offset + 0.001 * i, 0.6 + 0.002 * i, 0.0]
    hand[9] = [offset + 0.02, 0.65, 0.0]
    return hand


def test_feature_shape_and_presence():
    vec = frame_to_features(make_pose(), make_hand(0.25), make_hand(0.75))
    assert vec.shape == (FEATURE_DIM,)
    assert np.isfinite(vec).all()
    assert vec[LEFT_PRESENT] == 1.0
    assert vec[RIGHT_PRESENT] == 1.0


def test_missing_hands_are_explicit():
    vec = frame_to_features(make_pose(), None, None)
    assert vec[LEFT_PRESENT] == 0.0
    assert vec[RIGHT_PRESENT] == 0.0


def _transform(pose, left, right, scale, angle, shift):
    c, s = np.cos(angle), np.sin(angle)
    for arr in (pose, left, right):
        if arr is None:
            continue
        xy = arr[:, :2].copy()
        arr[:, 0] = scale * (c * xy[:, 0] - s * xy[:, 1]) + shift[0]
        arr[:, 1] = scale * (s * xy[:, 0] + c * xy[:, 1]) + shift[1]
        if arr is pose:
            arr[:, 2] *= scale


def test_normalization_is_scale_rotation_translation_invariant():
    base = frame_to_features(make_pose(), make_hand(0.25), make_hand(0.75))
    pose2 = make_pose().copy()
    left2 = make_hand(0.25).copy()
    right2 = make_hand(0.75).copy()
    _transform(pose2, left2, right2, scale=1.7, angle=0.25, shift=np.array([0.12, -0.05]))
    moved = frame_to_features(pose2, left2, right2)
    assert np.allclose(base, moved, atol=2e-3)


def test_resample_sequence():
    seq = np.random.randn(17, FEATURE_DIM).astype(np.float32)
    out = resample_sequence(seq, 64)
    assert out.shape == (64, FEATURE_DIM)
    assert np.isfinite(out).all()
    out2 = resample_sequence(seq[:1], 32)
    assert out2.shape == (32, FEATURE_DIM)


def test_resample_rejects_bad_shape():
    import pytest

    with pytest.raises(ValueError):
        resample_sequence(np.zeros((10, 3)), 64)
