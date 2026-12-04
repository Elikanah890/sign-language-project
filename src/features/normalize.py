"""Signer-invariant landmark normalization shared by training and serving.

Design goals
------------
* Remove camera distance, image position, body size and camera roll.
* Keep hand shape (wrist-relative, hand-scale normalized).
* Keep the meaningful hand/body relation (wrist position in shoulder coordinates).
* Never mirror: left and right hands stay in their own channels.
* Represent missing detections explicitly with presence flags + zero vectors.

The same function is used by:
  - offline feature extraction (src/features/extract.py)
  - the FastAPI backend when it receives browser landmarks (src/serving/main.py)
so there is no train/serve preprocessing skew.

Feature layout (FEATURE_DIM = 169), all float32:
  pose_body        8 * 3 = 24   upper-body joints in shoulder frame
  pose_visibility  8     =  8
  left_local      21 * 3 = 63   wrist-relative, hand-scale normalized
  left_present           =  1
  left_wrist_body        =  2
  left_scale             =  1
  left_conf              =  1
  right_local     21 * 3 = 63
  right_present          =  1
  right_wrist_body       =  2
  right_scale            =  1
  right_conf             =  1
  inter_hand_dist        =  1
"""
from __future__ import annotations

import numpy as np

FEATURE_VERSION = 1
POSE_INDICES = np.array([11, 12, 13, 14, 15, 16, 23, 24], dtype=np.int64)
N_POSE = len(POSE_INDICES)
N_HAND = 21

L_SHOULDER, R_SHOULDER = 0, 1
L_ELBOW, R_ELBOW = 2, 3
L_WRIST, R_WRIST = 4, 5
L_HIP, R_HIP = 6, 7

# Slice boundaries (keep in sync with the docstring above).
_OFF = 0
POSE_BODY = slice(_OFF, _OFF + N_POSE * 3); _OFF += N_POSE * 3
POSE_VIS = slice(_OFF, _OFF + N_POSE); _OFF += N_POSE
LEFT_LOCAL = slice(_OFF, _OFF + N_HAND * 3); _OFF += N_HAND * 3
LEFT_PRESENT = _OFF; _OFF += 1
LEFT_WRIST_BODY = slice(_OFF, _OFF + 2); _OFF += 2
LEFT_SCALE = _OFF; _OFF += 1
LEFT_CONF = _OFF; _OFF += 1
RIGHT_LOCAL = slice(_OFF, _OFF + N_HAND * 3); _OFF += N_HAND * 3
RIGHT_PRESENT = _OFF; _OFF += 1
RIGHT_WRIST_BODY = slice(_OFF, _OFF + 2); _OFF += 2
RIGHT_SCALE = _OFF; _OFF += 1
RIGHT_CONF = _OFF; _OFF += 1
INTER_HAND = _OFF; _OFF += 1
FEATURE_DIM = _OFF

PRESENCE_INDICES = np.array([LEFT_PRESENT, RIGHT_PRESENT], dtype=np.int64)

_EPS = 1e-6
_MIN_SHOULDER_WIDTH = 0.08
_MIN_HAND_SCALE = 0.04


def _as_pose(pose) -> np.ndarray | None:
    if pose is None:
        return None
    arr = np.asarray(pose, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 25 or arr.shape[1] < 4:
        return None
    return arr


def _as_hand(hand) -> np.ndarray | None:
    if hand is None:
        return None
    arr = np.asarray(hand, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != N_HAND or arr.shape[1] < 2:
        return None
    if arr.shape[1] == 2:
        arr = np.concatenate([arr, np.zeros((N_HAND, 1), np.float32)], axis=1)
    return arr


def _rotate_xy(xy: np.ndarray, angle: float, origin: np.ndarray) -> np.ndarray:
    c, s = np.cos(-angle), np.sin(-angle)
    x = xy[:, 0] - origin[0]
    y = xy[:, 1] - origin[1]
    return np.stack([c * x - s * y, s * x + c * y], axis=1)


def frame_to_features(
    pose,
    left_hand,
    right_hand,
    left_conf: float = 1.0,
    right_conf: float = 1.0,
    fallback_origin: np.ndarray | None = None,
    fallback_scale: float | None = None,
) -> np.ndarray:
    """Normalize one frame into a fixed-length feature vector."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    pose_arr = _as_pose(pose)
    left = _as_hand(left_hand)
    right = _as_hand(right_hand)

    origin = fallback_origin
    scale = fallback_scale
    angle = 0.0

    if pose_arr is not None:
        body = pose_arr[POSE_INDICES, :4]
        l_sh, r_sh = body[L_SHOULDER], body[R_SHOULDER]
        shoulder_width = float(np.linalg.norm(r_sh[:2] - l_sh[:2]))
        mid = (l_sh[:2] + r_sh[:2]) / 2.0
        if np.isfinite(shoulder_width) and shoulder_width > _MIN_SHOULDER_WIDTH:
            origin = mid.astype(np.float32)
            scale = shoulder_width
            angle = float(np.arctan2(r_sh[1] - l_sh[1], r_sh[0] - l_sh[0]))

        vis = body[:, 3]
        vec[POSE_VIS] = np.clip(np.nan_to_num(vis), 0.0, 1.0)

    if origin is None or scale is None or not np.isfinite(scale) or scale <= _EPS:
        # No usable pose: fall back to image-relative coordinates.
        origin = np.array([0.5, 0.5], dtype=np.float32) if fallback_origin is None else fallback_origin
        scale = 0.3 if fallback_scale is None else fallback_scale
        angle = 0.0

    if pose_arr is not None:
        pts = pose_arr[POSE_INDICES, :3].copy()
        pts_xy = _rotate_xy(pts[:, :2], angle, origin)
        body = np.concatenate([pts_xy, pts[:, 2:3]], axis=1) / scale
        vec[POSE_BODY] = np.nan_to_num(body).ravel()

    wrist_body: dict[str, np.ndarray | None] = {"left": None, "right": None}
    for side, hand, conf in (("left", left, left_conf), ("right", right, right_conf)):
        if hand is None:
            continue
        xy_rot = _rotate_xy(hand[:, :2], angle, origin)
        pts = np.concatenate([xy_rot, hand[:, 2:3]], axis=1)
        wrist = pts[0]
        hand_scale = float(np.linalg.norm(pts[9, :2] - wrist[:2]))
        if not np.isfinite(hand_scale) or hand_scale < _MIN_HAND_SCALE:
            hand_scale = _MIN_HAND_SCALE
        local = (pts - wrist) / hand_scale
        # ``_rotate_xy`` already returned coordinates centered on the body
        # origin, so do not subtract the origin a second time.
        wrist_body_pt = wrist[:2] / scale
        if side == "left":
            vec[LEFT_LOCAL] = np.nan_to_num(local).ravel()
            vec[LEFT_PRESENT] = 1.0
            vec[LEFT_WRIST_BODY] = np.nan_to_num(wrist_body_pt)
            vec[LEFT_SCALE] = float(hand_scale / scale)
            vec[LEFT_CONF] = float(np.clip(conf, 0.0, 1.0))
        else:
            vec[RIGHT_LOCAL] = np.nan_to_num(local).ravel()
            vec[RIGHT_PRESENT] = 1.0
            vec[RIGHT_WRIST_BODY] = np.nan_to_num(wrist_body_pt)
            vec[RIGHT_SCALE] = float(hand_scale / scale)
            vec[RIGHT_CONF] = float(np.clip(conf, 0.0, 1.0))
        wrist_body[side] = wrist_body_pt

    if wrist_body["left"] is not None and wrist_body["right"] is not None:
        vec[INTER_HAND] = float(np.linalg.norm(wrist_body["left"] - wrist_body["right"]))

    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def resample_sequence(features: np.ndarray, seq_len: int, feature_dim: int = FEATURE_DIM) -> np.ndarray:
    """Linearly resample a (T, D) sequence to (seq_len, D)."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != feature_dim:
        raise ValueError(f"expected (T,{feature_dim}) got {arr.shape}")
    t = arr.shape[0]
    if t == 0:
        return np.zeros((seq_len, feature_dim), dtype=np.float32)
    if t == seq_len:
        return arr.copy()
    if t == 1:
        return np.repeat(arr, seq_len, axis=0)
    src = np.linspace(0.0, t - 1.0, num=t, dtype=np.float32)
    dst = np.linspace(0.0, t - 1.0, num=seq_len, dtype=np.float32)
    out = np.empty((seq_len, feature_dim), dtype=np.float32)
    for d in range(feature_dim):
        out[:, d] = np.interp(dst, src, arr[:, d])
    if feature_dim == FEATURE_DIM:
        out[:, [LEFT_PRESENT, RIGHT_PRESENT]] = (
            out[:, [LEFT_PRESENT, RIGHT_PRESENT]] > 0.5
        ).astype(np.float32)
    return out
