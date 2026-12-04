"""Full-body normalization for MediaPipe Holistic landmarks.

Landmarks per frame: Pose 33 + Face 468 + left hand 21 + right hand 21 = 543.
Feature layout (1674 dims, float32):

  pose_body        33*3 =  99   shoulder/torso frame
  pose_visibility  33    =  33
  left_local       21*3 =  63   wrist-relative, hand-scale normalized
  left_present           =   1
  left_wrist_body        =   2
  left_scale             =   1
  left_conf              =   1
  right_local      21*3 =  63
  right_present          =   1
  right_wrist_body       =   2
  right_scale            =   1
  right_conf             =   1
  face_local      468*3 = 1404  head-local (nose origin, inter-ocular scale)
  face_present           =   1
  inter_hand_dist        =   1
"""
from __future__ import annotations

import numpy as np

FULL_FEATURE_DIM = 1674

L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
FACE_NOSE = 1
EYE_L, EYE_R = 33, 263
N_POSE, N_FACE, N_HAND = 33, 468, 21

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
FACE_LOCAL = slice(_OFF, _OFF + N_FACE * 3); _OFF += N_FACE * 3
FACE_PRESENT = _OFF; _OFF += 1
INTER_HAND = _OFF; _OFF += 1
assert _OFF == FULL_FEATURE_DIM

PRESENCE_INDICES = np.array([LEFT_PRESENT, RIGHT_PRESENT, FACE_PRESENT], dtype=np.int64)
_EPS = 1e-6
_MIN_TORSO = 0.12
_MIN_HAND = 0.04
_MIN_EYE = 0.01


def _as_pose(pose) -> np.ndarray | None:
    if pose is None:
        return None
    arr = np.asarray(pose, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 25 or arr.shape[1] < 4:
        return None
    return arr


def _as_face(face) -> np.ndarray | None:
    if face is None:
        return None
    arr = np.asarray(face, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < N_FACE or arr.shape[1] < 2:
        return None
    arr = arr[:N_FACE]
    if arr.shape[1] == 2:
        arr = np.concatenate([arr, np.zeros((N_FACE, 1), np.float32)], axis=1)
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


def frame_to_features_full(
    pose,
    face,
    left_hand,
    right_hand,
    left_conf: float = 1.0,
    right_conf: float = 1.0,
    fallback_origin: np.ndarray | None = None,
    fallback_scale: float | None = None,
) -> np.ndarray:
    vec = np.zeros(FULL_FEATURE_DIM, dtype=np.float32)
    pose_arr = _as_pose(pose)
    face_arr = _as_face(face)
    left = _as_hand(left_hand)
    right = _as_hand(right_hand)

    origin = fallback_origin
    scale = fallback_scale
    angle = 0.0

    if pose_arr is not None:
        l_sh, r_sh = pose_arr[L_SHOULDER], pose_arr[R_SHOULDER]
        l_hip, r_hip = pose_arr[L_HIP], pose_arr[R_HIP]
        shoulder_mid = (l_sh[:2] + r_sh[:2]) / 2.0
        hip_mid = (l_hip[:2] + r_hip[:2]) / 2.0
        torso = float(np.linalg.norm(hip_mid - shoulder_mid))
        shoulder_w = float(np.linalg.norm(r_sh[:2] - l_sh[:2]))
        if np.isfinite(torso) and torso > _MIN_TORSO:
            origin = shoulder_mid.astype(np.float32)
            scale = torso
            angle = float(np.arctan2(r_sh[1] - l_sh[1], r_sh[0] - l_sh[0]))
        elif np.isfinite(shoulder_w) and shoulder_w > 0.08:
            origin = shoulder_mid.astype(np.float32)
            scale = shoulder_w * 1.3
            angle = float(np.arctan2(r_sh[1] - l_sh[1], r_sh[0] - l_sh[0]))
        vec[POSE_VIS] = np.clip(np.nan_to_num(pose_arr[:, 3]), 0.0, 1.0)

    if origin is None or scale is None or not np.isfinite(scale) or scale <= _EPS:
        origin = np.array([0.5, 0.5], dtype=np.float32) if fallback_origin is None else fallback_origin
        scale = 0.5 if fallback_scale is None else fallback_scale
        angle = 0.0

    if pose_arr is not None:
        pts = pose_arr[:, :3].copy()
        pts_xy = _rotate_xy(pts[:, :2], angle, origin)
        body = np.concatenate([pts_xy, pts[:, 2:3]], axis=1) / scale
        vec[POSE_BODY] = np.nan_to_num(body).ravel()

    wrists: dict[str, np.ndarray | None] = {"left": None, "right": None}
    for side, hand, conf in (("left", left, left_conf), ("right", right, right_conf)):
        if hand is None:
            continue
        xy_rot = _rotate_xy(hand[:, :2], angle, origin)
        pts = np.concatenate([xy_rot, hand[:, 2:3]], axis=1)
        wrist = pts[0]
        hand_scale = float(np.linalg.norm(pts[9, :2] - wrist[:2]))
        if not np.isfinite(hand_scale) or hand_scale < _MIN_HAND:
            hand_scale = _MIN_HAND
        local = (pts - wrist) / hand_scale
        wrist_body = wrist[:2] / scale
        if side == "left":
            vec[LEFT_LOCAL] = np.nan_to_num(local).ravel()
            vec[LEFT_PRESENT] = 1.0
            vec[LEFT_WRIST_BODY] = np.nan_to_num(wrist_body)
            vec[LEFT_SCALE] = float(hand_scale / scale)
            vec[LEFT_CONF] = float(np.clip(conf, 0.0, 1.0))
        else:
            vec[RIGHT_LOCAL] = np.nan_to_num(local).ravel()
            vec[RIGHT_PRESENT] = 1.0
            vec[RIGHT_WRIST_BODY] = np.nan_to_num(wrist_body)
            vec[RIGHT_SCALE] = float(hand_scale / scale)
            vec[RIGHT_CONF] = float(np.clip(conf, 0.0, 1.0))
        wrists[side] = wrist_body

    if wrists["left"] is not None and wrists["right"] is not None:
        vec[INTER_HAND] = float(np.linalg.norm(wrists["left"] - wrists["right"]))

    if face_arr is not None:
        face_xy = _rotate_xy(face_arr[:, :2], angle, origin)
        face_pts = np.concatenate([face_xy, face_arr[:, 2:3]], axis=1)
        nose = face_pts[FACE_NOSE]
        eye_scale = float(np.linalg.norm(face_pts[EYE_L, :2] - face_pts[EYE_R, :2]))
        if not np.isfinite(eye_scale) or eye_scale < _MIN_EYE:
            lo = np.min(face_pts[:, :2], axis=0)
            hi = np.max(face_pts[:, :2], axis=0)
            eye_scale = max(float(np.linalg.norm(hi - lo)) * 0.25, _MIN_EYE)
        local = (face_pts - nose) / eye_scale
        vec[FACE_LOCAL] = np.nan_to_num(local).ravel()
        vec[FACE_PRESENT] = 1.0

    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
