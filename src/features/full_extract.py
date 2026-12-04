"""Full-body (Holistic) feature extraction for the entire 6,975-sign dictionary.

MediaPipe Holistic returns Pose 33 + Face 468 + left hand 21 + right hand 21
= 543 landmarks per frame. Features are normalized by a torso/shoulder frame
(see src/features/full_normalize.py) and cached as float16 .npy sequences.

Measured on an i5-10210U: ~58 ms/frame, ~0.6 s per 10-frame clip.
Projected: ~1.5-2 h for 6,975 clips.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import load_config, ensure_dirs
from src.features.full_normalize import FULL_FEATURE_DIM, frame_to_features_full
from src.features.extract import _frame_indices


def _fallback(pose):
    if pose is None:
        return None, None
    l_sh, r_sh = pose[11, :2], pose[12, :2]
    l_hip, r_hip = pose[23, :2], pose[24, :2]
    mid = ((l_sh + r_sh) / 2.0).astype(np.float32)
    torso = float(np.linalg.norm(((l_hip + r_hip) / 2.0) - mid))
    shoulder = float(np.linalg.norm(r_sh - l_sh))
    scale = max(torso, shoulder * 1.3)
    if scale < 0.1:
        return None, None
    return mid, scale


def _lm(obj, keep: int):
    if obj is None:
        return None
    return np.array([[p.x, p.y, p.z, getattr(p, "visibility", 1.0)] for p in obj.landmark], np.float32)


def extract_video(path: Path, holistic, max_frames: int) -> tuple[np.ndarray, dict]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError("cannot open video")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if total <= 0:
        cap.release()
        raise IOError("empty video")
    wanted = set(_frame_indices(total, max_frames).tolist())

    feats = []
    n_pose = n_face = n_hands = 0
    last_origin = last_scale = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)
            pose = _lm(res.pose_landmarks, 33)
            face = _lm(res.face_landmarks, 468)
            left = _lm(res.left_hand_landmarks, 21)
            right = _lm(res.right_hand_landmarks, 21)

            vec = frame_to_features_full(
                None if pose is None else pose[:, :4],
                None if face is None else face[:, :3],
                None if left is None else left[:, :3],
                None if right is None else right[:, :3],
                1.0 if left is not None else 0.0,
                1.0 if right is not None else 0.0,
                fallback_origin=last_origin,
                fallback_scale=last_scale,
            )
            if pose is not None:
                n_pose += 1
                o, s = _fallback(pose)
                if o is not None:
                    last_origin, last_scale = o, s
            if face is not None:
                n_face += 1
            if left is not None or right is not None:
                n_hands += 1
            feats.append(vec)
        idx += 1
    cap.release()

    if not feats:
        raise IOError("no frames decoded")
    arr = np.stack(feats).astype(np.float16)
    return arr, {
        "n_frames": len(feats),
        "total_frames": total,
        "fps": round(fps, 3),
        "detected_pose_frames": n_pose,
        "detected_face_frames": n_face,
        "detected_hand_frames": n_hands,
    }


def _relpath(sign_id: str, video_rel: str) -> Path:
    digest = hashlib.sha1(video_rel.encode("utf-8")).hexdigest()[:16]
    return Path(sign_id) / f"{digest}.npy"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract full-body Holistic features")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    out_dir = cfg.path("paths.features_full")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_frames = args.max_frames or int(cfg.get("features.full_extract_max_frames", 10))

    labels = pd.read_csv(cfg.path("paths.labels"))
    labels = labels[labels["is_valid"].astype(bool)].copy()
    labels["gloss"] = labels["display_en"].fillna("")
    labels = (
        labels.sort_values(["sign_key", "take_rank"])
        .drop_duplicates("sign_key", keep="first")
        .reset_index(drop=True)
    )

    index_path = out_dir / "features_index.csv"
    done: set[str] = set()
    old = None
    if index_path.exists() and not args.overwrite:
        old = pd.read_csv(index_path)
        done = set(old.loc[old["status"] == "ok", "video_path"].astype(str))
    df = labels[~labels["video_path"].astype(str).isin(done)].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    if df.empty:
        print("[full-extract] nothing to do")
        return 0

    import mediapipe as mp
    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    print(f"[full-extract] {len(df)} clips | max_frames={max_frames} | dim={FULL_FEATURE_DIM}")
    rows: list[dict] = []
    t0 = time.perf_counter()
    try:
        for _, r in tqdm(df.iterrows(), total=len(df), desc="full"):
            rel = str(Path(r["video_path"]))
            out_rel = _relpath(str(r["sign_id"]), rel)
            out_path = out_dir / out_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "video_path": rel,
                "filename": r["filename"],
                "sign_key": r["sign_key"],
                "sign_id": r["sign_id"],
                "class_key": r["class_key"],
                "label_id": r["label_id"],
                "display_sw": r["display_sw"],
                "display_en": r["gloss"],
                "n_takes": int(r["n_takes"]),
                "feature_path": str(out_rel),
                "feature_dim": FULL_FEATURE_DIM,
                "feature_version": 3,
                "status": "ok",
                "error": "",
            }
            try:
                arr, meta = extract_video(cfg.resolve(rel), holistic, max_frames)
                np.save(out_path, arr)
                row.update(meta)
            except Exception as exc:  # noqa: BLE001
                row.update({"status": "failed", "error": str(exc)[:180], "n_frames": 0})
            rows.append(row)
            if len(rows) % 50 == 0:
                _flush(rows, index_path, old)
    finally:
        holistic.close()
        _flush(rows, index_path, old)
        print(f"[full-extract] finished in {(time.perf_counter() - t0)/60:.1f} min")
    return 0


def _flush(rows: list[dict], index_path: Path, old: pd.DataFrame | None) -> None:
    if not rows:
        return
    new = pd.DataFrame(rows)
    if old is not None:
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(subset=["video_path"], keep="last")
    new.to_csv(index_path, index=False)


if __name__ == "__main__":
    raise SystemExit(main())
