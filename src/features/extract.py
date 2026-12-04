"""Phase 4-5: extract normalized landmarks from DICTIONERY videos and cache them.

Uses the SAME MediaPipe Tasks models as the browser frontend
(pose_landmarker_lite + hand_landmarker), so training and live inference share
landmark definitions and handedness convention.

Cost on an i5-10210U: ~45 ms per processed frame (hands + pose, VIDEO mode).
With ``extract_max_frames=32`` that is ~1.5 s per 5 s clip.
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
from src.features.normalize import frame_to_features, FEATURE_DIM

POSE_IDX = [11, 12, 13, 14, 15, 16, 23, 24]


def _hand_map_tasks(result, rect: tuple[float, float, float, float] | None = None):
    """Map Tasks hand results to {'left': (21x3, conf), 'right': ...}.

    ``rect`` = (x, y, w, h) in normalized full-frame coordinates; when given,
    crop-relative landmarks are mapped back to the full frame.
    """
    out: dict[str, tuple[np.ndarray, float]] = {}
    hands = getattr(result, "hand_landmarks", None) or getattr(result, "landmarks", None) or []
    handed = getattr(result, "handedness", None) or getattr(result, "handednesses", None) or []
    for i, lm in enumerate(hands):
        label = "right"
        conf = 1.0
        if i < len(handed) and len(handed[i]) > 0:
            cat = handed[i][0]
            label = str(getattr(cat, "category_name", getattr(cat, "display_name", ""))).lower()
            conf = float(getattr(cat, "score", 1.0))
        label = "left" if label.startswith("l") else "right"
        pts = []
        for p in lm:
            if rect is not None:
                pts.append([rect[0] + float(p.x) * rect[2], rect[1] + float(p.y) * rect[3], float(p.z)])
            else:
                pts.append([float(p.x), float(p.y), float(p.z)])
        arr = np.array(pts, dtype=np.float32)
        if label in out and out[label][1] >= conf:
            continue
        out[label] = (arr, conf)
    return out


def _upper_body_crop(rgb: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray | None, tuple[float, float, float, float] | None]:
    """Crop and upscale the upper body around the pose shoulders."""
    h, w = rgb.shape[:2]
    idx = [11, 12, 13, 14, 23, 24]
    pts = pose[idx, :2]
    x0, y0 = np.min(pts, axis=0)
    x1, y1 = np.max(pts, axis=0)
    bw = max(x1 - x0, 0.15)
    bh = max(y1 - y0, 0.20)
    x0 = max(0.0, x0 - 0.20 * bw)
    x1 = min(1.0, x1 + 0.20 * bw)
    y0 = max(0.0, y0 - 0.35 * bh)
    y1 = min(1.0, y1 + 0.25 * bh)
    if x1 - x0 < 0.05 or y1 - y0 < 0.05:
        return None, None
    px0, py0 = int(x0 * w), int(y0 * h)
    px1, py1 = int(x1 * w), int(y1 * h)
    if px1 - px0 < 24 or py1 - py0 < 24:
        return None, None
    crop = rgb[py0:py1, px0:px1]
    cw, ch = crop.shape[1], crop.shape[0]
    scale = max(1.0, 320.0 / max(1, cw))
    if scale > 1.01:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    rect = (x0, y0, (x1 - x0), (y1 - y0))
    return crop, rect


def _pose_tasks(result) -> np.ndarray | None:
    poses = getattr(result, "pose_landmarks", None) or []
    if not poses:
        return None
    pts = poses[0]
    if len(pts) < 33:
        return None
    return np.array(
        [[p.x, p.y, p.z, getattr(p, "visibility", 1.0), getattr(p, "presence", 1.0)] for p in pts],
        dtype=np.float32,
    )


class LandmarkExtractor:
    """Unified extractor (MediaPipe Tasks by default, legacy Holistic optional)."""

    def __init__(self, cfg, detector: str | None = None):
        self.detector = detector or cfg.get("features.detector", "mediapipe_tasks")
        self._ts = 0
        if self.detector == "mediapipe_tasks":
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            pose_path = cfg.resolve(cfg.get("features.pose_model"))
            hand_path = cfg.resolve(cfg.get("features.hand_model"))
            for p in (pose_path, hand_path):
                if not Path(p).exists():
                    raise FileNotFoundError(f"MediaPipe task model missing: {p}")

            det = float(cfg.get("features.min_detection_confidence", 0.3))
            trk = float(cfg.get("features.min_tracking_confidence", 0.3))
            self._mp = mp
            self._hand = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(hand_path)),
                    num_hands=2,
                    running_mode=vision.RunningMode.VIDEO,
                    min_hand_detection_confidence=det,
                    min_hand_presence_confidence=det,
                    min_tracking_confidence=trk,
                )
            )
            self._pose = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
                    num_poses=1,
                    running_mode=vision.RunningMode.VIDEO,
                    min_pose_detection_confidence=det,
                    min_pose_presence_confidence=det,
                    min_tracking_confidence=trk,
                )
            )
        elif self.detector == "holistic":
            import mediapipe as mp

            self._mp = mp
            self._holistic = mp.solutions.holistic.Holistic(
                static_image_mode=False,
                model_complexity=0,
                smooth_landmarks=True,
                enable_segmentation=False,
                refine_face_landmarks=False,
                min_detection_confidence=float(cfg.get("features.min_detection_confidence", 0.3)),
                min_tracking_confidence=float(cfg.get("features.min_tracking_confidence", 0.3)),
            )
        else:
            raise ValueError(f"Unknown detector: {self.detector}")

    def _next_ts(self, step_ms: int = 33) -> int:
        self._ts += step_ms
        return self._ts

    def process(self, rgb: np.ndarray, timestamp_ms: int) -> dict:
        if self.detector == "mediapipe_tasks":
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            hr = self._hand.detect_for_video(img, timestamp_ms)
            pr = self._pose.detect_for_video(img, timestamp_ms)
            hands = _hand_map_tasks(hr)
            pose = _pose_tasks(pr)
            if not hands and pose is not None:
                crop, rect = _upper_body_crop(rgb, pose)
                if crop is not None:
                    cimg = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                          data=np.ascontiguousarray(crop))
                    hr2 = self._hand.detect_for_video(cimg, self._next_ts())
                    mapped = _hand_map_tasks(hr2, rect=rect)
                    if mapped:
                        hands = mapped
            left = hands.get("left", (None, 0.0))
            right = hands.get("right", (None, 0.0))
            return {
                "pose": pose,
                "left": left[0],
                "right": right[0],
                "left_conf": left[1],
                "right_conf": right[1],
            }

        res = self._holistic.process(rgb)
        def lm(obj):
            if obj is None:
                return None
            return np.array([[p.x, p.y, p.z, getattr(p, "visibility", 1.0)] for p in obj.landmark], np.float32)
        pose = lm(res.pose_landmarks)
        left = lm(res.left_hand_landmarks)
        right = lm(res.right_hand_landmarks)
        return {
            "pose": pose,
            "left": None if left is None else left[:, :3],
            "right": None if right is None else right[:, :3],
            "left_conf": 1.0 if left is not None else 0.0,
            "right_conf": 1.0 if right is not None else 0.0,
        }

    def close(self) -> None:
        for attr in ("_hand", "_pose", "_holistic"):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, "close"):
                obj.close()


def _frame_indices(total: int, max_frames: int) -> np.ndarray:
    if total <= 0:
        return np.array([], dtype=int)
    k = min(total, max_frames)
    return np.unique(np.linspace(0, total - 1, num=k).round().astype(int))


def extract_video(path: Path, extractor: LandmarkExtractor, max_frames: int) -> tuple[np.ndarray, dict]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError("cannot open video")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if total <= 0:
        cap.release()
        raise IOError("empty video")
    wanted = set(_frame_indices(total, max_frames).tolist())

    feats: list[np.ndarray] = []
    n_pose = n_hands = 0
    last_origin = None
    last_scale = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            det = extractor.process(rgb, extractor._next_ts())
            vec = frame_to_features(
                det["pose"], det["left"], det["right"],
                det["left_conf"], det["right_conf"],
                fallback_origin=last_origin, fallback_scale=last_scale,
            )
            if det["pose"] is not None:
                n_pose += 1
                body = det["pose"][POSE_IDX, :2]
                width = float(np.linalg.norm(body[1] - body[0]))
                if width > 0.08:
                    last_origin = ((body[0] + body[1]) / 2.0).astype(np.float32)
                    last_scale = width
            if det["left"] is not None or det["right"] is not None:
                n_hands += 1
            feats.append(vec)
        idx += 1
    cap.release()

    if not feats:
        raise IOError("no frames decoded")
    arr = np.stack(feats).astype(np.float16)
    meta = {
        "n_frames": len(feats),
        "total_frames": total,
        "fps": round(fps, 3),
        "detected_pose_frames": n_pose,
        "detected_hand_frames": n_hands,
    }
    return arr, meta


def feature_relpath(label_id: str, video_rel: str) -> Path:
    digest = hashlib.sha1(video_rel.encode("utf-8")).hexdigest()[:16]
    return Path(label_id) / f"{digest}.npy"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract normalized landmark features")
    parser.add_argument("--config", default=None)
    parser.add_argument("--subset", default="multi_take",
                        choices=["multi_take", "single_take", "alphabet", "all"])
    parser.add_argument("--min-takes", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0, help="cap number of clips (0 = all)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--detector", default=None,
                        choices=["mediapipe_tasks", "holistic", "holistic_full"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--classes-file", default=None, help="optional newline list of label_id")
    args = parser.parse_args(argv)

    # Full-body Holistic extraction (Pose 33 + Face 468 + Hands 42 = 543).
    if args.detector == "holistic_full":
        from src.features.full_extract import main as full_main
        full_argv: list[str] = []
        if args.config:
            full_argv += ["--config", args.config]
        if args.limit:
            full_argv += ["--limit", str(args.limit)]
        if args.max_frames:
            full_argv += ["--max-frames", str(args.max_frames)]
        if args.overwrite:
            full_argv += ["--overwrite"]
        return full_main(full_argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    max_frames = args.max_frames or int(cfg.get("features.extract_max_frames", 32))
    min_takes = args.min_takes if args.min_takes is not None else int(cfg.get("training.min_takes", 2))

    labels = pd.read_csv(cfg.path("paths.labels"))
    df = labels[(labels["is_valid"].astype(bool)) & (labels["duplicate_of"].isna())].copy()
    if args.subset != "all":
        df = df[df["subset"] == args.subset]
    if args.subset == "multi_take":
        df = df[df["n_takes"] >= min_takes]
    if args.classes_file:
        wanted = {ln.strip() for ln in Path(args.classes_file).read_text().splitlines() if ln.strip()}
        df = df[df["label_id"].isin(wanted)]

    feats_dir = cfg.path("paths.features_dir")
    feats_dir.mkdir(parents=True, exist_ok=True)

    # Resume support
    index_path = feats_dir / "features_index.csv"
    done: set[str] = set()
    old = None
    if index_path.exists() and not args.overwrite:
        old = pd.read_csv(index_path)
        done = set(old["video_path"].astype(str))
    df = df[~df["video_path"].astype(str).isin(done)].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)

    if df.empty:
        print("[extract] nothing to do")
        return 0

    extractor = LandmarkExtractor(cfg, args.detector)
    print(f"[extract] {len(df)} clips | detector={extractor.detector} | max_frames={max_frames}")
    rows: list[dict] = []
    t_start = time.perf_counter()
    try:
        for _, r in tqdm(df.iterrows(), total=len(df), desc="extract"):
            path = cfg.resolve(r["video_path"])
            rel = str(Path(r["video_path"]))
            out_rel = feature_relpath(str(r["label_id"]), rel)
            out_path = feats_dir / out_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "video_path": rel,
                "filename": r["filename"],
                "class_key": r["class_key"],
                "label_id": r["label_id"],
                "sign_key": r.get("sign_key", r["class_key"]),
                "sign_id": r.get("sign_id", r["label_id"]),
                "display_sw": r["display_sw"],
                "display_en": r["display_en"],
                "take_rank": int(r["take_rank"]),
                "n_takes": int(r["n_takes"]),
                "subset": r["subset"],
                "feature_path": str(out_rel),
                "feature_dim": FEATURE_DIM,
                "feature_version": int(cfg.get("features.version", 1)),
                "status": "ok",
                "error": "",
            }
            try:
                arr, meta = extract_video(path, extractor, max_frames)
                np.save(out_path, arr)
                row.update(meta)
            except Exception as exc:  # noqa: BLE001
                row.update({"status": "failed", "error": str(exc)[:180], "n_frames": 0})
            rows.append(row)
            if len(rows) % 25 == 0:
                _flush(rows, index_path, old)
    finally:
        extractor.close()
        _flush(rows, index_path, old)
        elapsed = time.perf_counter() - t_start
        print(f"[extract] done in {elapsed/60:.1f} min")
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
