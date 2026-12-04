# Full-body, full-vocabulary architecture (6,975 signs)

This document describes the v2 system: Pose + Face + Hands landmarks and a
6,975-sign retrieval gallery. The v1 50-word pipeline remains in the repo as a
smaller fallback.

## 1. Landmarks: 543 per frame

MediaPipe Holistic:

| Stream | Points | Use |
|---|---:|---|
| Pose | 33 | shoulders, arms, torso, hips, legs |
| Face | 468 | facial mesh / non-manual cues |
| Left hand | 21 | handshape |
| Right hand | 21 | handshape |
| **Total** | **543** | |

Python extraction uses `mp.solutions.holistic.Holistic` (`model_complexity=0`,
`refine_face_landmarks=False`). The browser uses three Tasks models
(`PoseLandmarker`, `FaceLandmarker`, `HandLandmarker`) and sends **landmarks
only**; video never leaves the browser.

Uploaded video and live camera share the same browser `detectFrame()` path,
including the upper-body crop/upscale fallback for missed hands.

## 2. Feature vector: 1,674 dims per frame

| Block | Dims | Normalization |
|---|---:|---|
| pose_body | 99 | shoulder-mid origin, **torso length** scale, camera-roll removed |
| pose_visibility | 33 | raw visibility |
| left/right hand local | 126 | wrist-relative, hand-scale normalized |
| hand presence / wrist / scale / conf | 12 | explicit missing-hand masks |
| face_local | 1,404 | nose-tip origin, inter-ocular scale (head-local) |
| face_present | 1 | mask |
| inter-hand distance | 1 | shoulder/torso units |
| **Total** | **1,674** | |

The same `frame_to_features_full()` runs in extraction, the backend, and tests.

## 3. Extraction

```bash
python -m src.features.full_extract
# or through the unified CLI:
python -m src.features.extract --detector holistic_full
```

- One clip per distinct `sign_key` (6,975).
- 10 evenly spaced frames per clip, cached as float16 `.npy`.
- Measured: **~58 ms/frame**, **~1.0 s/clip**, **460 MB peak**.
- Projected: **~1.9 h** for all 6,975 clips.
- Resumable: `artifacts/landmarks_full/features_index.csv`.

## 4. One-shot training

99.8% of signs have exactly one recording. Training uses:

- **P-K sampler**: each step samples `P=16` classes and `K=4` random
  augmentations of each class's single clip.
- **Heavy on-the-fly augmentation**: temporal crop/warp, scale, rotation,
  translation, landmark noise, frame dropout, pose dropout, hand dropout, face
  dropout.
- **Mixup** on 30% of batches (soft-target CE; ArcFace margin on the rest).
- **ArcFace** head: margin 0.3, scale 30, 128-d L2 embedding.
- **Early stopping** on cross-variant retrieval over the 57 multi-variant words
  (one variant per word held out).
- **Final all-class pass** for one epoch so all 6,975 signs (including the
  held-out variants) are seen before building the gallery.

```bash
python -m src.train_full
```

Model: projection 1674→256, 1D-CNN, 2-layer BiGRU, mean+max pool, embedding
128. ~1.1–2 M params with the 6,975-way ArcFace head; CPU-only.

## 5. Gallery + FAISS

```bash
python -m src.build_full_gallery
python -m src.export_full_onnx
```

- Embed all 6,975 signs (no augmentation), L2-normalize.
- `faiss.IndexFlatIP(128)` with **6,975 vectors**.
- `gallery_meta.csv` has sign metadata; `gallery_config.json` sets
  **similarity ≥ 0.95** (stricter than the 50-word demo) and margin 0.
- `sign_model.onnx` outputs a 128-d embedding; the backend searches FAISS and
  returns the **Top 5** nearest signs.
- If the best similarity is `< 0.95`, `/recognize` returns `unknown`.

## 6. Backend

- `/health` exposes class count (6,975), feature dim (1,674), and thresholds.
- `/classes` returns all 6,975 signs (the UI pages the list).
- `/recognize` accepts `{pose, face, left_hand, right_hand}` frames, rebuilds
  the 1,674-d features, embeds with ONNX, and searches FAISS.
- **Enroll**: `POST /enroll` adds a user recording embedding to the gallery and
  FAISS index with a slightly lower per-class threshold (0.90) so a user's own
  version can be recognized.

## 7. Frontend

- Pose + Face + Hands landmarkers at ~10 FPS (CPU-friendly).
- Drawing: pose skeleton (shoulders/arms/torso/legs), hand skeletons, light face
  oval. Toggle **Show skeleton** (default on); off = dots only.
- Full dictionary banner and header badge (`6,975-word dictionary ready`).
- Vocabulary panel loads all 6,975 signs with search + 200-row paging/“Load
  more” (avoids rendering 6,975 DOM nodes).
- Prominent enrollment card: because the corpus is one-shot, users are told to
  record a clip and **Enroll this sign** if live recognition fails.

## 8. Commands

```bash
make extract-full     # 1.5-2 h on the i5
make train-full
make gallery-full
make export-full
python -m src.evaluate_full
```

To switch serving to the full model, set `paths.models_dir` to
`artifacts/models_full` in `configs/default.yaml` (the v1 50-word model remains
in `artifacts/models`).

## 9. Honest limits

- **1-shot corpus**: most signs have one recording. Retrieval can only be as
  good as the embedding learned from that clip.
- **Strict threshold**: 0.95 is deliberately conservative; a user performing the
  sign differently will often get Unknown. Enrollment is the intended fix.
- **No signer-independent measurement**: the corpus still lacks cross-signer
  examples of the same sign.
- **Face noise**: 468 face points are normalized head-local, but face detection
  can fail on profile/occluded faces; masks make this explicit.
- Full-body extraction is **~1.9 h** on this CPU; training and FAISS search are
  the smaller costs.

See `docs/FULL_EVALUATION.md` for measured results after the run.

## Measured result (honest)

- Extraction: 6,962/6,962 clips extracted with Pose+Face+Hands (132 min on i5-10210U).
- Gallery: 6,962-vector FAISS (`faiss.IndexFlatIP`, cosine).
- **Measured end-to-end, the model does not work** (`docs/FULL_EVALUATION.md`):
  augmented self-retrieval R@1 = **0.023**, held-out-variant R@1 = **0.15**,
  shuffled-frame garbage input → “known” with **0.9999** similarity. Gallery
  pairwise cosine ≈ 0.997. The model rejects nothing except zero input. The 1-shot, single-signer,
  static-background corpus cannot support full-vocabulary recognition.
- The full pipeline is **mechanically complete** (extraction → training → FAISS →
  API → UI with 6,975/6,962 signs and full-body skeleton); it is **not usable
  for autonomous recognition**. Use the 50-word gallery (`make serve-50`) or
  enroll your own signs.
