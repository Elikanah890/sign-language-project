# Architecture and design decisions

> **Current full-vocabulary mode (v2):** Pose 33 + Face 468 + Hands 42 = 543
> landmarks per frame, 1,674 features, trained on all 6,975 signs with a P-K
> sampler + ArcFace, served by FAISS with a 0.95 similarity threshold. See
> `docs/FULL_VOCAB.md`. The sections below describe the 50-word v1 fallback
> (Pose + Hands, 169 features) which remains in the repo.



## 1. Why landmarks, not pixels

- CPU-only target: a landmark head is ~0.4 M params and runs in single-digit
  milliseconds; the bottleneck is MediaPipe (~45 ms/frame), not the classifier.
- Nuisance removal: normalized geometry discards background, clothing, camera
  distance and most body-size variation.
- Privacy: the browser extracts landmarks and never uploads frames.

## 2. Detector parity (critical)

Feature extraction in Python and live inference in the browser both use:

- `pose_landmarker_lite.task`
- `hand_landmarker.task`
- VIDEO running mode, confidence thresholds 0.3

This avoids the classic train/serve skew where Python uses Holistic and the
browser uses a different model with different left/right conventions.
Legacy Holistic is available via `--detector holistic` for comparison only.

### Hand recovery (crop + upscale)

Small hands and close-up webcams are the main landmark failure mode. Both sides
use the same fallback: if the full frame returns no hands, crop the upper body
around the pose shoulders (with margin), upscale to at least 320 px wide, run the
hand landmarker on the crop, and map the landmarks back to full-frame normalized
coordinates. The offline extractor and the browser implement the same rule.

## 3. Normalization

Per frame:

1. Shoulder midpoint becomes the body origin; shoulder width becomes the scale.
2. The whole frame is rotated so the shoulder line is horizontal (removes camera
   roll only; preserves sign orientation relative to the torso).
3. Pose joints are expressed in that shoulder frame.
4. Each hand is expressed wrist-relative and normalized by hand size
   (`wrist → middle MCP`).
5. The wrist position is also stored in shoulder coordinates, preserving the
   meaningful hand/body relation.
6. Missing hands are explicit zero vectors with `present=0`.
7. No mirroring. Left and right are separate channels.

Invariance is unit-tested: uniform scale, translation and camera roll leave the
feature vector unchanged (within numerical tolerance).

## 4. Sequence model

```
LayerNorm → Conv1d(169→128,k=5) → BN → ReLU
         → Conv1d(128→128,k=5) → BN → ReLU
         → BiGRU(128→64×2, 2 layers)
         → mean+max pool → Dropout → Linear(256→128) → L2 norm
         → Linear(128→C)   (training head, not used for serving)
```

~0.38 M parameters for 50 classes. The **L2 embedding** is the served output:
queries are compared with reference embeddings by cosine similarity.

## 4b. Why retrieval is served

Visual inspection showed the `(a)/(b)/(c)` variants are **different signs**, so
the corpus has one recording per sign. A closed-set softmax cannot represent
that. Retrieval works with one reference per sign, supports open-set rejection,
and lets you add signs by adding gallery rows. The classifier remains a research
baseline and is reported separately.

## 5. Splits and leakage

- Frames from one video never cross train/test.
- Default (`repeatability`): the last take of every multi-take class is held out;
  classes are divided by class into val/test; training uses earlier takes.
- `signer` mode holds out every clip of one signer, but only runs when
  `data/signer_labels.csv` exists and contains cross-signer classes.
- Single-take classes are excluded from classifier training.

## 6. Unknown rejection

Served rule: cosine similarity to the best gallery class must be at least the
calibrated threshold (currently 0.924). The threshold is set so that at most
~10% of out-of-vocabulary clips are accepted. The UI shows “Unknown sign” when
the threshold is not met; it never forces one of the 50 labels.

## 7. Backend contract

The backend receives landmark JSON, rebuilds the exact 169-dim feature vector,
resamples to 64 frames, runs ONNX for the 128-d embedding, and searches the
gallery. It never receives video.

### Personalization

`POST /enroll` accepts the same landmark frames plus a Swahili/English label,
computes the embedding, appends it to `gallery_embeddings.npy`/`gallery_meta.csv`,
and stores a slightly more permissive per-class threshold. This is few-shot
adaptation without retraining and is the intended path for the user's own signs
or a new signer. Normalization code is shared with offline
feature extraction, so train/serve skew is limited to detector differences
(both sides use the same MediaPipe Tasks models).

## 8. Security / privacy

- Landmarks only; no frame upload.
- CORS restricted to local dev origins; override with `CORS_ORIGINS`.
- No secrets in code. No dataset content is logged.
- The API is intended for local/trusted deployment; add auth and rate limiting
  before exposing it publicly.
