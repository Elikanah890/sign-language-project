# Evaluation (authoritative)

> **Full-vocabulary v2 (6,962 signs):** the full-body pipeline works end-to-end
> (Pose + Face + Hands → FAISS) but the BiGRU is NOT usable for recognition
> decisions (gallery cosine ≈ **0.997**; see `docs/FULL_EVALUATION.md`). Full mode
> therefore serves uploads via the **local backend decoder + direct feature
> matching** against `full_direct.faiss` — uploading `ingine` returns ingine at
> ~0.99. Enrollments persist in `artifacts/custom_enrollments/` and are checked
> first. Live camera is disabled in full mode; the 50-word mode keeps the BiGRU.

Measured results of the shipped 50-word v1 system. No numbers are estimated.
Detailed retrieval output is in `docs/RETRIEVAL.md`; the classifier-only run is in
`docs/CLASSIFIER_REPORT.md`.

## 1. Corpus reality (verified)

The `(a)/(b)/(c)` groups are **different signs**, not re-takes (verified visually
on multiple words; within-group feature cosine is only 0.844 vs 0.797 random).
Dataset-wide: **6,962 extractable distinct signs** (6,975 total including 13 unreadable files), only **13** with more than one recording.

Consequences: one recording per sign → the served decision rule is **retrieval +
similarity/margin rejection**, not a forced classifier label.

## 2. Served system

Gallery: 50 signs / 151 references, 128-d ONNX embeddings, class-level cosine.
Accept only when **similarity ≥ 0.90 AND margin (top1−top2 class) ≥ 0.10**.

| Experiment | Recall@1 | Recall@5 | n |
|---|---|---|---|
| Closed-set, leave-one-recording-out | 1.000 | 1.000 | 151 |
| Closed-set, 3 augmented query views | 0.852 | 0.898 | 453 |
| **Held-out visual variant (honest)** | **0.116** | **0.256** | **43** |

Threshold calibration (151 references, 300 OOV clips): known-LOO acceptance
**0.980**, OOV acceptance **0.107**. Independent 300-clip OOV evaluation: **0.120**.

Measured examples through the full API (browser-style landmarks → normalization →
ONNX → gallery):

| Clip | Result | Similarity | Margin |
|---|---|---|---|
| `geji (c) - gauge` (supported) | **known: geji** | 0.930 | 0.186 |
| `Asia (a)` (out of vocabulary) | **unknown** | 0.748 | 0.038 |

## 3. Classifier research baseline

`cnn_bigru`, ~0.38 M params, 64 frames, 169 features/frame, trained on
deterministic augmented views of the 50 signs.

| Protocol | Accuracy | Macro F1 | Notes |
|---|---|---|---|
| Closed-set augmented views | ~1.000 | ~1.000 | same recordings; **not** generalization |
| Held-out visual variant | 0.000–0.023 | 0.000–0.022 | honest cross-variant gap |

The classifier is not served: its confidence was badly calibrated and its OOV
rejection was worse than the retrieval rule.

## 4. Landmark extraction

- Hand detection on the original cache: **34.3%** of sampled frames.
- With the crop+upscale fallback (upper body around pose shoulders): **39.2%**
  on the v2 cache; the same fallback is active in the browser.
- Pose detection: **96.9%** of frames.
- Live close-up frames without shoulders use the explicit fallback frame; the
  feature vector keeps missing landmarks as zero + presence mask.

A v2 retrain on the fallback cache was evaluated but not adopted for serving:
the served v1 model already passes the acceptance tests, and the v2 embedding
metrics were initially mis-read due to a row-level margin bug (now fixed to
class-level). See `docs/PROJECT_REPORT.md`.

## 5. Measured performance (i5-10210U, 16 GB, CPU only)

| Stage | Measurement |
|---|---|
| Landmark extraction (hands + pose, VIDEO mode) | ~45 ms/frame (up to ~3 s/clip with fallback) |
| 50-clip benchmark | 1.6 min, 517 MB peak RSS |
| Training, 50 classes | ~12 min, early stop ~epoch 43 |
| ONNX model | 1.5 MB fp32 / 0.82 MB int8 |
| Retrieval end-to-end | 9.06 ms/query (~110/s) |

## 6. Not measured

- **Signer-independent accuracy** (no cross-signer examples of the same sign).
- **Live camera vs dataset gap** on a new person.
- **Alphabet A–Z** (one recording per letter).
- **Full 6,900-sign recognition** (50 curated signs only).

## 7. Personalization

`POST /enroll` appends a user-recorded sign to the gallery with a per-class
similarity threshold (0.80) while keeping the global margin rule. This is
few-shot adaptation without retraining and is the intended path for the user's
own signs or a new signer.

## 8. Reproduce

```bash
python -m src.data.audit
python -m src.features.extract --subset multi_take
python -m src.train --split augmented --classes-file artifacts/selected_classes.txt --min-takes 3
python -m src.gallery
python -m src.export_onnx --quantize
python -m src.evaluate_retrieval
```
