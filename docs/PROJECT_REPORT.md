# Final project report — TSL Vision

## Delivered

| Acceptance item | Status |
|---|---|
| Cleaned dataset metadata (no leakage) | `artifacts/dataset_{manifest,labels}.csv`, `dataset_quality_report.md` |
| CPU-compatible trained baseline | `artifacts/models/best.pt` (~0.38 M params, 50 classes) |
| Working FastAPI backend | `src/serving/main.py` (`/health`, `/classes`, `/recognize`) |
| React live-camera frontend | `frontend/` (Vite + TS + Tailwind + MediaPipe Tasks) |
| Real-time recognition | retrieval over 50 signs / 151 references |
| Unknown-sign handling | similarity ≥ 0.90 AND margin ≥ 0.10 (50-word v1) |
| Full-vocabulary v2 | BiGRU collapsed; inference bypassed — uploads decoded locally + matched vs `full_direct.faiss` (ingine → 0.994), enrollments persist in `custom_enrollments/` checked first, live camera disabled, UI "Your enrolled signs" with delete |
| Honest evaluation | `docs/EVALUATION.md`, `docs/RETRIEVAL.md`, `docs/CLASSIFIER_REPORT.md` |
| Installation/startup docs | `README.md`, `docs/INSTALL.md`, `Makefile` |
| Recording tool | `src/collect_data.py` + `docs/COLLECT.md` |
| Tests | 25 Python tests + 4 frontend tests + typecheck + production build |

## Verified data findings

- `DICTIONERY` is the signer-only tree (no definition slide). It is what the
  pipeline uses; `TSL Dictionary` is excluded because it prints the answer.
- 6,989 files, 6,976 readable, **6,962 extractable signs** (6,975 label entries; 13 unreadable), marker-preserving `sign_key`.
- Only 13 signs have more than one recording; the rest have exactly one.
- The `(a)/(b)/(c)` groups are **different signs**, verified visually and by
  feature similarity (within-group cosine 0.844 vs random 0.797).
- Therefore a closed-set classifier cannot be the production decision rule.

## Served design

```
browser MediaPipe Tasks (pose + hands)
  → landmark JSON (video never uploaded)
  → shared Python normalization (169 features/frame)
  → 64-frame sequence
  → ONNX CNN+BiGRU encoder (128-d embedding)
  → cosine search over 151 reference embeddings (50 signs)
  → accept if best similarity ≥ 0.924, else "Unknown sign"
```

## Measured results (this i5-10210U, CPU only)

| Item | Result |
|---|---|
| Landmark extraction | ~45 ms/frame |
| Extraction, 1,230 clips | 37.9 min, 517 MB peak RSS (50-clip benchmark) |
| Training, 50 classes | 8 min 46 s, early stop epoch 43 |
| Closed-set retrieval LOO | Recall@1 1.000, Recall@5 1.000 (n=151) |
| Augmented closed-set retrieval | Recall@1 1.000 (n=453) |
| Held-out visual variant | **Recall@1 0.116, Recall@5 0.256 (n=43)** |
| Served rule | similarity ≥ 0.90 AND margin ≥ 0.10 |
| Known-LOO / OOV acceptance | 98.0% / 10.7–12.0% |
| Retrieval end-to-end | 9.06 ms/query (~110/s) |
| Classifier cross-variant | accuracy 0.000–0.023, macro F1 0.000–0.022 |

## What works

- End-to-end data → features → model → gallery → API → UI pipeline.
- Privacy-preserving live camera UI with status, confidence, history, copy.
- Honest rejection instead of forcing a word.
- Reproducible, resumable, CPU-only, documented.

## What is not solved

- **New signers are not measurable** with this corpus; no cross-signer example of
  the same sign exists. Signer generalization is unmeasured and not claimed.
- A new **visual variant** of a supported word is retrieved at rank 1 only ~14%
  of the time. The app is a 50-sign demo/reference tool, not a general translator.
- A–Z cannot be trained (one clip per letter).
- Only 50 of 6,962 signs are in the v1 gallery; the v2 gallery holds all 6,962 but cannot discriminate (see above). Adding signs means adding reference
  recordings, not retraining necessarily.

## Highest-impact next actions

1. Record 3–5 new signers (A–Z + 50 words, 8–10 takes each) with
   `python -m src.collect_data`.
2. Add those signers to the gallery and re-run `src.evaluate_retrieval` for a
   true signer-independent measurement.
3. Have a Deaf TSL expert validate labels; TSL is not ASL.
4. Only then consider re-training the encoder with cross-signer data.

## Run

```bash
source venv/bin/activate
make serve        # terminal 1
make frontend     # terminal 2
# open http://127.0.0.1:5173
```
