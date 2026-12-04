# TSL Vision — Tanzanian Sign Language to Text (CPU-first)

A complete, runnable TSL recognition application: MediaPipe landmarks → small
temporal neural network → ONNX Runtime → FastAPI → React live-camera UI.

Designed for an **Intel i5 (10th gen), 16 GB RAM, Ubuntu, no GPU**.

---

## What this project actually does

1. **Audits** the signer-only `DICTIONERY` videos (no definition slide, no leakage).
2. **Extracts** normalized hand + upper-body landmarks with the *same* MediaPipe
   Tasks models the browser uses.
3. **Trains** a ~0.4 M-parameter 1D-CNN + BiGRU encoder (research baseline).
4. **Serves retrieval**: embeds the query and matches a reference gallery, rejecting
   low-similarity movement instead of forcing a word.
5. **Exposes** predictions over FastAPI from landmark JSON only.
6. **Runs** a React camera UI where MediaPipe executes in the browser; raw video
   never leaves the device.
7. **Accepts uploaded videos** and lets you **enroll your own sign** into the
   gallery, so your version is recognized immediately without retraining.

Full delivery summary: **`docs/PROJECT_REPORT.md`**.

### Full dictionary mode (v2)

The repository also includes a **full-vocabulary full-body** pipeline (Pose 33
+ Face 468 + Hands 42 = 543 landmarks/frame, 1,674 features):

```bash
make extract-full     # ~2.2 h on the i5 (10 frames/clip)
make train-full       # P-K sampler + ArcFace
make gallery-full     # FAISS IndexFlatIP with 6,962 vectors
make export-full      # ONNX embedding model + metadata
python -m src.evaluate_full
```

**Honest status, updated: the full-vocabulary system now works for the actual
user flows.** The BiGRU model itself collapsed (gallery cosine ≈ 0.997 — see
`docs/FULL_EVALUATION.md`), so the full mode does **not** use it at inference.
Instead:

- **Uploads** (e.g. `ingine - another; othe.mp4`) are decoded by the **local
  backend** with the same python Holistic pipeline used for the dataset index,
  then matched against `full_direct.faiss` (raw normalized landmarks, presence-
  aligned per-hand cosine). Uploading `ingine` returns **ingine at ~0.99**.
  Live camera is disabled in full mode — the browser landmark pipeline cannot
  match python Holistic landmarks on this corpus.
- **Enrollments** persist to `artifacts/custom_enrollments/` (`.npy` landmarks
  + `enrollments.json`), are checked **before** the dictionary at a 0.90
  similarity threshold, survive restarts, and are listed/deletable in the UI
  (“Your enrolled signs”).

Switch serving with `make serve-50` (50-word system, live camera, BiGRU) /
`make serve-full` (full dictionary). See `docs/FULL_VOCAB.md` for measured
results and design notes.

### Honest status (measured)

- Visual inspection proved the `(a)/(b)/(c)` variants are **different signs**,
  not re-takes. Measured: **6,962 extractable signs** (6,975 label entries;
  13 are unreadable), only **13** with more than one recording. The corpus therefore has effectively **one recording per sign**;
  a closed-set classifier is the wrong tool and the served system is retrieval.
- Curated vocabulary: **50 signs / 151 reference recordings**.
- Retrieval, leave-one-recording-out: **Recall@1 = 1.000** (closed-set; not
  generalization). Held-out visual variant: **Recall@1 = 0.116, Recall@5 = 0.256**
  — this is the honest capability of the corpus.
- Served rule: **similarity ≥ 0.90 AND class margin ≥ 0.10**; known-LOO
  acceptance 98.0%, out-of-vocabulary acceptance **10.7–12.0%**.
- Measured API check: supported `geji` → known (0.930, margin 0.186);
  out-of-vocabulary `Asia` → unknown (0.748, margin 0.038).
- There are **no cross-signer examples of the same sign**, so signer
  generalization is **unmeasured**, not claimed.
- Classifier baseline (research only): 1.000 on augmented views, 0.023 on a
  held-out variant. See `docs/EVALUATION.md` and `docs/RETRIEVAL.md`.
- This is a complete engineering baseline, not a certified accessibility product.

---

## Run from a fresh clone (collaborators)

The repo ships the trained models, so you can run the app **without the video
dataset and without training**. Everything runs on CPU.

```bash
git clone <your-repo-url> tsl-vision && cd tsl-vision

# 1. Backend (serving only — no torch needed)
python3 -m venv venv && . venv/bin/activate
pip install -r requirements-serving.txt

# 2. Frontend deps + MediaPipe assets (downloaded, not committed)
cd frontend && npm install && cd ..
bash scripts/fetch_models.sh          # pose/hand/face .task models (~17 MB)

# 3. Run
make serve-full                        # 6,962-word dictionary (upload mode) on :8000
#   or: make serve-50                    # 50-word live-camera demo
cd frontend && npm run dev             # UI on http://localhost:5173
```

What is **not** in the repository (by design): the 11 GB raw `DICTIONERY`
videos, landmark caches, and the 233 MB full feature sequence (GitHub rejects
>100 MB files). Full-dictionary matching uses the compact 18 MB hands-only
index, which is committed. Re-training requires your own copy of the dataset —
see the full quick start below.

## Quick start (Ubuntu)

```bash
cd "/home/karera/felix project"

# 1. Python environment (CPU-only)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Dataset audit (writes artifacts/*.csv + report + review sheets)
python -m src.data.audit
python scripts/make_review_sheets.py

# 3. Benchmark, then extract cached landmarks (resumable)
python scripts/benchmark_extraction.py --n 50
python -m src.features.extract --subset multi_take

# 4. Curate 50 signs, train, build gallery, evaluate, export
python scripts/select_classes.py --n 50 --min-takes 3
python -m src.train --split augmented --classes-file artifacts/selected_classes.txt --min-takes 3
python -m src.gallery
python -m src.evaluate
python -m src.export_onnx --quantize
python -m src.evaluate_retrieval

# 5. Run backend
uvicorn src.serving.main:app --host 127.0.0.1 --port 8000

# 6. Run frontend (new terminal)
cd frontend
npm install          # also copies MediaPipe wasm into public/
npm run dev          # http://127.0.0.1:5173
```

Or use the Makefile:

```bash
make setup
make audit
make extract
make train
make gallery
make eval
make export
make retrieval-eval
make serve        # terminal 1
make frontend     # terminal 2
make test
```

---

## Architecture

```
Browser camera
   │  (raw frames stay local)
   ▼
@mediapipe/tasks-vision  PoseLandmarker + HandLandmarker
   │  landmark JSON (x,y,z,visibility per frame)
   ▼
FastAPI /recognize
   │  frame_to_features()  ← identical Python used offline
   │  resample to 64 frames
   ▼
ONNX Runtime (CPUExecutionProvider)
   │  SignNet: 1D-CNN → BiGRU → L2 embedding
   ▼
Cosine search against gallery embeddings (151 references / 50 signs)
   │
   ▼
Decision: best similarity >= calibrated threshold → known / unknown
   │
   ▼
React result panel, confidence bar, history
```

### Feature vector (169 dims per frame)

| Block | Dims | Meaning |
|---|---|---|
| pose_body | 24 | 8 upper-body joints, shoulder frame, camera-roll removed |
| pose_visibility | 8 | explicit confidence mask |
| left_local | 63 | 21 wrist-relative, hand-scale-normalized points |
| left_present | 1 | hand detected flag |
| left_wrist_body | 2 | wrist position in shoulder coordinates |
| left_scale / left_conf | 2 | hand size ratio, detector confidence |
| right_* | 69 | same for the right hand |
| inter_hand | 1 | wrist distance |

No horizontal flipping. Left/right stay in separate channels. Missing hands are
zero vectors with `present=0`, never silently imputed.

---

## Project layout

```
data/DICTIONERY/              symlink to the signer-only raw tree (never modified)
artifacts/
  dataset_manifest.csv        technical facts for every clip
  dataset_labels.csv          engineered labels, takes, subsets
  dataset_quality_report.md
  landmarks_norm/             cached 169-d features + features_index.csv (v1)
  landmarks_full/             cached 1,674-d full-body features (v2)
  models/                     50-word v1 model + retrieval gallery
  models_full/                v2 full-body model, ONNX, FAISS index, 6,975 gallery
  reports/                    metrics, confusion matrix, training history, retrieval_metrics.json
src/
  data/{labels,audit,splits}.py
  features/{normalize,extract}.py
  training/{dataset,model}.py
  train.py evaluate.py export_onnx.py inference.py collect_data.py
  serving/{main,schemas}.py
frontend/                     React + Vite + TypeScript + Tailwind
tests/                        pytest suite (labels, features, splits, API, integrity)
docs/                         INSTALL, ARCHITECTURE, COLLECT, EVALUATION,
                              RETRIEVAL, CLASSIFIER_REPORT, PROJECT_REPORT
```

---

## Upload and personalization

The UI has two extra cards below the live panel:

- **Analyze a video** — upload a 2–8 s MP4/WebM; the browser extracts landmarks,
  the backend returns the same prediction/top-k as live mode.
- **Enroll this sign** — enter a Swahili label + English gloss and upload a clip;
  its embedding is appended to the local gallery with a per-class threshold.
  Your own version is then recognized by the live camera and by future uploads.
- **Supported vocabulary** — searchable list of the 50 currently supported signs,
  so you know what the model can answer today.

Enrollment stores only landmarks/embeddings, never the video file.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | model loaded, class count, uptime |
| `/classes` | GET | supported labels (Swahili + English) |
| `/recognize` | POST | `{frames:[{pose,left_hand,right_hand,...}],session_id}` → prediction |
| `/enroll` | POST | `{frames, sw, en}` → append a reference embedding to the gallery |

`/recognize` returns `status` (`known`/`unknown`), `sw`, `en`, `confidence`,
`margin`, `entropy`, `processing_ms`, `window_frames`, and `top_k`.

---

## Measured on this machine

| Stage | Measurement |
|---|---|
| Landmark extraction (hands + pose, VIDEO mode) | ~45 ms/frame |
| 50-clip extraction benchmark | 1.6 min, 517 MB peak RSS |
| Full multi-variant extraction | 1,230 clips in 37.9 min |
| Training (50 classes) | 8 min 46 s, early stop epoch 43 |
| ONNX model | 1.5 MB fp32 / 0.82 MB int8 |
| Retrieval end-to-end (resample + ONNX + search) | 9.06 ms/query (~110/s) |

Re-run `python scripts/benchmark_extraction.py` to reproduce; do not trust
estimates over measurements.

---

## Adding new signers (the real fix)

```bash
python -m src.collect_data --signer S01 --label "asante" --gloss "thank you" --take 1 --consent
```

See `docs/COLLECT.md`. Target: A–Z + 50 common words × 8–10 takes × 3–5 new
signers, recorded across different backgrounds, clothing, lighting and distances.

---

## Sign-level vs word-level labels

The audit preserves two identities:

- `sign_key` / `sign_id`: **exact marker-preserving sign identity** (6,962 extractable signs).
  This satisfies the project rule that `(a)/(b)/(c)` are different signs.
- `class_key` / `label_id`: **word-level grouping** (6,311 keys) used only for the
  50-sign demo and its classifier baseline.

The demo groups the variants of one headword because they share the same word and
gloss. The evaluation still reports the **cross-variant** gap so the grouping is
never hidden. Switch the pipeline to `sign_key` for a strict sign-level system.

## Tests

```bash
pytest                 # Python: labels, normalization invariance, splits, API, integrity
cd frontend && npm test  # Vitest
cd frontend && npm run typecheck && npm run build
```

---

## Troubleshooting

- **`cv2` has no `VideoCapture`** → you have a broken OpenCV install from mixing
  `opencv-python` and `opencv-contrib-python`. Remove both and reinstall only
  `opencv-contrib-python==4.11.0.86`.
- **`mediapipe` has no `solutions`** → MediaPipe 1.x dropped them. Use
  `mediapipe==0.10.21` (pinned in `requirements.txt`).
- **`address already in use`** → a dev server from a previous run is still up.
  Run `make stop` (stops :8000 and :5173), then `make serve` again. Check with
  `make status`.
- **Backend offline badge** → start uvicorn; check `CORS_ORIGINS` and
  `VITE_BACKEND_URL`.
- **Camera blocked** → browsers require `https://` or `http://localhost`.
  Use `127.0.0.1`, not a random LAN IP, for local development.

---

## Data and ethics

- Use only `DICTIONERY` for training. `TSL Dictionary` prints the answer on the
  right half and must never be fed to a model.
- Original videos are never modified or deleted.
- Signer IDs are `unknown` unless you create `data/signer_labels.csv`; no IDs
  are invented.
- Confirm consent/licence with the corpus owners before publishing a model or
  demo. TSL signs differ from ASL and other sign languages; have a Deaf TSL
  expert validate labels.
