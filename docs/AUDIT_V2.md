# Audit v2 — user-testing feedback

Scope: explain the 50-word demo, the 89%-similarity rejection, the landmark
drawing, and the upload path; then document the fixes. No model retraining.

---

## Phase 1 — Audit and explanation

### 1. How the 50 words were selected

Source: `scripts/select_classes.py` (run as
`python scripts/select_classes.py --n 50 --min-takes 3`) over
`artifacts/landmarks_norm/features_index.csv` (the cached multi-variant clips).

Selection is **not random**. It is deterministic:

1. Keep only cached clips with `status == "ok"`.
2. Collapse to one row per word-level `class_key`.
3. Keep words with `n_takes >= 3` (three or more recordings/variants in the
   cache).
4. Exclude capitalised proper nouns unless `--include-proper-nouns` is passed.
5. Keep headwords with length 2–28.
6. Sort by `n_takes` descending, then shorter headword, then alphabetically.
7. Take the first `--n` (50).

Measured result:

- **57** word-level groups have `>= 3` recordings.
- **50** were selected: 49 groups with 3 recordings + `takwimu` with 4.
- The 7 left out (not errors, simply beyond the top 50) are:
  `hospitali`, `kandambili`, `karanga; njugunyasa`, `lala kifudifudi`,
  `nusu duara`, `tabaka (1)`, `tukana; tusi`.

Why not all 6,000+? The corpus has **6,975 distinct signs** (marker-preserving
`sign_key`) and **6,311 word-level groups**. Only **586** groups have 2+
recordings and only **57** have 3+. The remaining **5,574** have a single
recording. A 50-word demo needs repeated examples per word, so it is built from
the 57 eligible groups. Single-recording signs are not trained; they can be
added through **Enroll**.

### 2. Why 89% was rejected

The backend does **not** use a probability. For retrieval it computes:

- `top_sim` = highest **class-level cosine similarity** between the query
  embedding and the gallery (max over that word's variants).
- `second` = the next-best word's similarity.
- `margin = top_sim - second`.

Acceptance rule (`src/inference.py`, `gallery_config.json`):

```text
known  iff  top_sim >= 0.90  AND  margin >= 0.10
```

The API field named `confidence` is actually `max(0, top_sim)`. So the UI’s
“89% Confidence” meant **0.89 cosine similarity**, which is below 0.90 and is
correctly rejected. It is not a probability and not a model confidence.

Fix: the UI now labels this value **“Similarity score”**, explains that it is
cosine similarity rather than probability, and shows the live acceptance
thresholds (`similarity ≥ 0.90`, `margin ≥ 0.10`) fetched from `/health`.

### 3. `ingine` is not in the 50-word list

`ingine - another; othe.mp4` is a **single-take** entry (`n_takes = 1`,
`subset = single_take`), so it was never eligible for the 50-word demo.

Measured through the full landmark → backend path:

| Video | Status | Top match | Similarity | Margin |
|---|---|---|---|---|
| `ingine` | **unknown** | `amita` | 0.8762 | 0.2469 |
| `geji (c)` | **known** | `geji` | 0.9772 | 0.3037 |
| `amita (a)` | **known** | `amita` | 0.9996 | 0.2341 |

So rejecting `ingine` is correct behavior. The UI now says:

> Sign not recognized. It may be outside the 50-word demo, or your hand shape
> did not match closely enough.

It also shows the closest word and its similarity, e.g. “Closest: amita (88%
similarity) — below the 0.90 acceptance threshold.”

---

## Phase 2 — Landmark visualization

Implemented in `frontend/src/lib/skeleton.ts`:

- `HAND_CONNECTIONS`: standard MediaPipe 21 connections (thumb, index, middle,
  ring, pinky, palm base).
- `drawConnectors(...)`: draws wrist → knuckles → fingertips with a dark
  underlay and a colored bone layer.
- `drawLandmarks(...)`: draws the 21 joints; fingertips are slightly larger.
- `drawHandSkeleton(...)`: connectors + landmarks.
- `drawSkeletonFrame(...)`: clears the canvas, draws pose dots, then both hands.

Both paths use the same function:

- Live camera: `useSignRecognition.tick` → `drawSkeletonFrame`.
- Uploaded video preview: `analyzeVideo` → `drawSkeletonFrame` for every sampled
  frame; the last frame remains visible.

Toggle: **“Show skeleton”** in the header, default **on**. When off, only joint
dots are drawn. The setting applies to live and upload previews.

If you previously saw only dots, it was a stale frontend bundle. Rebuild/restart
Vite and hard-refresh the browser (Ctrl+Shift+R).

---

## Phase 3 — Upload pipeline parity

The browser extracts landmarks for **both** live and uploaded video through the
same function:

```text
detectFrame(video)
  → PoseLandmarker + HandLandmarker (Tasks, same .task models)
  → if full frame misses hands: crop upper body, upscale, run hands again
  → map crop landmarks back to full-frame normalized coordinates
  → send only landmark JSON
```

The backend then uses the same `frame_to_feature` + `resample_sequence` code as
training. Differences are only sampling:

| Path | Sampling | Window |
|---|---|---|
| Live | ~15 FPS (`DETECT_INTERVAL_MS=66`) | rolling ~3 s buffer |
| Upload | 12 FPS across the clip (max 64 frames) | whole clip or middle 8 s |

Both are resampled to 64 frames before inference. There is no separate
video-pixel preprocessing on the server.

Verification (measured above): known `geji` → 0.9772 known; known `amita` →
0.9996 known; `ingine` → 0.8762 unknown. The test used the same MediaPipe Tasks
models and crop fallback as the browser upload path.

### Note on the rejected upload

`ingine` is outside the 50-word demo. This is not an extraction failure: the
top-1 similarity (0.8762) and margin (0.2469) are healthy, but similarity is
below the 0.90 acceptance threshold. Use **Enroll this sign** to add it, or test
with a listed word (`geji`, `amita`, `kuni`, …).

---

## Phase 4 — UI clarity

- “Confidence” → **“Similarity score”** throughout the result panel.
- Added the explanation: “Cosine similarity, not a probability”, plus the live
  thresholds.
- Unknown message replaced with the requested text.
- Added a prominent banner: **“This is a 50-word demo. Signs outside the
  supported vocabulary return Unknown. See all 50 signs.”**
- Vocabulary panel now says: **“This is a 50-word demo. Words outside this list
  will return Unknown.”** and anchors from the banner (`#vocabulary`).
- Header badge now says **“50-word demo ready”** instead of “50 signs ready”.

---

## Verification

| Check | Result |
|---|---|
| `cd frontend && npm run typecheck` | pass |
| `cd frontend && npm test` | 10 tests pass |
| `cd frontend && npm run build` | pass |
| `python -m pytest` | 26 tests pass |
| Backend `/health` exposes thresholds | `sim_threshold: 0.9`, `margin_threshold: 0.1` |
| Known upload path (`geji`, `amita`) | known, correct labels |
| Out-of-vocabulary (`ingine`) | unknown, as designed |

Servers: backend `http://127.0.0.1:8000`, frontend `http://127.0.0.1:5173`.

---

## Files changed

- `frontend/src/lib/skeleton.ts` — `drawConnectors` + `drawLandmarks`, toggle support.
- `frontend/src/lib/skeleton.test.ts` — connector/landmark/toggle tests.
- `frontend/src/hooks/useSignRecognition.ts` — shared drawing, `showSkeleton`, thresholds.
- `frontend/src/components/RecognitionPanel.tsx` — similarity label, clearer unknown text.
- `frontend/src/components/ConfidenceBar.tsx` — default label “Similarity score”.
- `frontend/src/components/VocabularyPanel.tsx` — 50-word demo notice + anchor.
- `frontend/src/App.tsx` — skeleton toggle, demo banner, threshold prop.
- `frontend/src/types.ts` — health threshold fields.
- `src/serving/schemas.py`, `src/serving/main.py` — expose thresholds in `/health`.
- `src/inference.py` — safe default `margin_threshold`.

## Remaining limits (unchanged)

- The demo supports 50 words; others must be enrolled or added to the gallery.
- Held-out visual variant retrieval is low (Recall@1 ≈ 0.12); new signers still
  need new recordings.
- No model retraining was performed in this audit.
