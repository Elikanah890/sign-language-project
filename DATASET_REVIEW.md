# TSL Dictionary Dataset Review

Review of `DICTIONARYY/` for the **Sign to Text** (Tanzanian Sign Language) project.
All numbers below were measured from the files, not estimated.

> **Correction (measured after this review):** later frame-by-frame inspection
> showed that the `(a)/(b)/(c)` groups are **different signs**, not re-takes.
> Pairwise feature similarity within a letter group is only slightly above random
> (cosine 0.844 vs 0.797). The corpus therefore has roughly **one recording per
> distinct sign**, and the "622 multi-take labels" below should be read as
> "622 headword groups whose variants differ." The shipped system uses retrieval;
> see `docs/EVALUATION.md` and `docs/RETRIEVAL.md`.

Companion files produced by this review:

- `dataset_manifest.csv` — one row per clip (path, label, duration, resolution, fps, codec, recording tags, size)
- `dataset_labels.csv` — manifest + cleaned `label`, `take`, `n_takes`, `subset`
- `dataset_review/*.jpg` — visual evidence sheets

---

## 1. TL;DR

1. There are **7,233 clips (~10.0 hours)** in `TSL Dictionary`, plus a **near-duplicate copy** in `DICTIONERY` (6,989 clips, ~6,600 same filenames, different encoding). Use **only `TSL Dictionary`**.
2. Labels are **Swahili words** (~6,530 distinct), **not 26 letters**. The letter folders are only alphabetical index folders.
3. **Most words have exactly one clip.** 5,912 of 6,534 labels have 1 take. Only **622 labels have 2–5 takes** (1,318 clips).
4. There is **one signer per word**, and the repeated takes I checked are the **same signer in the same session**. There is no cross-signer example of the same word.
5. The right half of every clip is a **definition slide containing the word in text** (Swahili + English) and often a picture of the sign. Training on full frames would let the model **read the answer**. Crop the signer (left half).
6. Audio is **silent** (30/30 sampled at about −91 dB). Drop audio.
7. **You cannot train a 6,000-class live recognizer from this data.** It is a dictionary/reference corpus, not a recognizer training set. It is usable for: alphabet reference, lexicon, retrieval/demo, and a small few-shot experiment on the 622 repeated words.
8. Best CPU-friendly route: **MediaPipe Holistic landmarks → small temporal model**, with a **frozen pretrained visual encoder** as a secondary feature, not end-to-end fine-tuning of a video transformer.

---

## 2. What is actually in the folders

| Item | Value |
|---|---|
| `TSL Dictionary` clips | 7,233 MP4 |
| `DICTIONERY` clips | 6,989 MP4 |
| Same filename in both trees | 6,599 |
| Total size | 5.06 GB (`TSL Dictionary`), 5.9 GB (`DICTIONERY`) |
| Total video time | **10.04 hours** |
| Duration | mean 5.0 s, median 5.0 s, 1% = 2.2 s, 99% = 8.0 s, max 12.0 s |
| Resolution / fps | 6,042 clips @ 1280×720 25 fps; 1,188 @ 1440×540 ~30 fps |
| Codec | H.264 video + AAC audio (silent) |
| Containers | two encoding batches; some keep original 2020 camera/export tags |
| Empty / broken files | 3 files, 0 bytes (see §6) |
| Truncated clips | 5 clips at 1.2 s |
| Corrupt/unreadable | none besides the 3 empty files |

### Per-letter inventory (from `TSL Dictionary`)

`paired` = clips that belong to a label with at least 2 takes.

| Letter | Clips | Labels | Paired clips | Median s | Letter-sign clip |
|---|---:|---:|---:|---:|:---:|
| A | 315 | 276 | 76 | 5.01 | yes |
| B | 405 | 361 | 82 | 5.36 | yes |
| C | 288 | 257 | 60 | 5.36 | yes |
| D | 242 | 219 | 44 | 5.36 | yes |
| E | 126 | 117 | 17 | 5.36 | yes |
| F | 283 | 244 | 74 | 5.36 | yes |
| G | 195 | 170 | 44 | 5.01 | yes |
| H | 243 | 216 | 50 | 4.32 | yes |
| I | 124 | 113 | 22 | 5.01 | yes |
| J | 197 | 178 | 37 | 4.32 | yes |
| K | 1,020 | 877 | 266 | 4.32 | no (exists in `DICTIONERY`) |
| L | 128 | 114 | 26 | 5.01 | yes |
| M | 942 | 901 | 79 | 5.01 | yes |
| N | 373 | 333 | 77 | 5.01 | yes |
| O | 100 | 96 | 8 | 5.01 | yes |
| P | 349 | 316 | 63 | 5.01 | yes |
| Q | 1 | 1 | 0 | 5.01 | yes |
| R | 128 | 120 | 16 | 5.01 | yes |
| S | 490 | 464 | 48 | 5.01 | yes |
| T | 435 | 391 | 82 | 5.01 | no (exists in `DICTIONERY`) |
| U | 507 | 465 | 81 | 5.36 | no (exists in `DICTIONERY`) |
| V | 94 | 80 | 26 | 4.32 | yes |
| W | 104 | 98 | 12 | 4.32 | yes |
| X | 1 | 1 | 0 | 4.32 | yes |
| Y | 39 | 36 | 6 | 5.01 | no (exists in `DICTIONERY`) |
| Z | 101 | 90 | 22 | 4.88 | no (exists in `DICTIONERY`) |
| **Total** | **7,230** | **6,534** | **1,318** | | **21 of 26** |

K and M are huge because they contain many `k*` and `m*` words, not because they have more sign examples per word.

---

## 3. Clip structure — and a serious leakage trap

In every clip sampled (80/80), the frame is a split-screen composite:

- **Left half:** the signer, fixed studio, blue background, maroon T-shirt.
- **Right half:** a definition card with the **word printed in Swahili and English** plus an illustration (sometimes a 3D hand showing the sign).
- The alphabet clips are the same layout, with "`A a` — the first sign of the alphabet" and a hand image on the right.

Checked on 80 random clips: **80/80 had the signer on the left and the bright slide on the right**. No flipped layouts found.

**Consequence:** if you feed full frames to a CNN, it can learn to read the word from the slide, or match the illustration, without learning the sign. Reported accuracy would be fake (near 100%), and live webcam inference would fail completely.

**Required preprocessing:** crop `x = 0 .. width/2` (the signer region), resize, and drop audio. Optionally run pose/hand detection inside that crop.

Also note: the signer is in frame the whole time; the sign itself occupies roughly the first 1–3 seconds, followed by a neutral hold. Frame sampling should cover the whole clip, not only the start.

Evidence: `dataset_review/clip_structure.jpg`.

---

## 4. Labels: words, not letters

- Filenames are `swahili headword - english gloss.mp4`, e.g. `acha (2); tengana - divorce.mp4`.
- Sense markers `(a)/(b)/(1)/(2)` are used for:
  - **additional takes of the same sign** (e.g. `abiria (a)` / `abiria (b)`, both "passenger"), and
  - **homographs with different meanings and different signs** (e.g. `acha (1) - leave` vs `acha (2) - stop`, `baka (1) - rape`, `baka (2) - spot`, `baka (3) - grab`).
- After cleaning: **6,534 sense-aware labels** across **6,150 headwords**. **327 headwords have more than one distinct gloss** and must not be merged.
- Label distribution: **5,912 labels with 1 take; 552 with 2; 67 with 3; 2 with 4; 1 with 5.**
- Only **1,318 clips** belong to the 622 multi-take labels.

The only alphabet-sign clips are the `A a.mp4 … Z z.mp4` files: **21 in `TSL Dictionary`** (K, T, U, Y, Z missing) and **5 more in `DICTIONERY`** (K, T, U, Y, Z), so all 26 letters exist across the two trees — but still **only one take per letter**.

**Do not treat each letter folder as a class.** Folder `C` contains 288 different C-words, not 288 examples of the letter C.

---

## 5. Signer check

Visual review of 48 clips sampled across all folders plus 24 random clips (`dataset_review/signers_sample.jpg`, `signers_over_time.jpg`):

- **At least 4 distinct signers** are visible: two women (one with long braids and a larger build, one slimmer) and two men (one older/bald, one younger/slimmer). There may be 5–6; the wardrobe is identical, which makes counting harder.
- All signers use the **same maroon top, same blue backdrop, same camera framing**. Only the person changes.
- The alphabet clips were recorded by different signers than many of the word clips in the same folder.
- `rdDateTimeUtc` tags look like **export/render times**, not acting times: several different signers appear within the same minute in the same letter folder. Do not use timestamps as signer IDs.
- Spot-checked 8 repeated-take pairs (`abiria`, `abudu`, `acha`, `adhana`, `adui`, `agano`, `aibu`, `aina`): each pair is the **same signer**, recorded within about 1–2 minutes. So the 622 multi-take labels give **same-signer re-takes**, not cross-signer variation.
- Consequence: **signer identity is confounded with word identity.** Every word was signed by one person only. A model can score well by recognizing the person, and there is no way to measure signer-independent accuracy without new recordings.

Evidence: `dataset_review/signers_sample.jpg`, `dataset_review/signers_over_time.jpg`, `dataset_review/same_word_takes.jpg`.

---

## 6. Data quality issues

1. **3 zero-byte files** (unreadable):
   - `B b/bara; nchi kavu - mainland; hinterland.mp4`
   - `S s/sanda - burial cloth; shroud.mp4`
   - `V v/volkano tuli; volkano bwete - dormant volcano.mp4`
2. **5 clips only 1.2 s long** — likely truncated: `haraka (b)`, `Joshua`, `sosawia`, `tafsiri mashine`, `ubadilishanaji maradufu (a)`.
3. **Duplicate tree:** `DICTIONERY` is the same material with different encoding/filenames. Do not add it as extra data. It only helps recover the 5 missing alphabet clips (still 1 take each).
4. **Silent audio:** 30/30 sampled clips at ~−91 dB. No narration or speech to exploit; drop the audio stream.
5. **Filenames are not clean labels:** semicolons, commas, parentheses, typos, trailing spaces, mixed languages (`Ikama. - Iqamamp4.mp4`), and named entities (countries, people, technical terms). A label-cleaning pass is required.
6. **No license/consent file** in the workspace. Confirm permission before training a public model or shipping a demo.

---

## 7. What this means for training

### What is realistic now

| Task | Feasible? | Why |
|---|---|---|
| 6,000-word live classifier | **No** | ~1 example per class, one signer per word, no cross-signer data |
| 622-word classifier on re-takes | **Partially** | 2–5 takes per class, same signer; good for pipeline testing, not for deployment |
| Alphabet A–Z classifier | **No, not yet** | 1 clip per letter, 26 clips total |
| Sign → word **retrieval** (nearest neighbour) | **Yes** | Works with 1 example per class; useful as a dictionary search/demo |
| Few-shot / prototype model on 622 classes | **Yes** | CPU-feasible with landmark features |
| Self-supervised pretraining on all 7,230 clips | **Yes, optional** | Can learn useful motion features, but validate on held-out takes and signers |
| Fine-tuning a video transformer (I3D, VideoMAE) | **Not on this CPU** | 10 h of video, 4-core i5, 16 GB RAM, ~4 GB free; too slow and will overfit |

### The hard truth

The dataset is a **dictionary/reference corpus**. It defines vocabulary and provides reference clips, but it is not a training set for a real recognizer. To ship "Sign to Text", you need **new recordings** with:

- multiple signers per word,
- multiple takes per word per signer,
- varied backgrounds, clothing, lighting, camera distances,
- continuous/transition examples and "no sign" negatives.

The existing 622 multi-take words are useful as an **initial evaluation set** and for a **demo**, but their re-takes are same-session/same-signer and visually very similar, so scores on them will be optimistic.

---

## 8. Recommended framing

Build three separate things instead of one 6,000-class model:

### A. Live fingerspelling A–Z (product-critical)
- 26 classes, one-hand static/short signs.
- Needs a small, purpose-built dataset: **26 letters × 10–20 takes × 3–5 signers ≈ 800–2,600 clips** (about 2–5 hours of video).
- Verify the TSL manual alphabet with Deaf TSL experts; do not assume ASL letters.

### B. Small live vocabulary (50–150 common words)
- Greetings, numbers, family, needs, question words, common verbs.
- **50 words × 10 takes × 3 signers = 1,500 clips** (~5–6 hours) is a realistic first product.
- Add an "unknown/neutral" class and transition examples.

### C. Dictionary lookup / learning mode (uses this dataset)
- Record or upload a clip → landmark embedding → nearest reference clip in the 6,000-word dictionary → show the Swahili/English definition from the existing slide.
- This is the honest use of the current corpus and still valuable for a TSL dictionary app.

---

## 9. CPU-feasible pipeline (i5-10210U, 16 GB RAM, CPU only)

Environment today: TensorFlow 2.21 installed; PyTorch, OpenCV and MediaPipe are **not** installed; FFmpeg/ffprobe are available. The `.gitignore` already expects `data/landmarks/`, `models/*.pt`, `models/*.onnx`, and a frontend — the plan below fits that layout.

### Stage 0 — Curate
- Use `TSL Dictionary` only; drop the 3 empty files; flag the 5 truncated clips.
- Clean labels from `dataset_labels.csv`; keep `label` sense-aware.
- Crop the left half; sample 16–32 frames per clip; no audio.
- Add signer labels by manual annotation or face clustering (4–6 people). This is small enough to do manually in a simple review UI.

### Stage 1 — Pretrained perception, no training yet
- **Primary: MediaPipe Holistic** (pretrained, CPU): 21 landmarks × 2 hands + upper-body pose (shoulders, elbows, wrists) + optional face.
- Normalize per frame: translate to shoulder midpoint, scale by shoulder distance, rotate into the torso frame. Do **not** horizontally flip (handedness is meaningful).
- Cache to `data/landmarks_norm/*.npz` (a few hundred MB).
- **Secondary: frozen ImageNet CNN** (MobileNetV3-Small or EfficientNet-B0), 112–160 px, 8–16 frames per clip, mean+max pooled. Cache embeddings (~20 MB total).
- Do **not** fine-tune the CNN in the first pass.

### Stage 2 — Train a small temporal head
- Input: landmark sequence (and optionally the frozen visual embedding).
- Model: 2-layer BiGRU or a small 1D-CNN + Transformer encoder, ~200k–1M parameters.
- Heads: linear/prototype for retrieval, ArcFace or cosine softmax for few-shot.
- Train first as a **few-shot episodic** model (e.g., 10-way 2-shot) on the 622 multi-take labels; this avoids a 6,000-way softmax on 1,318 clips.
- Baselines before any deep model: nearest-neighbour/prototype on landmark features. Keep it as the reference number.

### Stage 3 — Optional light fine-tune
- Only if Stage 2 saturates: unfreeze the **last block** of the visual encoder, freeze BatchNorm, LR ~1e-4, 10–20 epochs, early stopping. Never full end-to-end fine-tuning on this machine.

### CPU budget (rough, to verify with a small benchmark)
| Step | Work | Estimate |
|---|---|---|
| Landmarks, all clips at 10 fps | ~360k frames | 4–10 h (overnight) |
| Landmarks, only 1,318 paired clips | ~66k frames | 20–60 min |
| Visual features, 8 frames × 7,230 clips | ~58k frames | 20–60 min |
| Head training on cached features | 622 classes | minutes per epoch |
| Full 26-class alphabet model | <3k clips | trains in minutes |

Memory note: the machine currently shows ~11 GB used and only ~3.9 GB available. Close other apps or add swap before extraction; cache features to disk instead of holding videos in RAM.

---

## 10. Preventing overfitting — concrete rules

### Splits (most important)
- **Never split clips randomly.** Takes of the same word must stay on the same side.
- Use `GroupKFold` / `GroupShuffleSplit` with `label` as the group.
- Train on take 1, validate on take 2 for the 552 two-take labels; for 3+ takes, hold out one take.
- Hold out **entire letter blocks** as an additional stress test (e.g., no `k*` words in training, test on `k*`).
- Once signer labels exist, do **leave-one-signer-out**. Because each word is signed by only one person, this measures "unseen signer + unseen word"; report it explicitly, not as ordinary accuracy.
- Keep the 5,912 single-take labels out of supervised training. Use them only for retrieval evaluation or self-supervised pretraining.
- Deduplicate near-identical files (the two folder trees, and re-takes with high frame similarity).

### Augmentation
- Temporal: random 16–32 frame window, speed 0.85–1.15×, frame dropout.
- Spatial: ±5% translation, ±10% scale, ±10° rotation, small landmark noise (σ ≈ 0.01–0.02).
- Photometric (visual branch only): brightness, contrast, gamma, slight blur/noise.
- **No horizontal flip** (or flip and swap left/right hand labels; otherwise you teach wrong handedness).
- Do not use heavy cutout that hides the hands.

### Regularization and training
- Small model, dropout 0.3–0.5, weight decay 1e-4, label smoothing 0.1.
- Cosine schedule + warmup, gradient clipping, early stopping on grouped validation only.
- Class-balanced sampling; exclude 1-take classes instead of oversampling them.
- Prototype/metric learning and few-shot episodes rather than a huge softmax.
- Report **train vs validation gap** and the gap between same-signer and cross-signer results.
- 5-fold grouped CV and ensemble fold predictions if time allows.
- For live mode, add a **distance/rejection threshold** so unknown signs produce "not recognized" rather than a random word.

### What "pretrained" should mean here
- Use MediaPipe/ImageNet models as **frozen feature extractors**. That is the safe kind of pretraining for this data size.
- Optionally do self-supervised pretraining (masked landmark reconstruction or contrastive) on all 7,230 clips, then fine-tune the small head. Validate strictly on held-out takes; if the gain disappears under signer-disjoint validation, drop it.
- ASL/other sign-language pretrained models (I3D/WLASL, Sign Language Transformers) are **not** TSL models. Test transfer on a small TSL set before committing; TSL handshapes and grammar differ.

---

## 11. Evaluation protocol

Report all four, not one number:

1. **Same-signer, new-take accuracy** on the 622 multi-take labels (optimistic upper bound).
2. **Unseen-word retrieval** on all 6,534 labels: record a clip, rank reference clips; report Recall@1, Recall@5, Recall@10 and mean rank.
3. **Signer-disjoint** results once signer labels exist.
4. **Live latency**: landmark extraction + model inference per frame, buffer length, time-to-decision; target <100 ms per inference step and a decision within 1–2 s.

Also inspect per-class confusion, especially minimal pairs (handshape, palm orientation, movement direction), and per-letter accuracy. A high top-1 with poor Recall@5 usually means the model memorized signers.

---

## 12. Data collection plan (to actually ship)

Minimum viable TSL recognizer:

| Block | Classes | Takes × signers | Clips | Video |
|---|---:|---:|---:|---:|
| Alphabet | 26 | 10 × 3 | 780 | ~1.5 h |
| Core words | 50 | 10 × 3 | 1,500 | ~3 h |
| Unknown/transition | 1 + transitions | — | 300 | ~0.5 h |
| **Total** | **77** | | **~2,580** | **~5 h** |

Rules for recording:
- 3+ signers, balanced across classes.
- Vary background, shirt color, distance, lighting, camera angle.
- Include rest/transition/no-sign clips.
- Keep the sign centered, hands visible, no face occlusion.
- Store raw video + a CSV with `clip, signer_id, label, take, background, device`.
- Get consent and a license.

Then the existing 7,230-clip dictionary becomes the **reference/lexicon and retrieval gallery**, and the new ~2,580 clips become the **recognition training set**. That separation is what prevents the current confounds.

---

## 13. Decisions needed

1. **Product scope:** alphabet only, 50-word demo, or full dictionary lookup? (Recommended: alphabet + 50 words + dictionary lookup, in that order.)
2. **Pretrained route:** MediaPipe landmarks (recommended for CPU and small data), frozen ImageNet CNN + landmarks, or both?
3. **Can you record new data?** If yes, plan §12. If no, the honest deliverable is a retrieval/dictionary app, not live translation.
4. **Who verifies TSL correctness?** A Deaf TSL signer/linguist should review the 26 alphabet clips and the 50-word list.
5. **License/consent** for the 2020 videos.

---

## Appendix — files created by this review

| File | Purpose |
|---|---|
| `dataset_manifest.csv` | Technical manifest of all 7,233 clips |
| `dataset_labels.csv` | Cleaned labels, takes, supervised/retrieval subset |
| `dataset_review/signers_sample.jpg` | 48-clip signer sample across all letters |
| `dataset_review/signers_over_time.jpg` | Chronological sample, shows multiple signers |
| `dataset_review/per_letter_sample.jpg` | Letter-sign clip + one word per folder |
| `dataset_review/clip_structure.jpg` | Frames across one clip (signer left, slide right) |
| `dataset_review/same_word_takes.jpg` | Evidence that `(a)/(b)` takes share the same signer |
