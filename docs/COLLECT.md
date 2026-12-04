# Recording new signers (the only real generalization fix)

Augmentation perturbs existing bodies; it does not create new people. To
recognize new signers you need new signers.

## Tool

```bash
python -m src.collect_data \
  --signer S01 \
  --label "asante" \
  --gloss "thank you" \
  --take 1 \
  --consent \
  --lighting daylight \
  --background office \
  --distance medium
```

Keys: **SPACE** starts/stops a ~3 s recording, **q/ESC** quits.

Output:

```
data/collected/
  raw/S01/asante/take01.mp4 ...
  recordings.csv
```

`recordings.csv` stores signer, label, gloss, take, consent, camera, resolution,
fps, lighting, background, distance and timestamp.

## Minimum viable set

| Block | Classes | Takes × signers | Clips |
|---|---:|---:|---:|
| Alphabet A–Z | 26 | 10 × 3 | 780 |
| Core words | 50 | 10 × 3 | 1,500 |
| Unknown / transitions | 1 + transitions | — | 300 |
| **Total** | **77** | | **~2,580** |

## Protocol

- 3–5 signers, balanced across classes and handedness.
- Vary shirt colour, background, lighting, camera distance and signing speed.
- Include rest, transition and "no sign" clips for rejection.
- Keep hands and face visible; avoid occlusion and motion blur.
- Record at 720p/25 fps or better.
- Get consent per signer and store it in the CSV.
- Have a Deaf TSL expert validate the label list before training.

## Enabling signer-independent evaluation

Create `data/signer_labels.csv`:

```csv
filename,signer_id
A a.mp4,S01
kaa (1a) - sit.mp4,S02
```

Then:

```bash
python -m src.train  --signer-split S01
python -m src.evaluate --signer-split S01
```

Classes without a recording from the held-out signer are dropped from that
experiment; the console reports the count.
