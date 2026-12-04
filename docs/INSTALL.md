# Installation (Ubuntu, CPU only)

Verified on Ubuntu 24.04, Python 3.11.10, Node 20, Intel i5-10210U, 16 GB RAM.

## System packages

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip ffmpeg build-essential
```

`ffmpeg`/`ffprobe` are required by the audit and review-sheet scripts.

## Python environment

```bash
cd "/home/karera/felix project"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The pinned versions matter:

- `mediapipe==0.10.21` — the 1.x series removed `mp.solutions`; this project uses
  the legacy Holistic fallback and the Tasks API.
- `opencv-contrib-python==4.11.0.86` — do **not** also install `opencv-python`;
  mixing them deletes shared `cv2` files.
- `onnx==1.16.2` — newer onnx requires protobuf ≥ 6, which conflicts with
  MediaPipe's protobuf 4.25.
- `numpy==1.26.4` — required by MediaPipe 0.10.21.
- `faiss-cpu` — flat cosine index for the 6,975-sign gallery.

## Frontend

```bash
cd frontend
npm install          # runs scripts/copy-mediapipe.mjs
npm run dev
```

`npm install` copies the MediaPipe wasm bundle from `node_modules` into
`public/mediapipe/wasm`. The full-body model also needs `face_landmarker.task`;
`./scripts/fetch_models.sh` downloads it if missing. The `.task` models are vendored in `public/models/`;
if they are missing (fresh clone), fetch them once:

```bash
./scripts/fetch_models.sh
```

Nothing is loaded from a CDN at runtime.

## Models used

| File | Purpose |
|---|---|
| `frontend/public/models/pose_landmarker_lite.task` | 33 pose landmarks |
| `frontend/public/models/hand_landmarker.task` | 21 landmarks × 2 hands |
| `frontend/public/models/face_landmarker.task` | 468 face landmarks (full-body v2) |

Python extraction loads the same files, so training and live inference share
landmark definitions.

## Smoke check

```bash
python -c "import cv2, mediapipe, torch, onnxruntime; print('ok')"
pytest
cd frontend && npm run typecheck && npm run build
```
