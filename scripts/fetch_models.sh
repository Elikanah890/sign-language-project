#!/usr/bin/env bash
# Download the MediaPipe Tasks models used by both the browser UI and the
# Python extractor. Models are vendored locally so runtime needs no CDN.
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)/frontend/public/models"
mkdir -p "$DIR"
HAND="$DIR/hand_landmarker.task"
POSE="$DIR/pose_landmarker_lite.task"
FACE="$DIR/face_landmarker.task"
[ -s "$HAND" ] || curl -sSL -o "$HAND" https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
[ -s "$POSE" ] || curl -sSL -o "$POSE" https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
[ -s "$FACE" ] || curl -sSL -o "$FACE" https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
ls -lh "$HAND" "$POSE" "$FACE"
