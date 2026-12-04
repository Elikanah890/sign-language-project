"""Phase 9: interactive recording tool for NEW signers (the only real fix for
signer generalization).

Usage:
  python -m src.collect_data --signer S01 --label "asante" --gloss "thank you" --take 1 --consent

Keys in the preview window:
  SPACE  start a recording (press again to stop early)
  q/ESC  quit
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
from pathlib import Path

import cv2

from src.config import PROJECT_ROOT


def slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return s or "sign"


def append_metadata(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record new TSL samples from a new signer")
    ap.add_argument("--signer", required=True, help="anonymous signer id, e.g. S01")
    ap.add_argument("--label", default=None, help="Swahili label")
    ap.add_argument("--gloss", default="", help="English gloss")
    ap.add_argument("--take", type=int, default=1)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--consent", action="store_true", help="signer consented to anonymous recording")
    ap.add_argument("--lighting", default="")
    ap.add_argument("--background", default="")
    ap.add_argument("--distance", default="")
    ap.add_argument("--out", default="data/collected")
    args = ap.parse_args(argv)

    if not args.consent:
        answer = input("Does the signer consent to anonymous recording for model training? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Consent not given. Aborting.")
            return 2

    label = args.label or input("Swahili label: ").strip()
    gloss = args.gloss or input("English gloss (optional): ").strip()
    if not label:
        print("A label is required.")
        return 2

    out_root = PROJECT_ROOT / args.out / "raw" / args.signer / slug(label)
    out_root.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}")
        return 2
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if width > 1280:
        scale = 1280.0 / width
        width, height = 1280, int(height * scale)

    take = args.take
    print(f"Signer={args.signer} label='{label}' camera={args.camera} {width}x{height}@{fps:.0f}")
    print("SPACE = record, q/ESC = quit")
    writer = None
    recording = False
    frames_written = 0
    target_frames = int(args.seconds * fps)
    out_path: Path | None = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed")
                break
            frame = cv2.resize(frame, (width, height))
            preview = frame.copy()
            status = "RECORDING" if recording else "READY"
            cv2.putText(preview, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 0, 255) if recording else (0, 255, 0), 2)
            cv2.putText(preview, f"{args.signer} | {label} | take {take}", (16, 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("TSL collect", preview)

            if recording and writer is not None:
                writer.write(frame)
                frames_written += 1
                if frames_written >= target_frames:
                    recording = False

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                if not recording and writer is None:
                    out_path = out_root / f"take{take:02d}.mp4"
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    recording = True
                    frames_written = 0
                elif recording:
                    recording = False

            if writer is not None and not recording and frames_written > 0:
                writer.release()
                writer = None
                meta_path = PROJECT_ROOT / args.out / "recordings.csv"
                append_metadata(meta_path, {
                    "path": str(out_path.relative_to(PROJECT_ROOT)),
                    "signer_id": args.signer,
                    "label": label,
                    "gloss": gloss,
                    "take": take,
                    "consent": True,
                    "camera": args.camera,
                    "width": width,
                    "height": height,
                    "fps": round(fps, 2),
                    "lighting": args.lighting,
                    "background": args.background,
                    "distance": args.distance,
                    "recorded_at": dt.datetime.now().isoformat(timespec="seconds"),
                })
                print(f"Saved {out_path} ({frames_written} frames) -> {meta_path}")
                take += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
