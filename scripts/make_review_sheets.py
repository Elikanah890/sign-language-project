#!/usr/bin/env python3
"""Build visual review sheets for signer annotation and duplicate inspection."""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from src.config import load_config


def extract_frame(video: Path, t: float, out: Path) -> bool:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video),
           "-frames:v", "1", "-y", str(out)]
    return subprocess.run(cmd, capture_output=True).returncode == 0 and out.exists()


def sheet(rows: list[tuple[Path, str]], out_path: Path, cols: int = 8, cell=(220, 150)) -> None:
    n = len(rows)
    if n == 0:
        print(f"[review] no rows for {out_path}")
        return
    rws = (n + cols - 1) // cols
    W, H = cell[0] * cols, (cell[1] + 22) * rws
    canvas = Image.new("RGB", (W, H), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    with tempfile.TemporaryDirectory() as tmp:
        for i, (video, caption) in enumerate(rows):
            img_path = Path(tmp) / f"{i}.jpg"
            if not video.exists() or not extract_frame(video, 2.0, img_path):
                continue
            img = Image.open(img_path).convert("RGB").resize(cell)
            x, y = (i % cols) * cell[0], (i // cols) * (cell[1] + 22)
            canvas.paste(img, (x, y))
            draw.text((x + 3, y + cell[1] + 4), caption[:34], fill=(230, 230, 230))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=85)
    print(f"[review] {out_path} ({n} cells)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = pd.read_csv(cfg.path("paths.labels"))
    out_dir = cfg.path("paths.review_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Alphabet sheet
    alpha = df[df["subset"] == "alphabet"].sort_values("headword")
    sheet([(cfg.resolve(r.video_path), f"{r.display_sw}: {r.filename[:22]}") for r in alpha.itertuples()],
          out_dir / "alphabet_sheet.jpg", cols=7)

    # Random signer review (for manual signer annotation)
    sample = df[df["subset"].isin(["multi_take", "single_take"])].sample(
        min(48, len(df)), random_state=11)
    sheet([(cfg.resolve(r.video_path), r.filename) for r in sample.itertuples()],
          out_dir / "signer_review.jpg", cols=8)

    # Duplicate inspection
    dups = df[df["duplicate_of"].notna() & (df["duplicate_of"] != "")]
    rows = []
    for r in dups.head(24).itertuples():
        rows.append((cfg.resolve(r.video_path), f"DUP {r.filename[:26]}"))
        target = df[df["filename"] == r.duplicate_of]
        if not target.empty:
            rows.append((cfg.resolve(target.iloc[0].video_path), f"ORIG {r.duplicate_of[:26]}"))
    sheet(rows, out_dir / "duplicates_review.jpg", cols=8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
