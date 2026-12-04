#!/usr/bin/env python3
"""Choose a curated, trainable vocabulary (default: 50 signs).

Only classes that already have cached features and >= min-takes recordings are
eligible. Proper nouns (capitalised headwords) and very long entries are
excluded by default so the demo vocabulary is useful, not place names.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
from pathlib import Path

import pandas as pd

from src.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--min-takes", type=int, default=2)
    ap.add_argument("--include-proper-nouns", action="store_true")
    ap.add_argument("--out", default="artifacts/selected_classes.txt")
    ap.add_argument("--csv", default="artifacts/selected_classes.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    feats = pd.read_csv(cfg.path("paths.features_dir") / "features_index.csv")
    feats = feats[feats["status"] == "ok"]
    df = feats.drop_duplicates("class_key")[["class_key", "label_id", "display_sw", "display_en", "n_takes"]].copy()
    df = df[df["n_takes"] >= args.min_takes]
    if not args.include_proper_nouns:
        df = df[~df["display_sw"].str[:1].str.isupper()]
    df = df[df["display_sw"].str.len().between(2, 28)]
    df["_len"] = df["display_sw"].str.len()
    df = df.sort_values(["n_takes", "_len", "display_sw"], ascending=[False, True, True])
    df = df.drop(columns=["_len"]).head(args.n)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(df["label_id"].tolist()) + "\n", encoding="utf-8")
    df.to_csv(args.csv, index=False)
    print(f"[select] {len(df)} classes -> {out}")
    print(df[["display_sw", "display_en", "n_takes"]].to_string(index=False))
    dist = df["n_takes"].value_counts().sort_index().to_dict()
    print(f"[select] takes distribution: {dist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
