"""Phase 1-2: audit the DICTIONERY tree and build leakage-safe metadata.

Reads videos with ffprobe only. Never modifies, moves or deletes source files.
Outputs:
  artifacts/dataset_manifest.csv   one row per video, technical facts
  artifacts/dataset_labels.csv     manifest + engineered labels / groups / splits
  artifacts/dataset_quality_report.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from src.config import load_config, ensure_dirs
from src.data.labels import parse_filename, to_record

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def discover_videos(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")
    files = [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    return sorted(files, key=lambda p: str(p).lower())


def probe(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if out.returncode != 0 or not out.stdout.strip():
            return {"status": "unreadable", "error": out.stderr.strip()[:200]}
        data = json.loads(out.stdout)
    except Exception as exc:  # noqa: BLE001
        return {"status": "unreadable", "error": str(exc)[:200]}

    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = any(s.get("codec_type") == "audio" for s in streams)
    fmt = data.get("format", {})
    if video is None:
        return {"status": "no_video_stream", "has_audio": audio}

    fps_raw = video.get("avg_frame_rate") or "0/1"
    try:
        num, den = fps_raw.split("/")
        fps = round(float(num) / float(den), 3) if float(den) else 0.0
    except Exception:  # noqa: BLE001
        fps = 0.0

    duration = fmt.get("duration") or video.get("duration") or 0
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        duration = 0.0

    try:
        size = int(fmt.get("size") or path.stat().st_size)
    except (TypeError, ValueError):
        size = path.stat().st_size

    return {
        "status": "ok",
        "duration": round(duration, 3),
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": fps,
        "codec": video.get("codec_name", ""),
        "has_audio": audio,
        "size_bytes": size,
        "bit_rate": int(fmt.get("bit_rate") or 0) if str(fmt.get("bit_rate", "0")).isdigit() else 0,
    }


def _load_signer_labels(root: Path) -> dict[str, str]:
    """Optional manual annotation file: filename,signer_id. Never invented."""
    path = root / "data" / "signer_labels.csv"
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
        return {str(r["filename"]): str(r["signer_id"]) for _, r in df.iterrows()}
    except Exception:  # noqa: BLE001
        return {}


def build_dataset(cfg) -> pd.DataFrame:
    raw_dir = cfg.path("paths.raw_dir")
    videos = discover_videos(raw_dir)
    print(f"[audit] discovered {len(videos)} videos under {raw_dir}")

    with ThreadPoolExecutor(max_workers=16) as pool:
        probes = list(pool.map(probe, videos))

    signer_map = _load_signer_labels(cfg.root)
    rows: list[dict] = []
    for path, info in zip(videos, probes):
        parsed = parse_filename(path.name)
        rel = str(path.relative_to(cfg.root))
        row = to_record(parsed, rel)
        row.update(info)
        row["signer_id"] = signer_map.get(path.name, "unknown")
        row.setdefault("error", "")
        rows.append(row)

    df = pd.DataFrame(rows)

    # Validity: readable video with a plausible duration.
    df["is_valid"] = (df["status"] == "ok") & (df["duration"] >= 0.5) & (df["size_bytes"] > 0)
    df.loc[~df["is_valid"] & (df["error"] == ""), "error"] = "invalid_or_short"

    # Duplicate detection: exact (size, duration, resolution) signature.
    sig = df.apply(
        lambda r: f"{r['size_bytes']}|{r['duration']}|{r['width']}x{r['height']}"
        if r["is_valid"] else None,
        axis=1,
    )
    df["dup_signature"] = sig
    first_seen: dict[str, str] = {}
    dup_of = []
    for _, r in df.iterrows():
        key = r["dup_signature"]
        if not r["is_valid"] or key is None:
            dup_of.append("")
        elif key in first_seen:
            dup_of.append(first_seen[key])
        else:
            first_seen[key] = r["filename"]
            dup_of.append("")
    df["duplicate_of"] = dup_of

    # Takes per class, counting only valid, non-duplicate clips.
    usable = df["is_valid"] & (df["duplicate_of"] == "")
    counts = df.loc[usable].groupby("class_key").size().to_dict()
    df["n_takes"] = df["class_key"].map(counts).fillna(0).astype(int)

    def classify(r) -> str:
        if r["group"] == "alphabet":
            return "alphabet"
        if not r["is_valid"]:
            return "invalid"
        if r["duplicate_of"]:
            return "duplicate"
        return "multi_take" if r["n_takes"] >= 2 else "single_take"

    df["subset"] = df.apply(classify, axis=1)

    # Stable ordering of takes within a class for deterministic splits.
    df = df.sort_values(["class_key", "take_index", "filename"]).reset_index(drop=True)
    df["take_rank"] = df.groupby("class_key").cumcount()
    return df


def write_quality_report(df: pd.DataFrame, out_path: Path) -> None:
    valid = df[df["is_valid"]]
    subsets = df["subset"].value_counts().to_dict()
    res = Counter(f"{int(r.width)}x{int(r.height)}@{r.fps:g}" for r in valid.itertuples())
    durations = valid["duration"]
    n_classes = df["class_key"].nunique()
    multi = df[(df["subset"] == "multi_take")]["class_key"].nunique()
    single = df[(df["subset"] == "single_take")]["class_key"].nunique()
    n_signs = df["sign_key"].nunique() if "sign_key" in df.columns else n_classes
    sign_counts = df.groupby("sign_key").size() if "sign_key" in df.columns else None
    signs_multi = int((sign_counts > 1).sum()) if sign_counts is not None else 0
    signers = Counter(df["signer_id"].value_counts().to_dict())

    lines = [
        "# TSL DICTIONERY dataset quality report",
        "",
        "Generated by `src/data/audit.py`. All numbers are measured with ffprobe.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Video files discovered | {len(df):,} |",
        f"| Readable / plausible | {len(valid):,} |",
        f"| Unreadable / invalid | {len(df) - len(valid):,} |",
        f"| Exact-duplicate candidates | {(df['duplicate_of'] != '').sum():,} |",
        f"| Distinct word-level class keys | {n_classes:,} |",
        f"| Distinct signs (marker-preserving) | {n_signs:,} |",
        f"| Signs with >=2 recordings | {signs_multi:,} |",
        f"| Headword groups with variants (`subset=multi_take`) | {multi:,} |",
        f"| Single-word classes | {single:,} |",
        f"| Total video time | {durations.sum() / 3600:.2f} h |",
        f"| Mean clip duration | {durations.mean():.2f} s |",
        f"| Median clip duration | {durations.median():.2f} s |",
        "",
        "> **Important:** visual inspection showed that the `(a)/(b)/(c)` variants in a",
        "> `multi_take` group are **different signs**, not re-takes. `multi_take` therefore",
        "> means 'headword with several distinct variants', not 'repeated recording'.",
        "> The marker-preserving `sign_key` column is the true sign identity.",
        "",
        "## Subsets",
        "",
        "| Subset | Clips |",
        "|---|---|",
    ]
    for key in ("multi_take", "single_take", "alphabet", "duplicate", "invalid"):
        lines.append(f"| {key} | {subsets.get(key, 0):,} |")

    lines += ["", "## Resolutions / FPS (readable clips)", "", "| Format | Clips |", "|---|---|"]
    for fmt, count in res.most_common(10):
        lines.append(f"| {fmt} | {count:,} |")

    lines += [
        "",
        "## Signers",
        "",
        f"Signer labels source: `data/signer_labels.csv` "
        f"({'present' if (df['signer_id'] != 'unknown').any() else 'MISSING'}).",
        "",
        "| signer_id | Clips |",
        "|---|---|",
    ]
    for sid, count in signers.most_common(20):
        lines.append(f"| {sid} | {count:,} |")

    invalid = df[~df["is_valid"]]
    lines += ["", "## Invalid / unreadable files", ""]
    if invalid.empty:
        lines.append("None detected.")
    else:
        lines.append("| File | Status | Error |")
        lines.append("|---|---|---|")
        for _, r in invalid.head(50).iterrows():
            lines.append(f"| `{r['filename']}` | {r['status']} | {r['error']} |")

    dup = df[df["duplicate_of"] != ""]
    lines += ["", "## Duplicate candidates (same size, duration and resolution)", ""]
    if dup.empty:
        lines.append("None detected.")
    else:
        lines.append("| File | Duplicate of |")
        lines.append("|---|---|")
        for _, r in dup.head(50).iterrows():
            lines.append(f"| `{r['filename']}` | `{r['duplicate_of']}` |")

    lines += [
        "",
        "## Leakage guard",
        "",
        "This report is built **only** from `data/DICTIONERY`, which has the signer centered",
        "and no printed definition slide. `TSL Dictionary` is intentionally excluded because",
        "its right half prints the answer.",
        "",
        "## Honest limits",
        "",
        "- Signer identity is `unknown` unless `data/signer_labels.csv` exists; no signer ID is invented.",
        "- Word identity and signer identity are confounded in the source corpus.",
        "- Single-take classes are for retrieval/indexing, not classifier training.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit the TSL DICTIONERY dataset")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    df = build_dataset(cfg)

    manifest_cols = [
        "video_path", "filename", "duration", "width", "height", "fps", "codec",
        "has_audio", "size_bytes", "bit_rate", "status", "error", "is_valid",
    ]
    df[manifest_cols].to_csv(cfg.path("paths.manifest"), index=False)

    label_cols = [
        "video_path", "filename", "headword", "gloss", "sense_marker", "numeric_sense",
        "take_marker", "class_key", "label_id", "sign_key", "sign_id",
        "display_sw", "display_en", "group",
        "take_index", "take_rank", "n_takes", "subset", "signer_id", "duplicate_of",
        "is_valid", "status", "error", "duration", "width", "height", "fps",
        "codec", "has_audio", "size_bytes",
    ]
    df[label_cols].to_csv(cfg.path("paths.labels"), index=False)
    write_quality_report(df, cfg.path("paths.quality_report"))

    print(f"[audit] manifest -> {cfg.path('paths.manifest')}")
    print(f"[audit] labels   -> {cfg.path('paths.labels')}")
    print(f"[audit] report   -> {cfg.path('paths.quality_report')}")
    print(df["subset"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
