"""Configuration loading with project-relative paths and typed access."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"

# Enable deterministic CPU execution and quiet noisy MediaPipe/absl logs.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)
    root: Path = PROJECT_ROOT

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str) -> Path:
        value = self.get(dotted)
        if value is None:
            raise KeyError(f"Missing path config: {dotted}")
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def resolve(self, value: str | Path) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.root / p


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if overrides:
        raw = _deep_merge(raw, overrides)
    return Config(raw=raw)


def ensure_dirs(cfg: Config) -> None:
    for key in ("paths.manifest", "paths.labels", "paths.quality_report", "paths.features_dir", "paths.features_full",
                "paths.models_dir", "paths.models_full", "paths.reports_dir", "paths.review_dir"):
        p = cfg.path(key)
        target = p if p.suffix == "" else p.parent
        target.mkdir(parents=True, exist_ok=True)
