"""Configuration loading and validation for TwinSight."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _as_float(raw: dict[str, Any], key: str, default: float) -> float:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Config '{key}' must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"Config '{key}' must be finite, got {val!r}")
    return out


def _as_int(raw: dict[str, Any], key: str, default: int) -> int:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Config '{key}' must be an integer, got {val!r}")
    return int(val)


def _as_keywords(raw: dict[str, Any], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    val = raw.get(key, default)
    if isinstance(val, str) or not isinstance(val, (list, tuple)):
        raise ValueError(f"Config '{key}' must be a list of non-empty strings, got {val!r}")
    cleaned = tuple(str(item).strip() for item in val if str(item).strip())
    if not cleaned:
        raise ValueError(f"Config '{key}' must contain at least one non-empty keyword")
    return cleaned


@dataclass
class TwinSightConfig:
    """Thresholds and processing parameters for Problem 1 verification."""

    scale: float = 0.5
    min_area_fullres: int = 2500
    highlight_threshold: float = 22.0
    texture_threshold: float = 12.0
    coverage_threshold: float = 0.60
    edge_threshold: float = 0.60
    panel_erode_kernel: int = 7
    part_erode_kernel: int = 3
    min_eroded_pixels: int = 30
    dominant_min_ratio: float = 0.25
    dominant_min_pixels: int = 20
    silhouette_lab_dist: float = 22.0
    min_alignment_iou: float = 0.50
    min_edge_alignment: float = 0.80
    structural_keywords: tuple[str, ...] = ("box", "cover", "plate")
    panel_keywords: tuple[str, ...] = ("box",)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all numeric ranges, finiteness, and keyword lists."""
        for name in (
            "scale",
            "highlight_threshold",
            "texture_threshold",
            "coverage_threshold",
            "edge_threshold",
            "dominant_min_ratio",
            "silhouette_lab_dist",
            "min_alignment_iou",
            "min_edge_alignment",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Config '{name}' must be a finite number, got {val!r}")

        if not (0.0 < self.scale <= 4.0):
            raise ValueError(f"Config 'scale' must be in (0, 4.0], got {self.scale}")
        if self.min_area_fullres < 0:
            raise ValueError(f"Config 'min_area_fullres' must be >= 0, got {self.min_area_fullres}")
        for ratio_name in ("coverage_threshold", "edge_threshold", "dominant_min_ratio", "min_alignment_iou", "min_edge_alignment"):
            r = getattr(self, ratio_name)
            if not (0.0 <= r <= 1.0):
                raise ValueError(f"Config '{ratio_name}' must be in [0.0, 1.0], got {r}")
        for int_pos in ("panel_erode_kernel", "part_erode_kernel", "min_eroded_pixels", "dominant_min_pixels"):
            iv = getattr(self, int_pos)
            if isinstance(iv, bool) or not isinstance(iv, int) or iv < 1:
                raise ValueError(f"Config '{int_pos}' must be an integer >= 1, got {iv!r}")
        if self.silhouette_lab_dist <= 0.0:
            raise ValueError(f"Config 'silhouette_lab_dist' must be > 0, got {self.silhouette_lab_dist}")
        if not self.structural_keywords:
            raise ValueError("Config 'structural_keywords' must not be empty")
        if not self.panel_keywords:
            raise ValueError("Config 'panel_keywords' must not be empty")


def load_config(path: str | Path | None = None) -> TwinSightConfig:
    """Load and validate TwinSightConfig from a YAML file."""
    if path is None:
        default_path = Path(__file__).resolve().parent.parent / "config.yaml"
        if not default_path.exists():
            return TwinSightConfig()
        path = default_path

    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    try:
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in configuration file {cfg_path}: {exc}") from exc

    if loaded is None:
        raw: dict[str, Any] = {}
    elif isinstance(loaded, dict):
        raw = loaded
    else:
        raise ValueError(f"Configuration file {cfg_path} must contain a YAML mapping, got {type(loaded).__name__}")

    return TwinSightConfig(
        scale=_as_float(raw, "scale", 0.5),
        min_area_fullres=_as_int(raw, "min_area_fullres", 2500),
        highlight_threshold=_as_float(raw, "highlight_threshold", 22.0),
        texture_threshold=_as_float(raw, "texture_threshold", 12.0),
        coverage_threshold=_as_float(raw, "coverage_threshold", 0.60),
        edge_threshold=_as_float(raw, "edge_threshold", 0.60),
        panel_erode_kernel=_as_int(raw, "panel_erode_kernel", 7),
        part_erode_kernel=_as_int(raw, "part_erode_kernel", 3),
        min_eroded_pixels=_as_int(raw, "min_eroded_pixels", 30),
        dominant_min_ratio=_as_float(raw, "dominant_min_ratio", 0.25),
        dominant_min_pixels=_as_int(raw, "dominant_min_pixels", 20),
        silhouette_lab_dist=_as_float(raw, "silhouette_lab_dist", 22.0),
        min_alignment_iou=_as_float(raw, "min_alignment_iou", 0.50),
        min_edge_alignment=_as_float(raw, "min_edge_alignment", 0.80),
        structural_keywords=_as_keywords(raw, "structural_keywords", ("box", "cover", "plate")),
        panel_keywords=_as_keywords(raw, "panel_keywords", ("box",)),
    )
