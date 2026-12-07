"""Configuration loading for TwinSight."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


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
    structural_keywords: tuple[str, ...] = ("box", "cover", "plate")
    panel_keywords: tuple[str, ...] = ("box",)


def load_config(path: str | Path | None = None) -> TwinSightConfig:
    """Load TwinSightConfig from a YAML file, falling back to defaults."""
    if path is None:
        default_path = Path(__file__).resolve().parent.parent / "config.yaml"
        if not default_path.exists():
            return TwinSightConfig()
        path = default_path

    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return TwinSightConfig(
        scale=float(raw.get("scale", 0.5)),
        min_area_fullres=int(raw.get("min_area_fullres", 2500)),
        highlight_threshold=float(raw.get("highlight_threshold", 22.0)),
        texture_threshold=float(raw.get("texture_threshold", 12.0)),
        coverage_threshold=float(raw.get("coverage_threshold", 0.60)),
        edge_threshold=float(raw.get("edge_threshold", 0.60)),
        panel_erode_kernel=int(raw.get("panel_erode_kernel", 7)),
        part_erode_kernel=int(raw.get("part_erode_kernel", 3)),
        min_eroded_pixels=int(raw.get("min_eroded_pixels", 30)),
        dominant_min_ratio=float(raw.get("dominant_min_ratio", 0.25)),
        dominant_min_pixels=int(raw.get("dominant_min_pixels", 20)),
        silhouette_lab_dist=float(raw.get("silhouette_lab_dist", 22.0)),
        structural_keywords=tuple(raw.get("structural_keywords", ("box", "cover", "plate"))),
        panel_keywords=tuple(raw.get("panel_keywords", ("box",))),
    )
