"""Core data models for TwinSight part presence verification."""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Status(str, Enum):
    """Presence status assigned to each CAD part."""

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    UNCERTAIN = "UNCERTAIN"
    NOT_VISIBLE = "NOT_VISIBLE"


@dataclass(frozen=True)
class PartSpec:
    """Metadata for a single part from the CAD JSON manifest."""

    id: int
    name: str
    kind: str  # "structural" or "hardware"
    node_id: int = 0


@dataclass
class SampleData:
    """Loaded images, stencil mask, and part list for one inspection sample."""

    sample_dir: str
    real_filename: str
    cad_filename: str
    mask_filename: str
    json_filename: str
    real_bgr: np.ndarray
    cad_bgr: np.ndarray
    mask: np.ndarray
    parts: list[PartSpec]


@dataclass
class PanelCalibration:
    """Photometric calibration statistics derived from the CAD panel region."""

    panel_lightness: float
    panel_lab: np.ndarray
    calibration_part_ids: list[int]


@dataclass
class PartResult:
    """Verification verdict, numeric scores, and explanation for one CAD part."""

    id: int
    name: str
    kind: str
    status: str
    scores: dict[str, float | int | None] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class VerificationReport:
    """Full verification output for a single image."""

    image: str
    sample_dir: str
    panel_lightness: float
    summary: dict[str, int]
    parts: list[PartResult]
    alignment: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the verification report to a JSON-compatible dictionary."""
        return {
            "image": self.image,
            "sample_dir": self.sample_dir,
            "panel_lightness": round(self.panel_lightness, 2),
            "alignment": self.alignment,
            "metadata": self.metadata,
            "summary": self.summary,
            "parts": [p.to_dict() for p in self.parts],
        }
