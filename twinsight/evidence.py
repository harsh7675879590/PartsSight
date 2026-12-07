"""Per-part region filtering and photometric/texture evidence extraction."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

from twinsight.config import TwinSightConfig
from twinsight.models import PanelCalibration, PartSpec


def extract_dominant_region(
    part_mask: np.ndarray,
    min_ratio: float = 0.25,
    min_pixels: int = 20,
) -> np.ndarray:
    """Keep dominant connected components to discard anti-aliased border slivers."""
    binary = (part_mask > 0).astype(np.uint8)
    if binary.sum() == 0:
        return binary > 0

    ys, xs = np.where(binary > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = binary[y0:y1, x0:x1]

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(crop)
    if num_labels <= 1:
        return binary > 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    keep_thresh = max(max_area * min_ratio, float(min_pixels))

    kept_crop = np.zeros_like(crop, dtype=bool)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= keep_thresh:
            kept_crop |= labels == lbl

    # If all components were smaller than min_pixels, retain the single largest component.
    if not kept_crop.any():
        largest_lbl = 1 + int(np.argmax(areas))
        kept_crop = labels == largest_lbl

    out = np.zeros_like(binary, dtype=bool)
    out[y0:y1, x0:x1] = kept_crop
    return out


@dataclass
class PartEvidence:
    """Extracted geometric and photometric measurements for one CAD part."""

    part: PartSpec
    fullres_raw_area: int
    clean_fullres_area: int
    coverage: float
    highlight: float
    texture: float
    clean_mask_scaled: np.ndarray


class EvidenceScorer(ABC):
    """Pluggable interface for scoring per-part presence evidence."""

    @abstractmethod
    def score_all(
        self,
        real_bgr_scaled: np.ndarray,
        real_lab_scaled: np.ndarray,
        mask_fullres: np.ndarray,
        mask_scaled: np.ndarray,
        hull_mask_scaled: np.ndarray,
        calibration: PanelCalibration,
        parts: list[PartSpec],
    ) -> list[PartEvidence]:
        """Compute evidence measurements for every part in the manifest."""


class ClassicalScorer(EvidenceScorer):
    """CPU-fast classical scorer using Lab highlight, Sobel texture, and hull coverage."""

    def __init__(self, config: TwinSightConfig) -> None:
        self.config = config

    def score_all(
        self,
        real_bgr_scaled: np.ndarray,
        real_lab_scaled: np.ndarray,
        mask_fullres: np.ndarray,
        mask_scaled: np.ndarray,
        hull_mask_scaled: np.ndarray,
        calibration: PanelCalibration,
        parts: list[PartSpec],
    ) -> list[PartEvidence]:
        if not math.isfinite(self.config.scale) or self.config.scale <= 0.0:
            raise ValueError(f"Invalid scale {self.config.scale!r} in ClassicalScorer")

        l_ch = real_lab_scaled[:, :, 0].astype(np.float32)
        gray = cv2.cvtColor(real_bgr_scaled, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)

        full_counts = np.bincount(mask_fullres.ravel(), minlength=256)
        inv_scale_sq = 1.0 / (self.config.scale * self.config.scale)
        k = max(1, self.config.part_erode_kernel)
        erode_kernel = np.ones((k, k), np.uint8)
        panel_l_ok = math.isfinite(calibration.panel_lightness)

        results: list[PartEvidence] = []
        for part in parts:
            if not (1 <= part.id <= 255):
                results.append(
                    PartEvidence(
                        part=part,
                        fullres_raw_area=0,
                        clean_fullres_area=0,
                        coverage=0.0,
                        highlight=float("nan"),
                        texture=float("nan"),
                        clean_mask_scaled=np.zeros(mask_scaled.shape[:2], dtype=bool),
                    )
                )
                continue

            raw_full = int(full_counts[part.id]) if part.id < len(full_counts) else 0
            if raw_full == 0:
                results.append(
                    PartEvidence(
                        part=part,
                        fullres_raw_area=0,
                        clean_fullres_area=0,
                        coverage=0.0,
                        highlight=0.0,
                        texture=0.0,
                        clean_mask_scaled=np.zeros(mask_scaled.shape[:2], dtype=bool),
                    )
                )
                continue

            part_mask_s = mask_scaled == part.id
            clean_mask = extract_dominant_region(
                part_mask_s,
                min_ratio=self.config.dominant_min_ratio,
                min_pixels=self.config.dominant_min_pixels,
            )
            clean_scaled_px = int(clean_mask.sum())
            clean_full_est = int(round(clean_scaled_px * inv_scale_sq))

            if clean_scaled_px == 0:
                results.append(
                    PartEvidence(
                        part=part,
                        fullres_raw_area=raw_full,
                        clean_fullres_area=0,
                        coverage=0.0,
                        highlight=0.0,
                        texture=0.0,
                        clean_mask_scaled=clean_mask,
                    )
                )
                continue

            coverage = float(hull_mask_scaled[clean_mask].mean())

            ys, xs = np.where(clean_mask)
            y0, y1 = max(0, int(ys.min()) - k), min(clean_mask.shape[0], int(ys.max()) + k + 1)
            x0, x1 = max(0, int(xs.min()) - k), min(clean_mask.shape[1], int(xs.max()) + k + 1)
            crop_mask = clean_mask[y0:y1, x0:x1].astype(np.uint8)
            eroded_crop = cv2.erode(crop_mask, erode_kernel) > 0
            if int(eroded_crop.sum()) < self.config.min_eroded_pixels:
                eroded_crop = crop_mask > 0

            l_vals = l_ch[y0:y1, x0:x1][eroded_crop]
            g_vals = grad_mag[y0:y1, x0:x1][eroded_crop]

            l_finite = l_vals[np.isfinite(l_vals)]
            g_finite = g_vals[np.isfinite(g_vals)]

            if not panel_l_ok or l_finite.size == 0:
                highlight = float("nan")
            else:
                highlight = float(np.percentile(l_finite, 90) - calibration.panel_lightness)

            if g_finite.size == 0:
                texture = float("nan")
            else:
                texture = float(g_finite.mean())

            results.append(
                PartEvidence(
                    part=part,
                    fullres_raw_area=raw_full,
                    clean_fullres_area=clean_full_est,
                    coverage=coverage,
                    highlight=highlight,
                    texture=texture,
                    clean_mask_scaled=clean_mask,
                )
            )

        return results
