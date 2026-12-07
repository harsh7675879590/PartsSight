"""Photometric panel calibration from CAD box region."""

import cv2
import numpy as np

from twinsight.config import TwinSightConfig
from twinsight.models import PanelCalibration, PartSpec


def calibrate_panel(
    real_lab: np.ndarray,
    mask_scaled: np.ndarray,
    parts: list[PartSpec],
    config: TwinSightConfig,
) -> PanelCalibration:
    """Estimate panel lightness and Lab color from the eroded CAD box region."""
    if real_lab.size == 0 or mask_scaled.size == 0:
        raise ValueError("Cannot calibrate panel on empty image or mask")
    if real_lab.shape[:2] != mask_scaled.shape[:2]:
        raise ValueError(
            f"Calibration shape mismatch: real_lab={real_lab.shape[:2]}, mask={mask_scaled.shape[:2]}"
        )

    box_ids = [
        p.id
        for p in parts
        if any(kw.lower() in p.name.lower() for kw in config.panel_keywords)
    ]
    if not box_ids:
        box_ids = [p.id for p in parts if p.kind == "structural"]

    box_mask = np.isin(mask_scaled, box_ids).astype(np.uint8) if box_ids else np.zeros(mask_scaled.shape[:2], dtype=np.uint8)
    if box_mask.sum() == 0:
        # Fallback to largest nonzero stencil region; never fall back to background ID 0.
        counts = np.bincount(mask_scaled.ravel(), minlength=256)
        counts[0] = 0
        best_id = int(np.argmax(counts))
        if best_id > 0 and counts[best_id] > 0:
            box_ids = [best_id]
            box_mask = (mask_scaled == best_id).astype(np.uint8)
        else:
            box_ids = []
            box_mask = np.zeros(mask_scaled.shape[:2], dtype=np.uint8)

    k = max(1, config.panel_erode_kernel)
    kernel = np.ones((k, k), np.uint8)
    eroded = cv2.erode(box_mask, kernel) > 0
    if int(eroded.sum()) < 50:
        eroded = box_mask > 0

    if int(eroded.sum()) == 0:
        flat_lab = real_lab.reshape(-1, 3).astype(np.float32)
        finite_mask = np.isfinite(flat_lab).all(axis=1)
        if not finite_mask.any():
            raise ValueError("real_lab contains no finite pixels for fallback calibration")
        panel_lab = np.median(flat_lab[finite_mask], axis=0).astype(np.float32)
        return PanelCalibration(
            panel_lightness=float(panel_lab[0]),
            panel_lab=panel_lab,
            calibration_part_ids=box_ids,
        )

    panel_pixels = real_lab[eroded].astype(np.float32)
    finite_mask = np.isfinite(panel_pixels).all(axis=1)
    if not finite_mask.any():
        raise ValueError("Calibration region contains no finite Lab pixels")
    panel_lab = np.median(panel_pixels[finite_mask], axis=0).astype(np.float32)
    panel_lightness = float(panel_lab[0])
    return PanelCalibration(
        panel_lightness=panel_lightness,
        panel_lab=panel_lab,
        calibration_part_ids=box_ids,
    )
