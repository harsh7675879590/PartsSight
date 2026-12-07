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
    box_ids = [
        p.id
        for p in parts
        if any(kw.lower() in p.name.lower() for kw in config.panel_keywords)
    ]
    if not box_ids:
        box_ids = [p.id for p in parts if p.kind == "structural"]

    box_mask = np.isin(mask_scaled, box_ids).astype(np.uint8)
    if box_mask.sum() == 0:
        # Fallback to largest nonzero stencil region if no structural keyword matched.
        counts = np.bincount(mask_scaled.ravel(), minlength=256)
        counts[0] = 0
        best_id = int(np.argmax(counts))
        box_ids = [best_id] if best_id > 0 else []
        box_mask = (mask_scaled == best_id).astype(np.uint8)

    k = max(1, config.panel_erode_kernel)
    kernel = np.ones((k, k), np.uint8)
    eroded = cv2.erode(box_mask, kernel) > 0
    if eroded.sum() < 50:
        eroded = box_mask > 0

    if eroded.sum() == 0:
        return PanelCalibration(
            panel_lightness=float(np.median(real_lab[:, :, 0])),
            panel_lab=np.median(real_lab.reshape(-1, 3), axis=0).astype(np.float32),
            calibration_part_ids=box_ids,
        )

    panel_pixels = real_lab[eroded]
    panel_lab = np.median(panel_pixels, axis=0).astype(np.float32)
    panel_lightness = float(panel_lab[0])
    return PanelCalibration(
        panel_lightness=panel_lightness,
        panel_lab=panel_lab,
        calibration_part_ids=box_ids,
    )
