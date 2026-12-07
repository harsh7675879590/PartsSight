"""Real-image object silhouette segmentation and convex hull construction."""

import cv2
import numpy as np

from twinsight.config import TwinSightConfig
from twinsight.models import PanelCalibration


def segment_object_hull(
    real_lab: np.ndarray,
    mask_scaled: np.ndarray,
    calibration: PanelCalibration,
    config: TwinSightConfig,
) -> np.ndarray:
    """Segment the main painted object via panel Lab proximity and return its convex hull mask."""
    if real_lab.size == 0 or mask_scaled.size == 0:
        return np.zeros(mask_scaled.shape[:2], dtype=bool)
    if not calibration.calibration_part_ids:
        return np.zeros(mask_scaled.shape[:2], dtype=bool)
    if not np.isfinite(calibration.panel_lab).all():
        return np.zeros(mask_scaled.shape[:2], dtype=bool)

    diff = real_lab.astype(np.float32) - calibration.panel_lab.reshape(1, 1, 3)
    dist = np.linalg.norm(diff, axis=2)
    fg_candidates = (np.isfinite(dist) & (dist < config.silhouette_lab_dist)).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_candidates)
    if num_labels <= 1:
        return np.zeros(mask_scaled.shape[:2], dtype=bool)

    box_seed = np.isin(mask_scaled, calibration.calibration_part_ids)
    best_label = 0

    if box_seed.any():
        overlaps = np.bincount(labels[box_seed].ravel(), minlength=num_labels)
        overlaps[0] = 0
        if overlaps.max() > 0:
            best_label = int(np.argmax(overlaps))
        else:
            # Foreground candidates did not overlap the expected CAD box region at all.
            return np.zeros(mask_scaled.shape[:2], dtype=bool)
    else:
        best_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    obj_mask = (labels == best_label).astype(np.uint8)
    ys, xs = np.where(obj_mask > 0)
    hull_mask = np.zeros(mask_scaled.shape[:2], dtype=np.uint8)
    if len(xs) >= 3:
        pts = np.column_stack((xs, ys)).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(hull_mask, hull, 1)
    else:
        hull_mask = obj_mask

    return hull_mask > 0
