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
    diff = real_lab.astype(np.float32) - calibration.panel_lab.reshape(1, 1, 3)
    dist = np.linalg.norm(diff, axis=2)
    fg_candidates = (dist < config.silhouette_lab_dist).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_candidates)
    if num_labels <= 1:
        return np.zeros(mask_scaled.shape[:2], dtype=bool)

    box_seed = np.isin(mask_scaled, calibration.calibration_part_ids)
    best_label = 0
    best_score = -1

    for lbl in range(1, num_labels):
        overlap = int(((labels == lbl) & box_seed).sum()) if box_seed.any() else 0
        score = overlap if overlap > 0 else int(stats[lbl, cv2.CC_STAT_AREA])
        if overlap > 0 and best_score > 0 and box_seed.any():
            if overlap > best_score:
                best_score = overlap
                best_label = lbl
        elif best_label == 0 or (overlap > 0 and score > best_score):
            best_score = score
            best_label = lbl

    if best_label == 0:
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
