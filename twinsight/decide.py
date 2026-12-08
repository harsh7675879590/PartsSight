"""Decision engine mapping per-part evidence to TwinSight statuses."""

import math
import platform
from collections import Counter
from dataclasses import asdict

import cv2
import matplotlib
import numpy as np

from twinsight.calibrate import calibrate_panel
from twinsight.config import TwinSightConfig
from twinsight.evidence import ClassicalScorer, EvidenceScorer, PartEvidence
from twinsight.io import downscale_image
from twinsight.models import PartResult, SampleData, Status, VerificationReport
from twinsight.silhouette import segment_object_hull

_TWINSIGHT_VERSION = "0.1.0"


def _safe_round(val: float, digits: int) -> float | None:
    return round(val, digits) if math.isfinite(val) else None


def decide_part(
    ev: PartEvidence,
    config: TwinSightConfig,
    alignment_ok: bool = True,
    alignment_iou: float | None = None,
    edge_alignment: float | None = None,
) -> PartResult:
    """Apply visibility gate, alignment gate, validity checks, class rules, and edge gate."""
    part = ev.part
    scores: dict[str, float | int | None] = {
        "area_fullres": int(ev.clean_fullres_area),
        "coverage": _safe_round(ev.coverage, 3),
        "highlight": _safe_round(ev.highlight, 2),
        "texture": _safe_round(ev.texture, 2),
    }

    if ev.clean_fullres_area < config.min_area_fullres:
        return PartResult(
            id=part.id,
            name=part.name,
            kind=part.kind,
            status=Status.NOT_VISIBLE.value,
            scores=scores,
            reason=f"area {ev.clean_fullres_area} < {config.min_area_fullres}",
        )

    if not alignment_ok:
        iou_str = f"{alignment_iou:.2f}" if alignment_iou is not None else "n/a"
        edge_str = f"{edge_alignment:.2f}" if edge_alignment is not None else "n/a"
        return PartResult(
            id=part.id,
            name=part.name,
            kind=part.kind,
            status=Status.UNCERTAIN.value,
            scores=scores,
            reason=(
                f"alignment confidence low (IoU={iou_str}>={config.min_alignment_iou:.2f}, "
                f"edge_align={edge_str}>={config.min_edge_alignment:.2f})"
            ),
        )

    if not (math.isfinite(ev.coverage) and math.isfinite(ev.highlight) and math.isfinite(ev.texture)):
        return PartResult(
            id=part.id,
            name=part.name,
            kind=part.kind,
            status=Status.UNCERTAIN.value,
            scores=scores,
            reason="invalid or non-finite evidence values",
        )

    if part.kind == "structural":
        if ev.coverage >= config.coverage_threshold:
            return PartResult(
                id=part.id,
                name=part.name,
                kind=part.kind,
                status=Status.PRESENT.value,
                scores=scores,
                reason=f"coverage {ev.coverage:.2f} >= {config.coverage_threshold:.2f}",
            )
        return PartResult(
            id=part.id,
            name=part.name,
            kind=part.kind,
            status=Status.ABSENT.value,
            scores=scores,
            reason=f"coverage {ev.coverage:.2f} < {config.coverage_threshold:.2f}",
        )

    if ev.coverage < config.edge_threshold:
        return PartResult(
            id=part.id,
            name=part.name,
            kind=part.kind,
            status=Status.UNCERTAIN.value,
            scores=scores,
            reason=f"silhouette coverage {ev.coverage:.2f} < {config.edge_threshold:.2f} (edge/outside)",
        )

    # Hardware parts require both specular highlight and edge texture.
    hilite_ok = ev.highlight >= config.highlight_threshold
    tex_ok = ev.texture >= config.texture_threshold
    if hilite_ok and tex_ok:
        return PartResult(
            id=part.id,
            name=part.name,
            kind=part.kind,
            status=Status.PRESENT.value,
            scores=scores,
            reason=(
                f"highlight {ev.highlight:.1f} >= {config.highlight_threshold:.1f} "
                f"and texture {ev.texture:.1f} >= {config.texture_threshold:.1f}"
            ),
        )

    reasons: list[str] = []
    if not hilite_ok:
        reasons.append(f"highlight {ev.highlight:.1f} < {config.highlight_threshold:.1f}")
    if not tex_ok:
        reasons.append(f"texture {ev.texture:.1f} < {config.texture_threshold:.1f}")
    return PartResult(
        id=part.id,
        name=part.name,
        kind=part.kind,
        status=Status.ABSENT.value,
        scores=scores,
        reason="; ".join(reasons),
    )


def evaluate_sample(
    sample: SampleData,
    config: TwinSightConfig,
    scorer: EvidenceScorer | None = None,
) -> tuple[VerificationReport, list[PartEvidence]]:
    """Run the full Problem 1 verification pipeline on a loaded sample."""
    config.validate()

    real_s = downscale_image(sample.real_bgr, config.scale, is_mask=False)
    mask_s = downscale_image(sample.mask, config.scale, is_mask=True)
    real_lab_s = cv2.cvtColor(real_s, cv2.COLOR_BGR2LAB)

    calibration = calibrate_panel(real_lab_s, mask_s, sample.parts, config)
    hull_s = segment_object_hull(real_lab_s, mask_s, calibration, config)

    cad_fg_s = mask_s > 0
    union = int((hull_s | cad_fg_s).sum())
    if union > 0 and cad_fg_s.any():
        alignment_iou = float((hull_s & cad_fg_s).sum() / union)
        cad_s = downscale_image(sample.cad_bgr, config.scale, is_mask=False)
        cad_gray = cv2.cvtColor(cad_s, cv2.COLOR_BGR2GRAY)
        real_gray = cv2.cvtColor(real_s, cv2.COLOR_BGR2GRAY)
        c_edges = (cv2.Canny(cad_gray, 50, 140) > 0) & cad_fg_s
        if int(c_edges.sum()) >= 20:
            r_edges = cv2.Canny(real_gray, 40, 120)
            rad = max(3, int(round(24 * config.scale)))
            dil = cv2.dilate(r_edges, np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)) > 0
            edge_alignment = float(dil[c_edges].mean())
        else:
            edge_alignment = 1.0
        alignment_ok = (
            alignment_iou >= config.min_alignment_iou
            and edge_alignment >= config.min_edge_alignment
        )
    else:
        alignment_iou = 0.0
        edge_alignment = 1.0
        # Empty CAD mask has no visible parts to verify, so alignment gate is N/A.
        alignment_ok = not cad_fg_s.any()

    active_scorer = scorer or ClassicalScorer(config)
    evidences = active_scorer.score_all(
        real_bgr_scaled=real_s,
        real_lab_scaled=real_lab_s,
        mask_fullres=sample.mask,
        mask_scaled=mask_s,
        hull_mask_scaled=hull_s,
        calibration=calibration,
        parts=sample.parts,
    )

    part_results = [
        decide_part(
            ev,
            config,
            alignment_ok=alignment_ok,
            alignment_iou=alignment_iou,
            edge_alignment=edge_alignment,
        )
        for ev in evidences
    ]
    summary = {status.value: 0 for status in Status}
    for r in part_results:
        summary[r.status] = summary.get(r.status, 0) + 1

    # Detect mask IDs present in BMP (> min_area) that are missing from JSON manifest,
    # as well as duplicate part names in JSON.
    known_ids = {p.id for p in sample.parts}
    mask_counts = np.bincount(sample.mask.ravel(), minlength=256)
    unlisted_mask_ids = [
        {"id": int(sv), "area_fullres": int(cnt)}
        for sv, cnt in enumerate(mask_counts)
        if sv > 0 and sv not in known_ids and int(cnt) >= config.min_area_fullres
    ]
    name_counts = Counter(p.name for p in sample.parts)
    duplicate_part_names = sorted(name for name, c in name_counts.items() if c > 1)

    h_full, w_full = sample.real_bgr.shape[:2]
    h_work, w_work = real_s.shape[:2]
    cfg_dict = asdict(config)
    cfg_dict["structural_keywords"] = list(config.structural_keywords)
    cfg_dict["panel_keywords"] = list(config.panel_keywords)

    report = VerificationReport(
        image=sample.real_filename,
        sample_dir=sample.sample_dir,
        panel_lightness=calibration.panel_lightness,
        alignment={
            "silhouette_iou": round(alignment_iou, 4),
            "min_alignment_iou": config.min_alignment_iou,
            "edge_alignment": round(edge_alignment, 4),
            "min_edge_alignment": config.min_edge_alignment,
            "ok": alignment_ok,
        },
        metadata={
            "cad_filename": sample.cad_filename,
            "mask_filename": sample.mask_filename,
            "json_filename": sample.json_filename,
            "image_dimensions": {"width": int(w_full), "height": int(h_full)},
            "working_dimensions": {"width": int(w_work), "height": int(h_work), "scale": config.scale},
            "unlisted_mask_ids": unlisted_mask_ids,
            "duplicate_part_names": duplicate_part_names,
            "config": cfg_dict,
            "software_versions": {
                "twinsight": _TWINSIGHT_VERSION,
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
            },
        },
        summary=summary,
        parts=part_results,
    )
    return report, evidences
