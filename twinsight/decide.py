"""Decision engine mapping per-part evidence to TwinSight statuses."""

import cv2

from twinsight.calibrate import calibrate_panel
from twinsight.config import TwinSightConfig
from twinsight.evidence import ClassicalScorer, EvidenceScorer, PartEvidence
from twinsight.io import downscale_image
from twinsight.models import PartResult, SampleData, Status, VerificationReport
from twinsight.silhouette import segment_object_hull


def decide_part(ev: PartEvidence, config: TwinSightConfig) -> PartResult:
    """Apply visibility gate, edge gate, and class-specific rules to one part."""
    part = ev.part
    scores: dict[str, float | int] = {
        "area_fullres": ev.clean_fullres_area,
        "coverage": round(ev.coverage, 3),
        "highlight": round(ev.highlight, 2),
        "texture": round(ev.texture, 2),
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

    if ev.coverage < config.edge_threshold:
        return PartResult(
            id=part.id,
            name=part.name,
            kind=part.kind,
            status=Status.UNCERTAIN.value,
            scores=scores,
            reason=f"silhouette coverage {ev.coverage:.2f} < {config.edge_threshold:.2f} (edge/outside)",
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
    real_s = downscale_image(sample.real_bgr, config.scale, is_mask=False)
    mask_s = downscale_image(sample.mask, config.scale, is_mask=True)
    real_lab_s = cv2.cvtColor(real_s, cv2.COLOR_BGR2LAB)

    calibration = calibrate_panel(real_lab_s, mask_s, sample.parts, config)
    hull_s = segment_object_hull(real_lab_s, mask_s, calibration, config)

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

    part_results = [decide_part(ev, config) for ev in evidences]
    summary = {status.value: 0 for status in Status}
    for r in part_results:
        summary[r.status] = summary.get(r.status, 0) + 1

    report = VerificationReport(
        image=sample.real_filename,
        sample_dir=sample.sample_dir,
        panel_lightness=calibration.panel_lightness,
        summary=summary,
        parts=part_results,
    )
    return report, evidences
