"""3-panel diagnostic visualization renderer for TwinSight."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from twinsight.evidence import PartEvidence
from twinsight.io import downscale_image
from twinsight.models import PartResult, SampleData, Status, VerificationReport


def _overlay_masks(
    base_rgb: np.ndarray,
    masks: list[tuple[np.ndarray, tuple[int, int, int], str]],
    alpha: float = 0.42,
) -> np.ndarray:
    """Blend colored semi-transparent overlays and contours onto an RGB image."""
    out = base_rgb.copy()
    for mask_bool, color, label in masks:
        if not mask_bool.any():
            continue
        color_arr = np.array(color, dtype=np.float32)
        out[mask_bool] = np.clip(
            out[mask_bool].astype(np.float32) * (1.0 - alpha) + color_arr * alpha,
            0,
            255,
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, color, 2)
        if label:
            ys, xs = np.where(mask_bool)
            cx, cy = int(xs.mean()), max(18, int(ys.min()) - 6)
            cv2.putText(
                out,
                label,
                (cx - 12, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
                cv2.LINE_AA,
            )
    return out


def render_report(
    sample: SampleData,
    report: VerificationReport,
    evidences: list[PartEvidence],
    out_path: str | Path,
    scale: float = 0.5,
) -> Path:
    """Render 3-panel verification figure (CAD, Real Present, Real Absent) with summary."""
    cad_s = cv2.cvtColor(downscale_image(sample.cad_bgr, scale), cv2.COLOR_BGR2RGB)
    real_s = cv2.cvtColor(downscale_image(sample.real_bgr, scale), cv2.COLOR_BGR2RGB)

    green = (46, 204, 113)
    red = (231, 76, 60)
    amber = (241, 196, 15)

    cad_layers: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    present_layers: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    absent_layers: list[tuple[np.ndarray, tuple[int, int, int], str]] = []

    absent_names: list[str] = []
    uncertain_names: list[str] = []

    for res, ev in zip(report.parts, evidences):
        # Skip massive structural box fill on overlays so hardware highlights remain readable;
        # outline structural parts subtly on CAD/present panels via contour-only if desired.
        is_box = res.kind == "structural"
        m = ev.clean_mask_scaled
        if res.status == Status.PRESENT.value:
            if not is_box:
                cad_layers.append((m, green, ""))
                present_layers.append((m, green, f"#{res.id}"))
        elif res.status == Status.ABSENT.value:
            cad_layers.append((m, red, f"#{res.id}"))
            absent_layers.append((m, red, f"#{res.id}"))
            absent_names.append(f"#{res.id} {res.name}")
        elif res.status == Status.UNCERTAIN.value:
            cad_layers.append((m, amber, f"?{res.id}"))
            absent_layers.append((m, amber, f"?{res.id}"))
            uncertain_names.append(f"#{res.id} {res.name}")

    panel1 = _overlay_masks(cad_s, cad_layers, alpha=0.45)
    panel2 = _overlay_masks(real_s, present_layers, alpha=0.40)
    panel3 = _overlay_masks(real_s, absent_layers, alpha=0.48)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), dpi=140)
    titles = [
        "CAD Reference (Green=Present, Red=Absent)",
        "Real Photo: Present Hardware",
        "Real Photo: Absent (Red) / Uncertain (Amber)",
    ]
    for ax, img, title in zip(axes, (panel1, panel2, panel3), titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    s = report.summary
    header = (
        f"TwinSight Verification | {report.image} | "
        f"PRESENT={s.get('PRESENT', 0)}  ABSENT={s.get('ABSENT', 0)}  "
        f"UNCERTAIN={s.get('UNCERTAIN', 0)}  NOT_VISIBLE={s.get('NOT_VISIBLE', 0)}"
    )
    fig.suptitle(header, fontsize=13, fontweight="bold", y=0.98)

    absent_line = "Absent: " + (", ".join(absent_names) if absent_names else "None")
    uncertain_line = "Uncertain (edge): " + (", ".join(uncertain_names) if uncertain_names else "None")
    fig.text(
        0.5,
        0.02,
        f"{absent_line}\n{uncertain_line}",
        ha="center",
        va="bottom",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f4f6f7", "edgecolor": "#bdc3c7"},
    )

    plt.tight_layout(rect=(0, 0.08, 1, 0.94))
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file
