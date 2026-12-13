"""3-panel diagnostic visualization renderer for TwinSight."""

from pathlib import Path
import os
import tempfile
import textwrap

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from twinsight.evidence import PartEvidence
from twinsight.io import downscale_image
from twinsight.models import SampleData, Status, VerificationReport

_PALETTE = {
    Status.PRESENT.value: (46, 204, 113),     # Emerald
    Status.ABSENT.value: (239, 68, 68),       # Vivid Red
    Status.UNCERTAIN.value: (245, 158, 11),   # Amber
    Status.NOT_VISIBLE.value: (148, 163, 184),
}


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 4) -> bool:
    """Return True if two (x0, y0, x1, y1) rectangles overlap with padding."""
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _draw_pill_badge(
    img: np.ndarray,
    text: str,
    anchor_xy: tuple[int, int],
    target_xy: tuple[int, int],
    color: tuple[int, int, int],
    draw_leader: bool = False,
) -> None:
    """Draw a high-contrast dark pill badge with colored border and optional leader line."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 7, 5
    x0, y0 = anchor_xy
    x1, y1 = x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y

    if draw_leader:
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        cv2.line(img, target_xy, (cx, cy), (17, 18, 20), 3, cv2.LINE_AA)
        cv2.line(img, target_xy, (cx, cy), color, 1, cv2.LINE_AA)

    roi = img[y0:y1, x0:x1]
    if roi.size > 0:
        bg_fill = np.full_like(roi, (17, 18, 20))
        cv2.addWeighted(bg_fill, 0.86, roi, 0.14, 0, dst=roi)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    cv2.putText(
        img,
        text,
        (x0 + pad_x, y0 + pad_y + th - baseline // 2 + 1),
        font,
        font_scale,
        (248, 250, 252),
        thickness,
        cv2.LINE_AA,
    )


def _place_and_draw_labels(
    img: np.ndarray,
    label_specs: list[tuple[np.ndarray, tuple[int, int, int], str]],
) -> None:
    """Place badge labels without overlap using candidate offsets around each part."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    pad_x, pad_y = 7, 5

    placed: list[tuple[int, int, int, int]] = []
    # Sort smaller masks first so bolt heads claim inner positions cleanly while washers step out.
    ordered = sorted(label_specs, key=lambda item: int(item[0].sum()))

    for mask_bool, color, text in ordered:
        if not text or not mask_bool.any():
            continue
        ys, xs = np.where(mask_bool)
        cx, cy = int(xs.mean()), int(ys.mean())
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        bw, bh = tw + 2 * pad_x, th + 2 * pad_y

        candidates = [
            (cx - bw // 2, y_min - bh - 8),      # above
            (cx - bw // 2, y_max + 8),           # below
            (x_max + 10, cy - bh // 2),          # right
            (x_min - bw - 10, cy - bh // 2),     # left
            (x_max + 8, y_min - bh - 4),         # top-right
            (x_min - bw - 8, y_min - bh - 4),    # top-left
            (x_max + 8, y_max + 6),              # bottom-right
            (x_min - bw - 8, y_max + 6),         # bottom-left
            (cx - bw // 2, y_min - 2 * bh - 14), # far above
            (cx - bw // 2, y_max + bh + 14),     # far below
        ]

        chosen: tuple[int, int, int, int] | None = None
        for idx, (cand_x, cand_y) in enumerate(candidates):
            px = max(6, min(w - bw - 6, cand_x))
            py = max(6, min(h - bh - 6, cand_y))
            box = (px, py, px + bw, py + bh)
            if not any(_boxes_overlap(box, prev) for prev in placed):
                chosen = box
                draw_leader = idx >= 2 or abs((px + bw // 2) - cx) > 36
                break

        if chosen is None:
            px = max(6, min(w - bw - 6, candidates[0][0]))
            py = max(6, min(h - bh - 6, candidates[0][1]))
            chosen = (px, py, px + bw, py + bh)
            draw_leader = True

        placed.append(chosen)
        _draw_pill_badge(img, text, (chosen[0], chosen[1]), (cx, cy), color, draw_leader=draw_leader)


def _overlay_masks(
    base_rgb: np.ndarray,
    masks: list[tuple[np.ndarray, tuple[int, int, int], str]],
    alpha: float = 0.28,
) -> np.ndarray:
    """Blend semi-transparent fills, crisp contours, and collision-free pill labels."""
    out = base_rgb.copy()
    for mask_bool, color, _ in masks:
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
        cv2.drawContours(out, contours, -1, (15, 23, 42), 4, cv2.LINE_AA)
        cv2.drawContours(out, contours, -1, color, 2, cv2.LINE_AA)

    _place_and_draw_labels(out, masks)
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

    green = _PALETTE[Status.PRESENT.value]
    red = _PALETTE[Status.ABSENT.value]
    amber = _PALETTE[Status.UNCERTAIN.value]

    cad_layers: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    present_layers: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    absent_layers: list[tuple[np.ndarray, tuple[int, int, int], str]] = []

    absent_details: list[str] = []
    uncertain_details: list[str] = []

    target_hw = cad_s.shape[:2]
    for res, ev in zip(report.parts, evidences):
        is_box = res.kind == "structural"
        m = ev.clean_mask_scaled
        if m.shape[:2] != target_hw:
            m = cv2.resize(
                m.astype(np.uint8),
                (target_hw[1], target_hw[0]),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        if res.status == Status.PRESENT.value:
            if not is_box:
                cad_layers.append((m, green, ""))
                present_layers.append((m, green, f"#{res.id}"))
        elif res.status == Status.ABSENT.value:
            cad_layers.append((m, red, f"#{res.id}"))
            absent_layers.append((m, red, f"#{res.id}"))
            absent_details.append(f"#{res.id} {res.name} ({res.reason})")
        elif res.status == Status.UNCERTAIN.value:
            cad_layers.append((m, amber, f"?{res.id}"))
            absent_layers.append((m, amber, f"?{res.id}"))
            uncertain_details.append(f"#{res.id} {res.name} ({res.reason})")

    panel1 = _overlay_masks(cad_s, cad_layers, alpha=0.30)
    panel2 = _overlay_masks(real_s, present_layers, alpha=0.25)
    panel3 = _overlay_masks(real_s, absent_layers, alpha=0.32)

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.9), dpi=140, facecolor="#141518")
    titles = [
        "1. CAD Reference (Verifiable Hardware)",
        "2. Real Photo — Present Hardware",
        "3. Real Photo — Absent & Edge Review",
    ]
    for ax, img, title in zip(axes, (panel1, panel2, panel3), titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=10.5, fontweight="semibold", color="#eceef2", pad=8, loc="left")
        ax.set_facecolor("#0b0c0e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2d34")
            spine.set_linewidth(1.0)
        ax.set_xticks([])
        ax.set_yticks([])

    s = report.summary
    al = report.alignment or {}
    iou_txt = f"IoU {al.get('silhouette_iou', 1.0):.3f}" if al else ""
    header = (
        f"TwinSight Inspection  ·  {report.image}  ·  "
        f"Panel L* {report.panel_lightness:.1f}"
        + (f"  ·  {iou_txt}" if iou_txt else "")
    )
    fig.suptitle(header, fontsize=13, fontweight="semibold", color="#f4f5f7", y=0.97)

    legend_handles = [
        mpatches.Patch(color=np.array(green) / 255.0, label=f"PRESENT ({s.get('PRESENT', 0)})"),
        mpatches.Patch(color=np.array(red) / 255.0, label=f"ABSENT ({s.get('ABSENT', 0)})"),
        mpatches.Patch(color=np.array(amber) / 255.0, label=f"UNCERTAIN ({s.get('UNCERTAIN', 0)})"),
        mpatches.Patch(color=np.array(_PALETTE[Status.NOT_VISIBLE.value]) / 255.0, label=f"NOT_VISIBLE ({s.get('NOT_VISIBLE', 0)})"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
        frameon=True,
        facecolor="#1d2024",
        edgecolor="#2a2d34",
        labelcolor="#d1d5db",
        fontsize=9.0,
    )

    absent_line = textwrap.fill(
        "ABSENT: " + ("  |  ".join(absent_details) if absent_details else "None — all visible hardware verified"),
        width=145,
    )
    uncertain_line = textwrap.fill(
        "UNCERTAIN (edge): " + ("  |  ".join(uncertain_details) if uncertain_details else "None"),
        width=145,
    )
    fig.text(
        0.5,
        0.025,
        f"{absent_line}\n{uncertain_line}",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#d1d5db",
        family="monospace",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#1d2024", "edgecolor": "#2a2d34"},
    )

    plt.tight_layout(rect=(0.01, 0.10, 0.99, 0.87))
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_file.parent,
            prefix=f".{out_file.stem}_",
            suffix=out_file.suffix or ".png",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        fig.savefig(tmp_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
        os.replace(tmp_path, out_file)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        plt.close(fig)
    return out_file
