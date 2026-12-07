"""Dataset loading and part manifest normalization for TwinSight."""

import json
from pathlib import Path

import cv2
import numpy as np

from twinsight.models import PartSpec, SampleData


def classify_part_kind(name: str, structural_keywords: tuple[str, ...]) -> str:
    """Return 'structural' if part name matches structural keywords, else 'hardware'."""
    lower = name.lower()
    if any(kw.lower() in lower for kw in structural_keywords):
        return "structural"
    return "hardware"


def load_part_registry(
    json_path: Path,
    mask_filename: str,
    structural_keywords: tuple[str, ...] = ("box", "cover", "plate"),
) -> list[PartSpec]:
    """Parse CAD JSON manifest into normalized PartSpec objects."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if mask_filename in raw and isinstance(raw[mask_filename], list):
        entries = raw[mask_filename]
    else:
        entries = next((v for v in raw.values() if isinstance(v, list)), [])

    parts: list[PartSpec] = []
    for entry in entries:
        sv = int(entry["StencilValue"])
        name = str(entry["Name"])
        node_id = int(entry.get("NodeId", 0))
        kind = classify_part_kind(name, structural_keywords)
        parts.append(PartSpec(id=sv, name=name, kind=kind, node_id=node_id))
    return parts


def load_sample(
    sample_dir: str | Path,
    real_filename: str,
    cad_filename: str = "FG_00.png",
    mask_filename: str = "Mask_00_00.bmp",
    json_filename: str = "0000.json",
    structural_keywords: tuple[str, ...] = ("box", "cover", "plate"),
) -> SampleData:
    """Load real photo, CAD render, red-channel stencil mask, and part registry."""
    root = Path(sample_dir)
    real_path = root / real_filename
    cad_path = root / cad_filename
    mask_path = root / mask_filename
    json_path = root / json_filename

    for p in (real_path, cad_path, mask_path, json_path):
        if not p.exists():
            raise FileNotFoundError(f"Required sample file not found: {p}")

    real_bgr = cv2.imread(str(real_path), cv2.IMREAD_COLOR)
    cad_bgr = cv2.imread(str(cad_path), cv2.IMREAD_COLOR)
    mask_bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)

    if real_bgr is None or cad_bgr is None or mask_bgr is None:
        raise ValueError(f"Failed to decode one or more images in {root}")

    if real_bgr.shape[:2] != mask_bgr.shape[:2] or cad_bgr.shape[:2] != mask_bgr.shape[:2]:
        raise ValueError(
            f"Image dimension mismatch: real={real_bgr.shape[:2]}, "
            f"cad={cad_bgr.shape[:2]}, mask={mask_bgr.shape[:2]}"
        )

    # Stencil IDs are stored in the red channel (BGR index 2).
    mask = mask_bgr[:, :, 2]
    parts = load_part_registry(json_path, mask_filename, structural_keywords)

    return SampleData(
        sample_dir=str(root),
        real_filename=real_filename,
        cad_filename=cad_filename,
        mask_filename=mask_filename,
        json_filename=json_filename,
        real_bgr=real_bgr,
        cad_bgr=cad_bgr,
        mask=mask,
        parts=parts,
    )


def downscale_image(img: np.ndarray, scale: float, is_mask: bool = False) -> np.ndarray:
    """Resize image or label mask by scale factor."""
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img, new_size, interpolation=interp)
