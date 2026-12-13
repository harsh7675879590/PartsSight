"""Dataset loading, image decoding, and part manifest normalization for TwinSight."""

import json
import math
import os
import tempfile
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
    """Parse and validate CAD JSON manifest into normalized PartSpec objects."""
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON manifest {json_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"JSON manifest {json_path} must be an object mapping mask name to part list")

    if mask_filename in raw:
        entries = raw[mask_filename]
    else:
        entries = next((v for v in raw.values() if isinstance(v, list)), None)

    if not isinstance(entries, list) or len(entries) == 0:
        raise ValueError(f"JSON manifest {json_path} contains no valid part list")

    parts: list[PartSpec] = []
    seen_ids: set[int] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"JSON entry #{idx} in {json_path} must be an object, got {type(entry).__name__}")
        if "StencilValue" not in entry or "Name" not in entry:
            raise ValueError(f"JSON entry #{idx} in {json_path} missing required 'StencilValue' or 'Name'")

        sv_raw = entry["StencilValue"]
        if isinstance(sv_raw, bool) or not isinstance(sv_raw, int):
            raise ValueError(f"Invalid StencilValue {sv_raw!r} at entry #{idx} in {json_path}; expected int")
        if not (1 <= sv_raw <= 255):
            raise ValueError(f"StencilValue {sv_raw} at entry #{idx} in {json_path} must be in 1..255")
        if sv_raw in seen_ids:
            raise ValueError(f"Duplicate StencilValue {sv_raw} in {json_path}")
        seen_ids.add(sv_raw)

        name_raw = entry["Name"]
        if not isinstance(name_raw, str) or not name_raw.strip():
            raise ValueError(f"Invalid empty/non-string Name {name_raw!r} at entry #{idx} in {json_path}")

        node_raw = entry.get("NodeId", 0)
        if node_raw is None:
            node_id = 0
        elif isinstance(node_raw, bool) or not isinstance(node_raw, int):
            raise ValueError(f"Invalid NodeId {node_raw!r} at entry #{idx} in {json_path}")
        else:
            node_id = int(node_raw)

        kind = classify_part_kind(name_raw, structural_keywords)
        parts.append(PartSpec(id=sv_raw, name=name_raw, kind=kind, node_id=node_id))
    return parts


def _read_bgr_uint8(path: Path, role: str) -> np.ndarray:
    """Read an 8-bit grayscale, BGR, or BGRA image and normalize to 3-channel BGR."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise ValueError(f"Failed to decode {role} image: {path}")
    if img.dtype != np.uint8:
        raise ValueError(f"Unsupported bit depth {img.dtype} for {role} image {path}; expected uint8")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3].copy()
    raise ValueError(f"Unsupported channel layout {img.shape} for {role} image: {path}")


def _read_mask_red_uint8(path: Path) -> np.ndarray:
    """Read an 8-bit grayscale, RGB/BGR, or RGBA/BGRA mask and return red-channel IDs."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.size == 0:
        raise ValueError(f"Failed to decode mask image: {path}")
    if raw.dtype != np.uint8:
        raise ValueError(f"Unsupported bit depth {raw.dtype} for mask {path}; expected uint8")
    if raw.ndim == 2:
        return raw
    if raw.ndim == 3 and raw.shape[2] in (3, 4):
        # In OpenCV BGR/BGRA, the red channel is index 2.
        return raw[:, :, 2].copy()
    raise ValueError(f"Unsupported mask channel layout {raw.shape} in {path}")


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
    if not root.is_dir():
        raise FileNotFoundError(f"Sample directory not found: {root}")

    root_resolved = root.resolve()
    real_path = root / real_filename
    cad_path = root / cad_filename
    mask_path = root / mask_filename
    json_path = root / json_filename

    for p in (real_path, cad_path, mask_path, json_path):
        resolved = p.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(f"Path escapes sample directory {root}: {p}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Required sample file not found: {p}")

    real_bgr = _read_bgr_uint8(real_path, "real")
    cad_bgr = _read_bgr_uint8(cad_path, "CAD")
    mask = _read_mask_red_uint8(mask_path)

    if real_bgr.shape[:2] != mask.shape[:2] or cad_bgr.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Image dimension mismatch: real={real_bgr.shape[:2]}, "
            f"cad={cad_bgr.shape[:2]}, mask={mask.shape[:2]}"
        )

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
    if img is None or img.size == 0:
        raise ValueError("Cannot resize an empty image")
    if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Resize scale must be finite and > 0, got {scale!r}")
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img, new_size, interpolation=interp)


def atomic_write_text(path: str | Path, content: str, encoding: str = "utf-8") -> Path:
    """Write text atomically via a same-directory temp file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=target.parent,
            prefix=f".{target.stem}_",
            suffix=".tmp",
            delete=False,
        ) as fh:
            fh.write(content)
            tmp_path = Path(fh.name)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target
