"""Unit tests for region filtering, decision gates, and JSON normalization."""

import json
from pathlib import Path

import numpy as np

from twinsight.config import TwinSightConfig
from twinsight.decide import decide_part
from twinsight.evidence import PartEvidence, extract_dominant_region
from twinsight.io import load_part_registry
from twinsight.models import PartSpec, Status


def test_dominant_region_drops_stray_slivers():
    mask = np.zeros((100, 100), dtype=bool)
    # Main part: 20x20 = 400 px
    mask[20:40, 20:40] = True
    # Anti-aliased stray fragments: 3 px and 5 px
    mask[5, 5:8] = True
    mask[90:95, 90] = True

    cleaned = extract_dominant_region(mask, min_ratio=0.25, min_pixels=20)
    assert cleaned[20:40, 20:40].all()
    assert not cleaned[5, 5:8].any()
    assert not cleaned[90:95, 90].any()
    assert int(cleaned.sum()) == 400


def test_dominant_region_keeps_multiple_large_components():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:20, 10:20] = True  # 100 px
    mask[60:70, 60:70] = True  # 100 px
    mask[5, 5:7] = True        # 2 px noise

    cleaned = extract_dominant_region(mask, min_ratio=0.25, min_pixels=20)
    assert int(cleaned.sum()) == 200
    assert not cleaned[5, 5:7].any()


def test_visibility_and_edge_gates():
    cfg = TwinSightConfig()
    dummy_mask = np.zeros((10, 10), dtype=bool)
    hw = PartSpec(id=10, name="M8_bolt", kind="hardware")

    hidden = PartEvidence(hw, 1200, 1200, 1.0, 50.0, 40.0, dummy_mask)
    assert decide_part(hidden, cfg).status == Status.NOT_VISIBLE.value

    edge = PartEvidence(hw, 5000, 5000, 0.35, 50.0, 40.0, dummy_mask)
    assert decide_part(edge, cfg).status == Status.UNCERTAIN.value


def test_hardware_and_structural_rules():
    cfg = TwinSightConfig()
    dummy_mask = np.zeros((10, 10), dtype=bool)
    hw = PartSpec(id=24, name="hex_nut", kind="hardware")
    st = PartSpec(id=2, name="Side cover-1", kind="structural")

    hw_ok = PartEvidence(hw, 10000, 10000, 1.0, 30.0, 25.0, dummy_mask)
    assert decide_part(hw_ok, cfg).status == Status.PRESENT.value

    hw_low_hilite = PartEvidence(hw, 10000, 10000, 1.0, 18.0, 25.0, dummy_mask)
    res = decide_part(hw_low_hilite, cfg)
    assert res.status == Status.ABSENT.value
    assert "highlight" in res.reason

    hw_low_tex = PartEvidence(hw, 10000, 10000, 1.0, 30.0, 8.0, dummy_mask)
    assert decide_part(hw_low_tex, cfg).status == Status.ABSENT.value

    st_ok = PartEvidence(st, 50000, 50000, 0.95, 5.0, 6.0, dummy_mask)
    assert decide_part(st_ok, cfg).status == Status.PRESENT.value

    st_missing = PartEvidence(st, 50000, 50000, 0.65, 5.0, 6.0, dummy_mask)
    # Coverage >= 0.60 passes structural presence
    assert decide_part(st_missing, cfg).status == Status.PRESENT.value


def test_json_manifest_key_fallback(tmp_path: Path):
    manifest = tmp_path / "0000.json"
    manifest.write_text(
        json.dumps({"0000_00.bmp": [{"NodeId": 0, "Name": "Box", "StencilValue": 32}]}),
        encoding="utf-8",
    )
    parts = load_part_registry(manifest, "Mask_00_00.bmp")
    assert len(parts) == 1
    assert parts[0].id == 32
    assert parts[0].kind == "structural"
