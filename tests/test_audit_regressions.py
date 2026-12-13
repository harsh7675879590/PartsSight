"""Comprehensive regression tests for bugs and edge cases uncovered in audit."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from twinsight.calibrate import calibrate_panel
from twinsight.cli import main as cli_main
from twinsight.config import TwinSightConfig, load_config
from twinsight.decide import decide_part, evaluate_sample
from twinsight.evidence import ClassicalScorer, PartEvidence
from twinsight.html_report import build_case_bundle, write_html_viewer
from twinsight.io import downscale_image, load_part_registry, load_sample
from twinsight.models import PanelCalibration, PartSpec, Status
from twinsight.render import render_report
from twinsight.silhouette import segment_object_hull

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _write_synthetic_sample(
    root: Path,
    real_img: np.ndarray,
    cad_img: np.ndarray,
    mask_img: np.ndarray,
    parts_list: list[dict],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "BG_00.png"), real_img)
    cv2.imwrite(str(root / "FG_00.png"), cad_img)
    cv2.imwrite(str(root / "Mask_00_00.bmp"), mask_img)
    (root / "0000.json").write_text(
        json.dumps({"Mask_00_00.bmp": parts_list}), encoding="utf-8"
    )


def test_config_validation_rejects_invalid_values(tmp_path: Path):
    # Malformed YAML
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("scale: [1, 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML"):
        load_config(bad_yaml)

    # Non-mapping YAML
    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(list_yaml)

    # String instead of list for keywords (would split characters)
    str_kw = tmp_path / "str_kw.yaml"
    str_kw.write_text('structural_keywords: "box"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="list of non-empty strings"):
        load_config(str_kw)

    # Boolean coerced as number, NaN, zero scale, out-of-range ratio
    for bad_kwargs in [
        {"scale": 0.0},
        {"scale": float("nan")},
        {"scale": True},
        {"highlight_threshold": float("inf")},
        {"coverage_threshold": 1.2},
        {"edge_threshold": -0.1},
        {"dominant_min_ratio": 1.5},
        {"panel_erode_kernel": 0},
        {"min_area_fullres": -1},
    ]:
        with pytest.raises(ValueError):
            TwinSightConfig(**bad_kwargs)


def test_io_rejects_corrupt_mismatched_and_16bit_inputs(tmp_path: Path):
    # Corrupt file
    d1 = tmp_path / "corrupt"
    d1.mkdir()
    (d1 / "BG_00.png").write_bytes(b"not an image")
    (d1 / "FG_00.png").write_bytes(b"not an image")
    (d1 / "Mask_00_00.bmp").write_bytes(b"not an image")
    (d1 / "0000.json").write_text('{"Mask_00_00.bmp": [{"Name": "box", "StencilValue": 1}]}')
    with pytest.raises(ValueError, match="Failed to decode"):
        load_sample(d1, "BG_00.png")

    # Dimension mismatch
    d2 = tmp_path / "mismatch"
    real = np.zeros((100, 100, 3), dtype=np.uint8)
    cad = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((80, 100, 3), dtype=np.uint8)
    _write_synthetic_sample(d2, real, cad, mask, [{"Name": "box", "StencilValue": 1}])
    with pytest.raises(ValueError, match="dimension mismatch"):
        load_sample(d2, "BG_00.png")

    # 16-bit mask rejected cleanly
    d3 = tmp_path / "bit16"
    d3.mkdir()
    cv2.imwrite(str(d3 / "BG_00.png"), np.zeros((60, 60, 3), dtype=np.uint8))
    cv2.imwrite(str(d3 / "FG_00.png"), np.zeros((60, 60, 3), dtype=np.uint8))
    cv2.imwrite(str(d3 / "Mask_00_00.png"), np.zeros((60, 60), dtype=np.uint16))
    (d3 / "0000.json").write_text('{"Mask_00_00.png": [{"Name": "box", "StencilValue": 1}]}')
    with pytest.raises(ValueError, match="Unsupported bit depth"):
        load_sample(d3, "BG_00.png", mask_filename="Mask_00_00.png")

    # downscale_image guards
    with pytest.raises(ValueError):
        downscale_image(np.zeros((0, 0, 3), dtype=np.uint8), 0.5)
    with pytest.raises(ValueError):
        downscale_image(real, 0.0)


def test_io_accepts_grayscale_and_rgba_images(tmp_path: Path):
    d = tmp_path / "gray_rgba"
    d.mkdir()
    gray = np.full((80, 80), 110, dtype=np.uint8)
    rgba = np.full((80, 80, 4), 120, dtype=np.uint8)
    mask_gray = np.zeros((80, 80), dtype=np.uint8)
    mask_gray[10:70, 10:70] = 2
    cv2.imwrite(str(d / "BG_00.png"), gray)
    cv2.imwrite(str(d / "FG_00.png"), rgba)
    cv2.imwrite(str(d / "Mask_00_00.png"), mask_gray)
    (d / "0000.json").write_text('{"Mask_00_00.png": [{"Name": "box", "StencilValue": 2}]}')

    sample = load_sample(d, "BG_00.png", mask_filename="Mask_00_00.png")
    assert sample.real_bgr.shape == (80, 80, 3)
    assert sample.cad_bgr.shape == (80, 80, 3)
    assert sample.mask.shape == (80, 80)
    assert int(sample.mask[30, 30]) == 2


def test_json_registry_validation(tmp_path: Path):
    def _write(name: str, payload) -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    # Non-dict root
    with pytest.raises(ValueError, match="must be an object"):
        load_part_registry(_write("arr.json", [{"Name": "box", "StencilValue": 1}]), "m.bmp")

    # Empty list
    with pytest.raises(ValueError, match="no valid part list"):
        load_part_registry(_write("empty.json", {"m.bmp": []}), "m.bmp")

    # Missing fields
    with pytest.raises(ValueError, match="missing required"):
        load_part_registry(_write("missing.json", {"m.bmp": [{"Name": "box"}]}), "m.bmp")

    # Out of 1..255 range
    with pytest.raises(ValueError, match="1..255"):
        load_part_registry(_write("zero.json", {"m.bmp": [{"Name": "box", "StencilValue": 0}]}), "m.bmp")
    with pytest.raises(ValueError, match="1..255"):
        load_part_registry(_write("hi.json", {"m.bmp": [{"Name": "box", "StencilValue": 256}]}), "m.bmp")

    # Duplicate StencilValue
    with pytest.raises(ValueError, match="Duplicate StencilValue"):
        load_part_registry(
            _write(
                "dup.json",
                {"m.bmp": [{"Name": "box", "StencilValue": 2}, {"Name": "bolt", "StencilValue": 2}]},
            ),
            "m.bmp",
        )


def test_empty_mask_calibration_and_silhouette_do_not_use_background(tmp_path: Path):
    cfg = TwinSightConfig(min_area_fullres=100)
    # Create an image with bright background (L ~ 200) and empty all-zero mask
    real_bgr = np.full((120, 120, 3), 200, dtype=np.uint8)
    cad_bgr = np.zeros((120, 120, 3), dtype=np.uint8)
    mask_bgr = np.zeros((120, 120, 3), dtype=np.uint8)
    d = tmp_path / "empty_mask"
    _write_synthetic_sample(
        d,
        real_bgr,
        cad_bgr,
        mask_bgr,
        [{"Name": "box", "StencilValue": 2}, {"Name": "bolt_1", "StencilValue": 5}],
    )
    sample = load_sample(d, "BG_00.png")
    report, _ = evaluate_sample(sample, cfg)
    assert all(p.status == Status.NOT_VISIBLE.value for p in report.parts)

    lab = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2LAB)
    cal = calibrate_panel(lab, mask_bgr[:, :, 2], sample.parts, cfg)
    assert cal.calibration_part_ids == []
    hull = segment_object_hull(lab, mask_bgr[:, :, 2], cal, cfg)
    assert not hull.any()


def test_silhouette_returns_empty_when_box_missing_in_real_image():
    cfg = TwinSightConfig(min_area_fullres=100)
    # Real photo has white background except a dark distractor blob in corner, NO object at CAD box
    real_bgr = np.full((200, 200, 3), 240, dtype=np.uint8)
    real_bgr[150:195, 150:195] = 40  # distractor blob outside CAD box
    real_lab = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2LAB)

    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[20:100, 20:100] = 2  # CAD box at top-left
    cal = PanelCalibration(
        panel_lightness=40.0,
        panel_lab=np.array([40.0, 128.0, 128.0], dtype=np.float32),
        calibration_part_ids=[2],
    )
    hull = segment_object_hull(real_lab, mask, cal, cfg)
    assert not hull.any(), "Distractor blob outside CAD box must not be chosen as object hull"


def test_structural_absent_and_nan_inf_handling():
    cfg = TwinSightConfig(min_area_fullres=100, coverage_threshold=0.60, edge_threshold=0.60)
    dummy = np.zeros((10, 10), dtype=bool)
    st = PartSpec(id=2, name="Side cover-1", kind="structural")
    hw = PartSpec(id=10, name="M8_bolt", kind="hardware")

    # Structural part with low coverage must be ABSENT, not UNCERTAIN
    st_low = PartEvidence(st, 5000, 5000, 0.25, 5.0, 5.0, dummy)
    res_st = decide_part(st_low, cfg)
    assert res_st.status == Status.ABSENT.value

    # Non-finite highlight/texture/coverage must become UNCERTAIN, never ABSENT, and serialize cleanly
    nan_ev = PartEvidence(hw, 5000, 5000, 1.0, float("nan"), 20.0, dummy)
    res_nan = decide_part(nan_ev, cfg)
    assert res_nan.status == Status.UNCERTAIN.value
    assert res_nan.scores["highlight"] is None
    json.dumps(res_nan.to_dict(), allow_nan=False)

    inf_ev = PartEvidence(hw, 5000, 5000, float("inf"), 30.0, 20.0, dummy)
    res_inf = decide_part(inf_ev, cfg)
    assert res_inf.status == Status.UNCERTAIN.value


@pytest.mark.parametrize(
    ("area", "cov", "hilite", "tex", "kind", "expected"),
    [
        (2499, 1.0, 50.0, 50.0, "hardware", Status.NOT_VISIBLE.value),
        (2500, 0.599, 50.0, 50.0, "hardware", Status.UNCERTAIN.value),
        (2500, 0.600, 22.0, 12.0, "hardware", Status.PRESENT.value),
        (2500, 0.600, 21.99, 12.0, "hardware", Status.ABSENT.value),
        (2500, 0.600, 22.0, 11.99, "hardware", Status.ABSENT.value),
        (2500, 0.600, 0.0, 0.0, "structural", Status.PRESENT.value),
        (2500, 0.599, 50.0, 50.0, "structural", Status.ABSENT.value),
    ],
)
def test_decision_threshold_boundaries(area, cov, hilite, tex, kind, expected):
    cfg = TwinSightConfig()
    dummy = np.zeros((10, 10), dtype=bool)
    part = PartSpec(id=5, name="box" if kind == "structural" else "bolt", kind=kind)
    ev = PartEvidence(part, area, area, cov, hilite, tex, dummy)
    assert decide_part(ev, cfg).status == expected


def test_synthetic_lighting_shadow_and_low_contrast(tmp_path: Path):
    # Synthetic steel panel with bright textured bolt vs smooth missing bolt under shadow gradient
    h, w = 240, 240
    bg = np.full((h, w, 3), 20, dtype=np.uint8)
    # Grey panel across center with horizontal lighting gradient (shadow on left)
    for x in range(30, 210):
        val = int(95 + (x - 30) * 0.15)
        bg[30:210, x] = (val, val, val)

    # Present textured metallic bolt at (80..115, 80..115)
    bg[85:115, 85:115] = 175
    bg[90:110:2, 90:110:2] = 95

    # Missing bolt at (140..170, 85..115) — plain panel (left untouched)
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    mask[30:210, 30:210, 2] = 2      # box
    mask[85:115, 85:115, 2] = 10     # present bolt
    mask[85:115, 140:170, 2] = 11    # absent bolt

    d = tmp_path / "synth"
    _write_synthetic_sample(
        d,
        bg,
        bg,
        mask,
        [
            {"Name": "box", "StencilValue": 2},
            {"Name": "bolt_present", "StencilValue": 10},
            {"Name": "bolt_absent", "StencilValue": 11},
        ],
    )
    cfg = TwinSightConfig(scale=1.0, min_area_fullres=400)
    sample = load_sample(d, "BG_00.png")
    report, _ = evaluate_sample(sample, cfg)
    by_id = {p.id: p for p in report.parts}
    assert by_id[2].status == Status.PRESENT.value
    assert by_id[10].status == Status.PRESENT.value
    assert by_id[11].status == Status.ABSENT.value


def test_scorer_guards_invalid_part_ids_and_nonfinite_pixels():
    cfg = TwinSightConfig(scale=1.0, min_area_fullres=10)
    scorer = ClassicalScorer(cfg)
    real_bgr = np.full((40, 40, 3), 100, dtype=np.uint8)
    real_lab = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    real_lab[:, :, 0] = float("nan")
    mask = np.full((40, 40), 5, dtype=np.uint8)
    hull = np.ones((40, 40), dtype=bool)
    cal = PanelCalibration(panel_lightness=100.0, panel_lab=np.array([100.0, 128.0, 128.0]), calibration_part_ids=[5])

    bad_id = PartSpec(id=0, name="invalid_zero", kind="hardware")
    nan_part = PartSpec(id=5, name="bolt", kind="hardware")
    evs = scorer.score_all(real_bgr, real_lab, mask, mask, hull, cal, [bad_id, nan_part])
    assert evs[0].clean_fullres_area == 0
    assert decide_part(evs[1], cfg).status == Status.UNCERTAIN.value


def test_deterministic_execution_and_render_html_edge_cases(tmp_path: Path):
    cfg = load_config()
    sample = load_sample(DATA_DIR, "BG_00_TestImage3.png", structural_keywords=cfg.structural_keywords)
    r1, ev1 = evaluate_sample(sample, cfg)
    r2, _ = evaluate_sample(sample, cfg)
    assert r1.to_dict() == r2.to_dict()

    # Render with mismatched scale parameter should not crash
    out_png = tmp_path / "mismatch_scale.png"
    render_report(sample, r1, ev1, out_png, scale=0.25)
    assert out_png.is_file() and out_png.stat().st_size > 10_000

    # HTML XSS escaping check and empty bundles rejection
    with pytest.raises(ValueError, match="zero case bundles"):
        write_html_viewer([], tmp_path / "empty.html")

    bundle = build_case_bundle(sample, r1, ev1, cfg, label='<script>alert("x")</script>')
    html_file = write_html_viewer([bundle], tmp_path / "xss.html", title='<img src=x onerror=1>')
    html_text = html_file.read_text(encoding="utf-8")
    assert "&lt;img src=x onerror=1&gt;" in html_text
    assert "<script>alert(" not in html_text


def test_ground_truth_manifest_accuracy():
    cfg = load_config()
    gt = json.loads((Path(__file__).resolve().parent / "ground_truth.json").read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parent.parent
    tp = fp = fn = 0
    for img_entry in gt["images"]:
        sample = load_sample(
            root / img_entry["sample_dir"],
            img_entry["image"],
            structural_keywords=cfg.structural_keywords,
        )
        rep, _ = evaluate_sample(sample, cfg)
        assert rep.alignment["ok"] is True
        actual = {p.id: p.status for p in rep.parts}
        for gp in img_entry["parts"]:
            exp = gp["expected_status"]
            act = actual[gp["id"]]
            if exp == "ABSENT" and act == "ABSENT":
                tp += 1
            elif exp != "ABSENT" and act == "ABSENT":
                fp += 1
            elif exp == "ABSENT" and act != "ABSENT":
                fn += 1
    assert tp == 5
    assert fp == 0
    assert fn == 0


def test_mask_association_duplicate_names_and_unlisted_ids(tmp_path: Path):
    h, w = 160, 160
    real = np.full((h, w, 3), 100, dtype=np.uint8)
    real[20:140, 20:140] = 105
    real[40:70, 40:70] = 180
    real[45:65:2, 45:65:2] = 95
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    mask[20:140, 20:140, 2] = 2
    mask[40:70, 40:70, 2] = 10
    mask[90:125, 90:125, 2] = 99  # unlisted in JSON!

    d = tmp_path / "unlisted"
    _write_synthetic_sample(
        d,
        real,
        real,
        mask,
        [
            {"Name": "box", "StencilValue": 2},
            {"Name": "dup_bolt", "StencilValue": 10},
            {"Name": "dup_bolt", "StencilValue": 11},  # duplicate name, distinct ID
        ],
    )
    cfg = TwinSightConfig(scale=1.0, min_area_fullres=400)
    sample = load_sample(d, "BG_00.png")
    rep, _ = evaluate_sample(sample, cfg)
    assert rep.metadata["duplicate_part_names"] == ["dup_bolt"]
    unlisted = rep.metadata["unlisted_mask_ids"]
    assert len(unlisted) == 1 and unlisted[0]["id"] == 99


def test_neighbor_evidence_leakage_isolation():
    cfg = load_config()
    sample = load_sample(DATA_DIR, "BG_00_TestImage.png", structural_keywords=cfg.structural_keywords)
    im = sample.real_bgr.copy()
    m24 = sample.mask == 24
    ring = (cv2.dilate(m24.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (~m24)
    im[ring] = (255, 255, 255)
    sample.real_bgr = im
    rep, _ = evaluate_sample(sample, cfg)
    p24 = next(p for p in rep.parts if p.id == 24)
    assert p24.status == Status.ABSENT.value


def test_alignment_failure_gate_refuses_confident_verdicts():
    cfg = load_config()
    base = load_sample(DATA_DIR, "BG_00_TestImage.png", structural_keywords=cfg.structural_keywords)
    h, w = base.real_bgr.shape[:2]

    for fn in [
        lambda im: cv2.warpAffine(im, np.float32([[1, 0, 180], [0, 1, 180]]), (w, h)),
        lambda im: cv2.warpAffine(im, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 35.0, 1.0), (w, h)),
        lambda im: np.full_like(im, 240),
    ]:
        bad = load_sample(DATA_DIR, "BG_00_TestImage.png", structural_keywords=cfg.structural_keywords)
        bad.real_bgr = fn(base.real_bgr)
        rep, _ = evaluate_sample(bad, cfg)
        assert rep.alignment["ok"] is False
        assert rep.summary["PRESENT"] == 0
        assert rep.summary["ABSENT"] == 0


def test_report_metadata_and_atomic_nested_outputs(tmp_path: Path):
    out_png = tmp_path / "nested" / "sub" / "report.png"
    # Pre-seed an existing file to verify safe atomic overwrite
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(b"stale")
    out_png.with_suffix(".json").write_text("stale", encoding="utf-8")

    rc = cli_main(
        [
            "--dir",
            str(DATA_DIR / "TestCase2"),
            "--real",
            "BG_00.png",
            "--out",
            str(out_png),
        ]
    )
    assert rc == 0
    payload = json.loads(out_png.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["alignment"]["ok"] is True
    assert payload["alignment"]["edge_alignment"] >= 0.90
    meta = payload["metadata"]
    assert meta["cad_filename"] == "FG_00.png"
    assert meta["image_dimensions"] == {"width": 2902, "height": 2176}
    assert meta["working_dimensions"]["scale"] == 0.5
    assert "opencv" in meta["software_versions"]
    assert "min_edge_alignment" in meta["config"]


def test_path_traversal_and_directory_output_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="escapes sample directory"):
        load_sample(DATA_DIR / "TestCase2", "../BG_00.png")

    dir_out = tmp_path / "existing_dir"
    dir_out.mkdir()
    assert cli_main(["--dashboard", str(DATA_DIR), "--out", str(dir_out)]) == 1
    assert cli_main(["--dir", str(DATA_DIR), "--real", "BG_00.png", "--out", str(dir_out)]) == 1
