"""Ground-truth decision tests and CLI smoke test against provided samples."""

import json
from pathlib import Path

import pytest

from twinsight.cli import main as cli_main
from twinsight.config import load_config
from twinsight.decide import evaluate_sample
from twinsight.io import load_sample
from twinsight.models import Status

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.parametrize(
    ("sample_subdir", "real_name", "expected_absent", "must_present", "must_uncertain"),
    [
        ("", "BG_00.png", set(), {6, 7, 8, 9, 10, 22, 23, 24, 25, 26}, {27}),
        ("", "BG_00_TestImage.png", {10, 24}, {6, 7, 8, 9, 22, 23, 25, 26}, {27}),
        ("", "BG_00_TestImage2.png", set(), {6, 7, 8, 9, 10, 22, 23, 24, 25, 26}, {27}),
        ("", "BG_00_TestImage3.png", {25}, {6, 7, 8, 9, 10, 22, 23, 24, 26}, {27}),
        ("TestCase2", "BG_00.png", {30, 31}, {2, 19, 28, 29, 32}, {15}),
    ],
)
def test_ground_truth_table(
    sample_subdir: str,
    real_name: str,
    expected_absent: set[int],
    must_present: set[int],
    must_uncertain: set[int],
):
    cfg = load_config()
    sample_dir = DATA_DIR / sample_subdir if sample_subdir else DATA_DIR
    sample = load_sample(sample_dir, real_name, structural_keywords=cfg.structural_keywords)
    report, _ = evaluate_sample(sample, cfg)

    by_id = {p.id: p for p in report.parts}
    actual_absent = {p.id for p in report.parts if p.status == Status.ABSENT.value}
    assert actual_absent == expected_absent

    for pid in must_present:
        assert by_id[pid].status == Status.PRESENT.value, f"Expected #{pid} PRESENT, got {by_id[pid]}"

    for pid in must_uncertain:
        assert by_id[pid].status == Status.UNCERTAIN.value, f"Expected #{pid} UNCERTAIN, got {by_id[pid]}"


def test_cli_smoke_testcase2(tmp_path: Path):
    out_png = tmp_path / "case2_smoke.png"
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
    assert out_png.exists() and out_png.stat().st_size > 10_000

    out_json = out_png.with_suffix(".json")
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["summary"]["ABSENT"] == 2
    absent_ids = {p["id"] for p in payload["parts"] if p["status"] == "ABSENT"}
    assert absent_ids == {30, 31}

    out_html = out_png.with_suffix(".html")
    assert out_html.exists()
    html_text = out_html.read_text(encoding="utf-8")
    assert "TwinSight Inspection Viewer" in html_text
    assert "Bolts_M8_2" in html_text


def test_cli_dashboard_and_missing_file_handling(tmp_path: Path):
    dash_html = tmp_path / "index.html"
    rc = cli_main(["--dashboard", str(DATA_DIR), "--out", str(dash_html)])
    assert rc == 0
    assert dash_html.exists()
    text = dash_html.read_text(encoding="utf-8")
    assert "BG_00_TestImage3.png" in text
    assert "TestCase2" in text

    bad_rc = cli_main(
        ["--dir", str(DATA_DIR), "--real", "DOES_NOT_EXIST.png", "--out", str(tmp_path / "bad.png")]
    )
    assert bad_rc == 1
