"""Command-line entry point for TwinSight part presence verification."""

import argparse
import json
from pathlib import Path

from twinsight.config import load_config
from twinsight.decide import evaluate_sample
from twinsight.io import load_sample
from twinsight.render import render_report


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser matching TwinSight specification."""
    parser = argparse.ArgumentParser(
        description="TwinSight: CAD-to-Real Part Presence Verification"
    )
    parser.add_argument("--dir", required=True, help="Directory containing CAD, mask, JSON, and real images")
    parser.add_argument("--real", required=True, help="Real photograph filename inside --dir")
    parser.add_argument("--cad", default="FG_00.png", help="CAD render filename (default: FG_00.png)")
    parser.add_argument("--mask", default="Mask_00_00.bmp", help="Mask BMP filename (default: Mask_00_00.bmp)")
    parser.add_argument("--json", default="0000.json", help="Part manifest JSON filename (default: 0000.json)")
    parser.add_argument("--config", default=None, help="Optional path to config.yaml")
    parser.add_argument("--out", required=True, help="Output PNG path (JSON written alongside as <out>.json)")
    return parser


def _print_table(report) -> None:
    print(f"\nTwinSight Report: {report.image} (panel L={report.panel_lightness:.1f})")
    print(f"{'ID':>3}  {'Kind':<10}  {'Status':<11}  {'Area':>7}  {'Cov':>5}  {'Hilite':>6}  {'Tex':>6}  {'Name'}")
    print("-" * 92)
    for p in report.parts:
        sc = p.scores
        print(
            f"{p.id:>3}  {p.kind:<10}  {p.status:<11}  "
            f"{sc.get('area_fullres', 0):>7}  {sc.get('coverage', 0.0):>5.2f}  "
            f"{sc.get('highlight', 0.0):>6.1f}  {sc.get('texture', 0.0):>6.1f}  {p.name}"
        )
    print("-" * 92)
    print("Summary:", report.summary)


def main(argv: list[str] | None = None) -> int:
    """Run TwinSight verification from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    sample = load_sample(
        sample_dir=args.dir,
        real_filename=args.real,
        cad_filename=args.cad,
        mask_filename=args.mask,
        json_filename=args.json,
        structural_keywords=cfg.structural_keywords,
    )
    report, evidences = evaluate_sample(sample, cfg)
    _print_table(report)

    out_png = Path(args.out)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    render_report(sample, report, evidences, out_png, scale=cfg.scale)

    out_json = out_png.with_suffix(".json")
    out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
