"""Command-line entry point for TwinSight part presence verification."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from twinsight.config import load_config
from twinsight.decide import evaluate_sample
from twinsight.html_report import CaseBundle, build_case_bundle, write_html_viewer
from twinsight.io import atomic_write_text, load_sample
from twinsight.render import render_report


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser matching TwinSight specification."""
    parser = argparse.ArgumentParser(
        description="TwinSight: CAD-to-Real Part Presence Verification"
    )
    parser.add_argument("--dir", help="Directory containing CAD, mask, JSON, and real images")
    parser.add_argument("--real", help="Real photograph filename inside --dir")
    parser.add_argument("--cad", default="FG_00.png", help="CAD render filename (default: FG_00.png)")
    parser.add_argument("--mask", default="Mask_00_00.bmp", help="Mask BMP filename (default: Mask_00_00.bmp)")
    parser.add_argument("--json", default="0000.json", help="Part manifest JSON filename (default: 0000.json)")
    parser.add_argument("--config", default=None, help="Optional path to config.yaml")
    parser.add_argument("--out", required=True, help="Output PNG path (or HTML path when --dashboard is set)")
    parser.add_argument("--no-html", action="store_true", help="Skip generating the interactive .html report")
    parser.add_argument(
        "--dashboard",
        metavar="DATA_ROOT",
        default=None,
        help="Generate a multi-case interactive HTML dashboard from all samples under DATA_ROOT",
    )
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


def _discover_dashboard_cases(
    data_root: Path,
    cad_filename: str = "FG_00.png",
    mask_filename: str = "Mask_00_00.bmp",
    json_filename: str = "0000.json",
) -> list[tuple[Path, str, str]]:
    """Discover (sample_dir, real_filename, human_label) tuples under data_root."""
    candidates: list[tuple[Path, str, str]] = []
    search_dirs = [data_root] + sorted(p for p in data_root.iterdir() if p.is_dir())
    for folder in search_dirs:
        if not (
            (folder / cad_filename).is_file()
            and (folder / mask_filename).is_file()
            and (folder / json_filename).is_file()
        ):
            continue
        reals = sorted(
            f.name
            for f in folder.glob("BG_*.png")
            if f.is_file()
        )
        prefix = "Case 1" if folder == data_root else folder.name
        for r in reals:
            short = r.replace("BG_00_", "").replace(".png", "")
            label = f"{prefix} · {short}"
            candidates.append((folder, r, label))
    return candidates


def main(argv: list[str] | None = None) -> int:
    """Run TwinSight verification from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)

        if args.dashboard:
            data_root = Path(args.dashboard)
            if not data_root.is_dir():
                raise FileNotFoundError(f"Dashboard data root directory not found: {data_root}")
            out_target = Path(args.out)
            if out_target.exists() and out_target.is_dir():
                raise ValueError(f"Output path must be a file, got directory: {out_target}")
            discovered = _discover_dashboard_cases(
                data_root,
                cad_filename=args.cad,
                mask_filename=args.mask,
                json_filename=args.json,
            )
            if not discovered:
                raise FileNotFoundError(f"No valid sample directories found under: {data_root}")
            bundles: list[CaseBundle] = []
            for sample_dir, real_name, label in discovered:
                sample = load_sample(
                    sample_dir=sample_dir,
                    real_filename=real_name,
                    cad_filename=args.cad,
                    mask_filename=args.mask,
                    json_filename=args.json,
                    structural_keywords=cfg.structural_keywords,
                )
                report, evidences = evaluate_sample(sample, cfg)
                bundles.append(build_case_bundle(sample, report, evidences, cfg, label=label))
            out_html = write_html_viewer(bundles, out_target, title="TwinSight Multi-Case Inspection Dashboard")
            print(f"Saved dashboard ({len(bundles)} cases): {out_html}")
            return 0

        if not args.dir or not args.real:
            parser.error("--dir and --real are required unless --dashboard is specified.")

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
        if out_png.exists() and out_png.is_dir():
            raise ValueError(f"Output path must be a file, got directory: {out_png}")
        if not out_png.suffix:
            out_png = out_png.with_suffix(".png")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        render_report(sample, report, evidences, out_png, scale=cfg.scale)

        out_json = out_png.with_suffix(".json")
        atomic_write_text(out_json, json.dumps(report.to_dict(), indent=2, allow_nan=False))
        print(f"Saved: {out_png}")
        print(f"Saved: {out_json}")

        if not args.no_html:
            bundle = build_case_bundle(sample, report, evidences, cfg)
            out_html = write_html_viewer([bundle], out_png.with_suffix(".html"), title=f"TwinSight · {report.image}")
            print(f"Saved: {out_html}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
