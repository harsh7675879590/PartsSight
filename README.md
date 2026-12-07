# TwinSight: CAD-to-Real Part Verification

Deterministic, CPU-fast CAD-to-Real part presence verification using CAD stencil masks and photometric/texture evidence.

## Setup

Requires Python 3.10+ (validated on Python 3.12.4) and 8-bit (`uint8`) images/stencil masks.

```bash
pip install -r requirements.txt
```

## How to Run

```bash
# Case 1
python part_presence.py --dir data --real BG_00.png --out results/case1_BG_00.png
python part_presence.py --dir data --real BG_00_TestImage.png --out results/case1_TestImage1.png
python part_presence.py --dir data --real BG_00_TestImage2.png --out results/case1_TestImage2.png
python part_presence.py --dir data --real BG_00_TestImage3.png --out results/case1_TestImage3.png

# Case 2 (different object and JSON part names)
python part_presence.py --dir data/TestCase2 --real BG_00.png --out results/case2_BG_00.png

# Generate multi-case interactive HTML inspection dashboard
python part_presence.py --dashboard data --out results/index.html
```

Each single-image run prints a per-part status table and writes `<out>.png` (3-panel diagnostic overlay), `<out>.json` (structured scores, statuses, and reasons), and `<out>.html` (interactive inspection viewer; pass `--no-html` to skip).

## Tests

```bash
pytest
```

## Architecture & Configuration

* **`config.yaml`**: Externalized thresholds (`scale`, `min_area_fullres`, `highlight_threshold`, `texture_threshold`, `coverage_threshold`, `edge_threshold`).
* **`twinsight/io.py`**: Loads real photo, CAD render, red-channel BMP stencil mask, and normalized part registry.
* **`twinsight/calibrate.py`**: Estimates panel lightness and Lab color from the eroded CAD `Box` region.
* **`twinsight/silhouette.py`**: Segments the painted assembly in Lab space and computes its convex hull.
* **`twinsight/evidence.py`**: Dominant-component filtering (removes anti-aliased stencil slivers) and `ClassicalScorer` (`EvidenceScorer` interface).
* **`twinsight/decide.py`**: Applies visibility gate (`NOT_VISIBLE`), structural coverage rule, silhouette edge gate (`UNCERTAIN`), and hardware presence rules (`PRESENT` / `ABSENT`).
* **`twinsight/render.py`**: Renders the 3-panel comparison figure and status summary.
* **`twinsight/html_report.py`**: Generates self-contained interactive HTML inspection reports and the multi-case dashboard.

See [implementation (1).md](implementation%20(1).md) for the full design document and [BUG_AUDIT_REPORT.md](BUG_AUDIT_REPORT.md) for the technical audit and regression verification summary.
