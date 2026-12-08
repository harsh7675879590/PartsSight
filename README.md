# TwinSight: CAD-to-Real Part Verification

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-34%20passed-22c55e)
![Runtime](https://img.shields.io/badge/Runtime-~1.0s%20CPU-38bdf8)
![Mode](https://img.shields.io/badge/Inference-Deterministic%20%7C%20No%20GPU-0f172a)

**TwinSight** verifies whether every physical part modeled in a CAD assembly is present in a real-world camera photograph using deterministic, CPU-efficient computer vision—no deep-learning model downloads or GPU required.

---

## Visual Output Preview

### Case 1 — Partial Removal (`BG_00_TestImage3.png`)
Detects missing bolt head `#25` (`ABSENT`) while preserving intact underlying washer `#7` (`PRESENT`) and flagging silhouette-edge nut `#27` (`UNCERTAIN`).

![Case 1 TestImage3 Verification](results/case1_TestImage3.png)

### Case 2 — Multi-Bolt Removal (`TestCase2/BG_00.png`)
Detects both missing plate bolts `#30` and `#31` (`ABSENT`), verifies `#28`, `#29`, and `#19` (`PRESENT`), and defers exterior edge bolt `#15` (`UNCERTAIN`).

![Case 2 BG_00 Verification](results/case2_BG_00.png)

---

## Core Design & Four-Status Model

Because the CAD stencil mask (`Mask_00_00.bmp`) is pixel-aligned to the fixed camera pose, each `StencilValue` defines the exact region where a part must appear in the real photo. Rather than matching synthetic CAD colors to real painted steel, TwinSight calibrates panel lightness per image and scores **specular highlight**, **Sobel texture**, and **silhouette hull coverage**.

| Status | Meaning | Counts as Missing? |
|---|---|---|
| `PRESENT` | Physical part evidence verified inside expected mask region | No |
| `ABSENT` | Region matches plain painted panel or fails hardware/coverage checks | **Yes** |
| `UNCERTAIN` | Low alignment confidence, silhouette edge contamination, or non-finite scores | No (flagged for review) |
| `NOT_VISIBLE` | Part is occluded or smaller than `min_area_fullres` in this CAD view | No |

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[Real Photo + CAD + Mask + JSON] --> B[Validate & Downscale 0.5x]
    B --> C[Panel Calibration<br/>Eroded CAD Box Lab L*]
    C --> D[Assembly Silhouette Hull<br/>Lab Proximity + Convex Hull]
    D --> E[Alignment Confidence Gate<br/>Silhouette IoU + Edge Alignment]
    E --> F[Dominant-Region Filter<br/>Drop Anti-Aliased Slivers]
    F --> G[Decision Engine<br/>Visibility, Coverage, Highlight, Texture]
    G --> H[Atomic Outputs<br/>.png + .json + .html]
```

### Pipeline Modules (`twinsight/`)

| Module | Responsibility |
|---|---|
| `twinsight/io.py` | Strict 8-bit image/mask decoding (`BGR[:, :, 2]` red-channel IDs), JSON manifest validation (`1..255`, duplicate ID checks), `atomic_write_text` |
| `twinsight/config.py` | YAML loader + `TwinSightConfig.validate()` range, type, and finiteness checks |
| `twinsight/calibrate.py` | Estimates panel lightness and Lab color from the eroded CAD `Box` mask |
| `twinsight/silhouette.py` | Segments the painted assembly in Lab space and builds its convex hull |
| `twinsight/evidence.py` | `extract_dominant_region()` sliver filter, `EvidenceScorer` interface, and `ClassicalScorer` |
| `twinsight/decide.py` | Visibility gate, dual alignment confidence gate, class-specific rules, metadata, and `VerificationReport` |
| `twinsight/render.py` | 3-panel dark-theme diagnostic PNG renderer with collision-free pill badges |
| `twinsight/html_report.py` | Self-contained offline HTML5/SVG inspection viewer and multi-case dashboard (`results/index.html`) |
| `twinsight/cli.py` | CLI entry point (`part_presence.py`) supporting single-image runs and `--dashboard` |

---

## Project Structure

```text
PartsSight/
├── README.md
├── BUG_AUDIT_REPORT.md        # Technical audit, benchmarks, perturbation & sensitivity results
├── implementation (1).md      # Design spec & Problem 2 (6-DoF + dimension) architecture
├── pyproject.toml             # Package metadata & pytest configuration
├── requirements.txt           # Runtime & test dependencies
├── config.yaml                # Externalized thresholds & validation parameters
├── part_presence.py           # CLI entry point
├── twinsight/                 # Core Python package
│   ├── __init__.py
│   ├── models.py
│   ├── config.py
│   ├── io.py
│   ├── calibrate.py
│   ├── silhouette.py
│   ├── evidence.py
│   ├── decide.py
│   ├── render.py
│   ├── html_report.py
│   └── cli.py
├── tests/
│   ├── ground_truth.json      # Verified 160-pair (5 images x 32 parts) ground truth
│   ├── test_decisions.py      # Ground-truth sample suite & CLI smoke tests
│   ├── test_regions.py        # Sliver filtering & gate unit tests
│   └── test_audit_regressions.py
├── data/                      # Case 1 & TestCase2 CAD renders, masks, JSONs, and real photos
└── results/                   # Generated .png, .json, .html reports & index.html dashboard
```

---

## Setup & Usage

Requires **Python 3.10+** (validated on Python 3.12.4) and **8-bit (`uint8`)** images/stencil masks.

```bash
pip install -r requirements.txt
```

### Run Verification on Case 1 & Case 2

```bash
# Case 1
python part_presence.py --dir data --real BG_00.png --out results/case1_BG_00.png
python part_presence.py --dir data --real BG_00_TestImage.png --out results/case1_TestImage1.png
python part_presence.py --dir data --real BG_00_TestImage2.png --out results/case1_TestImage2.png
python part_presence.py --dir data --real BG_00_TestImage3.png --out results/case1_TestImage3.png

# Case 2 (different assembly view and JSON naming)
python part_presence.py --dir data/TestCase2 --real BG_00.png --out results/case2_BG_00.png

# Multi-case interactive HTML inspection dashboard
python part_presence.py --dashboard data --out results/index.html
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--dir` | — | Directory containing CAD, mask, JSON, and real photos |
| `--real` | — | Real photograph filename inside `--dir` |
| `--cad` | `FG_00.png` | CAD reference render filename |
| `--mask` | `Mask_00_00.bmp` | Stencil mask filename (IDs read from red channel) |
| `--json` | `0000.json` | Part manifest JSON filename |
| `--config` | `config.yaml` | Optional custom YAML config path |
| `--out` | — | Output PNG path (or HTML path when `--dashboard` is set) |
| `--no-html` | `false` | Skip generating standalone `.html` alongside `.png` and `.json` |
| `--dashboard` | — | Build multi-case interactive viewer from all sample directories under `DATA_ROOT` |

---

## Configuration (`config.yaml`)

| Key | Default | Valid Range | Purpose |
|---|---:|---|---|
| `scale` | `0.5` | `(0.0, 4.0]` | Working resolution downscale factor |
| `min_area_fullres` | `2500` | `>= 0` | Minimum full-resolution mask area (`NOT_VISIBLE` gate) |
| `highlight_threshold` | `22.0` | finite float | Minimum `p90(Lab L*) - panel_L*` for hardware |
| `texture_threshold` | `12.0` | finite float | Minimum mean Sobel gradient magnitude for hardware |
| `coverage_threshold` | `0.60` | `[0.0, 1.0]` | Minimum silhouette hull coverage for structural parts |
| `edge_threshold` | `0.60` | `[0.0, 1.0]` | Minimum silhouette coverage before `UNCERTAIN` edge gate |
| `min_alignment_iou` | `0.50` | `[0.0, 1.0]` | Minimum CAD-to-silhouette hull IoU |
| `min_edge_alignment` | `0.80` | `[0.0, 1.0]` | Minimum CAD edge hit rate against real edges |
| `silhouette_lab_dist` | `22.0` | `> 0.0` | Lab color distance threshold for assembly segmentation |
| `panel_erode_kernel` | `7` | `int >= 1` | Kernel size eroding CAD `Box` mask before calibration |
| `part_erode_kernel` | `3` | `int >= 1` | Kernel size eroding part masks to prevent boundary bleed |
| `dominant_min_ratio` | `0.25` | `[0.0, 1.0]` | Drops disconnected mask fragments below ratio of largest blob |

---

## Validation & Performance Summary

* **Automated Test Suite (`pytest`):** **34/34 passed** (`36.33s` total across unit, boundary, alignment-failure, atomic-I/O, and ground-truth tests).
* **Ground-Truth Accuracy (160 `(image, part)` pairs across 5 images):**
  * Binary `ABSENT` detection: **Precision `1.000`, Recall `1.000`, F1 `1.000`, FPR `0.000`, FNR `0.000`**.
  * 4-class exact match: **`100.0%`** on Case 1 (`128/128`), **`96.88%`** on Case 2 (`31/32`; exterior-edge bolt `#15` intentionally deferred to `UNCERTAIN`), **`99.38%` overall**.
* **CPU Runtime (`scale=0.5`):**
  * Case 1 (`4032×3024`, 32 parts): **`1.031s`** (`32.2 ms/part`, `235.5 MB` peak traced memory).
  * Case 2 (`2902×2176`, 32 parts): **`0.518s`** (`16.2 ms/part`, `122.0 MB` peak traced memory).

### Known Scope & Limitations

* **Fixed-Pose Assumption:** Problem 1 requires the camera pose to match the CAD render (misaligned inputs fail the alignment gate and report `UNCERTAIN`). Arbitrary poses require Problem 2 6-DoF registration.
* **CAD-to-Real Verification Only:** TwinSight evaluates parts defined in `Mask_00_00.bmp` + `0000.json`. Unmodeled physical hardware present in a photo without a CAD mask entry (such as the upper-left interior nut visible in Case 1 real photos but absent from `FG_00.png` and `Mask_00_00.bmp`) is out of scope for CAD-mask presence verification.
* **Calibration Scope:** Thresholds are calibrated on the 5 supplied images (narrow `1.0`-unit highlight margin on partial removal `#25` in `TestImage3`).

---

## Further Documentation

* [implementation (1).md](implementation%20(1).md) — Problem 1 design decisions & Problem 2 architecture (6-DoF registration, placement & millimeter dimension checks).
* [BUG_AUDIT_REPORT.md](BUG_AUDIT_REPORT.md) — Complete bug log, perturbation testing, threshold sensitivity sweeps, and benchmarks.
