# TwinSight Technical Audit & Validation Report

**Project:** TwinSight: CAD-to-Real Part Verification  
**Environment:** Windows, Python 3.12.4, OpenCV 4.10.0.84, NumPy 2.4.2, Matplotlib 3.10.8, PyYAML 6.0.3, Pytest 9.0.2  
**Audit & Validation Status:** Completed — 10 software bugs fixed, alignment confidence gate + atomic writes + metadata added, 34 automated tests passing, and Sections 15–22 evaluated empirically.

---

## 1. Software Bugs Discovered & Fixed

| ID | Severity | Module | Root Cause | Exact Fix |
|---|---|---|---|---|
| **BUG-01** | **High** | `twinsight/config.py` | `load_config()` did not catch `yaml.YAMLError`, accepted non-mapping YAML roots, allowed `bool` values as numeric parameters, split scalar keyword strings character-by-character via `tuple("box")`, and did not validate finiteness (`NaN`/`Inf`) or numeric ranges. | Added strict typed extractors (`_as_float`, `_as_int`, `_as_keywords`), `TwinSightConfig.validate()`, and `yaml.YAMLError` → `ValueError` handling. |
| **BUG-02** | **High** | `twinsight/io.py` | `load_part_registry()` crashed with uncaught `KeyError`/`TypeError`/`AttributeError` on malformed JSON, accepted empty lists, allowed `StencilValue` outside `1..255` (colliding with background `0` or wrapping negative indices), and allowed duplicate IDs. | Added strict JSON schema validation (dict root, non-empty list, required `StencilValue`/`Name`, integer `1..255` bounds, duplicate ID rejection). |
| **BUG-03** | **High** | `twinsight/io.py` | `load_sample()` used `IMREAD_COLOR` (silently truncating `uint16` masks/images), checked `.exists()` instead of `.is_file()`, and `downscale_image()` did not validate empty images or `<= 0`/non-finite `scale`. | Switched to `IMREAD_UNCHANGED` (`_read_bgr_uint8`, `_read_mask_red_uint8`) rejecting unsupported depths/corrupt files, enforced `.is_file()`, and validated `downscale_image()`. |
| **BUG-04** | **Medium** | `twinsight/calibrate.py` | On an all-zero mask (`best_id == 0`), `box_mask = (mask_scaled == best_id)` calibrated panel lightness and Lab color from the **background**. Also lacked non-finite pixel filtering. | Guarded `best_id > 0 and counts[best_id] > 0`, kept `box_mask` empty on empty masks, and filtered non-finite Lab pixels. |
| **BUG-05** | **Medium** | `twinsight/silhouette.py` | When `box_seed.any()` was `True` and zero foreground candidates overlapped `box_seed`, `segment_object_hull()` fell back to the largest arbitrary background blob. | Returned an empty hull mask when `calibration_part_ids` is empty, `panel_lab` is non-finite, or `box_seed` has zero overlap. |
| **BUG-06** | **High** | `twinsight/evidence.py` | `ClassicalScorer.score_all()` propagated `NaN`/`Inf` from non-finite image/calibration values and did not guard `part.id` outside `1..255` or invalid `scale`. | Added `1 <= part.id <= 255` guard, finite scale check, and `np.isfinite` filtering. |
| **BUG-07** | **High** | `twinsight/decide.py` | **(a)** `coverage < edge_threshold` (`UNCERTAIN`) ran before `if part.kind == "structural"`, making `structural ABSENT` unreachable whenever `edge_threshold >= coverage_threshold`. **(b)** Non-finite metrics (`NaN`/`Inf`) became `ABSENT` and emitted invalid JSON. | Reordered gates (`NOT_VISIBLE` → alignment gate → finite check → `structural` → `hardware` edge gate → `hardware` highlight/texture). Non-finite metrics classify as `UNCERTAIN` and serialize as `null`. |
| **BUG-08** | **Medium** | `twinsight/render.py` | Scale mismatch crashed with `IndexError`, `_draw_pill_badge()` copied the full `2016×1512×3` image per badge, and unwrapped footer strings overflowed wide absent-part lists. | Resized mismatched masks (`INTER_NEAREST`), blended only badge ROI slices, and wrapped footer lines (`textwrap.fill(..., width=145)`). |
| **BUG-09** | **Medium** | `twinsight/html_report.py` | Empty `bundles` crashed JS, embedded JSON only escaped `</`, `makeStage` lacked `esc()`, `Split Compare` lacked click-to-deselect, `json.dumps` allowed `NaN`, and hover rebuilt `#inspector`/`<svg>` DOM mid-click. | Added empty-bundle validation, `\u003c`/`\u003e`/`\u0026` escaping with `allow_nan=False`, `esc()` on headers, Split Compare deselect, `N/A` formatting, and stable `#inspector` DOM + `updateOverlayHighlight()`. |
| **BUG-10** | **Medium** | `twinsight/cli.py` | `_discover_dashboard_cases()` hardcoded `Mask_00_00.bmp`/`0000.json`, `json.dumps` lacked `allow_nan=False`, and `--out` without suffix failed `fig.savefig`. | Parameterized `_discover_dashboard_cases()`, enforced `data_root.is_dir()`, defaulted empty `--out` suffix to `.png`, and enabled `allow_nan=False`. |
| **GAP-01** | **High** | `twinsight/decide.py`, `config.yaml` | No alignment confidence gate existed: misaligned inputs (`shift_180px`, `rotate_35deg`, `blank_white`) silently produced confident `PRESENT`/`ABSENT` verdicts. | Added dual alignment confidence gate (`min_alignment_iou: 0.50` and `min_edge_alignment: 0.80`), refusing confident verdicts (`UNCERTAIN`) when alignment cannot be trusted. |
| **GAP-02** | **Medium** | `twinsight/io.py`, `models.py`, `render.py`, `html_report.py`, `cli.py` | Output writes were non-atomic and JSON reports lacked CAD/mask/JSON filenames, image/working dimensions, alignment metrics, config snapshot, and software versions. | Added temp-file + `os.replace` atomic writes for PNG, JSON, and HTML, and populated `alignment` and `metadata` blocks in `VerificationReport`. |

---

## 2. Ground-Truth Accuracy & Classification Validation (Section 15)

Ground truth for all **160 `(image, part)` pairs** (`5 images × 32 parts`) was established by cropping and inspecting CAD/Real pixel pairs and recorded in [tests/ground_truth.json](tests/ground_truth.json) without altering physical labels to flatter pipeline results.

### Per-Image & Per-Case Results (Binary Defect Detection: Positive = `ABSENT`)

| Scope | Total Parts | 4-Class Exact Match | TP | FP | FN | TN | Precision | Recall | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Case1 / BG_00.png` | 32 | 100.0% (32/32) | 0 | 0 | 0 | 32 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 |
| `Case1 / BG_00_TestImage.png` | 32 | 100.0% (32/32) | 2 | 0 | 0 | 30 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 |
| `Case1 / BG_00_TestImage2.png` | 32 | 100.0% (32/32) | 0 | 0 | 0 | 32 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 |
| `Case1 / BG_00_TestImage3.png` | 32 | 100.0% (32/32) | 1 | 0 | 0 | 31 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 |
| **`Case 1 Subtotal`** | **128** | **100.00% (128/128)** | **3** | **0** | **0** | **125** | **1.000** | **1.000** | **1.000** | **0.0000** | **0.0000** |
| `Case2 / BG_00.png` | 32 | 96.88% (31/32) | 2 | 0 | 0 | 30 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 |
| **`OVERALL (Case 1 + Case 2)`** | **160** | **99.38% (159/160)** | **5** | **0** | **0** | **155** | **1.000** | **1.000** | **1.000** | **0.0000** | **0.0000** |

### Overall 4×4 Confusion Matrix (`rows = expected`, `cols = actual`)

| Expected \ Actual | `PRESENT` | `ABSENT` | `UNCERTAIN` | `NOT_VISIBLE` |
|---|---:|---:|---:|---:|
| **`PRESENT`** | **54** | 0 | **1** (`#15 Bolts_M10_5`) | 0 |
| **`ABSENT`** | 0 | **5** | 0 | 0 |
| **`UNCERTAIN`** | 0 | 0 | **4** (`#27` across Case 1) | 0 |
| **`NOT_VISIBLE`** | 0 | 0 | 0 | **96** |

* **Identified Mismatch / Edge Deferral:** In `Case2 / BG_00.png`, `#15 Bolts_M10_5` is physically present protruding from the bottom-left exterior edge against the cushion (`highlight=106.0`, `texture=60.1`), while the pipeline defers it to `UNCERTAIN` because `silhouette coverage = 0.00 < 0.60` (intentional silhouette edge gate to prevent background contamination; zero false `ABSENT` alarms).
* **Borderline Stability Note:** In `Case1 / BG_00_TestImage3.png`, erased bolt head `#25` scores `highlight = 21.0` vs threshold `22.0` (`1.0`-unit margin).

---

## 3. Robustness & Perturbation Testing (Section 16)

Controlled perturbations evaluated on `Case1/BG_00_TestImage3.png` (`#25` absent, `#7` washer present, `#24` bolt present) and `Case2/BG_00.png` (`#30` absent, `#28` present):

| Perturbation | C1 `#25` (exp ABS) | C1 `#7` (exp PRE) | C2 `#30` (exp ABS) | C2 `#28` (exp PRE) | Observation |
|---|---|---|---|---|---|
| Baseline | ABS (`21.0 / 28.0`) | PRE (`27.0 / 38.6`) | ABS (`16.0`) | PRE (`71.0`) | Exact match |
| Brightness `-35` / `+35` | ABS / ABS | PRE / PRE | ABS / ABS | PRE / PRE | Robust (panel-relative calibration) |
| Color Temp (`±25 R/B`) | ABS / ABS | PRE / PRE | ABS / ABS | PRE / PRE | Robust |
| Blur (`5×5`, `9×9`) | ABS / ABS | PRE / PRE | ABS / ABS | PRE / PRE | Robust |
| Small Shift (`5px`, `20px`) | ABS / ABS | PRE / PRE | ABS / ABS | PRE / PRE | Robust (`edge_align >= 0.88`) |
| Rotate `2°` | ABS (`20.0`) | PRE (`24.0`) | ABS (`12.0`) | PRE (`79.0`) | Robust |
| Scale `0.97×`, `1.03×` | ABS / ABS | PRE / PRE | ABS / ABS | PRE / PRE | Robust |
| Contrast `0.7×` | ABS (`14.0`) | **ABS (`18.0`)** | ABS (`11.0`) | PRE (`50.0`) | Low contrast shrinks L* delta below `22.0` |
| Contrast `1.3×` | **PRE (`26.0`)** | PRE (`35.0`) | **PRE (`22.0`)** | PRE (`93.0`) | Amplifies residual texture delta past `22.0` |
| Shadow Gradient (`0.45×` left) | ABS (`10.0`) | **ABS (`16.0`)** | ABS (`7.0`) | PRE (`45.4`) | Uneven lighting breaks single median `panel_L` |
| Gaussian Noise (`σ=12`, `σ=25`) | **PRE (`22.0`/`25.0`)** | PRE | ABS (`18.0`) / **PRE (`24.0`)** | PRE | Noise inflates `p90` lightness & Sobel energy |
| Rotate `5°` | ABS (`20.0`) | **ABS (`4.0`)** | ABS (`11.0`) | PRE (`78.0`) | Now caught by alignment gate (`edge_align=0.681 < 0.80` → `UNCERTAIN`) |
| Full Occlusion on `#24` | — | — | — | — | `#24` → `ABSENT` (`hilite=-57.0, tex=0.0`); Problem 1 cannot separate occlusion from absence |
| Direct Glare on absent `#25` | **PRE (`148.0`)** | — | — | — | Specular reflection directly inside missing-bolt mask causes false `PRESENT` |

---

## 4. Threshold Sensitivity & Overfitting Audit (Section 17)

Every parameter in `config.yaml` and its valid range:

| Parameter | Value | Valid Range | Role & Sensitivity |
|---|---:|---|---|
| `scale` | `0.5` | `(0.0, 4.0]` | Working resolution factor (`4×` faster than `1.0×`). |
| `min_area_fullres` | `2500` | `>= 0` | Visibility gate. Stable across `[1500, 2500]`; `4500+` drops `#27`/`#15`, `7000+` drops `#16`/`#19`. |
| `highlight_threshold` | `22.0` | finite float | Primary steel-vs-panel discriminator (`p90(L*) - panel_L*`). **Case 1 + Case 2 achieve `F1=1.000` only in `[22.0, 26.0]`**: `<22.0` fails `#25` (`FN=1`), `>=28.0` fails `#7` (`FP=4`). |
| `texture_threshold` | `12.0` | finite float | Mean Sobel gradient gate. Stable across `[6.0, 18.0]` (`F1=1.000`); `>=24.0` fails `#16` (`21.9`). |
| `coverage_threshold` | `0.60` | `[0.0, 1.0]` | Structural presence coverage inside silhouette hull (`box=0.98`, `Side cover-1=1.00`). |
| `edge_threshold` | `0.60` | `[0.0, 1.0]` | Hardware silhouette edge gate (`#27=0.20`, `#15=0.00` → `UNCERTAIN`). |
| `panel_erode_kernel` | `7` | `int >= 1` | Erodes CAD `Box` mask before calibration to prevent edge bleed. |
| `part_erode_kernel` | `3` | `int >= 1` | Erodes hardware masks before scoring; blocks neighbor glare leakage (`#24` remained `ABSENT` with `hilite=-4.0` even with a white ring `1 px` outside its border). |
| `min_eroded_pixels` | `30` | `int >= 1` | Minimum pixel floor before falling back to uneroded clean mask. |
| `dominant_min_ratio` | `0.25` | `[0.0, 1.0]` | Drops anti-aliased stencil slivers (`< 25%` of largest component). |
| `dominant_min_pixels` | `20` | `int >= 1` | Minimum component pixel floor during dominant-region filtering. |
| `silhouette_lab_dist` | `22.0` | `> 0.0` | Max Lab Euclidean distance from calibrated panel color for assembly segmentation (`IoU=0.949` C1, `0.974` C2). |
| `min_alignment_iou` | `0.50` | `[0.0, 1.0]` | Minimum CAD-to-silhouette hull IoU required before judging parts. |
| `min_edge_alignment` | `0.80` | `[0.0, 1.0]` | Minimum fraction of CAD foreground Canny edges within scaled `12 px` radius of real edges. |

**Overfitting Assessment:** Calibrating on Case 2 alone leaves `[17.0, 55.0]` open for `highlight_threshold` (under-constrained), whereas calibrating on Case 1 alone yields `[22.0, 26.0]`, which generalizes at `F1=1.000` to Case 2. Nevertheless, the `1.0`-unit margin on `#25` confirms thresholds are tuned to this 5-image sample and require the Section 6.4 100-pair labeled evaluation protocol before production use.

---

## 5. Mask Association, Alignment Confidence & Output Integrity (Sections 18–20)

* **Part Identity & Mask Leakage (Section 18):**
  * Duplicate IDs, missing fields, and out-of-range IDs (`0`, `>255`) are rejected at load time.
  * Duplicate names and unlisted mask IDs (`> min_area_fullres`) are handled safely and surfaced in `report.metadata["duplicate_part_names"]` and `report.metadata["unlisted_mask_ids"]`.
  * Neighbor leakage test (painting a `255,255,255` ring immediately `1 px` outside absent `#24`) scored `highlight=-4.0, texture=2.01` (`ABSENT`) due to `part_erode_kernel=3`.
* **Alignment Confidence Gate (Section 19):**
  * Valid real images achieve `silhouette_iou = 0.9489–0.9742` and `edge_alignment = 0.9708–0.9745` (`ok=True`).
  * Misaligned / invalid inputs (`shift_180px`: `edge_align=0.452`; `rotate_5deg`: `0.681`; `rotate_35deg`: `0.663`; `blank_white`: `iou=0.239, edge_align=0.000`) all fail the gate (`ok=False`) and convert all visible parts to `UNCERTAIN` (`PRESENT=0, ABSENT=0`).
* **Reproducibility & Atomic Integrity (Section 20):**
  * Repeated runs produce bit-identical `to_dict()` JSON outputs (`test_deterministic_execution_and_render_html_edge_cases`).
  * JSON reports strictly use `allow_nan=False` and record `cad_filename`, `mask_filename`, `json_filename`, `image_dimensions`, `working_dimensions`, `alignment`, `config`, and `software_versions`.
  * PNG, JSON, and HTML outputs write atomically via temporary files + `os.replace`, auto-creating nested directories and safely overwriting stale files.

---

## 6. Performance Benchmarks (Section 21)

| Workload | Scale | Wall Time | ms / Part | CPU Time | Peak Traced Memory |
|---|---:|---:|---:|---:|---:|
| Case 1 (`4032×3024`, 32 parts) | `0.25` | `0.323s` | `10.1` | `0.609s` | `122.8 MB` |
| **Case 1 (`4032×3024`, 32 parts)** | **`0.50`** | **`1.031s`** | **`32.2`** | **`1.484s`** | **`235.5 MB`** |
| Case 1 (`4032×3024`, 32 parts) | `1.00` | `3.708s` | `115.9` | `4.531s` | `686.2 MB` |
| Case 2 (`2902×2176`, 32 parts) | `0.25` | `0.164s` | `5.1` | `0.266s` | `63.6 MB` |
| **Case 2 (`2902×2176`, 32 parts)** | **`0.50`** | **`0.518s`** | **`16.2`** | **`0.797s`** | **`122.0 MB`** |
| Case 2 (`2902×2176`, 32 parts) | `1.00` | `1.802s` | `56.3` | `2.375s` | `411.6 MB` |
| Synthetic (`2000×1500`, `n=10`) | `0.50` | `0.248s` | `24.75` | — | — |
| Synthetic (`2000×1500`, `n=100`) | `0.50` | `0.663s` | `6.63` | — | — |
| Synthetic (`2000×1500`, `n=200`) | `0.50` | `1.071s` | `5.35` | — | — |

---

## 7. Final Acceptance Assessment (Section 22)

* **Software Correctness — PASS:** All 34 unit, ground-truth, boundary, alignment-failure, and atomic-IO tests pass; repeated runs are deterministic; PNG, JSON, and HTML outputs agree cleanly.
* **Image-Processing Correctness — PASS (within fixed-pose scope):** Red-channel stencil extraction, dominant-component sliver removal, panel-relative Lab calibration, Lab silhouette segmentation, and CAD-edge alignment gating work deterministically without neighbor leakage.
* **Classification Accuracy — PASS on sample (with documented edge deferral):** Binary defect detection (`ABSENT`) achieves `Precision=1.000`, `Recall=1.000`, `F1=1.000`, `FPR=0.000`, `FNR=0.000` across all 160 parts; 4-class exact match is `100.0%` on Case 1 and `96.88%` on Case 2 (`99.38%` overall; `#15` is intentionally deferred to `UNCERTAIN` by the edge gate).
* **Performance — PASS:** `0.52s–1.03s` per image at default `0.5×` scale (`~16–32 ms/part`), CPU-only, well under the `10s` NFR.
* **Production Deployment Readiness — NOT YET PRODUCTION-READY:** TwinSight Problem 1 is validated as a **calibrated fixed-camera prototype**. Moving to production requires: (1) Problem 2 6-DoF pose registration to handle arbitrary viewpoints, (2) a `100+` real `(image, part)` benchmark across varying lighting/materials to eliminate threshold overfitting around the `1.0`-unit `#25` margin, (3) explicit occlusion vs absence classification, and (4) multi-view aggregation for occluded parts (`56–75%` of parts per view).
