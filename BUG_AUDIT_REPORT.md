# TwinSight Technical Audit & Bug Report

**Project:** TwinSight: CAD-to-Real Part Verification  
**Environment:** Windows, Python 3.12.4, OpenCV 4.10.0.84, NumPy 2.4.2, Matplotlib 3.10.8, PyYAML 6.0.3, Pytest 9.0.2  
**Audit Status:** Completed — all confirmed bugs fixed and verified with regression tests, CLI runs, and Playwright UI checks.

---

## 1. Bugs Discovered & Fixed

| ID | Severity | Module | Root Cause | Exact Fix |
|---|---|---|---|---|
| **BUG-01** | **High** | `twinsight/config.py` | `load_config()` did not catch `yaml.YAMLError`, accepted non-mapping YAML roots (crashing with `AttributeError`), allowed `bool` values as numeric parameters, split scalar keyword strings character-by-character via `tuple("box")`, and did not validate finiteness (`NaN`/`Inf`) or numeric ranges (`scale <= 0`, `coverage_threshold > 1`, `dominant_min_ratio > 1`, `panel_erode_kernel < 1`). | Added strict typed extractors (`_as_float`, `_as_int`, `_as_keywords`), `TwinSightConfig.validate()` invoked via `__post_init__` and `evaluate_sample()`, and wrapped `yaml.YAMLError` into `ValueError`. |
| **BUG-02** | **High** | `twinsight/io.py` | `load_part_registry()` crashed with uncaught `KeyError`/`TypeError`/`AttributeError` on malformed JSON, silently accepted empty part lists, allowed `StencilValue` outside `1..255` (colliding with background `0` or wrapping negative indices in `np.bincount`), and allowed duplicate `StencilValue` entries. | Added strict JSON schema checks (dict root, non-empty list, required `StencilValue`/`Name`, integer `1..255` bounds, duplicate ID rejection, `NodeId` validation). |
| **BUG-03** | **High** | `twinsight/io.py` | `load_sample()` used `cv2.imread(..., IMREAD_COLOR)`, silently truncating 16-bit (`uint16`) depth images/masks instead of rejecting unsupported depths, checked `.exists()` instead of `.is_file()`, and `downscale_image()` did not validate empty images or non-finite/`<= 0` scale. | Switched to `IMREAD_UNCHANGED` via `_read_bgr_uint8()` and `_read_mask_red_uint8()` (supporting 8-bit grayscale, BGR, and BGRA while rejecting `uint16` and corrupt files), enforced `.is_file()`, and added empty/scale validation to `downscale_image()`. |
| **BUG-04** | **Medium** | `twinsight/calibrate.py` | When no part matched `panel_keywords` or `structural` and the mask was all zeros (`best_id == 0`), `box_mask = (mask_scaled == best_id)` evaluated `mask_scaled == 0`, calibrating panel lightness and Lab color from the **background**. Also lacked `NaN`/`Inf` pixel filtering. | Guarded `best_id > 0 and counts[best_id] > 0`, kept `box_mask` empty when no foreground mask exists, added shape/empty validation, and filtered non-finite Lab pixels before `np.median`. |
| **BUG-05** | **Medium** | `twinsight/silhouette.py` | When `box_seed.any()` was `True` and zero foreground candidates overlapped `box_seed` (`overlaps.max() == 0`), `segment_object_hull()` fell back to the largest connected component in the image—potentially selecting a background distractor blob as the assembly hull. Also ran background fallback when `calibration_part_ids` was empty. | Returned an empty boolean hull mask when `calibration_part_ids` is empty, `panel_lab` is non-finite, or `box_seed` has zero overlap with `fg_candidates`. |
| **BUG-06** | **High** | `twinsight/evidence.py` | `ClassicalScorer.score_all()` propagated `NaN`/`Inf` from non-finite image/calibration values and did not guard `part.id` outside `1..255` or invalid `scale`. | Added `1 <= part.id <= 255` guard, finite scale check, and `np.isfinite` filtering on Lab/gradient samples (explicitly producing `nan` rather than arbitrary numeric values when no finite pixels exist). |
| **BUG-07** | **High** | `twinsight/decide.py` | **(a) Gate order bug:** `coverage < edge_threshold` ran *before* `if part.kind == "structural"`, making `structural ABSENT` unreachable whenever `edge_threshold >= coverage_threshold` (missing structural panels became `UNCERTAIN`). **(b) Silent `NaN` → `ABSENT`:** `NaN >= threshold` evaluated `False`, classifying non-finite evidence as `ABSENT` and emitting invalid JSON (`NaN`). | Reordered gates (`NOT_VISIBLE` → finite check → `structural` rule → `hardware` edge gate → `hardware` highlight/texture rule). Non-finite metrics now classify as `UNCERTAIN` and serialize as `null` via `_safe_round`. |
| **BUG-08** | **Medium** | `twinsight/render.py` | **(a)** Calling `render_report()` with a `scale` differing from `ev.clean_mask_scaled` caused `IndexError`. **(b)** `_draw_pill_badge()` copied the entire `2016×1512×3` image per badge. **(c)** Unwrapped footer strings overflowed wide absent-part lists. | Resized mismatched masks safely with `INTER_NEAREST`, blended only the badge ROI slice `img[y0:y1, x0:x1]`, and wrapped footer lines with `textwrap.fill(..., width=145)`. |
| **BUG-09** | **Medium** | `twinsight/html_report.py` | **(a)** Empty `bundles` caused browser JS crash. **(b)** Embedded JSON only escaped `</`, allowing `<script>` tags inside JSON strings; `makeStage` titles lacked `esc()`; `Split Compare` lacked click-to-deselect; `json.dumps` allowed `NaN`. **(c)** Hovering polygons/rows rebuilt `#inspector`/`<svg>` DOM mid-hover, detaching `#clearSelBtn` on click. | Added empty-bundle validation + JS guard, escaped `<`, `>`, `&` as `\u003c`/`\u003e`/`\u0026` with `allow_nan=False`, escaped stage headers, stabilized `#inspector` DOM and added `updateOverlayHighlight()`, added `null`/`NaN`-safe formatting (`N/A`), and added Split Compare click-to-deselect. |
| **BUG-10** | **Medium** | `twinsight/cli.py` | `_discover_dashboard_cases()` hardcoded `Mask_00_00.bmp` and `0000.json` (ignoring `--cad`/`--mask`/`--json`), `json.dumps` allowed `NaN`, and `--out` without extension failed `fig.savefig`. | Parameterized `_discover_dashboard_cases()` with CLI filenames, checked `data_root.is_dir()`, defaulted empty `--out` suffix to `.png`, and enabled `allow_nan=False`. |

---

## 2. Files Modified & Created

* **Core package:** [config.py](twinsight/config.py), [io.py](twinsight/io.py), [calibrate.py](twinsight/calibrate.py), [silhouette.py](twinsight/silhouette.py), [evidence.py](twinsight/evidence.py), [decide.py](twinsight/decide.py), [models.py](twinsight/models.py), [render.py](twinsight/render.py), [html_report.py](twinsight/html_report.py), [cli.py](twinsight/cli.py)
* **Tests:** Added [tests/test_audit_regressions.py](tests/test_audit_regressions.py) (17 test cases including parametrized decision boundaries), alongside existing [tests/test_decisions.py](tests/test_decisions.py) (7 test cases) and [tests/test_regions.py](tests/test_regions.py) (5 test cases).
* **Docs:** Updated [README.md](README.md) and added `BUG_AUDIT_REPORT.md`.

---

## 3. Verification Results

### Commands Executed & Test Outcome

1. `pip install -r requirements.txt` — exited `0` (all dependencies satisfied).
2. `pytest` — **29 passed, 0 failed** in `35.02s`:
   * `tests/test_audit_regressions.py`: 17 passed (config validation, corrupt/16-bit/mismatched IO, grayscale/RGBA support, JSON registry validation, empty mask & missing-box silhouette guards, structural `ABSENT`, `NaN`/`Inf` → `UNCERTAIN`, 7 boundary decision-table cases, synthetic lighting/shadow test, determinism, renderer scale mismatch, HTML XSS/empty-bundle checks).
   * `tests/test_decisions.py`: 7 passed (all 5 sample images against ground truth + CLI smoke test + dashboard & missing-file exit-code test).
   * `tests/test_regions.py`: 5 passed (dominant-component filtering, visibility/edge gates, JSON key fallback).
3. Case 1 & Case 2 CLI runs + Dashboard generation — all exited `0`:
   * `python part_presence.py --dir data --real BG_00.png --out results/case1_BG_00.png` → `PRESENT=13, ABSENT=0, UNCERTAIN=1 (#27), NOT_VISIBLE=18`
   * `python part_presence.py --dir data --real BG_00_TestImage.png --out results/case1_TestImage1.png` → `PRESENT=11, ABSENT=2 (#10, #24), UNCERTAIN=1 (#27), NOT_VISIBLE=18`
   * `python part_presence.py --dir data --real BG_00_TestImage2.png --out results/case1_TestImage2.png` → `PRESENT=13, ABSENT=0, UNCERTAIN=1 (#27), NOT_VISIBLE=18`
   * `python part_presence.py --dir data --real BG_00_TestImage3.png --out results/case1_TestImage3.png` → `PRESENT=12, ABSENT=1 (#25), UNCERTAIN=1 (#27), NOT_VISIBLE=18`
   * `python part_presence.py --dir data/TestCase2 --real BG_00.png --out results/case2_BG_00.png` → `PRESENT=5, ABSENT=2 (#30, #31), UNCERTAIN=1 (#15), NOT_VISIBLE=24`
   * `python part_presence.py --dashboard data --out results/index.html` → generated `results/index.html` (`1468 KB`, 5 cases).
4. Artifact & UI Verification:
   * Verified all 5 PNGs (`2661×954`), 5 JSONs (strict `json.loads`, 32 parts each), 5 standalone HTMLs, and `results/index.html` match underlying classifications.
   * Verified interactive UI in headless Chromium via Playwright: all 5 case tabs, `Side-by-Side`/`CAD Only`/`Real Only`/`Split Compare` (slider at 75%), all 5 layer toggles, status filter pills, search (`Bolts_M8` → 6 rows), row click, direct SVG polygon click, and `Clear` button passed with **zero console or page errors**.
5. Performance (single-image CPU runtime):
   * Case 1 (`4032×3024`, `BG_00_TestImage3.png`): `load=0.49s`, `eval=1.28s`, `total=1.76s`.
   * Case 2 (`2902×2176`, `TestCase2/BG_00.png`): `load=0.33s`, `eval=0.66s`, `total=0.98s`.

---

## 4. Confirmed Design Limitations (Not Software Bugs)

These are inherent architectural assumptions of the Problem 1 fixed-pose classical pipeline (documented in [implementation (1).md](implementation%20(1).md)):

1. **Fixed-Pose / Pre-Aligned CAD-to-Real Assumption:** Measurements on the provided samples show `~47–49%` of CAD Canny edges align within `2 px`, `~77–79%` within `5 px`, `~96%` within `10 px`, and `100%` within `20 px` (at `0.5×` scale). Significant camera pose changes or unaligned viewpoints require the Problem 2 6-DoF registration stage and are out of scope for Problem 1.
2. **Narrow Threshold Margin on Partial Removal:** In `BG_00_TestImage3.png`, absent bolt head `#25` scores `highlight=21.0` against threshold `22.0` (a `1.0`-unit margin), while the underlying intact washer `#7` scores `27.0`. Thresholds were calibrated on the 5 supplied images and require the Section 6.4 labeled evaluation protocol before generalizing to new lighting/surface finishes.
3. **2D Single-View Visibility:** Roughly 56–75% of parts (`18/32` in Case 1, `24/32` in Case 2) are occluded or tiny (`< 2500 px`) in a single view and are gated to `NOT_VISIBLE`; multi-view aggregation is required for complete assembly coverage.
4. **8-Bit Stencil Constraint:** BMP red-channel encoding limits part IDs to `1..255` (`0` reserved for background).
5. **Desktop Chrome DevTools Subagent:** Live `chrome_devtools` attachment could not connect because desktop Chrome was not running with `--remote-debugging-port` (`DevToolsActivePort` absent); interactive HTML verification was performed via headless Chromium (Playwright) instead.
