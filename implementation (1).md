# TwinSight: CAD-to-Real Part Verification

**Implementation plan, architecture and delivery roadmap**
Assignment: VizExperts, AI Developer Intern
Status: Problem 1 implemented and validated. Problem 2 designed.

---

## 1. Executive summary

TwinSight checks whether every part listed in a CAD model is physically present in a photograph of the assembled product.

- **Problem 1 (working code, done):** for each part in the JSON, decide `PRESENT`, `ABSENT`, `UNCERTAIN` or `NOT_VISIBLE`, and render highlighted screenshots.
- **Problem 2 (architecture, designed here):** extend the system to verify that present parts sit at the correct location and have the correct dimensions.

**Core design insight.** The CAD-derived mask is already pixel-registered to the real photo (same camera pose). So the mask tells us *where in the real image each part must be*. Presence checking then reduces to a per-region question: "does the real image contain part-like evidence here?" No image registration or trained detector is needed for Problem 1.

**Validated result.** On all 5 provided real images the pipeline produced the expected outcome, including a partial removal (bolt head missing, washer present) and a distractor (smudged but present bolt).

---

## 2. Data analysis (what was actually provided)

The folder differs from the wording in the assignment. Treat the real names as the contract:

| File | Role | Notes |
|---|---|---|
| `FG_00.png` | CAD render | 4032x3024 RGBA, black background |
| `BG_00.png` | Real photo, complete part | Reference "all parts present" |
| `BG_00_TestImage.png` | Real photo, test 1 | Top-right bolt **and** washer erased |
| `BG_00_TestImage2.png` | Real photo, test 2 | Smudged halo around top-right bolt, **bolt still present** (distractor) |
| `BG_00_TestImage3.png` | Real photo, test 3 | Top-left bolt **head** erased, washer remains |
| `Mask_00_00.bmp` | Part ID mask | Part ID is in the **red channel** (BGR index 2), values 1..32 |
| `0000.json` | Part list | `{mask_file: [{Name, StencilValue, NodeId}]}` |
| `TestCase2/` | Second object and view | CAD, real, mask and JSON. Different part names, 2 of 4 bolts missing in the real photo |

Key findings that shaped the design:

1. **Mask and real photo are aligned** in every case (verified by overlaying the CAD silhouette on each real image).
2. **Roughly half the listed parts are hidden from the camera.** Many have 0 or under 300 mask pixels. They cannot be judged from this view and must not be reported as "absent".
3. **CAD and real differ in appearance** (blue CAD panel against grey real panel, yellow CAD bolts against steel real bolts). Colour or appearance matching between CAD and real is therefore unreliable.
4. A single stencil value can contain **disconnected fragments** (for example a bolt head plus its shaft tip visible elsewhere in the image).
5. Parts on the **silhouette edge** pick up bright background pixels and give false evidence.

---

## 3. Goals and non-goals

**Goals**
- Per-part presence verdict with a numeric score, for every part in the JSON.
- Visual outputs: present parts highlighted on CAD and real, absent parts highlighted on the real image at their expected location.
- Machine-readable JSON report next to every screenshot.
- Deterministic, explainable, runs on CPU in seconds, no model downloads.

**Non-goals for Problem 1**
- Pose estimation, image registration (not needed for this data).
- Training a neural network (no labelled data).
- Dimension or position verification (Problem 2).

---

## 4. System architecture (Problem 1)

```mermaid
flowchart LR
    A[Real photo] --> D
    B[CAD render] --> V
    C[Mask BMP + JSON] --> P[Part registry<br/>id, name, region]
    P --> D[Per-part evidence extraction]
    A --> S[Object segmentation<br/>colour seed from CAD box region]
    S --> D
    D --> R[Decision engine<br/>visibility, kind, thresholds]
    R --> J[JSON report]
    R --> V[Visualiser<br/>3-panel screenshot]
```

### 4.1 Pipeline stages

| # | Stage | Input | Output | Why |
|---|---|---|---|---|
| 1 | **Load** | folder, filenames | real, CAD, mask (red channel), part list | Normalises the data contract in one place |
| 2 | **Downscale** | full-res images | 0.5x working copies | 4x faster, parts are still large enough |
| 3 | **Panel calibration** | real image + `Box` mask | panel lightness, panel colour | Makes every score relative to the same photo, so exposure changes do not break thresholds |
| 4 | **Object silhouette** | real image + panel colour | convex hull of the box in the real image | Detects whether structural parts exist and flags edge slivers |
| 5 | **Dominant-region filter** | part mask | largest connected component(s) | Ignores stray fragments of the same stencil ID |
| 6 | **Visibility gate** | part area (full-res px) | `NOT_VISIBLE` if under 2500 px | Hidden parts are not judged |
| 7 | **Edge gate** | part vs silhouette hull | `UNCERTAIN` if under 60% inside silhouette | Background contamination makes evidence meaningless |
| 8 | **Evidence + decision** | real pixels under mask | `PRESENT` / `ABSENT` + score | See 4.2 |
| 9 | **Report + render** | verdicts | JSON + PNG | Reviewer-facing output |

### 4.2 Decision logic

**Structural parts** (name contains `box`, `cover`, `plate`):
`coverage = fraction of the part mask lying on the real object silhouette`. `PRESENT` if coverage is at least 0.60.

**Hardware parts** (bolts, nuts, washers), both conditions must hold:

| Signal | Definition | Threshold | Intuition |
|---|---|---|---|
| Highlight | p90 of lightness (Lab L) under mask minus panel lightness | at least 22 | Steel catches light, painted panel does not |
| Texture | mean Sobel gradient magnitude under mask | at least 12 | Hex edges, threads, engravings give edges, an erased patch is smooth |

**Why these two signals.** Four alternatives were tried and rejected:

- *Mean colour distance from panel*: the inpainted patch in TestImage3 differs in colour from the panel, so this passes a missing bolt.
- *Gradient correlation with the CAD render*: too noisy cross-modal (NCC between about 0.0 and 0.27 even on present parts).
- *DINOv2 patch similarity*: strong in principle, but weights are not downloadable in the sandbox and it adds a heavy dependency. Kept as a future upgrade (section 9).
- *GrabCut for the real foreground*: leaked into the textured bed background. Colour seeding from the CAD box region worked far better.

### 4.3 Status definitions

| Status | Meaning | Counts as missing? |
|---|---|---|
| `PRESENT` | Evidence found under the part's expected region | No |
| `ABSENT` | Region looks like plain panel | **Yes** |
| `UNCERTAIN` | Part sits on the silhouette edge, background contaminates the score | No, flagged for review |
| `NOT_VISIBLE` | Part has almost no pixels in this CAD view | No, cannot be verified from this angle |

Separating the last two from `ABSENT` is deliberate. A system that calls hidden parts "missing" would cry wolf on almost every image.

---

## 5. Repository layout (recommended)

```
twinsight/
├── README.md
├── implementation.md          # this document
├── requirements.txt           # opencv-python, numpy, matplotlib
├── config.yaml                # thresholds, scale, min areas
├── part_presence.py           # current single-file implementation
├── twinsight/                 # target package layout (refactor, see 8.2)
│   ├── io.py                  # load_sample(), part registry
│   ├── calibrate.py           # panel statistics
│   ├── silhouette.py          # object segmentation + hull
│   ├── evidence.py            # highlight, texture, coverage
│   ├── decide.py              # status engine
│   ├── render.py              # 3-panel figure
│   └── cli.py                 # argparse entry point
├── tests/
│   ├── test_decisions.py      # ground-truth table (section 6)
│   └── test_regions.py        # dominant-component, gates
├── data/                      # provided samples (not committed if large)
└── results/                   # screenshots + JSON
```

---

## 6. Validation plan and measured results

### 6.1 Ground truth (established by inspecting every image)

| Image | Expected `ABSENT` | Expected tricky cases |
|---|---|---|
| `BG_00` | none | n/a |
| `TestImage` | #10 `large_washer_1`, #24 `hex_nut_1.021` | top-right bolt and washer both gone |
| `TestImage2` | none | smudge around a present bolt, **must stay PRESENT** |
| `TestImage3` | #25 `hex_nut_1.017` (head only) | washer #7 **must stay PRESENT** |
| `TestCase2` | #30 `Bolts_M8_2`, #31 `Bolts_M8_1` | left-edge bolt is edge case |

### 6.2 Measured outcome

All five cases match the ground truth. Key scores (highlight, texture):

| Case | Part | Score | Verdict |
|---|---|---|---|
| TestImage | #10 washer | -5.0, 0.1 | ABSENT |
| TestImage | #24 bolt head | -5.0, 0.2 | ABSENT |
| TestImage3 | #25 bolt head | 18.0, 23.4 | ABSENT |
| TestImage3 | #7 washer | 28.0, 26.8 | PRESENT |
| TestImage2 | #10 washer (smudged) | 30.0, 22.8 | PRESENT |
| TestCase2 | #30 bolt | 15.0, 14.6 | ABSENT |
| TestCase2 | #31 bolt | 9.0, 19.3 | ABSENT |
| TestCase2 | #28 / #29 bolts | 63 / 51 | PRESENT |

### 6.3 Honest assessment of confidence

- The separation is wide for fully erased parts (score at most 15 against at least 26 for present ones) and **narrow for the partial case** (#25: 18 against 26 for the weakest present washer).
- Thresholds were set by inspecting 5 images. This is a calibrated prototype, not a statistically validated detector.
- Recommended next step is the evaluation protocol in 6.4.

### 6.4 Evaluation protocol for scaling beyond this sample

1. Label each (image, part) pair as present or absent, for at least 100 pairs.
2. Plot highlight against texture, coloured by label, and choose thresholds from the plot or fit a 2-feature logistic regression.
3. Report precision and recall for `ABSENT`, with recall prioritised (a missed missing part is the costly error).
4. Stress tests: exposure -/+ 1 stop, blur, JPEG quality 40, 1-3 px mask misalignment, shadow on the part.

### 6.5 Automated tests (`tests/`)

- `test_decisions.py`: asserts the table in 6.1 against fresh pipeline runs.
- `test_regions.py`: synthetic masks to verify dominant-component filtering and the visibility and edge gates.
- Smoke test: CLI runs on `TestCase2` and produces both PNG and JSON.

---

## 7. How to run

```bash
pip install opencv-python numpy matplotlib

# Case 1
python part_presence.py --dir data --real BG_00_TestImage.png  --out results/case1_TestImage1.png
python part_presence.py --dir data --real BG_00_TestImage2.png --out results/case1_TestImage2.png
python part_presence.py --dir data --real BG_00_TestImage3.png --out results/case1_TestImage3.png

# Case 2 (different object, different JSON names)
python part_presence.py --dir data/TestCase2 --real BG_00.png --out results/case2_BG_00.png
```

Each run prints a per-part table and writes `<out>.png` and `<out>.json`.

**Screenshot layout.** CAD with present (green) and absent (red) parts, then the real image with present parts, then the real image with absent parts at their expected location, plus a text summary of all four statuses.

---

## 8. Engineering plan

### 8.1 Phases

| Phase | Scope | Exit criterion |
|---|---|---|
| **0. Data audit** (done) | Inspect files, mask channel, aligned overlay | Data contract written down |
| **1. Prototype** (done) | Single-file pipeline, 5 images validated | Ground-truth table passes |
| **2. Hardening** | Config file, dominant-component filter, edge gate, JSON output | No hard-coded thresholds, edge cases flagged |
| **3. Refactor** | Package layout (section 5), type hints, docstrings | `pytest` green |
| **4. Evaluation** | Labelled set, threshold fitting, stress tests | Report of precision and recall |
| **5. Packaging** | README, requirements, sample outputs, demo notebook | Fresh clone runs in under 5 minutes |

### 8.2 Refactor targets

- Move magic numbers (`SCALE`, `MIN_AREA_FULLRES`, `HILITE_T`, `TEXTURE_T`, `COVER_T`, `EDGE_T`) into `config.yaml`, loadable per object type.
- Introduce a `PartResult` dataclass (`id`, `name`, `kind`, `status`, `scores`, `reason`) so the renderer and reporter share one schema.
- Make the decision engine pluggable: `EvidenceScorer` interface with `ClassicalScorer` now and `LearnedScorer` later (section 9).
- Add a `reason` string to every verdict (for example "highlight 15 < 22") for explainability.

### 8.3 Non-functional requirements

| Concern | Target | Current |
|---|---|---|
| Runtime per image | under 10 s on CPU | a few seconds at 0.5x |
| Dependencies | OpenCV, NumPy, Matplotlib only | met |
| Determinism | same input gives same output | met (no randomness) |
| Explainability | every verdict has numbers | met (scores in JSON and figure) |
| Failure behaviour | uncertain and hidden parts never reported as absent | met |

### 8.4 Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Camera pose differs from CAD view | Medium | High | Registration stage (section 10.2); detect misalignment by silhouette IoU and refuse to judge below a threshold |
| Fixed thresholds fail under new lighting | Medium | Medium | Scores are already panel-relative; add per-image z-score and the fitting protocol in 6.4 |
| Dark or painted-over hardware (low highlight) | Medium | Medium | Add edge-structure signal; learned scorer |
| Occluded part by hand or tool | Low | Medium | Add `OCCLUDED` status via unexpected foreground in region |
| Mask 1-3 px off | Medium | Low | Erode masks before scoring, already done for thin parts |
| Overfitting to 5 images | High | Medium | Say so explicitly; run the protocol in 6.4 |

---

## 9. Upgrade path for the presence detector

1. **Self-supervised features (DINOv2).** Render CAD at the same pose, compare patch embeddings under each mask. Handles dark or unusual hardware. Needs model weights and optionally a GPU.
2. **Promptable segmentation (SAM / SAM2).** Prompt with each part's mask centroid and box, compare the resulting segment's shape and area with the CAD mask. Gives shape evidence in addition to appearance.
3. **Fine-tuned small detector.** Train on synthetic data (section 10.6). Best long-term accuracy, highest cost.
4. **Reference-image differencing.** When a known-good real photo exists (as `BG_00` here), diff each test photo against it. Excellent for fixtures with a fixed camera. Falls back to CAD-only when no reference exists.

---

## 10. Problem Statement 2: architecture for position and dimension verification

**Question.** Beyond presence, are present parts at the *correct location* and of the *correct dimensions* compared with CAD?

### 10.1 Architecture overview

```mermaid
flowchart TB
    subgraph IN[Inputs]
      I1[Real image]
      I2[CAD model + part tree]
      I3[Camera intrinsics or scale reference]
    end
    subgraph REG[1. Registration]
      R1[Object detection / coarse pose]
      R2[6-DoF pose refinement<br/>PnP + silhouette / edge alignment]
      R3[Render CAD at pose<br/>ID mask + depth + normals]
    end
    subgraph SEG[2. Part segmentation]
      S1[Region proposals from rendered masks]
      S2[SAM-style refinement per part]
      S3[Real instance masks]
    end
    subgraph CHK[3. Geometric checks]
      C1[Presence]
      C2[Placement: IoU, centroid offset, orientation]
      C3[Dimension: size in mm vs CAD]
    end
    subgraph OUT[4. Decision and report]
      D1[Per-part status + confidence]
      D2[Annotated overlay]
      D3[JSON / PDF report + review queue]
    end
    I1 --> R1 --> R2 --> R3
    I2 --> R3
    I3 --> R2
    R3 --> S1 --> S2 --> S3
    I1 --> S2
    S3 --> C1 & C2 & C3
    R3 --> C2 & C3
    C1 & C2 & C3 --> D1 --> D2 & D3
```

### 10.2 Component design

**1. Registration (pose).** Needed whenever the camera is not fixed to the CAD view.
- Coarse pose: template matching over rendered CAD views, or a learned pose network.
- Refinement: minimise silhouette and edge reprojection error (PnP on matched keypoints, then render-and-compare).
- Output: 6-DoF pose and a quality metric (silhouette IoU). Low quality means the check is aborted with `REGISTRATION_FAILED`, never guessed.

**2. Render CAD at the estimated pose.** Per-part ID mask, depth map and part-level 3D bounding boxes. This is exactly the role the provided mask plays today, generalised to any pose.

**3. Real part segmentation.** Use the rendered per-part mask as a prompt for SAM (box plus point prompt) or for a fine-tuned instance-segmentation model, giving a real-image mask for each part.

**4. Placement check (location).** For each present part:

| Metric | Formula | Fails when |
|---|---|---|
| Mask IoU | IoU(real mask, rendered mask) | below tolerance (for example 0.6) |
| Centroid offset | distance between centroids, in px or mm | above tolerance |
| Orientation | angle of principal axis difference (hex head rotation) | above tolerance |
| Depth consistency | with depth sensor or stereo: z difference | above tolerance |

Place tolerances per part class in a config (a washer tolerates less offset than a large panel).

**5. Dimension check.**
- Establish scale. In decreasing order of accuracy: calibrated camera with known depth, reference marker (ArUco or checkerboard) in the scene, or a known CAD dimension used as a ruler (for example the box width).
- Measure real extents of each part mask (min-area rectangle, or fitted ellipse for washers and heads) and convert to mm.
- Compare with CAD dimensions. Fail when relative error exceeds tolerance (for example 5%).
- Perspective correction: measure on the rectified plane for flat faces, or compare against the rendered mask size (render-and-compare) instead of absolute millimetres. The second is robust without calibration.

**6. Decision and reporting.** Each part gets exactly one of: `PRESENT_OK`, `ABSENT`, `MISPLACED`, `WRONG_SIZE`, `OCCLUDED`, `UNCERTAIN`, with a confidence, plus an annotated overlay and a JSON or PDF report. Low-confidence parts go to a human review queue, and reviewer decisions are stored as new labelled training data.

### 10.3 Data model

```json
{
  "image": "BG_00_TestImage.png",
  "pose": {"R": [...], "t": [...], "silhouette_iou": 0.94},
  "scale_mm_per_px": 0.21,
  "parts": [
    {
      "id": 24, "name": "hex nut style 1 ... 1.021",
      "status": "MISPLACED",
      "confidence": 0.82,
      "checks": {
        "presence":  {"score": 53.0, "pass": true},
        "placement": {"iou": 0.41, "centroid_offset_mm": 6.3, "orientation_deg": 12.0, "pass": false},
        "dimension": {"width_mm": 17.1, "cad_mm": 17.0, "rel_err": 0.006, "pass": true}
      }
    }
  ]
}
```

### 10.4 Deployment view

- **Edge or line-side:** fixed camera plus the classical pipeline from Problem 1 (fast, no GPU).
- **Service:** containerised REST API (`POST /verify` with image plus CAD asset ID returns JSON plus overlay). Registration and segmentation run on a GPU worker, with a queue for batch jobs.
- **Storage:** CAD assets and rendered masks cached per part number and pose. Results and reviewer labels in a database.
- **Monitoring:** track score distributions per camera station to detect drift (dirty lens, lighting change).

### 10.5 Failure handling

| Failure | Response |
|---|---|
| Registration quality low | Abort, report `REGISTRATION_FAILED` |
| No scale reference | Run presence and placement only, skip millimetre dimension check, report `DIMENSION_SKIPPED` |
| Part occluded | `OCCLUDED`, do not fail the part |
| Part hidden in the view | `NOT_VISIBLE`, recommend a second camera angle |

### 10.6 Synthetic data loop

Render the CAD with randomised pose, lighting, materials, backgrounds and **randomly removed or displaced parts**. This gives free pixel-perfect labels for presence, placement and dimension. Fine-tune the segmentation and detection models on this, then calibrate on a small set of real images (domain gap handled by real photos plus augmentation).

### 10.7 Multi-view

For parts hidden in one view (about half the parts in the provided data), capture 2-4 fixed viewpoints and aggregate per-part verdicts: present in any view means present, absent only if visible and absent in every view that sees it. Each part gets its best view.

---

## 11. Deliverables checklist

**For the assignment submission**

- [x] Working code for Problem 1: `part_presence.py`
- [x] Screenshots: `results/case1_TestImage1.png`, `case1_TestImage2.png`, `case1_TestImage3.png`, `case1_BG_00.png`, `case2_BG_00.png`
- [x] JSON per image with scores and statuses
- [x] Problem 2 architecture (section 10)
- [ ] Short README with run instructions (copy section 7)
- [ ] Upload screenshots to the link provided in the assignment

**Recommended screenshots to lead with:** `case1_TestImage3.png` (partial removal, the hardest case) and `case2_BG_00.png` (second object).

---

## 12. What to say when presenting this

1. **Start with the insight:** the CAD mask is already registered to the photo, so each part gives a precise region to test.
2. **Explain the four statuses,** especially why hidden parts are not reported as absent.
3. **Show TestImage3:** the bolt head is flagged absent while the washer under it stays present. This demonstrates per-part reasoning.
4. **Be upfront about limits:** thresholds are calibrated on 5 images, the camera pose must match the CAD view, and the evaluation protocol in 6.4 is how it would be made rigorous.
5. **Close with Problem 2:** registration, then render-and-compare, then placement and dimension checks, with a synthetic-data loop.

---

## 13. Glossary

| Term | Meaning |
|---|---|
| CAD render | Image of the digital model |
| Stencil value | Integer ID in the mask identifying one part |
| Panel | The painted box surface used as the reference for brightness |
| Highlight | p90 lightness of a part minus panel lightness |
| Silhouette hull | Convex hull of the real object, used as a coverage test |
| Registration | Aligning the real image or pose to the CAD view |
| Render-and-compare | Render CAD at the estimated pose, compare with the real image |
