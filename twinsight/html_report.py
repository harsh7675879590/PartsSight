"""Self-contained offline HTML5/SVG inspection workbench and multi-case viewer."""

import base64
import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from twinsight.config import TwinSightConfig
from twinsight.evidence import PartEvidence
from twinsight.io import atomic_write_text
from twinsight.models import SampleData, VerificationReport


@dataclass
class CaseBundle:
    """Serializable payload for one inspected image in the interactive viewer."""

    key: str
    label: str
    width: int
    height: int
    cad_b64: str
    real_b64: str
    report: dict[str, Any]
    thresholds: dict[str, float | int]
    polygons: dict[int, list[list[list[int]]]]


def _encode_jpeg_b64(bgr: np.ndarray, max_width: int = 1008, quality: int = 86) -> tuple[str, int, int]:
    """Resize BGR image to preview resolution and return (base64_data_uri, w, h)."""
    h, w = bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        nw, nh = max_width, max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        resized = bgr
        nw, nh = w, h

    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed to encode JPEG preview for HTML report")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", nw, nh


def _extract_svg_polygons(mask_bool: np.ndarray, dst_w: int, dst_h: int) -> list[list[list[int]]]:
    """Convert a boolean part mask into simplified SVG polygon point lists in dst coords."""
    if not mask_bool.any():
        return []
    mh, mw = mask_bool.shape[:2]
    sx = dst_w / float(mw)
    sy = dst_h / float(mh)
    contours, _ = cv2.findContours(
        mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polys: list[list[list[int]]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 8:
            continue
        eps = max(1.2, 0.008 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue
        pts = [[int(round(pt[0][0] * sx)), int(round(pt[0][1] * sy))] for pt in approx]
        polys.append(pts)
    return polys


def build_case_bundle(
    sample: SampleData,
    report: VerificationReport,
    evidences: list[PartEvidence],
    config: TwinSightConfig,
    label: str | None = None,
    key: str | None = None,
) -> CaseBundle:
    """Package images, scores, thresholds, and SVG part polygons for HTML rendering."""
    cad_uri, w, h = _encode_jpeg_b64(sample.cad_bgr)
    real_uri, _, _ = _encode_jpeg_b64(sample.real_bgr)

    polygons: dict[int, list[list[list[int]]]] = {}
    for res, ev in zip(report.parts, evidences):
        if res.status == "NOT_VISIBLE":
            continue
        polys = _extract_svg_polygons(ev.clean_mask_scaled, w, h)
        if polys:
            polygons[res.id] = polys

    case_key = key or f"{Path(sample.sample_dir).name}_{sample.real_filename}"
    case_label = label or f"{Path(sample.sample_dir).name} / {sample.real_filename}"
    thresholds = {
        "min_area_fullres": config.min_area_fullres,
        "highlight_threshold": config.highlight_threshold,
        "texture_threshold": config.texture_threshold,
        "coverage_threshold": config.coverage_threshold,
        "edge_threshold": config.edge_threshold,
    }
    return CaseBundle(
        key=case_key,
        label=case_label,
        width=w,
        height=h,
        cad_b64=cad_uri,
        real_b64=real_uri,
        report=report.to_dict(),
        thresholds=thresholds,
        polygons=polygons,
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #111214;
    --panel: #17191c;
    --panel-alt: #1d2024;
    --hover: #24282e;
    --border: #2a2d34;
    --border-strong: #3b404a;
    --text: #eceef2;
    --text-dim: #9aa0aa;
    --text-muted: #6c727d;
    --present: #22c55e;
    --absent: #ef4444;
    --uncertain: #f59e0b;
    --hidden: #71717a;
    --active-bg: #f4f5f7;
    --active-fg: #111214;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    font-size: 13px;
    line-height: 1.4;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  @media (max-width: 1080px) {
    body { height: auto; overflow: auto; }
  }

  /* Top header bar */
  .topbar {
    min-height: 48px;
    padding: 6px 14px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-shrink: 0;
  }
  .title-block {
    display: flex;
    align-items: baseline;
    gap: 10px;
    min-width: 0;
  }
  .title-block h1 {
    margin: 0;
    font-size: 13.5px;
    font-weight: 600;
    letter-spacing: -0.01em;
    white-space: nowrap;
  }
  .meta-line {
    font-size: 12px;
    color: var(--text-dim);
    font-family: var(--mono);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .header-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .case-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .case-tab {
    background: transparent;
    color: var(--text-dim);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .case-tab:hover { background: var(--hover); color: var(--text); }
  .case-tab.active {
    background: var(--active-bg);
    color: var(--active-fg);
    border-color: var(--active-bg);
    font-weight: 600;
  }
  .tab-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .tab-count {
    font-family: var(--mono);
    font-size: 11px;
    opacity: 0.85;
  }
  .export-btn {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }
  .export-btn:hover { background: var(--hover); border-color: var(--border-strong); }

  /* Main 2-pane workbench */
  .workbench {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 430px;
  }
  @media (max-width: 1080px) {
    .workbench { grid-template-columns: 1fr; }
  }

  /* Left: Image viewport pane */
  .viewport-pane {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    border-right: 1px solid var(--border);
    background: var(--bg);
  }
  @media (max-width: 1080px) {
    .viewport-pane { border-right: none; border-bottom: 1px solid var(--border); }
  }
  .toolbar {
    padding: 7px 12px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-shrink: 0;
  }
  .seg-group {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px;
    gap: 2px;
  }
  .btn {
    background: transparent;
    color: var(--text-dim);
    border: none;
    border-radius: 4px;
    padding: 4px 9px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }
  .btn:hover { color: var(--text); background: var(--hover); }
  .btn.active { background: var(--active-bg); color: var(--active-fg); font-weight: 600; }

  .zoom-controls {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 4px;
    font-family: var(--mono);
    font-size: 11.5px;
  }
  .zoom-val { min-width: 42px; text-align: center; color: var(--text-dim); }

  .toggles {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .toggle-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: var(--text-dim);
    cursor: pointer;
    user-select: none;
  }
  .toggle-chip:hover { color: var(--text); }
  .toggle-chip input { margin: 0; cursor: pointer; accent-color: var(--active-bg); }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

  .viewport-grid {
    flex: 1;
    min-height: 0;
    padding: 10px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .viewport-grid.single { grid-template-columns: 1fr; }
  .stage-card {
    display: flex;
    flex-direction: column;
    min-height: 300px;
    background: #0b0c0e;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
  }
  .stage-head {
    padding: 5px 10px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    font-size: 11.5px;
    font-weight: 500;
    color: var(--text-dim);
    display: flex;
    justify-content: space-between;
    flex-shrink: 0;
  }
  .stage-wrap {
    position: relative;
    flex: 1;
    min-height: 0;
    overflow: hidden;
    background: #08090b;
    display: flex;
    align-items: center;
    justify-content: center;
    touch-action: none;
  }
  .stage-wrap.pan-ready { cursor: grab; }
  .stage-wrap.panning { cursor: grabbing; }
  .stage-inner {
    position: relative;
    width: 100%;
    height: 100%;
    transform-origin: center center;
  }
  .stage-inner img, .stage-inner svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    object-fit: contain;
    user-select: none;
    -webkit-user-drag: none;
  }
  .stage-inner svg { z-index: 5; }
  .split-overlay {
    position: absolute;
    inset: 0;
    z-index: 2;
    overflow: hidden;
    pointer-events: none;
  }
  .split-divider {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #ffffff;
    z-index: 8;
    cursor: ew-resize;
  }
  .split-knob {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 22px;
    height: 34px;
    border-radius: 4px;
    background: var(--panel);
    border: 1px solid #ffffff;
    color: var(--text);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 10px;
    font-family: var(--mono);
  }

  .split-slider-bar {
    padding: 6px 12px;
    border-top: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 11.5px;
    color: var(--text-dim);
    flex-shrink: 0;
  }
  .split-slider-bar input[type="range"] { flex: 1; accent-color: var(--active-bg); cursor: ew-resize; }

  .statusbar {
    padding: 5px 12px;
    border-top: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    font-size: 11.5px;
    color: var(--text-muted);
    font-family: var(--mono);
    flex-shrink: 0;
  }

  svg polygon.part-poly {
    cursor: pointer;
    transition: fill-opacity 0.12s ease, opacity 0.12s ease;
  }
  svg polygon.dimmed { opacity: 0.15; }
  svg polygon.selected {
    stroke-width: 3.5 !important;
    fill-opacity: 0.42 !important;
  }
  .badge-rect { fill: rgba(17, 18, 20, 0.88); stroke-width: 1.5; }
  .badge-text {
    fill: #f4f5f7;
    font-size: 12px;
    font-weight: 600;
    font-family: var(--mono);
    pointer-events: none;
  }

  /* Right: Inspection sidebar */
  .sidebar {
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: var(--panel);
  }
  .inspector {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .inspector-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .inspector-title {
    font-size: 13px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .inspector-sub {
    font-size: 11.5px;
    color: var(--text-dim);
    margin: 4px 0 10px;
  }
  .spec-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    background: var(--bg);
  }
  .spec-cell {
    padding: 7px 9px;
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }
  .spec-cell:nth-child(2n) { border-right: none; }
  .spec-cell:nth-last-child(-n+2) { border-bottom: none; }
  .spec-label {
    font-size: 10.5px;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .spec-val-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-top: 2px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }
  .spec-val { font-size: 13px; font-weight: 600; }
  .spec-ref { font-size: 11px; color: var(--text-muted); }

  .table-controls {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex-shrink: 0;
  }
  .filter-pills { display: flex; flex-wrap: wrap; gap: 4px; }
  .filter-pill {
    background: var(--bg);
    color: var(--text-dim);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-variant-numeric: tabular-nums;
  }
  .filter-pill:hover { color: var(--text); background: var(--hover); }
  .filter-pill.active {
    background: var(--active-bg);
    color: var(--active-fg);
    border-color: var(--active-bg);
    font-weight: 600;
  }
  .search-input {
    width: 100%;
    padding: 6px 9px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 12px;
    outline: none;
  }
  .search-input:focus { border-color: var(--border-strong); }

  .table-scroll { flex: 1; min-height: 220px; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th {
    position: sticky;
    top: 0;
    z-index: 2;
    background: var(--panel-alt);
    color: var(--text-muted);
    text-align: left;
    font-weight: 600;
    padding: 6px 10px;
    border-bottom: 1px solid var(--border);
    font-size: 11px;
  }
  td {
    padding: 6px 10px;
    border-bottom: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
  }
  tr.part-row { cursor: pointer; }
  tr.part-row:hover { background: var(--hover); }
  tr.part-row.selected { background: #262b33; }
  .status-tag {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    font-weight: 600;
    font-family: var(--mono);
  }
  .st-PRESENT { color: #4ade80; }
  .st-ABSENT { color: #f87171; }
  .st-UNCERTAIN { color: #fbbf24; }
  .st-NOT_VISIBLE { color: var(--text-muted); }
  .mono { font-family: var(--mono); }
  .clear-btn {
    background: transparent;
    color: var(--text-dim);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 11px;
    cursor: pointer;
  }
  .clear-btn:hover { color: var(--text); background: var(--hover); }
  .empty-state {
    padding: 24px 12px;
    text-align: center;
    color: var(--text-muted);
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="title-block">
      <h1>TwinSight Inspection Viewer</h1>
      <span class="meta-line" id="metaSubtitle">CAD-to-Real Part Verification</span>
    </div>
    <div class="header-right">
      <div class="case-tabs" id="caseTabs"></div>
      <button class="export-btn" id="exportJsonBtn" type="button">Export JSON</button>
    </div>
  </header>

  <main class="workbench">
    <section class="viewport-pane">
      <div class="toolbar">
        <div class="seg-group" id="viewModeGroup" role="group" aria-label="View mode">
          <button class="btn active" data-mode="side" type="button">Side-by-Side</button>
          <button class="btn" data-mode="cad" type="button">CAD</button>
          <button class="btn" data-mode="real" type="button">Real</button>
          <button class="btn" data-mode="split" type="button">Split</button>
        </div>

        <div class="zoom-controls" aria-label="Zoom controls">
          <button class="btn" id="zoomOutBtn" type="button" title="Zoom out (-)">-</button>
          <span class="zoom-val" id="zoomVal">100%</span>
          <button class="btn" id="zoomInBtn" type="button" title="Zoom in (+)">+</button>
          <button class="btn" id="zoomResetBtn" type="button" title="Reset view (0)">Fit</button>
        </div>

        <div class="toggles">
          <label class="toggle-chip"><input type="checkbox" id="togPresent" checked /><span class="dot" style="background:var(--present)"></span>Present</label>
          <label class="toggle-chip"><input type="checkbox" id="togAbsent" checked /><span class="dot" style="background:var(--absent)"></span>Absent</label>
          <label class="toggle-chip"><input type="checkbox" id="togUncertain" checked /><span class="dot" style="background:var(--uncertain)"></span>Uncertain</label>
          <label class="toggle-chip"><input type="checkbox" id="togStructural" /><span class="dot" style="background:var(--text-dim)"></span>Structural</label>
          <label class="toggle-chip"><input type="checkbox" id="togBadges" checked />IDs</label>
        </div>
      </div>

      <div class="viewport-grid" id="viewportGrid"></div>

      <div class="split-slider-bar" id="splitSliderBar" style="display:none;">
        <span>CAD</span>
        <input type="range" id="splitRange" min="0" max="100" value="50" aria-label="Split CAD/Real divider" />
        <span>Real (<span id="splitPct">50</span>%)</span>
      </div>

      <footer class="statusbar">
        <span id="alignStatus">Alignment: --</span>
        <span>Keys: 1-4 View · +/-/0 Zoom · ↑↓ Parts · Esc Clear</span>
      </footer>
    </section>

    <aside class="sidebar">
      <div class="inspector" id="inspector">
        <div class="inspector-head">
          <div class="inspector-title" id="inspTitle"></div>
          <div style="display:flex;gap:6px;align-items:center;">
            <span class="status-tag" id="inspStatus"></span>
            <button class="clear-btn" id="clearSelBtn" type="button" style="display:none;">Clear</button>
          </div>
        </div>
        <div class="inspector-sub" id="inspSub"></div>
        <div class="spec-grid" id="inspGauges"></div>
      </div>

      <div class="table-controls">
        <div class="filter-pills" id="filterPills"></div>
        <input class="search-input" id="searchInput" type="search" placeholder="Filter by part name or ID (e.g. #25, washer, Bolts_M8)..." />
      </div>

      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Part</th>
              <th>Status</th>
              <th>Hilite</th>
              <th>Tex</th>
              <th>Cov</th>
            </tr>
          </thead>
          <tbody id="partsBody"></tbody>
        </table>
      </div>
    </aside>
  </main>

<script>
const CASES = __CASES_JSON__;

const STATUS_COLORS = {
  PRESENT: "#22c55e",
  ABSENT: "#ef4444",
  UNCERTAIN: "#f59e0b",
  NOT_VISIBLE: "#71717a",
};

const state = {
  caseIdx: 0,
  viewMode: "side",
  splitPct: 50,
  zoom: 1.0,
  panX: 0,
  panY: 0,
  statusFilter: "ALL",
  search: "",
  selectedId: null,
  hoveredId: null,
  layers: {
    PRESENT: true,
    ABSENT: true,
    UNCERTAIN: true,
    structural: false,
    badges: true,
  },
};

function esc(v) {
  return String(v)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function boxesOverlap(a, b, pad = 4) {
  return !(a[2] + pad <= b[0] || b[2] + pad <= a[0] || a[3] + pad <= b[1] || b[3] + pad <= a[1]);
}

function activeCase() { return CASES[state.caseIdx]; }

function shouldShowPart(part) {
  if (part.status === "NOT_VISIBLE") return false;
  if (part.kind === "structural" && !state.layers.structural && state.selectedId !== part.id && state.hoveredId !== part.id) return false;
  if (part.status === "PRESENT" && !state.layers.PRESENT && state.selectedId !== part.id) return false;
  if (part.status === "ABSENT" && !state.layers.ABSENT && state.selectedId !== part.id) return false;
  if (part.status === "UNCERTAIN" && !state.layers.UNCERTAIN && state.selectedId !== part.id) return false;
  return true;
}

function applyZoomPan() {
  document.getElementById("zoomVal").textContent = `${Math.round(state.zoom * 100)}%`;
  document.querySelectorAll(".stage-inner").forEach((el) => {
    el.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
  });
  document.querySelectorAll(".stage-wrap").forEach((w) => {
    w.classList.toggle("pan-ready", state.zoom > 1.01);
  });
}

function setZoom(nextZoom) {
  state.zoom = Math.max(1.0, Math.min(5.0, nextZoom));
  if (state.zoom <= 1.01) {
    state.zoom = 1.0;
    state.panX = 0;
    state.panY = 0;
  }
  applyZoomPan();
}

function buildOverlaySvg(c) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${c.width} ${c.height}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");

  const focusId = state.hoveredId ?? state.selectedId;
  const pendingBadges = [];
  for (const part of c.report.parts) {
    const polys = c.polygons[String(part.id)];
    if (!polys || !shouldShowPart(part)) continue;

    const color = STATUS_COLORS[part.status] || "#71717a";
    const isSelected = focusId === part.id;
    const isDimmed = focusId !== null && !isSelected;

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const pts of polys) {
      const poly = document.createElementNS(ns, "polygon");
      poly.setAttribute("points", pts.map(p => `${p[0]},${p[1]}`).join(" "));
      poly.setAttribute("fill", color);
      poly.setAttribute("fill-opacity", part.kind === "structural" ? "0.08" : "0.24");
      poly.setAttribute("stroke", color);
      poly.setAttribute("stroke-width", isSelected ? "3.5" : "2");
      poly.classList.add("part-poly");
      if (isSelected) poly.classList.add("selected");
      if (isDimmed) poly.classList.add("dimmed");
      poly.dataset.partId = String(part.id);

      poly.addEventListener("mouseenter", () => { state.hoveredId = part.id; updateOverlayHighlight(); renderInspector(); });
      poly.addEventListener("mouseleave", () => { state.hoveredId = null; updateOverlayHighlight(); renderInspector(); });
      poly.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedId = (state.selectedId === part.id) ? null : part.id;
        renderAll();
      });
      svg.appendChild(poly);

      for (const [x, y] of pts) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }

    if (state.layers.badges && (part.kind !== "structural" || isSelected)) {
      pendingBadges.push({ part, color, isDimmed, minX, maxX, minY, maxY, area: (maxX - minX) * (maxY - minY) });
    }
  }

  const placedBoxes = [];
  pendingBadges.sort((a, b) => a.area - b.area);
  for (const item of pendingBadges) {
    const { part, color, isDimmed, minX, maxX, minY, maxY } = item;
    const txt = part.status === "UNCERTAIN" ? `?${part.id}` : `#${part.id}`;
    const bw = txt.length * 8 + 12;
    const bh = 20;
    const cx = Math.round((minX + maxX) / 2);
    const cy = Math.round((minY + maxY) / 2);
    const cands = [
      [cx - bw / 2, minY - bh - 5],
      [cx - bw / 2, maxY + 5],
      [maxX + 6, cy - bh / 2],
      [minX - bw - 6, cy - bh / 2],
      [maxX + 4, minY - bh - 3],
      [minX - bw - 4, minY - bh - 3],
      [maxX + 4, maxY + 4],
      [minX - bw - 4, maxY + 4],
    ];
    let chosen = null;
    for (const [rx, ry] of cands) {
      const bx = Math.max(4, Math.min(c.width - bw - 4, Math.round(rx)));
      const by = Math.max(4, Math.min(c.height - bh - 4, Math.round(ry)));
      const box = [bx, by, bx + bw, by + bh];
      if (!placedBoxes.some(p => boxesOverlap(box, p))) {
        chosen = box;
        break;
      }
    }
    if (!chosen) {
      const bx = Math.max(4, Math.min(c.width - bw - 4, Math.round(cands[0][0])));
      const by = Math.max(4, Math.min(c.height - bh - 4, Math.round(cands[0][1])));
      chosen = [bx, by, bx + bw, by + bh];
    }
    placedBoxes.push(chosen);

    const g = document.createElementNS(ns, "g");
    g.dataset.badgePartId = String(part.id);
    if (isDimmed) g.setAttribute("opacity", "0.20");
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", chosen[0]);
    rect.setAttribute("y", chosen[1]);
    rect.setAttribute("width", bw);
    rect.setAttribute("height", bh);
    rect.setAttribute("rx", "3");
    rect.setAttribute("stroke", color);
    rect.classList.add("badge-rect");

    const label = document.createElementNS(ns, "text");
    label.setAttribute("x", chosen[0] + 6);
    label.setAttribute("y", chosen[1] + 14);
    label.classList.add("badge-text");
    label.textContent = txt;

    g.appendChild(rect);
    g.appendChild(label);
    svg.appendChild(g);
  }
  return svg;
}

let activeDrag = null;

window.addEventListener("pointermove", (e) => {
  if (!activeDrag) return;
  if (activeDrag.kind === "pan") {
    const dx = e.clientX - activeDrag.sx;
    const dy = e.clientY - activeDrag.sy;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) activeDrag.moved = true;
    state.panX = activeDrag.ox + dx;
    state.panY = activeDrag.oy + dy;
    applyZoomPan();
  } else if (activeDrag.kind === "split") {
    const rect = activeDrag.inner.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, Math.round(((e.clientX - rect.left) / rect.width) * 100)));
    state.splitPct = pct;
    document.getElementById("splitRange").value = String(pct);
    document.getElementById("splitPct").textContent = String(pct);
    activeDrag.clip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    activeDrag.divider.style.left = `${pct}%`;
  }
});

window.addEventListener("pointerup", () => {
  if (!activeDrag) return;
  if (activeDrag.kind === "pan") {
    activeDrag.wrap.classList.remove("panning");
    if (activeDrag.moved) activeDrag.wrap.dataset.justPanned = "1";
  }
  activeDrag = null;
});

function attachPanHandlers(wrap) {
  wrap.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.2 : 0.84;
    setZoom(state.zoom * factor);
  }, { passive: false });

  wrap.addEventListener("pointerdown", (e) => {
    if (state.zoom <= 1.01) return;
    if (e.target && e.target.closest(".split-divider")) return;
    wrap.classList.add("panning");
    activeDrag = {
      kind: "pan",
      wrap,
      sx: e.clientX,
      sy: e.clientY,
      ox: state.panX,
      oy: state.panY,
      moved: false,
    };
  });

  wrap.addEventListener("click", () => {
    if (wrap.dataset.justPanned === "1") {
      delete wrap.dataset.justPanned;
      return;
    }
    if (state.selectedId !== null) {
      state.selectedId = null;
      renderAll();
    }
  });
}

function renderCaseTabs() {
  const el = document.getElementById("caseTabs");
  el.innerHTML = "";
  CASES.forEach((c, idx) => {
    const abs = c.report.summary.ABSENT || 0;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "case-tab" + (idx === state.caseIdx ? " active" : "");
    const dotCol = abs > 0 ? "var(--absent)" : "var(--present)";
    const countTxt = abs > 0 ? `${abs} abs` : "pass";
    btn.innerHTML = `<span class="tab-dot" style="background:${dotCol}"></span><span>${esc(c.label)}</span><span class="tab-count">${esc(countTxt)}</span>`;
    btn.addEventListener("click", () => {
      state.caseIdx = idx;
      state.selectedId = null;
      state.hoveredId = null;
      setZoom(1.0);
      renderAll();
    });
    el.appendChild(btn);
  });
}

function renderViewports() {
  const c = activeCase();
  const grid = document.getElementById("viewportGrid");
  const sliderBar = document.getElementById("splitSliderBar");
  grid.innerHTML = "";
  sliderBar.style.display = state.viewMode === "split" ? "flex" : "none";

  const makeStage = (title, imgSrc, extraRight = "") => {
    const card = document.createElement("div");
    card.className = "stage-card";
    card.innerHTML = `<div class="stage-head"><span>${esc(title)}</span><span class="mono">${esc(extraRight)}</span></div>`;
    const wrap = document.createElement("div");
    wrap.className = "stage-wrap";
    const inner = document.createElement("div");
    inner.className = "stage-inner";
    const img = document.createElement("img");
    img.src = imgSrc;
    img.alt = title;
    inner.appendChild(img);
    inner.appendChild(buildOverlaySvg(c));
    wrap.appendChild(inner);
    attachPanHandlers(wrap);
    card.appendChild(wrap);
    return card;
  };

  if (state.viewMode === "side") {
    grid.className = "viewport-grid";
    grid.appendChild(makeStage("CAD Reference", c.cad_b64, `${c.width}x${c.height}`));
    grid.appendChild(makeStage("Real Photograph", c.real_b64, `L* ${c.report.panel_lightness}`));
  } else if (state.viewMode === "cad") {
    grid.className = "viewport-grid single";
    grid.appendChild(makeStage("CAD Reference", c.cad_b64, `${c.width}x${c.height}`));
  } else if (state.viewMode === "real") {
    grid.className = "viewport-grid single";
    grid.appendChild(makeStage("Real Photograph", c.real_b64, `L* ${c.report.panel_lightness}`));
  } else {
    grid.className = "viewport-grid single";
    const card = document.createElement("div");
    card.className = "stage-card";
    card.innerHTML = `<div class="stage-head"><span>Split Registration Compare (CAD / Real)</span><span class="mono">Drag divider</span></div>`;
    const wrap = document.createElement("div");
    wrap.className = "stage-wrap";
    const inner = document.createElement("div");
    inner.className = "stage-inner";

    const realImg = document.createElement("img");
    realImg.src = c.real_b64;
    realImg.alt = "Real";
    inner.appendChild(realImg);

    const clip = document.createElement("div");
    clip.className = "split-overlay";
    clip.style.clipPath = `inset(0 ${100 - state.splitPct}% 0 0)`;
    const cadImg = document.createElement("img");
    cadImg.src = c.cad_b64;
    cadImg.alt = "CAD";
    clip.appendChild(cadImg);
    inner.appendChild(clip);

    const divider = document.createElement("div");
    divider.className = "split-divider";
    divider.style.left = `${state.splitPct}%`;
    divider.innerHTML = `<div class="split-knob">||</div>`;
    inner.appendChild(divider);

    divider.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      activeDrag = { kind: "split", inner, clip, divider };
    });

    inner.appendChild(buildOverlaySvg(c));
    wrap.appendChild(inner);
    attachPanHandlers(wrap);
    card.appendChild(wrap);
    grid.appendChild(card);
  }
  applyZoomPan();
}

function renderInspector() {
  const c = activeCase();
  const focusId = state.hoveredId ?? state.selectedId;
  let part = c.report.parts.find(p => p.id === focusId);
  if (!part) {
    part = c.report.parts.find(p => p.status === "ABSENT") || c.report.parts.find(p => p.status === "PRESENT") || c.report.parts[0];
  }
  if (!part) {
    document.getElementById("inspTitle").textContent = "No parts in manifest";
    document.getElementById("inspGauges").innerHTML = "";
    return;
  }
  const sc = part.scores || {};
  const th = c.thresholds;

  const cell = (label, val, thresh, unit = "", digits = 1) => {
    const valid = val !== null && val !== undefined && Number.isFinite(Number(val));
    const numVal = valid ? Number(val) : 0;
    const ok = valid && numVal >= thresh;
    const col = !valid ? "var(--uncertain)" : (ok ? "var(--present)" : "var(--absent)");
    const fmt = (n) => Number(n).toFixed(digits);
    const valStr = valid ? `${fmt(numVal)}${unit}` : "N/A";
    const delta = valid ? `${numVal - thresh >= 0 ? "+" : ""}${fmt(numVal - thresh)}` : "";
    return `
      <div class="spec-cell">
        <div class="spec-label">${esc(label)}</div>
        <div class="spec-val-row">
          <span class="spec-val" style="color:${col}">${esc(valStr)}</span>
          <span class="spec-ref">&ge; ${esc(fmt(thresh))}${esc(unit)} (${esc(delta)})</span>
        </div>
      </div>
    `;
  };

  document.getElementById("inspTitle").textContent = `#${part.id} ${part.name}`;
  const badge = document.getElementById("inspStatus");
  badge.className = `status-tag st-${part.status}`;
  badge.innerHTML = `<span class="dot" style="background:${STATUS_COLORS[part.status] || "#71717a"}"></span>${esc(part.status)}`;
  document.getElementById("clearSelBtn").style.display = state.selectedId !== null ? "inline-block" : "none";
  document.getElementById("inspSub").innerHTML = `${esc(part.kind)} &middot; <span class="mono">${esc(part.reason)}</span>`;
  document.getElementById("inspGauges").innerHTML = `
    ${cell("Highlight", sc.highlight, th.highlight_threshold, "", 1)}
    ${cell("Texture", sc.texture, th.texture_threshold, "", 1)}
    ${cell("Coverage", sc.coverage, th.edge_threshold, "", 2)}
    ${cell("Area", sc.area_fullres, th.min_area_fullres, "px", 0)}
  `;
}

document.getElementById("clearSelBtn").addEventListener("click", () => {
  state.selectedId = null;
  renderAll();
});

function renderFilterPills() {
  const s = activeCase().report.summary;
  const total = activeCase().report.parts.length;
  const pills = [
    ["ALL", `All (${total})`],
    ["ABSENT", `Absent (${s.ABSENT || 0})`],
    ["UNCERTAIN", `Uncertain (${s.UNCERTAIN || 0})`],
    ["PRESENT", `Present (${s.PRESENT || 0})`],
    ["NOT_VISIBLE", `Hidden (${s.NOT_VISIBLE || 0})`],
  ];
  const el = document.getElementById("filterPills");
  el.innerHTML = "";
  for (const [key, label] of pills) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "filter-pill" + (state.statusFilter === key ? " active" : "");
    b.textContent = label;
    b.addEventListener("click", () => { state.statusFilter = key; renderTable(); renderFilterPills(); });
    el.appendChild(b);
  }
}

function getFilteredRows() {
  const c = activeCase();
  const q = state.search.trim().toLowerCase();
  const order = { ABSENT: 0, UNCERTAIN: 1, PRESENT: 2, NOT_VISIBLE: 3 };
  return c.report.parts
    .filter(p => state.statusFilter === "ALL" || p.status === state.statusFilter)
    .filter(p => !q || p.name.toLowerCase().includes(q) || (`#${p.id}`).includes(q) || String(p.id) === q)
    .slice()
    .sort((a, b) => (order[a.status] - order[b.status]) || (a.id - b.id));
}

function renderTable() {
  const tbody = document.getElementById("partsBody");
  const rows = getFilteredRows();

  tbody.innerHTML = "";
  if (rows.length === 0) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="6" class="empty-state">No parts match current filters. <button class="clear-btn" id="resetFilterBtn" type="button">Reset</button></td>`;
    tbody.appendChild(tr);
    document.getElementById("resetFilterBtn").addEventListener("click", () => {
      state.statusFilter = "ALL";
      state.search = "";
      document.getElementById("searchInput").value = "";
      renderFilterPills();
      renderTable();
    });
    return;
  }

  for (const p of rows) {
    const tr = document.createElement("tr");
    tr.className = "part-row" + (state.selectedId === p.id ? " selected" : "");
    tr.dataset.partId = String(p.id);
    const sc = p.scores || {};
    const fmtCell = (v, d) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "N/A" : Number(v).toFixed(d);
    tr.innerHTML = `
      <td class="mono">#${p.id}</td>
      <td>${esc(p.name)}</td>
      <td><span class="status-tag st-${esc(p.status)}"><span class="dot" style="background:${STATUS_COLORS[p.status] || "#71717a"}"></span>${esc(p.status)}</span></td>
      <td class="mono">${fmtCell(sc.highlight, 1)}</td>
      <td class="mono">${fmtCell(sc.texture, 1)}</td>
      <td class="mono">${fmtCell(sc.coverage, 2)}</td>
    `;
    tr.addEventListener("mouseenter", () => { state.hoveredId = p.id; updateOverlayHighlight(); renderInspector(); });
    tr.addEventListener("mouseleave", () => { state.hoveredId = null; updateOverlayHighlight(); renderInspector(); });
    tr.addEventListener("click", () => {
      state.selectedId = (state.selectedId === p.id) ? null : p.id;
      renderAll();
    });
    tbody.appendChild(tr);
  }
}

function updateOverlayHighlight() {
  const focusId = state.hoveredId ?? state.selectedId;
  document.querySelectorAll("svg polygon.part-poly").forEach((poly) => {
    const pid = Number(poly.dataset.partId);
    const isSelected = focusId === pid;
    const isDimmed = focusId !== null && !isSelected;
    poly.classList.toggle("selected", isSelected);
    poly.classList.toggle("dimmed", isDimmed);
    poly.setAttribute("stroke-width", isSelected ? "3.5" : "2");
  });
  document.querySelectorAll("svg g[data-badge-part-id]").forEach((g) => {
    const pid = Number(g.dataset.badgePartId);
    const isDimmed = focusId !== null && focusId !== pid;
    g.setAttribute("opacity", isDimmed ? "0.20" : "1");
  });
}

function renderOverlaysOnly() {
  const c = activeCase();
  document.querySelectorAll(".stage-wrap .stage-inner").forEach((inner) => {
    const oldSvg = inner.querySelector("svg");
    if (oldSvg) oldSvg.replaceWith(buildOverlaySvg(c));
  });
}

function renderAll() {
  if (!CASES.length) {
    document.getElementById("metaSubtitle").textContent = "No inspection cases loaded";
    return;
  }
  const c = activeCase();
  const dims = (c.report.metadata && c.report.metadata.image_dimensions) || { width: c.width, height: c.height };
  const al = c.report.alignment || {};
  document.getElementById("metaSubtitle").textContent = `${c.label} · ${dims.width}x${dims.height} · L* ${c.report.panel_lightness}`;
  document.getElementById("alignStatus").textContent =
    `Alignment: ${al.ok === false ? "LOW CONFIDENCE" : "OK"} (IoU ${Number(al.silhouette_iou ?? 1).toFixed(3)}, Edge ${Number(al.edge_alignment ?? 1).toFixed(3)})`;
  renderCaseTabs();
  renderViewports();
  renderInspector();
  renderFilterPills();
  renderTable();
}

document.querySelectorAll("#viewModeGroup .btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#viewModeGroup .btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.viewMode = btn.dataset.mode;
    renderViewports();
  });
});

document.getElementById("zoomInBtn").addEventListener("click", () => setZoom(state.zoom * 1.35));
document.getElementById("zoomOutBtn").addEventListener("click", () => setZoom(state.zoom / 1.35));
document.getElementById("zoomResetBtn").addEventListener("click", () => setZoom(1.0));

document.getElementById("splitRange").addEventListener("input", (e) => {
  state.splitPct = Number(e.target.value);
  document.getElementById("splitPct").textContent = String(state.splitPct);
  const clip = document.querySelector(".split-overlay");
  const div = document.querySelector(".split-divider");
  if (clip) clip.style.clipPath = `inset(0 ${100 - state.splitPct}% 0 0)`;
  if (div) div.style.left = `${state.splitPct}%`;
});

const toggleMap = [
  ["togPresent", "PRESENT"],
  ["togAbsent", "ABSENT"],
  ["togUncertain", "UNCERTAIN"],
  ["togStructural", "structural"],
  ["togBadges", "badges"],
];
for (const [id, key] of toggleMap) {
  document.getElementById(id).addEventListener("change", (e) => {
    state.layers[key] = Boolean(e.target.checked);
    renderOverlaysOnly();
  });
}

document.getElementById("searchInput").addEventListener("input", (e) => {
  state.search = e.target.value;
  renderTable();
});

document.getElementById("exportJsonBtn").addEventListener("click", () => {
  const c = activeCase();
  const blob = new Blob([JSON.stringify(c.report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${c.key}_report.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
});

window.addEventListener("keydown", (e) => {
  if (e.target && e.target.tagName === "INPUT") return;
  const modeMap = { "1": "side", "2": "cad", "3": "real", "4": "split" };
  if (modeMap[e.key]) {
    state.viewMode = modeMap[e.key];
    document.querySelectorAll("#viewModeGroup .btn").forEach(b => {
      b.classList.toggle("active", b.dataset.mode === state.viewMode);
    });
    renderViewports();
  } else if (e.key === "+" || e.key === "=") {
    setZoom(state.zoom * 1.25);
  } else if (e.key === "-") {
    setZoom(state.zoom / 1.25);
  } else if (e.key === "0") {
    setZoom(1.0);
  } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    const rows = getFilteredRows();
    if (!rows.length) return;
    e.preventDefault();
    const cur = rows.findIndex(r => r.id === state.selectedId);
    const nextIdx = e.key === "ArrowDown"
      ? (cur < 0 ? 0 : Math.min(rows.length - 1, cur + 1))
      : (cur < 0 ? rows.length - 1 : Math.max(0, cur - 1));
    state.selectedId = rows[nextIdx].id;
    renderAll();
    const rowEl = document.querySelector(`tr.part-row[data-part-id="${state.selectedId}"]`);
    if (rowEl) rowEl.scrollIntoView({ block: "nearest" });
  } else if (e.key === "Escape") {
    state.selectedId = null;
    renderAll();
  }
});

renderAll();
</script>
</body>
</html>
"""


def write_html_viewer(
    bundles: list[CaseBundle],
    out_path: str | Path,
    title: str = "TwinSight Inspection Viewer",
) -> Path:
    """Write a self-contained interactive HTML report or multi-case dashboard."""
    if not bundles:
        raise ValueError("Cannot write HTML viewer with zero case bundles")
    payload = [
        {
            "key": b.key,
            "label": b.label,
            "width": b.width,
            "height": b.height,
            "cad_b64": b.cad_b64,
            "real_b64": b.real_b64,
            "report": b.report,
            "thresholds": b.thresholds,
            "polygons": b.polygons,
        }
        for b in bundles
    ]
    serialized = (
        json.dumps(payload, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    html_text = (
        _HTML_TEMPLATE
        .replace("__TITLE__", html.escape(title))
        .replace("__CASES_JSON__", serialized)
    )
    return atomic_write_text(out_path, html_text, encoding="utf-8")
