"""Self-contained interactive HTML inspection viewer and multi-case dashboard."""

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


def _extract_svg_polygons(mask_bool: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> list[list[list[int]]]:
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
        pts = [
            [int(round(pt[0][0] * sx)), int(round(pt[0][1] * sy))]
            for pt in approx
        ]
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
        polys = _extract_svg_polygons(
            ev.clean_mask_scaled,
            ev.clean_mask_scaled.shape[1],
            ev.clean_mask_scaled.shape[0],
            w,
            h,
        )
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
    --bg: #0b1120;
    --surface: #0f172a;
    --card: #162033;
    --card-hover: #1e293b;
    --border: #2b3952;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --present: #22c55e;
    --absent: #ef4444;
    --uncertain: #f59e0b;
    --notvis: #64748b;
    --accent: #38bdf8;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 30;
    background: rgba(11, 17, 32, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-mark {
    width: 10px;
    height: 28px;
    border-radius: 4px;
    background: linear-gradient(180deg, var(--accent), var(--present));
  }
  .brand h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.01em;
  }
  .brand .sub {
    font-size: 12px;
    color: var(--muted);
  }
  .case-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .case-tab {
    background: var(--card);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    transition: 0.15s ease;
  }
  .case-tab:hover { background: var(--card-hover); color: var(--text); }
  .case-tab.active {
    background: #1d3557;
    color: #fff;
    border-color: var(--accent);
  }
  .pill-mini {
    font-size: 11px;
    padding: 1px 6px;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
  }
  .pill-mini.bad { background: rgba(239, 68, 68, 0.22); color: #fca5a5; }
  .pill-mini.ok { background: rgba(34, 197, 94, 0.2); color: #86efac; }

  .container {
    max-width: 1640px;
    margin: 0 auto;
    padding: 16px 20px 28px;
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(360px, 0.95fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1180px) {
    .container { grid-template-columns: 1fr; }
  }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }
  .toolbar {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    background: var(--card);
  }
  .btn-group {
    display: inline-flex;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }
  .btn {
    background: transparent;
    color: var(--muted);
    border: none;
    padding: 6px 11px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: 0.15s ease;
  }
  .btn:hover { color: var(--text); background: rgba(255,255,255,0.04); }
  .btn.active { background: var(--accent); color: #082f49; }

  .toggles {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .toggle-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    font-size: 12px;
    color: var(--text);
    cursor: pointer;
    user-select: none;
  }
  .toggle-chip input { margin: 0; accent-color: var(--accent); cursor: pointer; }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }

  .viewport-grid {
    padding: 14px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }
  .viewport-grid.single { grid-template-columns: 1fr; }
  .stage-card {
    background: #070b14;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }
  .stage-head {
    padding: 7px 11px;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
  }
  .stage-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 4 / 3;
    overflow: hidden;
    background: #050811;
  }
  .stage-wrap img, .stage-wrap svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    object-fit: contain;
  }
  .stage-wrap svg { z-index: 5; }
  .split-overlay {
    position: absolute;
    inset: 0;
    z-index: 2;
    overflow: hidden;
  }
  .split-divider {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: var(--accent);
    z-index: 8;
    pointer-events: none;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.8);
  }
  .split-slider-bar {
    padding: 8px 14px;
    display: flex;
    align-items: center;
    gap: 12px;
    border-top: 1px solid var(--border);
    background: var(--card);
    font-size: 12px;
    color: var(--muted);
  }
  .split-slider-bar input[type="range"] { flex: 1; accent-color: var(--accent); cursor: ew-resize; }

  svg polygon.part-poly {
    cursor: pointer;
    transition: fill-opacity 0.14s ease, stroke-width 0.14s ease, opacity 0.14s ease;
  }
  svg polygon.dimmed { opacity: 0.16; }
  svg polygon.selected {
    stroke-width: 4 !important;
    fill-opacity: 0.48 !important;
    filter: drop-shadow(0 0 6px rgba(255,255,255,0.65));
  }
  .badge-rect { fill: rgba(15, 23, 42, 0.86); stroke-width: 1.5; }
  .badge-text {
    fill: #f8fafc;
    font-size: 12px;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    pointer-events: none;
  }

  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .kpi .k-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .k-val { font-size: 20px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }

  .inspector {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    background: #111b2e;
  }
  .inspector-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }
  .inspector-title { font-size: 13.5px; font-weight: 700; }
  .inspector-sub { font-size: 12px; color: var(--muted); margin-bottom: 10px; }
  .gauge-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .gauge {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 9px;
  }
  .gauge-top {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    margin-bottom: 5px;
  }
  .gauge-bar {
    height: 6px;
    background: #1e293b;
    border-radius: 999px;
    overflow: visible;
    position: relative;
  }
  .gauge-fill { height: 100%; border-radius: 999px; transition: width 0.2s ease; }
  .gauge-thresh {
    position: absolute;
    top: -2px;
    bottom: -2px;
    width: 2px;
    background: #f8fafc;
    opacity: 0.75;
    border-radius: 1px;
  }

  .table-controls {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .filter-pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .filter-pill {
    background: var(--card);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
  }
  .filter-pill.active { background: var(--accent); color: #082f49; border-color: var(--accent); }
  .search-input {
    width: 100%;
    padding: 7px 10px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 12.5px;
    outline: none;
  }
  .search-input:focus { border-color: var(--accent); }

  .table-scroll { max-height: 460px; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th {
    position: sticky;
    top: 0;
    background: var(--card);
    color: var(--muted);
    text-align: left;
    font-weight: 600;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    font-size: 11.5px;
  }
  td {
    padding: 7px 10px;
    border-bottom: 1px solid rgba(43, 57, 82, 0.55);
    font-variant-numeric: tabular-nums;
  }
  tr.part-row { cursor: pointer; transition: background 0.12s ease; }
  tr.part-row:hover { background: var(--card-hover); }
  tr.part-row.selected { background: rgba(56, 189, 248, 0.16); }
  .status-badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.03em;
  }
  .st-PRESENT { background: rgba(34, 197, 94, 0.18); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.4); }
  .st-ABSENT { background: rgba(239, 68, 68, 0.20); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45); }
  .st-UNCERTAIN { background: rgba(245, 158, 11, 0.20); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }
  .st-NOT_VISIBLE { background: rgba(100, 116, 139, 0.20); color: #cbd5e1; border: 1px solid rgba(100, 116, 139, 0.35); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .clear-btn {
    background: transparent;
    color: var(--accent);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11.5px;
    cursor: pointer;
  }
  .clear-btn:hover { background: rgba(56, 189, 248, 0.12); }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark"></div>
      <div>
        <h1>TwinSight Inspection Viewer</h1>
        <div class="sub" id="metaSubtitle">CAD-to-Real Part Verification</div>
      </div>
    </div>
    <div class="case-tabs" id="caseTabs"></div>
  </header>

  <main class="container">
    <section class="panel">
      <div class="toolbar">
        <div class="btn-group" id="viewModeGroup" role="group" aria-label="View mode">
          <button class="btn active" data-mode="side">Side-by-Side</button>
          <button class="btn" data-mode="cad">CAD Only</button>
          <button class="btn" data-mode="real">Real Only</button>
          <button class="btn" data-mode="split">Split Compare</button>
        </div>
        <div class="toggles">
          <label class="toggle-chip"><input type="checkbox" id="togPresent" checked /><span class="dot" style="background:var(--present)"></span>Present</label>
          <label class="toggle-chip"><input type="checkbox" id="togAbsent" checked /><span class="dot" style="background:var(--absent)"></span>Absent</label>
          <label class="toggle-chip"><input type="checkbox" id="togUncertain" checked /><span class="dot" style="background:var(--uncertain)"></span>Uncertain</label>
          <label class="toggle-chip"><input type="checkbox" id="togStructural" /><span class="dot" style="background:var(--accent)"></span>Structural</label>
          <label class="toggle-chip"><input type="checkbox" id="togBadges" checked />ID Badges</label>
        </div>
      </div>

      <div class="viewport-grid" id="viewportGrid"></div>

      <div class="split-slider-bar" id="splitSliderBar" style="display:none;">
        <span>CAD</span>
        <input type="range" id="splitRange" min="0" max="100" value="50" aria-label="Split CAD/Real divider" />
        <span>Real (<span id="splitPct">50</span>%)</span>
      </div>
    </section>

    <aside class="panel">
      <div class="kpi-row" id="kpiRow"></div>

      <div class="inspector" id="inspector">
        <div class="inspector-head">
          <div class="inspector-title" id="inspTitle"></div>
          <div style="display:flex;gap:6px;align-items:center;">
            <span class="status-badge" id="inspStatus"></span>
            <button class="clear-btn" id="clearSelBtn" style="display:none;">Clear</button>
          </div>
        </div>
        <div class="inspector-sub" id="inspSub"></div>
        <div class="gauge-grid" id="inspGauges"></div>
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
  NOT_VISIBLE: "#64748b",
};

const state = {
  caseIdx: 0,
  viewMode: "side",
  splitPct: 50,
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

    const color = STATUS_COLORS[part.status] || "#94a3b8";
    const isSelected = focusId === part.id;
    const isDimmed = focusId !== null && !isSelected;

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const pts of polys) {
      const poly = document.createElementNS(ns, "polygon");
      poly.setAttribute("points", pts.map(p => `${p[0]},${p[1]}`).join(" "));
      poly.setAttribute("fill", color);
      poly.setAttribute("fill-opacity", part.kind === "structural" ? "0.10" : "0.26");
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
    if (isDimmed) g.setAttribute("opacity", "0.22");
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", chosen[0]);
    rect.setAttribute("y", chosen[1]);
    rect.setAttribute("width", bw);
    rect.setAttribute("height", bh);
    rect.setAttribute("rx", "4");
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

function renderCaseTabs() {
  const el = document.getElementById("caseTabs");
  el.innerHTML = "";
  CASES.forEach((c, idx) => {
    const abs = c.report.summary.ABSENT || 0;
    const btn = document.createElement("button");
    btn.className = "case-tab" + (idx === state.caseIdx ? " active" : "");
    btn.innerHTML = `<span>${esc(c.label)}</span><span class="pill-mini ${abs > 0 ? "bad" : "ok"}">${abs > 0 ? abs + " absent" : "all pass"}</span>`;
    btn.addEventListener("click", () => {
      state.caseIdx = idx;
      state.selectedId = null;
      state.hoveredId = null;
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
    card.innerHTML = `<div class="stage-head"><span>${esc(title)}</span><span>${esc(extraRight)}</span></div>`;
    const wrap = document.createElement("div");
    wrap.className = "stage-wrap";
    wrap.style.aspectRatio = `${c.width} / ${c.height}`;
    const img = document.createElement("img");
    img.src = imgSrc;
    img.alt = title;
    wrap.appendChild(img);
    wrap.appendChild(buildOverlaySvg(c));
    wrap.addEventListener("click", () => { state.selectedId = null; renderAll(); });
    card.appendChild(wrap);
    return card;
  };

  if (state.viewMode === "side") {
    grid.className = "viewport-grid";
    grid.appendChild(makeStage("CAD Reference", c.cad_b64, `${c.width}×${c.height}`));
    grid.appendChild(makeStage("Real Photograph", c.real_b64, `Panel L*: ${c.report.panel_lightness}`));
  } else if (state.viewMode === "cad") {
    grid.className = "viewport-grid single";
    grid.appendChild(makeStage("CAD Reference", c.cad_b64, `${c.width}×${c.height}`));
  } else if (state.viewMode === "real") {
    grid.className = "viewport-grid single";
    grid.appendChild(makeStage("Real Photograph", c.real_b64, `Panel L*: ${c.report.panel_lightness}`));
  } else {
    grid.className = "viewport-grid single";
    const card = document.createElement("div");
    card.className = "stage-card";
    card.innerHTML = `<div class="stage-head"><span>Split Registration Compare (CAD vs Real)</span><span>Drag slider below</span></div>`;
    const wrap = document.createElement("div");
    wrap.className = "stage-wrap";
    wrap.style.aspectRatio = `${c.width} / ${c.height}`;

    const realImg = document.createElement("img");
    realImg.src = c.real_b64;
    realImg.alt = "Real";
    wrap.appendChild(realImg);

    const clip = document.createElement("div");
    clip.className = "split-overlay";
    clip.style.clipPath = `inset(0 ${100 - state.splitPct}% 0 0)`;
    const cadImg = document.createElement("img");
    cadImg.src = c.cad_b64;
    cadImg.alt = "CAD";
    clip.appendChild(cadImg);
    wrap.appendChild(clip);

    const divider = document.createElement("div");
    divider.className = "split-divider";
    divider.style.left = `${state.splitPct}%`;
    wrap.appendChild(divider);

    wrap.appendChild(buildOverlaySvg(c));
    wrap.addEventListener("click", () => { state.selectedId = null; renderAll(); });
    card.appendChild(wrap);
    grid.appendChild(card);
  }
}

function renderKpis() {
  const s = activeCase().report.summary;
  const kpis = [
    ["PRESENT", s.PRESENT || 0, "var(--present)"],
    ["ABSENT", s.ABSENT || 0, "var(--absent)"],
    ["UNCERTAIN", s.UNCERTAIN || 0, "var(--uncertain)"],
    ["NOT VISIBLE", s.NOT_VISIBLE || 0, "var(--notvis)"],
  ];
  document.getElementById("kpiRow").innerHTML = kpis.map(([lbl, val, col]) => `
    <div class="kpi">
      <div class="k-label">${lbl}</div>
      <div class="k-val" style="color:${col}">${val}</div>
    </div>
  `).join("");
}

function renderInspector() {
  const c = activeCase();
  const focusId = state.hoveredId ?? state.selectedId;
  let part = c.report.parts.find(p => p.id === focusId);
  if (!part) {
    part = c.report.parts.find(p => p.status === "ABSENT") || c.report.parts.find(p => p.status === "PRESENT") || c.report.parts[0];
  }
  const sc = part.scores || {};
  const th = c.thresholds;

  const gauge = (label, val, thresh, maxVal, unit = "", digits = 1) => {
    const valid = val !== null && val !== undefined && Number.isFinite(Number(val));
    const numVal = valid ? Number(val) : 0;
    const pct = valid ? Math.max(0, Math.min(100, (numVal / maxVal) * 100)) : 0;
    const tPct = Math.max(0, Math.min(100, (thresh / maxVal) * 100));
    const ok = valid && numVal >= thresh;
    const col = !valid ? "var(--uncertain)" : (ok ? "var(--present)" : "var(--absent)");
    const fmt = (n) => Number(n).toFixed(digits);
    const valStr = valid ? `${fmt(numVal)}${unit}` : "N/A";
    return `
      <div class="gauge">
        <div class="gauge-top">
          <span>${label}</span>
          <span class="mono" style="color:${col}">${valStr} / ${fmt(thresh)}${unit}</span>
        </div>
        <div class="gauge-bar">
          <div class="gauge-fill" style="width:${pct}%;background:${col}"></div>
          <div class="gauge-thresh" style="left:${tPct}%"></div>
        </div>
      </div>
    `;
  };

  document.getElementById("inspTitle").textContent = `#${part.id} ${part.name}`;
  const badge = document.getElementById("inspStatus");
  badge.className = `status-badge st-${part.status}`;
  badge.textContent = part.status;
  document.getElementById("clearSelBtn").style.display = state.selectedId !== null ? "inline-block" : "none";
  document.getElementById("inspSub").innerHTML = `Kind: <b>${esc(part.kind)}</b> &middot; Reason: <span class="mono">${esc(part.reason)}</span>`;
  document.getElementById("inspGauges").innerHTML = `
    ${gauge("Highlight", sc.highlight, th.highlight_threshold, 80, "", 1)}
    ${gauge("Texture", sc.texture, th.texture_threshold, 80, "", 1)}
    ${gauge("Coverage", sc.coverage, th.edge_threshold, 1.0, "", 2)}
    ${gauge("Full-res Area", sc.area_fullres, th.min_area_fullres, 35000, "px", 0)}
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
    b.className = "filter-pill" + (state.statusFilter === key ? " active" : "");
    b.textContent = label;
    b.addEventListener("click", () => { state.statusFilter = key; renderTable(); renderFilterPills(); });
    el.appendChild(b);
  }
}

function renderTable() {
  const c = activeCase();
  const tbody = document.getElementById("partsBody");
  const q = state.search.trim().toLowerCase();
  const order = { ABSENT: 0, UNCERTAIN: 1, PRESENT: 2, NOT_VISIBLE: 3 };

  const rows = c.report.parts
    .filter(p => state.statusFilter === "ALL" || p.status === state.statusFilter)
    .filter(p => !q || p.name.toLowerCase().includes(q) || (`#${p.id}`).includes(q) || String(p.id) === q)
    .slice()
    .sort((a, b) => (order[a.status] - order[b.status]) || (a.id - b.id));

  tbody.innerHTML = "";
  for (const p of rows) {
    const tr = document.createElement("tr");
    tr.className = "part-row" + (state.selectedId === p.id ? " selected" : "");
    const sc = p.scores || {};
    const fmtCell = (v, d) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "N/A" : Number(v).toFixed(d);
    tr.innerHTML = `
      <td class="mono">#${p.id}</td>
      <td>${esc(p.name)}</td>
      <td><span class="status-badge st-${esc(p.status)}">${esc(p.status)}</span></td>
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
    g.setAttribute("opacity", isDimmed ? "0.22" : "1");
  });
}

function renderOverlaysOnly() {
  const c = activeCase();
  document.querySelectorAll(".stage-wrap").forEach((wrap) => {
    const oldSvg = wrap.querySelector("svg");
    if (oldSvg) oldSvg.replaceWith(buildOverlaySvg(c));
  });
}

function renderAll() {
  if (!CASES.length) {
    document.getElementById("metaSubtitle").textContent = "No inspection cases loaded";
    return;
  }
  const c = activeCase();
  document.getElementById("metaSubtitle").textContent = `${c.label}  ·  Panel L*: ${c.report.panel_lightness}`;
  renderCaseTabs();
  renderViewports();
  renderKpis();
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

window.addEventListener("keydown", (e) => {
  if (e.target && e.target.tagName === "INPUT") return;
  const modeMap = { "1": "side", "2": "cad", "3": "real", "4": "split" };
  if (modeMap[e.key]) {
    state.viewMode = modeMap[e.key];
    document.querySelectorAll("#viewModeGroup .btn").forEach(b => {
      b.classList.toggle("active", b.dataset.mode === state.viewMode);
    });
    renderViewports();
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
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_text, encoding="utf-8")
    return target
