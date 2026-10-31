import { downloadFile, isPlainObject, shortValue } from "./workbenchShared";
import { serializeSvgElementForExport } from "./workbenchSvgExport";
export function downloadStandaloneSvgViewer(
  elementId: string,
  filename: string,
  title: string,
  manifest: unknown,
  readout: string
) {
  const svg = document.getElementById(elementId);
  if (!(svg instanceof SVGElement)) {
    return;
  }
  const source = serializeSvgElementForExport(svg);
  const manifestText = JSON.stringify(manifest, null, 2);
  const html = buildStandaloneSvgViewerHtml(title, source, manifestText, readout);
  downloadFile(filename, "text/html;charset=utf-8", html);
}

function buildStandaloneSvgViewerHtml(title: string, svgSource: string, manifestText: string, readout: string) {
  const safeTitle = escapeHtml(title);
  const safeReadout = escapeHtml(readout);
  const safeManifest = escapeHtml(manifestText);
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${safeTitle}</title>
  <style>
    :root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: #eef3f8; color: #102033; }
    header { display: grid; grid-template-columns: minmax(220px, 1fr) auto; gap: 14px; align-items: center; padding: 12px 16px; background: #0f172a; color: white; }
    header h1 { margin: 0; font-size: 18px; letter-spacing: 0; }
    header .controls { display: flex; gap: 8px; align-items: center; justify-content: flex-end; flex-wrap: wrap; font-size: 12px; font-weight: 850; }
    label { display: inline-flex; gap: 6px; align-items: center; white-space: nowrap; }
    button, select { min-height: 32px; border: 0; border-radius: 8px; padding: 7px 10px; font: inherit; font-weight: 900; cursor: pointer; }
    button { color: white; background: #315bf4; }
    button.secondary { color: #12314a; background: #e7f0ff; }
    select { color: #102033; background: #ffffff; }
    input[type="range"] { width: min(26vw, 220px); accent-color: #60a5fa; }
    main { display: grid; gap: 12px; padding: 12px; }
    .stage { position: relative; overflow: hidden; min-height: 72vh; border: 1px solid #cbd7e7; border-radius: 12px; background: white; box-shadow: 0 18px 50px rgb(15 23 42 / 0.12); cursor: grab; touch-action: none; }
    .stage.grabbing { cursor: grabbing; }
    .stage.transparent {
      background-color: #f8fafc;
      background-image: linear-gradient(45deg, #e2e8f0 25%, transparent 25%), linear-gradient(-45deg, #e2e8f0 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #e2e8f0 75%), linear-gradient(-45deg, transparent 75%, #e2e8f0 75%);
      background-position: 0 0, 0 10px, 10px -10px, -10px 0;
      background-size: 20px 20px;
    }
    .svg-wrap { position: absolute; inset: 0; display: grid; place-items: center; padding: 28px; transform: translate(var(--pan-x, 0px), var(--pan-y, 0px)) scale(var(--viewer-zoom, 1)); transform-origin: center; transition: transform 120ms ease; }
    .stage.grabbing .svg-wrap { transition: none; }
    .svg-wrap svg { max-width: min(100%, 1600px); max-height: calc(72vh - 56px); }
    .readout { border: 1px solid #bfdbfe; border-radius: 10px; padding: 10px 12px; background: #eff6ff; font-weight: 800; line-height: 1.45; }
    details { border: 1px solid #d5e0ee; border-radius: 10px; background: white; }
    summary { cursor: pointer; padding: 10px 12px; font-weight: 950; }
    pre { overflow: auto; margin: 0; padding: 12px; border-top: 1px solid #d5e0ee; font-size: 12px; line-height: 1.45; white-space: pre-wrap; }
    .standalone-bond-class-controls { position: relative; border: 0; background: transparent; color: #102033; }
    .standalone-bond-class-controls summary { min-height: 32px; box-sizing: border-box; border-radius: 8px; padding: 7px 10px; background: #e7f0ff; color: #12314a; line-height: 18px; list-style: none; }
    .standalone-bond-class-controls summary::-webkit-details-marker { display: none; }
    .standalone-bond-class-options { position: absolute; right: 0; top: calc(100% + 6px); z-index: 20; display: grid; gap: 6px; min-width: 190px; padding: 10px; border: 1px solid #cbd7e7; border-radius: 10px; background: #ffffff; box-shadow: 0 16px 36px rgb(15 23 42 / 0.18); color: #102033; }
    .standalone-bond-class-options label { display: flex; justify-content: space-between; width: 100%; }
    .standalone-bond-class-options input { accent-color: #315bf4; }
    .molecule-bond-depth-shadow, .molecule-bond-halo, .molecule-bond-highlight { fill: none; stroke-linecap: round; pointer-events: none; }
    .molecule-bond-highlight { mix-blend-mode: screen; }
    .molecule-atom-occlusion { opacity: 1; fill-opacity: 1; stroke: none; pointer-events: none; }
    .molecule-atom-core { opacity: 1; fill-opacity: 1; }
    .molecule-atom-depth-shadow, .molecule-atom-rim-shade, .molecule-atom-highlight { pointer-events: none; }
    .molecule-atom-depth-shadow { filter: blur(0.4px); }
    .molecule-atom-highlight { filter: blur(0.2px); }
    .molecule-label-leader, .molecule-property-label-leader, .molecule-bond-label-leader { stroke: #64748b; stroke-width: 1.1px; stroke-dasharray: 2 3; stroke-linecap: round; opacity: 0.56; pointer-events: none; }
    .molecule-property-label-leader { stroke: #831843; opacity: 0.44; }
    @media (max-width: 860px) {
      header { grid-template-columns: 1fr; }
      header .controls { justify-content: flex-start; }
      input[type="range"] { width: 160px; }
      .stage { min-height: 68vh; }
    }
  </style>
</head>
<body data-standalone-molecule-viewer="true">
  <header>
    <h1>${safeTitle}</h1>
    <div class="controls">
      <label>Zoom <input id="zoom" type="range" min="0.35" max="4" step="0.05" value="1" /></label>
      <span id="zoomLabel">100%</span>
      <label>Background
        <select id="viewerBackground" aria-label="Viewer background">
          <option value="white">white</option>
          <option value="transparent">transparent</option>
        </select>
      </label>
      <label>Labels
        <select id="viewerLabels" aria-label="Viewer labels">
          <option value="full">full</option>
          <option value="atoms">atoms</option>
          <option value="values">values</option>
          <option value="none">none</option>
        </select>
      </label>
      <label>Drag
        <select id="viewerDragMode" aria-label="Viewer drag mode">
          <option value="rotate">rotate</option>
          <option value="pan">pan</option>
        </select>
      </label>
      <details id="standaloneBondClasses" class="standalone-bond-class-controls">
        <summary id="standaloneBondClassSummary">Bond classes</summary>
        <div class="standalone-bond-class-options" role="group" aria-label="Visible bond classes">
          <label>single <span data-bond-class-count="single"></span><input type="checkbox" data-bond-class="single" checked /></label>
          <label>double <span data-bond-class-count="double"></span><input type="checkbox" data-bond-class="double" checked /></label>
          <label>triple <span data-bond-class-count="triple"></span><input type="checkbox" data-bond-class="triple" checked /></label>
          <label>weak/partial BO <span data-bond-class-count="weak"></span><input type="checkbox" data-bond-class="weak" checked /></label>
          <label>aromatic <span data-bond-class-count="aromatic"></span><input type="checkbox" data-bond-class="aromatic" checked /></label>
          <label>metal-metal <span data-bond-class-count="metallic"></span><input type="checkbox" data-bond-class="metallic" checked /></label>
          <label>inferred <span data-bond-class-count="inferred"></span><input type="checkbox" data-bond-class="inferred" checked /></label>
          <label>intermolecular <span data-bond-class-count="intermolecular"></span><input type="checkbox" data-bond-class="intermolecular" checked /></label>
        </div>
      </details>
      <button id="fit" type="button" class="secondary">Fit</button>
      <button id="center" type="button" class="secondary">Center</button>
      <button id="reset3d" type="button" class="secondary">Reset 3D</button>
      <button id="exportSvg" type="button">Export SVG</button>
      <button id="exportPng" type="button">Export PNG 4x</button>
    </div>
  </header>
  <main>
    <section class="stage" id="stage" aria-label="Standalone molecular viewer">
      <div class="svg-wrap" id="viewer">${svgSource}</div>
    </section>
    <section class="readout">${safeReadout}</section>
    <details>
      <summary>Figure protocol JSON</summary>
      <pre id="manifestJson">${safeManifest}</pre>
    </details>
  </main>
  <script>
    const stage = document.getElementById("stage");
    const viewer = document.getElementById("viewer");
    const zoom = document.getElementById("zoom");
    const label = document.getElementById("zoomLabel");
    const background = document.getElementById("viewerBackground");
    const labelMode = document.getElementById("viewerLabels");
    const dragMode = document.getElementById("viewerDragMode");
    const bondClassSummary = document.getElementById("standaloneBondClassSummary");
    const bondClassControls = Array.from(document.querySelectorAll("[data-bond-class]"));
    let manifest = {};
    try {
      manifest = JSON.parse(document.getElementById("manifestJson").textContent || "{}");
    } catch {
      manifest = {};
    }
    const standaloneScene = manifest.standalone_scene || null;
    const standaloneDepthCueStrength = Math.min(2, Math.max(0.5, Number(standaloneScene?.depth_cue_strength || 1) || 1));
    const initialBondClassVisibility = standaloneScene?.bond_class_visibility || {};
    const standaloneBondClassCounts = standaloneScene?.bond_class_counts || {};
    const state = {
      zoom: Number(standaloneScene?.zoom || 1),
      x: Number(standaloneScene?.pan?.x || 0),
      y: Number(standaloneScene?.pan?.y || 0),
      dragging: false,
      startX: 0,
      startY: 0,
      originX: 0,
      originY: 0,
      lastX: 0,
      lastY: 0
    };
    const sceneState = {
      projection: standaloneScene?.projection || "free",
      fitFrame: manifest.camera?.live_fit === false ? manifest.camera.fit_frame : null,
      rotation: {
        x: standaloneScene?.rotation_rad?.x ?? -0.78,
        y: standaloneScene?.rotation_rad?.y ?? 0.62,
        z: standaloneScene?.rotation_rad?.z ?? -0.22
      },
      velocity: { x: 0, y: 0, z: 0 },
      frame: null
    };
    const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
    const setView = () => {
      state.zoom = clamp(state.zoom, 0.35, 4);
      viewer.style.setProperty("--viewer-zoom", String(state.zoom));
      viewer.style.setProperty("--pan-x", state.x + "px");
      viewer.style.setProperty("--pan-y", state.y + "px");
      zoom.value = String(state.zoom);
      label.textContent = Math.round(state.zoom * 100) + "%";
    };
    const setZoomFromControl = () => {
      state.zoom = Number(zoom.value);
      setView();
    };
    const centerView = () => {
      state.x = 0;
      state.y = 0;
      setView();
    };
    const fitView = () => {
      state.zoom = 1;
      state.x = 0;
      state.y = 0;
      if (sceneAvailable) {
        sceneState.fitFrame = null;
        renderStandaloneScene();
      }
      setView();
    };
    const applyBackground = () => {
      const fill = background.value === "transparent" ? "transparent" : "#ffffff";
      stage.classList.toggle("transparent", background.value === "transparent");
      viewer.querySelectorAll(".molecule-bg").forEach((node) => {
        node.setAttribute("fill", fill);
        const style = node.getAttribute("style") || "";
        node.setAttribute("style", style.replace(/fill:\\s*[^;]+;?/g, "") + "; fill: " + fill);
      });
    };
    const setLayerDisplay = (selector, visible) => {
      viewer.querySelectorAll(selector).forEach((node) => {
        node.style.display = visible ? "" : "none";
      });
    };
    const visibleBondClasses = new Set();
    const refreshVisibleBondClasses = () => {
      visibleBondClasses.clear();
      bondClassControls.forEach((control) => {
        if (control.checked) {
          visibleBondClasses.add(control.dataset.bondClass || "inferred");
        }
      });
      if (bondClassSummary) {
        bondClassSummary.textContent = "Bond classes " + visibleBondClasses.size + "/" + bondClassControls.length;
      }
    };
    const standaloneBondClassVisible = (bond) => visibleBondClasses.has(bond.class || "inferred");
    const applyLabelMode = () => {
      const mode = labelMode.value;
      setLayerDisplay(".molecule-label", mode === "full" || mode === "atoms");
      setLayerDisplay(".molecule-property-value-label", mode === "full" || mode === "values");
      setLayerDisplay(".molecule-bond-order-label", mode === "full" || mode === "values");
      setLayerDisplay(".molecule-dipole-label", mode !== "none");
      setLayerDisplay(".molecule-orientation-label", true);
    };
    const svgNs = "http://www.w3.org/2000/svg";
    const sceneAvailable = Boolean(standaloneScene && Array.isArray(standaloneScene.atoms) && standaloneScene.atoms.length);
    const sceneSvg = sceneAvailable ? document.createElementNS(svgNs, "svg") : null;
    const atomRadius = (atom) => {
      const exported = Number(atom?.display_radius_px);
      if (Number.isFinite(exported) && exported > 0) return exported;
      const fallback = Number(atom?.vdw_radius_A || atom?.covalent_radius_A || 1.2);
      if (standaloneScene?.representation === "licorice") return Math.max(5.5, fallback * 3.2);
      if (standaloneScene?.representation === "spacefill") return Math.max(9, fallback * 8.8);
      if (standaloneScene?.representation === "schematic") return Math.max(8, Math.min(24, fallback * 18));
      return Math.max(6.5, fallback * 12);
    };
    const atomStroke = (symbol) => String(symbol || "").trim() === "H" ? "#94a3b8" : "#ffffff";
    const bondWidth = (order) => {
      if (standaloneScene?.representation === "licorice") return Math.max(3.4, Math.min(7, 3.2 + (order || 0.7) * 1.4));
      if (standaloneScene?.representation === "spacefill") return Math.max(1.1, Math.min(3.2, 1.2 + (order || 0.7) * 0.7));
      if (standaloneScene?.representation === "schematic") return Math.max(4.8, Math.min(7.2, 5.0 + (order || 0.7) * 0.7));
      return Math.max(2.2, Math.min(8, 2.4 + (order || 0.7) * 2.2));
    };
    const projectRawPoint = (x, y, z) => {
      const projection = sceneState.projection || "free";
      if (projection === "xy") {
        return { x, y, depth: z };
      }
      if (projection === "xz") {
        return { x, y: z, depth: y };
      }
      if (projection === "yz") {
        return { x: y, y: z, depth: x };
      }
      const angleY = sceneState.rotation.y;
      const angleX = sceneState.rotation.x;
      const angleZ = sceneState.rotation.z;
      const x1 = x * Math.cos(angleY) + z * Math.sin(angleY);
      const z1 = -x * Math.sin(angleY) + z * Math.cos(angleY);
      const y1 = y * Math.cos(angleX) - z1 * Math.sin(angleX);
      const z2 = y * Math.sin(angleX) + z1 * Math.cos(angleX);
      const x2 = x1 * Math.cos(angleZ) - y1 * Math.sin(angleZ);
      const y2 = x1 * Math.sin(angleZ) + y1 * Math.cos(angleZ);
      return { x: x2, y: y2, depth: z2 };
    };
    const standaloneOrientationNumber = (value) => Math.abs(value) < 0.0005 ? 0 : Number(value.toFixed(3));
    const standaloneSigned = (value) => {
      const numeric = Number(value);
      if (!Number.isFinite(numeric) || numeric === 0 || Object.is(numeric, -0)) return "0.000";
      return (numeric > 0 ? "+" : "") + numeric.toFixed(3);
    };
    const standaloneOrientationState = () => {
      const axes = [
        { key: "x", label: "X", color: "#dc2626", vector: projectRawPoint(1, 0, 0) },
        { key: "y", label: "Y", color: "#15803d", vector: projectRawPoint(0, 1, 0) },
        { key: "z", label: "Z", color: "#2563eb", vector: projectRawPoint(0, 0, 1) }
      ].map((axis) => {
        const towardViewer = standaloneOrientationNumber(axis.vector.depth);
        return {
          key: axis.key,
          label: axis.label,
          color: axis.color,
          screenRight: standaloneOrientationNumber(axis.vector.x),
          screenUp: standaloneOrientationNumber(axis.vector.y),
          towardViewer,
          facing: towardViewer > 0.35 ? "toward" : towardViewer < -0.35 ? "away" : "in-plane"
        };
      });
      return {
        projectionLabel: sceneState.projection === "free" ? "free rotation" : String(sceneState.projection || "").toUpperCase(),
        axes
      };
    };
    const projectedSceneAtoms = () => {
      const atoms = standaloneScene.atoms || [];
      const width = standaloneScene.width || 1200;
      const height = standaloneScene.height || 720;
      const fit = standaloneScene.fit_inset || {};
      const insetLeft = clamp(Number(fit.left || 0), 0, width * 0.42);
      const insetRight = clamp(Number(fit.right || 0), 0, width * 0.42);
      const insetTop = clamp(Number(fit.top || 0), 0, height * 0.42);
      const insetBottom = clamp(Number(fit.bottom || 0), 0, height * 0.42);
      const fitWidth = Math.max(1, width - insetLeft - insetRight);
      const fitHeight = Math.max(1, height - insetTop - insetBottom);
      const fitCenterX = insetLeft + fitWidth / 2;
      const fitCenterY = insetTop + fitHeight / 2;
      const fitted = sceneState.fitFrame;
      const center = atoms.reduce((acc, atom) => {
        acc.x += atom.x || 0;
        acc.y += atom.y || 0;
        acc.z += atom.z || 0;
        return acc;
      }, { x: 0, y: 0, z: 0 });
      center.x /= atoms.length || 1;
      center.y /= atoms.length || 1;
      center.z /= atoms.length || 1;
      if (fitted?.referenceCenter) Object.assign(center, fitted.referenceCenter);
      const raw = atoms.map((atom) => {
        const point = projectRawPoint((atom.x || 0) - center.x, (atom.y || 0) - center.y, (atom.z || 0) - center.z);
        return { atom, x: point.x, y: point.y, depth: point.depth };
      });
      const xs = raw.map((point) => point.x);
      const ys = raw.map((point) => point.y);
      const depths = raw.map((point) => point.depth);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const minDepth = Math.min(...depths);
      const maxDepth = Math.max(...depths);
      const spanX = maxX - minX || 1;
      const spanY = maxY - minY || 1;
      const spanDepth = maxDepth - minDepth || 1;
      const fitPaddingX = standaloneScene?.fit_inset ? 104 : 140;
      const fitPaddingY = standaloneScene?.fit_inset ? 82 : 120;
      const scale = fitted?.scale ?? Math.min(Math.max(1, fitWidth - fitPaddingX) / spanX, Math.max(1, fitHeight - fitPaddingY) / spanY);
      if (!fitted && manifest.camera?.live_fit === false) {
        sceneState.fitFrame = { referenceCenter: { ...center }, scale, screenOffset: {
          x: fitCenterX - (minX + maxX) / 2 * scale,
          y: fitCenterY + (minY + maxY) / 2 * scale
        } };
      }
      return raw.map((point) => {
        const fraction = (point.depth - minDepth) / spanDepth;
        const radiusDepthScale = standaloneScene?.representation === "schematic" ? 1 : 0.86 + fraction * 0.22;
        return {
          atom: point.atom,
          x: fitted ? fitted.screenOffset.x + point.x * scale : fitCenterX + (point.x - (minX + maxX) / 2) * scale,
          y: fitted ? fitted.screenOffset.y - point.y * scale : fitCenterY - (point.y - (minY + maxY) / 2) * scale,
          depth: point.depth,
          radius: atomRadius(point.atom) * radiusDepthScale,
          opacity: Number(clamp(1 - (1 - fraction) * 0.24 * standaloneDepthCueStrength, 0.5, 1).toFixed(3))
        };
      });
    };
    const svgElement = (tag, attrs = {}) => {
      const node = document.createElementNS(svgNs, tag);
      Object.entries(attrs).forEach(([key, value]) => {
        if (value !== null && value !== undefined) {
          node.setAttribute(key, String(value));
        }
      });
      return node;
    };
    const appendText = (parent, text, attrs) => {
      const node = svgElement("text", attrs);
      node.textContent = text;
      parent.appendChild(node);
      return node;
    };
    const standaloneBondKey = (from, to) => {
      const left = Number(from);
      const right = Number(to);
      return left < right ? left + "-" + right : right + "-" + left;
    };
    const standaloneLabelBox = (placement, text, fontSize = 11.5) => {
      const textWidth = Math.max(20, String(text || "").length * fontSize * 0.62);
      const left = placement.anchor === "middle" ? placement.x - textWidth / 2 : placement.anchor === "end" ? placement.x - textWidth : placement.x;
      return {
        left: left - 3,
        right: left + textWidth + 3,
        top: placement.y - fontSize - 2,
        bottom: placement.y + fontSize * 0.38
      };
    };
    const standalonePlacementPenalty = (box, occupied, width, height) => {
      let penalty = 0;
      if (box.left < 8) penalty += (8 - box.left) * 8;
      if (box.right > width - 8) penalty += (box.right - (width - 8)) * 8;
      if (box.top < 8) penalty += (8 - box.top) * 8;
      if (box.bottom > height - 8) penalty += (box.bottom - (height - 8)) * 8;
      occupied.forEach((item) => {
        const overlapX = Math.max(0, Math.min(box.right, item.right) - Math.max(box.left, item.left));
        const overlapY = Math.max(0, Math.min(box.bottom, item.bottom) - Math.max(box.top, item.top));
        penalty += overlapX * overlapY * 8;
      });
      return penalty;
    };
    const standaloneRadialLabelCandidates = (point, kind, gap) => {
      const base = point.radius + gap + (kind === "property" ? 10 : 8);
      const rings = kind === "property"
        ? [base, base + 20, base + 42, base + 68, base + 96, base + 132, base + 174]
        : [base, base + 18, base + 38, base + 62, base + 92];
      const directions = [
        { x: 0, y: -1 },
        { x: 1, y: -0.66 },
        { x: -1, y: -0.66 },
        { x: 1, y: 0 },
        { x: -1, y: 0 },
        { x: 0, y: 1 },
        { x: 0.72, y: 0.72 },
        { x: -0.72, y: 0.72 },
        { x: 0.72, y: -0.72 },
        { x: -0.72, y: -0.72 }
      ];
      return rings.flatMap((ring) => directions.map((direction) => {
        const length = Math.hypot(direction.x, direction.y) || 1;
        const dx = direction.x / length;
        const dy = direction.y / length;
        return {
          x: point.x + dx * ring,
          y: point.y + dy * ring + 4,
          anchor: Math.abs(dx) < 0.25 ? "middle" : dx < 0 ? "end" : "start"
        };
      }));
    };
    const placeStandaloneLabel = (point, text, kind, occupied, width, height) => {
      const gap = kind === "property" ? 11 : 8;
      const primaryCandidates = kind === "property"
        ? [
            { x: point.x, y: point.y - point.radius - gap, anchor: "middle" },
            { x: point.x + point.radius + gap, y: point.y - point.radius - 2, anchor: "start" },
            { x: point.x - point.radius - gap, y: point.y - point.radius - 2, anchor: "end" },
            { x: point.x, y: point.y + point.radius + gap + 7, anchor: "middle" },
            { x: point.x + point.radius + gap, y: point.y + 4, anchor: "start" },
            { x: point.x - point.radius - gap, y: point.y + 4, anchor: "end" },
            { x: point.x + point.radius + gap + 14, y: point.y + point.radius + 12, anchor: "start" },
            { x: point.x - point.radius - gap - 14, y: point.y + point.radius + 12, anchor: "end" }
          ]
        : [
            { x: point.x + point.radius + gap, y: point.y + 4, anchor: "start" },
            { x: point.x - point.radius - gap, y: point.y + 4, anchor: "end" },
            { x: point.x, y: point.y - point.radius - gap, anchor: "middle" },
            { x: point.x, y: point.y + point.radius + gap + 8, anchor: "middle" },
            { x: point.x + point.radius + gap, y: point.y - point.radius - 3, anchor: "start" },
            { x: point.x - point.radius - gap, y: point.y - point.radius - 3, anchor: "end" },
            { x: point.x + point.radius + gap + 14, y: point.y + point.radius + 11, anchor: "start" },
            { x: point.x - point.radius - gap - 14, y: point.y + point.radius + 11, anchor: "end" }
          ];
      const candidates = primaryCandidates.concat(standaloneRadialLabelCandidates(point, kind, gap));
      return candidates
        .map((candidate) => {
          const box = standaloneLabelBox(candidate, text, kind === "property" ? 10.5 : 11.5);
          return {
            placement: candidate,
            box,
            score: standalonePlacementPenalty(box, occupied, width, height) + Math.hypot(candidate.x - point.x, candidate.y - point.y) * 0.12
          };
        })
        .sort((left, right) => left.score - right.score)[0];
    };
    const placeStandaloneBondLabel = (from, to, text, occupied, width, height) => {
      const midpoint = { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 };
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const length = Math.hypot(dx, dy) || 1;
      const nx = -dy / length;
      const ny = dx / length;
      const tx = dx / length;
      const ty = dy / length;
      const gap = 15;
      const candidates = [
        { x: midpoint.x + nx * gap, y: midpoint.y + ny * gap + 4, anchor: "middle" },
        { x: midpoint.x - nx * gap, y: midpoint.y - ny * gap + 4, anchor: "middle" },
        { x: midpoint.x + nx * gap + tx * 12, y: midpoint.y + ny * gap + ty * 12 + 4, anchor: "middle" },
        { x: midpoint.x - nx * gap - tx * 12, y: midpoint.y - ny * gap - ty * 12 + 4, anchor: "middle" },
        { x: midpoint.x + tx * 17, y: midpoint.y + ty * 17 + 4, anchor: "middle" },
        { x: midpoint.x - tx * 17, y: midpoint.y - ty * 17 + 4, anchor: "middle" },
        { x: midpoint.x, y: midpoint.y + 4, anchor: "middle" }
      ];
      return candidates
        .map((candidate) => {
          const box = standaloneLabelBox(candidate, text, 10.5);
          return {
            placement: candidate,
            box,
            score: standalonePlacementPenalty(box, occupied, width, height) + Math.hypot(candidate.x - midpoint.x, candidate.y - midpoint.y) * 0.18
          };
        })
        .sort((left, right) => left.score - right.score)[0];
    };
    const standaloneLeaderNeeded = (point, placement, extra = 16) => Math.hypot(placement.x - point.x, placement.y - point.y) > point.radius + extra;
    const appendStandaloneLeader = (parent, from, placement, className) => {
      parent.appendChild(svgElement("line", {
        x1: from.x,
        y1: from.y,
        x2: placement.x,
        y2: placement.y - 4,
        class: className
      }));
    };
    const standaloneProjectedBounds = (points, width, height) => {
      if (!points.length) {
        return { center: { x: width / 2, y: height / 2 }, radius: Math.min(width, height) * 0.28 };
      }
      const minX = Math.min(...points.map((point) => point.x - point.radius));
      const maxX = Math.max(...points.map((point) => point.x + point.radius));
      const minY = Math.min(...points.map((point) => point.y - point.radius));
      const maxY = Math.max(...points.map((point) => point.y + point.radius));
      return {
        center: { x: (minX + maxX) / 2, y: (minY + maxY) / 2 },
        radius: Math.max(maxX - minX, maxY - minY) / 2
      };
    };
    const placeStandaloneVectorLabel = (preferred, direction, normal, points, width, height) => {
      const labelWidth = 82;
      const labelHeight = 22;
      const firstAnchor = direction.x < -0.15 ? "end" : "start";
      const candidates = [
        { x: preferred.x, y: preferred.y, anchor: firstAnchor },
        { x: preferred.x + normal.x * 42, y: preferred.y + normal.y * 42, anchor: "middle" },
        { x: preferred.x - normal.x * 42, y: preferred.y - normal.y * 42, anchor: "middle" },
        { x: preferred.x + direction.x * 54, y: preferred.y + direction.y * 54, anchor: firstAnchor },
        { x: preferred.x + normal.x * 72, y: preferred.y + normal.y * 72, anchor: "middle" },
        { x: preferred.x - normal.x * 72, y: preferred.y - normal.y * 72, anchor: "middle" },
        { x: preferred.x - direction.x * 42, y: preferred.y - direction.y * 42, anchor: "middle" }
      ];
      return candidates
        .map((candidate) => {
          const x = clamp(candidate.x, 18 + labelWidth / 2, width - 18 - labelWidth / 2);
          const y = clamp(candidate.y, 24, height - 18);
          const collisions = points.reduce((sum, point) => {
            const dx = Math.abs(point.x - x);
            const dy = Math.abs(point.y - y);
            return sum + (dx < labelWidth / 2 + point.radius + 4 && dy < labelHeight / 2 + point.radius + 4 ? 1 : 0);
          }, 0);
          return {
            x,
            y,
            anchor: candidate.anchor,
            score: collisions * 1000 + Math.hypot(x - preferred.x, y - preferred.y)
          };
        })
        .sort((left, right) => left.score - right.score)[0];
    };
    const standalonePropertyLabelRows = (points) => {
      const mapped = points
        .filter((point) => point.atom.property_label && Number.isFinite(Number(point.atom.property_value)))
        .sort((left, right) => Math.abs(Number(right.atom.property_value) || 0) - Math.abs(Number(left.atom.property_value) || 0));
      const labelLimit = points.length <= 24 ? mapped.length : points.length <= 70 ? 10 : 14;
      return new Set(mapped.slice(0, labelLimit).map((point) => point.atom.row));
    };
    const standaloneAtomLabelRows = (points, propertyRows) => {
      if (points.length <= 24) {
        return new Set(points.map((point) => point.atom.row));
      }
      const rows = new Set(propertyRows);
      const heavyAtoms = points
        .filter((point) => String(point.atom.symbol || "").trim() !== "H")
        .sort((left, right) => left.atom.row - right.atom.row);
      const heavyLimit = points.length <= 70 ? 18 : 24;
      heavyAtoms.slice(0, heavyLimit).forEach((point) => rows.add(point.atom.row));
      return rows;
    };
    const buildStandaloneLabelLayout = (points, visibleBonds, pointByRow, width, height) => {
      const occupied = points.map((point) => ({
        left: point.x - point.radius * 2 - 12,
        right: point.x + point.radius * 2 + 12,
        top: point.y - point.radius * 2 - 12,
        bottom: point.y + point.radius * 2 + 12
      }));
      occupied.push({ left: 18, right: 92, top: 18, bottom: 92 });
      const atomLabels = new Map();
      const propertyLabels = new Map();
      const bondLabels = new Map();
      const propertyRows = standalonePropertyLabelRows(points);
      const atomRows = standaloneAtomLabelRows(points, propertyRows);
      points
        .filter((point) => propertyRows.has(point.atom.row))
        .sort((left, right) => Math.abs(right.atom.property_value || 0) - Math.abs(left.atom.property_value || 0))
        .forEach((point) => {
          const placed = placeStandaloneLabel(point, point.atom.property_label, "property", occupied, width, height);
          propertyLabels.set(point.atom.row, placed.placement);
          occupied.push(placed.box);
        });
      visibleBonds
        .map((bond) => ({ bond, from: pointByRow.get(bond.from), to: pointByRow.get(bond.to) }))
        .filter((item) => item.from && item.to && item.bond.bond_order !== null && item.bond.bond_order !== undefined)
        .sort((left, right) => Math.abs(right.bond.bond_order || 0) - Math.abs(left.bond.bond_order || 0))
        .forEach((item) => {
          const text = Number(item.bond.bond_order).toFixed(2);
          const placed = placeStandaloneBondLabel(item.from, item.to, text, occupied, width, height);
          bondLabels.set(standaloneBondKey(item.bond.from, item.bond.to), placed.placement);
          occupied.push(placed.box);
        });
      points
        .slice()
        .filter((point) => atomRows.has(point.atom.row))
        .sort((left, right) => (left.atom.symbol === "H" ? 1 : 0) - (right.atom.symbol === "H" ? 1 : 0) || left.atom.row - right.atom.row)
        .forEach((point) => {
          const placed = placeStandaloneLabel(point, point.atom.label, "atom", occupied, width, height);
          atomLabels.set(point.atom.row, placed.placement);
          occupied.push(placed.box);
        });
      return { atomLabels, propertyLabels, bondLabels };
    };
    const bondStroke = (bond) => {
      if (standaloneScene?.representation === "schematic" && !(bond.is_intermolecular || bond.class === "intermolecular")) return "#475569";
      if (bond.is_intermolecular || bond.class === "intermolecular") return "#64748b";
      if (bond.source === "inferred") return "#8a97a8";
      return "#56677c";
    };
    const bondDash = (bond, aromaticOffset) => {
      if (bond.is_intermolecular || bond.class === "intermolecular") return "7 6";
      if (bond.class === "weak") return "5 5";
      if (aromaticOffset) return "3 4";
      if (standaloneScene?.representation === "schematic") return null;
      return null;
    };
    const bondOffsets = (bond) => {
      if (standaloneScene?.bond_drawing_mode !== "multiplicity") return [0];
      const spread = standaloneScene?.representation === "licorice" ? 4.2 : standaloneScene?.representation === "spacefill" ? 2.6 : standaloneScene?.representation === "schematic" ? 5.2 : 5.5;
      if (bond.class === "triple") return [-spread, 0, spread];
      if (bond.class === "double") return [-spread * 0.56, spread * 0.56];
      if (bond.class === "aromatic") return [0, spread * 0.82];
      return [0];
    };
    const renderTriad = (root, height) => {
      const triadRoot = svgElement("g", {
        class: "molecule-orientation-triad",
        "aria-label": "Molecule orientation triad",
        transform: "translate(0 " + Math.max(0, height - 116).toFixed(1) + ")"
      });
      const origin = { x: 58, y: 58 };
      const axisLength = 34;
      const box = svgElement("rect", { x: 16, y: 16, width: 94, height: 82, rx: 12, fill: "#ffffff", opacity: "0.88", stroke: "#cbd5e1" });
      triadRoot.appendChild(box);
      triadRoot.appendChild(svgElement("circle", { cx: origin.x, cy: origin.y, r: 6.4, fill: "#dbeafe", stroke: "#ffffff", "stroke-width": 1.4 }));
      [
        { label: "X", color: "#dc2626", vector: projectRawPoint(1, 0, 0) },
        { label: "Y", color: "#15803d", vector: projectRawPoint(0, 1, 0) },
        { label: "Z", color: "#2563eb", vector: projectRawPoint(0, 0, 1) }
      ].map((axis, index) => {
        const magnitude = Math.hypot(axis.vector.x, axis.vector.y);
        const inPlane = magnitude > 0.05;
        const depthCue = Math.max(0, Math.min(1, (axis.vector.depth + 1) / 2));
        return {
          ...axis,
          index,
          inPlane,
          depthCue,
          dx: inPlane ? axis.vector.x / magnitude * axisLength : index * 10 - 10,
          dy: inPlane ? -axis.vector.y / magnitude * axisLength : 21,
          facing: axis.vector.depth > 0.35 ? "toward" : axis.vector.depth < -0.35 ? "away" : "in-plane"
        };
      }).sort((a, b) => a.vector.depth - b.vector.depth).forEach((axis) => {
        if (!axis.inPlane) {
          const cx = origin.x + axis.dx;
          const cy = origin.y + axis.dy;
          triadRoot.appendChild(svgElement("circle", {
            cx,
            cy,
            r: axis.facing === "toward" ? 8.4 : 7.2,
            class: "molecule-orientation-axis molecule-orientation-depth-dot",
            fill: axis.facing === "away" ? "#ffffff" : axis.color,
            stroke: axis.color,
            "stroke-width": axis.facing === "away" ? 2.2 : 1.2,
            opacity: (0.58 + axis.depthCue * 0.38).toFixed(2)
          }));
          if (axis.facing === "toward") {
            triadRoot.appendChild(svgElement("circle", { cx, cy, r: 3.2, fill: "#ffffff", opacity: 0.9 }));
          } else {
            triadRoot.appendChild(svgElement("line", { x1: cx - 4, y1: cy - 4, x2: cx + 4, y2: cy + 4, stroke: axis.color, "stroke-width": 1.5, "stroke-linecap": "round" }));
            triadRoot.appendChild(svgElement("line", { x1: cx + 4, y1: cy - 4, x2: cx - 4, y2: cy + 4, stroke: axis.color, "stroke-width": 1.5, "stroke-linecap": "round" }));
          }
          appendText(triadRoot, axis.label, { x: cx, y: cy + 18, class: "molecule-orientation-label", fill: axis.color, "font-size": 13, "font-weight": 950, "text-anchor": "middle" });
          return;
        }
        const end = { x: origin.x + axis.dx, y: origin.y + axis.dy };
        const len = Math.hypot(axis.dx, axis.dy) || 1;
        const ux = axis.dx / len;
        const uy = axis.dy / len;
        const px = -uy;
        const py = ux;
        const headLength = 8.5 + axis.depthCue * 3;
        const shaftWidth = 3.1 + axis.depthCue * 1.8;
        const headWidth = 8.8 + axis.depthCue * 3.2;
        const start = { x: origin.x + ux * 6.8, y: origin.y + uy * 6.8 };
        const base = { x: end.x - ux * headLength, y: end.y - uy * headLength };
        const shaftPoints = [
          [start.x + px * shaftWidth / 2, start.y + py * shaftWidth / 2],
          [base.x + px * shaftWidth / 2, base.y + py * shaftWidth / 2],
          [base.x - px * shaftWidth / 2, base.y - py * shaftWidth / 2],
          [start.x - px * shaftWidth / 2, start.y - py * shaftWidth / 2]
        ].map((point) => point.map((value) => value.toFixed(1)).join(",")).join(" ");
        const headPoints = [
          [end.x, end.y],
          [base.x + px * headWidth / 2, base.y + py * headWidth / 2],
          [base.x - px * headWidth / 2, base.y - py * headWidth / 2]
        ].map((point) => point.map((value) => value.toFixed(1)).join(",")).join(" ");
        const opacity = (0.58 + axis.depthCue * 0.38).toFixed(2);
        triadRoot.appendChild(svgElement("line", { x1: start.x + 2.5, y1: start.y + 3, x2: end.x + 2.5, y2: end.y + 3, stroke: "#0f172a", "stroke-width": 7, "stroke-linecap": "round", opacity: 0.12 }));
        triadRoot.appendChild(svgElement("polygon", { points: shaftPoints, class: "molecule-orientation-axis molecule-orientation-shaft", fill: axis.color, stroke: "#ffffff", "stroke-width": 0.8, opacity }));
        triadRoot.appendChild(svgElement("polygon", { points: headPoints, class: "molecule-orientation-head", fill: axis.color, stroke: "#ffffff", "stroke-width": 0.9, opacity }));
        triadRoot.appendChild(svgElement("line", { x1: start.x + px * shaftWidth * 0.14, y1: start.y + py * shaftWidth * 0.14, x2: base.x + px * shaftWidth * 0.14, y2: base.y + py * shaftWidth * 0.14, stroke: "#ffffff", "stroke-width": 1, "stroke-linecap": "round", opacity: 0.58 }));
        triadRoot.appendChild(svgElement("circle", { cx: base.x, cy: base.y, r: Math.max(2.2, shaftWidth * 0.45), fill: axis.color, stroke: "#ffffff", "stroke-width": 0.8, opacity: 0.68 }));
        appendText(triadRoot, axis.label, { x: origin.x + axis.dx * 1.18, y: origin.y + axis.dy * 1.18 + 4, class: "molecule-orientation-label", fill: axis.color, "font-size": 13, "font-weight": 950, "text-anchor": "middle" });
      });
      root.appendChild(triadRoot);
    };
    const renderStandaloneOrientationState = (root, width) => {
      const state = standaloneOrientationState();
      const panelWidth = 278;
      const panelHeight = 92;
      const x = Math.max(110, width - panelWidth - 22);
      const y = 18;
      const group = svgElement("g", {
        class: "standalone-orientation-state",
        role: "img",
        "aria-label": "Molecular orientation matrix"
      });
      group.appendChild(svgElement("rect", {
        x,
        y,
        width: panelWidth,
        height: panelHeight,
        rx: 10,
        fill: "#ffffff",
        opacity: "0.88",
        stroke: "#cbd5e1",
        "stroke-width": 1.1
      }));
      appendText(group, "Orientation: " + state.projectionLabel, {
        x: x + 12,
        y: y + 21,
        fill: "#102033",
        "font-size": 11.5,
        "font-weight": 950,
        "text-anchor": "start"
      });
      appendText(group, "right / up / toward", {
        x: x + panelWidth - 12,
        y: y + 21,
        fill: "#64748b",
        "font-size": 9.8,
        "font-weight": 850,
        "text-anchor": "end"
      });
      state.axes.forEach((axis, index) => {
        const rowY = y + 42 + index * 16;
        group.appendChild(svgElement("circle", {
          cx: x + 17,
          cy: rowY - 4,
          r: 4.6,
          fill: axis.color,
          stroke: "#ffffff",
          "stroke-width": 1.2
        }));
        appendText(group, axis.label, {
          x: x + 28,
          y: rowY,
          fill: "#15384a",
          "font-size": 10.5,
          "font-weight": 950,
          "text-anchor": "start"
        });
        appendText(group, [axis.screenRight, axis.screenUp, axis.towardViewer].map(standaloneSigned).join("  "), {
          x: x + 58,
          y: rowY,
          fill: "#15384a",
          "font-size": 10.2,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
          "font-weight": 850,
          "text-anchor": "start"
        });
        appendText(group, axis.facing, {
          x: x + panelWidth - 12,
          y: rowY,
          fill: axis.facing === "toward" ? "#1d4ed8" : axis.facing === "away" ? "#9f1239" : "#64748b",
          "font-size": 9.8,
          "font-weight": 900,
          "text-anchor": "end"
        });
      });
      root.appendChild(group);
    };
    const renderStandaloneDipoleDefs = (root) => {
      const defs = svgElement("defs");
      const shaftGradient = svgElement("linearGradient", { id: "standaloneDipoleGradient", x1: "0%", x2: "100%", y1: "0%", y2: "0%" });
      [
        ["0%", "#fce7f3", "0.50"],
        ["46%", "#be185d", "0.92"],
        ["100%", "#831843", "1"]
      ].forEach(([offset, color, opacity]) => {
        shaftGradient.appendChild(svgElement("stop", { offset, "stop-color": color, "stop-opacity": opacity }));
      });
      const coneGradient = svgElement("linearGradient", { id: "standaloneDipoleConeGradient", x1: "0%", x2: "100%", y1: "0%", y2: "0%" });
      [
        ["0%", "#f9a8d4", "0.96"],
        ["100%", "#831843", "1"]
      ].forEach(([offset, color, opacity]) => {
        coneGradient.appendChild(svgElement("stop", { offset, "stop-color": color, "stop-opacity": opacity }));
      });
      const originGradient = svgElement("radialGradient", { id: "standaloneDipoleOriginGradient", cx: "35%", cy: "28%", r: "70%" });
      [
        ["0%", "#ffffff", "0.95"],
        ["58%", "#fce7f3", "1"],
        ["100%", "#be185d", "0.88"]
      ].forEach(([offset, color, opacity]) => {
        originGradient.appendChild(svgElement("stop", { offset, "stop-color": color, "stop-opacity": opacity }));
      });
      const propertyGradient = svgElement("linearGradient", { id: "standalonePropertyGradient", x1: "0%", x2: "100%", y1: "0%", y2: "0%" });
      const propertyStops = Array.isArray(standaloneScene?.property_overlay?.palette?.gradient_stops)
        ? standaloneScene.property_overlay.palette.gradient_stops
        : [
            { offset: "0%", color: "#0e7490" },
            { offset: "50%", color: "#f8fafc" },
            { offset: "100%", color: "#be123c" }
          ];
      propertyStops.forEach(({ offset, color }) => {
        propertyGradient.appendChild(svgElement("stop", { offset, "stop-color": color }));
      });
      defs.appendChild(shaftGradient);
      defs.appendChild(coneGradient);
      defs.appendChild(originGradient);
      defs.appendChild(propertyGradient);
      root.appendChild(defs);
    };
    const formatStandaloneLegendValue = (value) => {
      const numeric = Number(value);
      if (!Number.isFinite(numeric)) return "";
      const abs = Math.abs(numeric);
      if (abs >= 100) return numeric.toFixed(0);
      if (abs >= 10) return numeric.toFixed(1);
      if (abs >= 1) return numeric.toFixed(2);
      return numeric.toFixed(3);
    };
    const standaloneRectOverlap = (left, right) => {
      const overlapX = Math.max(0, Math.min(left.right, right.right) - Math.max(left.left, right.left));
      const overlapY = Math.max(0, Math.min(left.bottom, right.bottom) - Math.max(left.top, right.top));
      return overlapX * overlapY;
    };
    const standalonePropertyLegendPlacement = (points, width, height, legendWidth, legendHeight) => {
      const margin = 24;
      const atomBoxes = points.map((point) => ({
        left: point.x - point.radius - 8,
        right: point.x + point.radius + 8,
        top: point.y - point.radius - 8,
        bottom: point.y + point.radius + 8
      }));
      const candidates = [
        { x: margin, y: height - legendHeight - margin, triad: 0 },
        { x: width - legendWidth - margin, y: height - legendHeight - margin, triad: 0 },
        { x: width - legendWidth - margin, y: margin, triad: 0 },
        { x: margin, y: 108, triad: 5500 }
      ];
      return candidates
        .map((candidate) => {
          const box = {
            left: candidate.x,
            right: candidate.x + legendWidth,
            top: candidate.y,
            bottom: candidate.y + legendHeight
          };
          const atomOverlap = atomBoxes.reduce((sum, atomBox) => sum + standaloneRectOverlap(box, atomBox), 0);
          const edgePenalty = candidate.x < margin || candidate.y < margin ? 1000 : 0;
          return { ...candidate, score: atomOverlap + candidate.triad + edgePenalty };
        })
        .sort((left, right) => left.score - right.score)[0];
    };
    const renderStandalonePropertyLegend = (root, points, width, height) => {
      const overlay = standaloneScene?.property_overlay || {};
      const values = (standaloneScene?.atoms || [])
        .map((atom) => Number(atom.property_value))
        .filter((value) => Number.isFinite(value));
      if (!values.length || !overlay.id || overlay.id === "element") {
        return;
      }
      const maxAbs = Math.max(Number(overlay.max_abs) || 0, ...values.map((value) => Math.abs(value)), 1e-8);
      const palette = overlay.palette || {};
      const negativeColor = String(palette.negative || "#0e7490");
      const zeroColor = String(palette.zero || "#334155");
      const positiveColor = String(palette.positive || "#be123c");
      const paletteLabel = String(palette.short_label || palette.label || "signed");
      const legendWidth = Math.max(180, Math.min(292, width - 48));
      const legendHeight = 78;
      const placement = standalonePropertyLegendPlacement(points, width, height, legendWidth, legendHeight);
      const title = String(((overlay.label || "Atomic property") + " " + (overlay.kind || "")).trim());
      const group = svgElement("g", {
        class: "standalone-property-legend",
        role: "img",
        "aria-label": title + " color scale"
      });
      group.appendChild(svgElement("rect", {
        x: placement.x,
        y: placement.y,
        width: legendWidth,
        height: legendHeight,
        rx: 12,
        fill: "#ffffff",
        opacity: "0.92",
        stroke: "#cbd5e1",
        "stroke-width": 1.2
      }));
      appendText(group, title, {
        x: placement.x + 14,
        y: placement.y + 21,
        fill: "#102033",
        "font-size": 12,
        "font-weight": 950,
        "text-anchor": "start"
      });
      appendText(group, values.length + "/" + (standaloneScene?.atoms || []).length + " atoms mapped", {
        x: placement.x + legendWidth - 14,
        y: placement.y + 21,
        fill: "#475569",
        "font-size": 10.5,
        "font-weight": 850,
        "text-anchor": "end"
      });
      appendText(group, paletteLabel, {
        x: placement.x + 14,
        y: placement.y + 33,
        fill: "#64748b",
        "font-size": 9.5,
        "font-weight": 850,
        "text-anchor": "start"
      });
      const barX = placement.x + 16;
      const barY = placement.y + 38;
      const barWidth = legendWidth - 32;
      group.appendChild(svgElement("rect", {
        x: barX,
        y: barY,
        width: barWidth,
        height: 13,
        rx: 6.5,
        class: "standalone-property-gradient",
        fill: "url(#standalonePropertyGradient)",
        stroke: "#dbe5f1",
        "stroke-width": 0.9
      }));
      [barX, barX + barWidth / 2, barX + barWidth].forEach((x) => {
        group.appendChild(svgElement("line", {
          x1: x,
          y1: barY + 16,
          x2: x,
          y2: barY + 21,
          stroke: "#64748b",
          "stroke-width": 1
        }));
      });
      appendText(group, formatStandaloneLegendValue(-maxAbs), {
        x: barX,
        y: placement.y + 68,
        fill: negativeColor,
        "font-size": 10.5,
        "font-weight": 900,
        "text-anchor": "start"
      });
      appendText(group, "0", {
        x: barX + barWidth / 2,
        y: placement.y + 68,
        fill: zeroColor,
        "font-size": 10.5,
        "font-weight": 900,
        "text-anchor": "middle"
      });
      appendText(group, "+" + formatStandaloneLegendValue(maxAbs), {
        x: barX + barWidth,
        y: placement.y + 68,
        fill: positiveColor,
        "font-size": 10.5,
        "font-weight": 900,
        "text-anchor": "end"
      });
      root.appendChild(group);
    };
    const standaloneElementLegendRows = () => {
      const palette = standaloneScene?.element_color_palette || {};
      if (Array.isArray(palette.elements) && palette.elements.length) {
        return palette.elements
          .filter((row) => row && row.symbol && row.color)
          .map((row) => ({
            symbol: String(row.symbol),
            count: Number(row.count) || 0,
            color: String(row.color),
            stroke: String(row.stroke || "#d4dee9")
          }));
      }
      const counts = new Map();
      const colors = new Map();
      (standaloneScene?.atoms || []).forEach((atom) => {
        const symbol = String(atom.symbol || "?");
        if (!counts.has(symbol)) {
          counts.set(symbol, 0);
          colors.set(symbol, String(atom.fill || "#b0b7c3"));
        }
        counts.set(symbol, counts.get(symbol) + 1);
      });
      return Array.from(counts.entries()).map(([symbol, count]) => ({
        symbol,
        count,
        color: colors.get(symbol) || "#b0b7c3",
        stroke: symbol === "H" ? "#94a3b8" : "#ffffff"
      }));
    };
    const renderStandaloneElementLegend = (root, points, width, height) => {
      const overlay = standaloneScene?.property_overlay || {};
      if (overlay.id && overlay.id !== "element") {
        return;
      }
      const rows = standaloneElementLegendRows();
      if (!rows.length) {
        return;
      }
      const palette = standaloneScene?.element_color_palette || {};
      const displayedRows = rows.slice(0, 10);
      const hiddenCount = rows.length - displayedRows.length;
      const columns = displayedRows.length > 5 ? 2 : 1;
      const rowCount = Math.ceil((displayedRows.length + (hiddenCount > 0 ? 1 : 0)) / columns);
      const legendWidth = Math.max(196, Math.min(300, width - 48));
      const legendHeight = 48 + rowCount * 21 + 14;
      const placement = standalonePropertyLegendPlacement(points, width, height, legendWidth, legendHeight);
      const group = svgElement("g", {
        class: "standalone-element-legend",
        role: "img",
        "aria-label": String(palette.label || "Element colors") + " color key"
      });
      group.appendChild(svgElement("rect", {
        x: placement.x,
        y: placement.y,
        width: legendWidth,
        height: legendHeight,
        rx: 12,
        fill: "#ffffff",
        opacity: "0.92",
        stroke: "#cbd5e1",
        "stroke-width": 1.2
      }));
      appendText(group, String(palette.label || standaloneScene?.element_color_scheme || "Element colors"), {
        x: placement.x + 14,
        y: placement.y + 22,
        fill: "#102033",
        "font-size": 12,
        "font-weight": 950,
        "text-anchor": "start"
      });
      appendText(group, (standaloneScene?.atoms || []).length + " atoms", {
        x: placement.x + legendWidth - 14,
        y: placement.y + 22,
        fill: "#475569",
        "font-size": 10.5,
        "font-weight": 850,
        "text-anchor": "end"
      });
      const startX = placement.x + 14;
      const startY = placement.y + 42;
      const itemWidth = (legendWidth - 28) / columns;
      const drawRow = (row, index, text) => {
        const col = index % columns;
        const gridRow = Math.floor(index / columns);
        const x = startX + col * itemWidth;
        const y = startY + gridRow * 21;
        group.appendChild(svgElement("circle", {
          cx: x + 7,
          cy: y + 7,
          r: 6.5,
          class: "standalone-element-swatch",
          fill: row.color,
          stroke: row.stroke,
          "stroke-width": 1.4
        }));
        appendText(group, text || (row.symbol + " " + row.count), {
          x: x + 20,
          y: y + 11,
          fill: "#15384a",
          "font-size": 10.5,
          "font-weight": 900,
          "text-anchor": "start"
        });
      };
      displayedRows.forEach((row, index) => drawRow(row, index));
      if (hiddenCount > 0) {
        drawRow({ color: "#e2e8f0", stroke: "#cbd5e1", symbol: "+", count: hiddenCount }, displayedRows.length, "+" + hiddenCount + " more");
      }
      root.appendChild(group);
    };
    const renderDipole = (root, labelRoot, points, width, height) => {
      const dipole = standaloneScene?.dipole;
      const vector = dipole?.vector_Debye || {};
      if (!dipole?.available || !dipole?.visible || typeof vector.x !== "number" || typeof vector.y !== "number" || typeof vector.z !== "number") {
        return;
      }
      const projected = projectRawPoint(vector.x, vector.y, vector.z);
      const dx = projected.x;
      const dy = -projected.y;
      const norm = Math.hypot(dx, dy);
      if (!norm) {
        return;
      }
      const ux = dx / norm;
      const uy = dy / norm;
      const momentNormal = { x: -uy, y: ux };
      const bounds = standaloneProjectedBounds(points, width, height);
      const sceneRadius = Math.max(bounds.radius, 90);
      const magnitude = dipole.magnitude_Debye !== null && dipole.magnitude_Debye !== undefined ? Number(dipole.magnitude_Debye) : Math.hypot(vector.x, vector.y, vector.z);
      const vectorScale = typeof dipole.visual_scale === "number" ? dipole.visual_scale : 0.82;
      const defaultVectorScale = 0.82;
      const defaultVectorLength = clamp(sceneRadius * 1.55 + magnitude * 8 * defaultVectorScale, 132, Math.min(width, height) * 0.66);
      const vectorLength = clamp(defaultVectorLength * (vectorScale / defaultVectorScale), 96, Math.min(width, height) * 0.86);
      const baseStart = {
        x: bounds.center.x - ux * vectorLength * 0.42,
        y: bounds.center.y - uy * vectorLength * 0.42
      };
      const baseEnd = {
        x: bounds.center.x + ux * vectorLength * 0.58,
        y: bounds.center.y + uy * vectorLength * 0.58
      };
      const pointToSegmentDistance = (point, segmentStart, segmentEnd) => {
        const segmentDx = segmentEnd.x - segmentStart.x;
        const segmentDy = segmentEnd.y - segmentStart.y;
        const lengthSq = segmentDx * segmentDx + segmentDy * segmentDy || 1;
        const t = clamp(((point.x - segmentStart.x) * segmentDx + (point.y - segmentStart.y) * segmentDy) / lengthSq, 0, 1);
        const x = segmentStart.x + segmentDx * t;
        const y = segmentStart.y + segmentDy * t;
        return Math.hypot(point.x - x, point.y - y);
      };
      const laneOffset = [
        0,
        sceneRadius * 0.18,
        -sceneRadius * 0.18,
        sceneRadius * 0.30,
        -sceneRadius * 0.30,
        sceneRadius * 0.42,
        -sceneRadius * 0.42
      ].map((offset) => {
        const shiftedStart = { x: baseStart.x + momentNormal.x * offset, y: baseStart.y + momentNormal.y * offset };
        const shiftedEnd = { x: baseEnd.x + momentNormal.x * offset, y: baseEnd.y + momentNormal.y * offset };
        let score = Math.abs(offset) * 0.35;
        points.forEach((point) => {
          const distance = pointToSegmentDistance(point, shiftedStart, shiftedEnd);
          const clearance = point.radius + 11;
          if (distance < clearance) score += (clearance - distance) * 42;
          if (distance < point.radius + 3) score += 1200;
        });
        [shiftedStart, shiftedEnd].forEach((item) => {
          if (item.x < 28) score += (28 - item.x) * 18;
          if (item.x > width - 28) score += (item.x - (width - 28)) * 18;
          if (item.y < 28) score += (28 - item.y) * 18;
          if (item.y > height - 28) score += (item.y - (height - 28)) * 18;
        });
        return { offset, score };
      }).sort((left, right) => left.score - right.score)[0].offset;
      const momentTail = {
        x: baseStart.x + momentNormal.x * laneOffset,
        y: baseStart.y + momentNormal.y * laneOffset
      };
      const momentHead = {
        x: baseEnd.x + momentNormal.x * laneOffset,
        y: baseEnd.y + momentNormal.y * laneOffset
      };
      const start = momentHead;
      const end = momentTail;
      const arrowDx = end.x - start.x;
      const arrowDy = end.y - start.y;
      const arrowLength = Math.hypot(arrowDx, arrowDy) || 1;
      const arrowUx = arrowDx / arrowLength;
      const arrowUy = arrowDy / arrowLength;
      const normal = { x: -arrowUy, y: arrowUx };
      const depthFraction = clamp((projected.depth + 1.5) / 3, 0, 1);
      const strokeWidth = 4.0 + depthFraction * 1.4;
      const headLength = clamp(strokeWidth * 4.1, 18, 28);
      const headHalfWidth = clamp(strokeWidth * 1.45, 8, 13);
      const shaftEnd = {
        x: end.x - arrowUx * headLength * 0.86,
        y: end.y - arrowUy * headLength * 0.86
      };
      const headBase = {
        x: end.x - arrowUx * headLength,
        y: end.y - arrowUy * headLength
      };
      const tailCrossHalf = clamp(strokeWidth * 2.1, 9, 14);
      const tailCross = {
        start: { x: start.x + normal.x * tailCrossHalf, y: start.y + normal.y * tailCrossHalf },
        end: { x: start.x - normal.x * tailCrossHalf, y: start.y - normal.y * tailCrossHalf }
      };
      const shadowOffset = { x: 2.4 - depthFraction * 1.2, y: 3.6 - depthFraction * 1.6 };
      const headPoints = [
        end.x.toFixed(1) + "," + end.y.toFixed(1),
        (headBase.x + normal.x * headHalfWidth).toFixed(1) + "," + (headBase.y + normal.y * headHalfWidth).toFixed(1),
        (headBase.x - normal.x * headHalfWidth).toFixed(1) + "," + (headBase.y - normal.y * headHalfWidth).toFixed(1)
      ].join(" ");
      const highlightOffset = -Math.max(1.1, strokeWidth * 0.28);
      const highlight = {
        start: { x: start.x + normal.x * highlightOffset + arrowUx * strokeWidth * 1.6, y: start.y + normal.y * highlightOffset + arrowUy * strokeWidth * 1.6 },
        end: { x: shaftEnd.x + normal.x * highlightOffset - arrowUx * strokeWidth * 0.7, y: shaftEnd.y + normal.y * highlightOffset - arrowUy * strokeWidth * 0.7 }
      };
      const label = placeStandaloneVectorLabel(
        { x: end.x + arrowUx * 30, y: end.y + arrowUy * 30 },
        { x: arrowUx, y: arrowUy },
        normal,
        points,
        width,
        height
      );
      const schematicDipole = standaloneScene?.representation === "schematic";
      const group = svgElement("g", { class: "molecule-dipole-overlay standalone-dipole-overlay" + (schematicDipole ? " schematic" : ""), "data-dipole-convention": "chemistry-positive-tail-to-negative-head" });
      group.appendChild(svgElement("line", { x1: start.x, y1: start.y, x2: end.x, y2: end.y, class: "molecule-dipole-halo", stroke: "#ffffff", "stroke-width": strokeWidth + 6.5, opacity: schematicDipole ? "0.82" : "0.84", "stroke-linecap": "round" }));
      if (!schematicDipole) {
        group.appendChild(svgElement("line", { x1: start.x + shadowOffset.x, y1: start.y + shadowOffset.y, x2: shaftEnd.x + shadowOffset.x, y2: shaftEnd.y + shadowOffset.y, class: "molecule-dipole-shadow-line", stroke: "#111827", "stroke-width": strokeWidth + 1.8, "stroke-linecap": "round", opacity: "0.14" }));
      }
      group.appendChild(svgElement("line", { x1: start.x, y1: start.y, x2: shaftEnd.x, y2: shaftEnd.y, class: "molecule-dipole-shaft", stroke: schematicDipole ? "#831843" : "#be185d", "stroke-width": strokeWidth, "stroke-linecap": "round", opacity: schematicDipole ? "0.94" : "0.96", style: schematicDipole ? "filter: none;" : "filter: drop-shadow(0 2px 3px rgba(15, 23, 42, 0.22));" }));
      group.appendChild(svgElement("line", { x1: tailCross.start.x, y1: tailCross.start.y, x2: tailCross.end.x, y2: tailCross.end.y, class: "molecule-dipole-tail-cross-halo", stroke: "#ffffff", "stroke-width": strokeWidth + 6, "stroke-linecap": "round", opacity: schematicDipole ? "0.82" : "0.9" }));
      group.appendChild(svgElement("line", { x1: tailCross.start.x, y1: tailCross.start.y, x2: tailCross.end.x, y2: tailCross.end.y, class: "molecule-dipole-tail-cross", stroke: schematicDipole ? "#831843" : "#be185d", "stroke-width": Math.max(2.2, strokeWidth * 0.82), "stroke-linecap": "round", opacity: "0.98" }));
      group.appendChild(svgElement("line", { x1: highlight.start.x, y1: highlight.start.y, x2: highlight.end.x, y2: highlight.end.y, class: "molecule-dipole-highlight", stroke: "#ffffff", "stroke-width": Math.max(1.2, strokeWidth * 0.24), "stroke-linecap": "round", opacity: schematicDipole ? "0.24" : "0.38" }));
      group.appendChild(svgElement("polygon", {
        points: headPoints,
        class: "molecule-dipole-head",
        fill: schematicDipole ? "#be185d" : "url(#standaloneDipoleConeGradient)",
        stroke: "#831843",
        "stroke-width": 1.2,
        style: schematicDipole ? "filter: none;" : "filter: drop-shadow(0 2px 3px rgba(15, 23, 42, 0.24));"
      }));
      root.appendChild(group);
      const labelText = "μ " + (dipole.magnitude_Debye !== null && dipole.magnitude_Debye !== undefined ? Number(dipole.magnitude_Debye).toFixed(2) : "") + " D";
      if (Math.hypot(label.x - end.x, label.y - end.y) > 34) {
        labelRoot.appendChild(svgElement("line", { x1: end.x, y1: end.y, x2: label.x, y2: label.y - 4, class: "molecule-dipole-label-leader molecule-property-label-leader" }));
      }
      appendText(labelRoot, labelText, { x: label.x, y: label.y, class: "molecule-dipole-label", fill: "#831843", "font-size": 12, "font-weight": 950, "paint-order": "stroke", stroke: "#ffffff", "stroke-width": 4, "stroke-linejoin": "round", "text-anchor": label.anchor || "start" });
    };
    const renderStandaloneAnnotations = (root, points) => {
      const annotations = Array.isArray(manifest.annotations) ? manifest.annotations : [];
      if (!annotations.length) return;
      const byRow = new Map(points.map((point) => [point.atom.row, point]));
      const layer = svgElement("g", { class: "molecule-annotations", "pointer-events": "none" });
      annotations.forEach((annotation) => {
        const rows = Array.isArray(annotation.atomRows) ? annotation.atomRows : [];
        const centers = rows.map((row) => byRow.get(row));
        // Only exported, visible atom identities may anchor an annotation.
        if (!centers.length || centers.length > 2 || centers.some((point) => !point)) return;
        const first = centers[0];
        const second = centers[1];
        const group = svgElement("g", {
          class: "molecule-annotation " + (second ? "molecule-pair-annotation" : "molecule-atom-annotation"),
          "data-annotation-id": annotation.id,
          "data-atom-rows": rows.join(",")
        });
        const title = svgElement("title", {});
        title.textContent = annotation.description || "";
        group.appendChild(title);
        group.appendChild(second ? svgElement("line", {
          x1: first.x, y1: first.y, x2: second.x, y2: second.y,
          stroke: annotation.color, "stroke-width": annotation.strokeWidth ?? 3,
          "stroke-dasharray": annotation.dashed ? "7 5" : undefined, opacity: "0.75"
        }) : svgElement("circle", {
          cx: first.x, cy: first.y, r: first.radius + (annotation.radiusOffset ?? 8),
          fill: "none", stroke: annotation.color, "stroke-width": annotation.strokeWidth ?? 2,
          "stroke-dasharray": annotation.dashed ? "4 4" : undefined
        }));
        if (annotation.label) {
          appendText(group, annotation.label, {
            x: second ? (first.x + second.x) / 2 : first.x,
            y: (second ? (first.y + second.y) / 2 : first.y - first.radius - (annotation.radiusOffset ?? 8)) - 7,
            "text-anchor": "middle", "font-size": 12, fill: annotation.color,
            stroke: "white", "stroke-width": 3, "paint-order": "stroke fill"
          });
        }
        layer.appendChild(group);
      });
      root.appendChild(layer);
    };
    const renderStandaloneScene = () => {
      if (!sceneAvailable || !sceneSvg) {
        return;
      }
      const width = standaloneScene.width || 1200;
      const height = standaloneScene.height || 720;
      const isSchematicScene = standaloneScene?.representation === "schematic";
      sceneSvg.replaceChildren();
      sceneSvg.setAttribute("id", "standaloneSceneSvg");
      sceneSvg.setAttribute("class", "standalone-scene-svg molecule-svg molecule-representation-" + (standaloneScene.representation || "ball-stick"));
      sceneSvg.setAttribute("viewBox", "0 0 " + width + " " + height);
      sceneSvg.setAttribute("role", "img");
      sceneSvg.setAttribute("aria-label", "Rotatable standalone molecular scene");
      sceneSvg.dataset.rotationX = String(sceneState.rotation.x);
      sceneSvg.dataset.rotationY = String(sceneState.rotation.y);
      sceneSvg.dataset.rotationZ = String(sceneState.rotation.z);
      sceneSvg.dataset.projection = String(sceneState.projection || "free");
      renderStandaloneDipoleDefs(sceneSvg);
      sceneSvg.appendChild(svgElement("rect", { class: "molecule-bg", x: 0, y: 0, width, height, fill: background.value === "transparent" ? "transparent" : "#ffffff" }));
      renderTriad(sceneSvg, height);
      renderStandaloneOrientationState(sceneSvg, width);
      const points = projectedSceneAtoms();
      const pointByRow = new Map(points.map((point) => [point.atom.row, point]));
      const sceneDepthMin = points.length ? Math.min(...points.map((point) => point.depth)) : 0;
      const sceneDepthSpan = points.length ? Math.max(1e-9, Math.max(...points.map((point) => point.depth)) - sceneDepthMin) : 1;
      const bondLayer = svgElement("g", { class: "standalone-bond-layer" });
      const labelLayer = svgElement("g", { class: "standalone-label-layer" });
      const visibleBonds = (standaloneScene.bonds || []).filter(standaloneBondClassVisible);
      const labelLayout = buildStandaloneLabelLayout(points, visibleBonds, pointByRow, width, height);
      visibleBonds.forEach((bond) => {
        const from = pointByRow.get(bond.from);
        const to = pointByRow.get(bond.to);
        if (!from || !to) return;
        const dx = to.x - from.x;
        const dy = to.y - from.y;
        const length = Math.hypot(dx, dy) || 1;
        const nx = -dy / length;
        const ny = dx / length;
        const depthFraction = clamp((((from.depth + to.depth) / 2) - sceneDepthMin) / sceneDepthSpan, 0, 1);
        const depthOpacity = isSchematicScene ? 1 : clamp(0.96 - (1 - depthFraction) * 0.18 * standaloneDepthCueStrength, 0.64, 1);
        const depthWidthScale = isSchematicScene ? 1 : 0.78 + Math.pow(depthFraction, 0.75) * 0.30;
        const strokeWidth = bondWidth(bond.bond_order) * depthWidthScale;
        bondOffsets(bond).forEach((offset, index) => {
          const aromaticOffset = bond.class === "aromatic" && index === 1;
          const x1 = from.x + nx * offset;
          const y1 = from.y + ny * offset;
          const x2 = to.x + nx * offset;
          const y2 = to.y + ny * offset;
          const visibleStrokeWidth = aromaticOffset ? Math.max(1.2, strokeWidth * 0.56) : strokeWidth;
          const shadowShift = 0.9 + depthFraction * 0.8;
          const highlightShift = Math.max(0.55, visibleStrokeWidth * 0.18);
          const highlightWidth = Math.max(0.85, visibleStrokeWidth * 0.22);
          const dash = bondDash(bond, aromaticOffset);
          if (!isSchematicScene) {
            bondLayer.appendChild(svgElement("line", {
              x1: x1 + shadowShift,
              y1: y1 + shadowShift,
              x2: x2 + shadowShift,
              y2: y2 + shadowShift,
              class: "molecule-bond-depth-shadow",
              stroke: "#0f172a",
              "stroke-width": visibleStrokeWidth + 2.4,
              "stroke-linecap": "round",
              opacity: String(clamp(0.10 + depthFraction * 0.10, 0.08, 0.20)),
              "stroke-dasharray": dash
            }));
          }
          bondLayer.appendChild(svgElement("line", {
            x1,
            y1,
            x2,
            y2,
            class: "molecule-bond-halo",
            stroke: "#ffffff",
            "stroke-width": visibleStrokeWidth + 2.4,
            "stroke-linecap": "round",
            opacity: String(isSchematicScene ? 0.88 : clamp(0.10 + depthFraction * 0.12, 0.08, 0.24)),
            "stroke-dasharray": dash
          }));
          bondLayer.appendChild(svgElement("line", {
            x1,
            y1,
            x2,
            y2,
            class: "molecule-bond molecule-bond-" + bond.source + " molecule-bond-order-" + bond.class + (aromaticOffset ? " aromatic-offset" : ""),
            stroke: bondStroke(bond),
            "stroke-width": visibleStrokeWidth,
            "stroke-linecap": "round",
            opacity: String(depthOpacity),
            "stroke-dasharray": dash
          }));
          if (!isSchematicScene) {
            bondLayer.appendChild(svgElement("line", {
              x1: x1 - nx * highlightShift,
              y1: y1 - ny * highlightShift,
              x2: x2 - nx * highlightShift,
              y2: y2 - ny * highlightShift,
              class: "molecule-bond-highlight",
              stroke: "#ffffff",
              "stroke-width": highlightWidth,
              "stroke-linecap": "round",
              opacity: String(clamp(0.10 + depthFraction * 0.14, 0.08, 0.26)),
              "stroke-dasharray": dash
            }));
          }
        });
        if (labelMode.value === "full" || labelMode.value === "values") {
          const value = bond.bond_order === null || bond.bond_order === undefined ? "" : Number(bond.bond_order).toFixed(2);
          if (value) {
            const midpoint = { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 };
            const placement = labelLayout.bondLabels.get(standaloneBondKey(bond.from, bond.to)) || { x: midpoint.x, y: midpoint.y + 4, anchor: "middle" };
            if (Math.hypot(placement.x - midpoint.x, placement.y - midpoint.y) > 11) {
              labelLayer.appendChild(svgElement("line", { x1: midpoint.x, y1: midpoint.y, x2: placement.x, y2: placement.y - 4, class: "molecule-bond-label-leader" }));
            }
            appendText(labelLayer, value, { x: placement.x, y: placement.y, class: "molecule-bond-order-label", fill: "#102033", "font-size": 10.5, "font-weight": 950, "paint-order": "stroke", stroke: "#ffffff", "stroke-width": 3, "text-anchor": placement.anchor || "middle" });
          }
        }
      });
      sceneSvg.appendChild(bondLayer);
      renderDipole(sceneSvg, labelLayer, points, width, height);
      points.sort((a, b) => a.depth - b.depth).forEach((point) => {
        const group = svgElement("g", { class: "molecule-atom" + (point.atom.property_value !== null ? " property-mapped" : "") });
        const atomDepthFraction = clamp((point.depth - sceneDepthMin) / sceneDepthSpan, 0, 1);
        const atomFill = point.atom.fill || "#b0b7c3";
        if (isSchematicScene) {
          group.appendChild(svgElement("circle", { cx: point.x, cy: point.y, r: point.radius + 1.7, class: "molecule-atom-occlusion molecule-atom-schematic-underlay", fill: "#ffffff", opacity: 1, "fill-opacity": 1 }));
          group.appendChild(svgElement("circle", { cx: point.x, cy: point.y, r: point.radius, class: "molecule-atom-core molecule-atom-schematic-core", fill: atomFill, stroke: atomStroke(point.atom.symbol), "stroke-width": 2.2, opacity: 1, "fill-opacity": 1 }));
          sceneSvg.appendChild(group);
          return;
        }
        group.appendChild(svgElement("ellipse", {
          cx: point.x + point.radius * 0.22,
          cy: point.y + point.radius * 0.28,
          rx: point.radius * 0.92,
          ry: point.radius * 0.58,
          class: "molecule-atom-depth-shadow",
          fill: "#0f172a",
          opacity: String(clamp(0.10 + atomDepthFraction * 0.18 + standaloneDepthCueStrength * 0.03, 0.08, 0.32))
        }));
        group.appendChild(svgElement("circle", { cx: point.x, cy: point.y, r: point.radius + 0.85, class: "molecule-atom-occlusion", fill: atomFill, opacity: 1, "fill-opacity": 1 }));
        group.appendChild(svgElement("circle", { cx: point.x, cy: point.y, r: point.radius, class: "molecule-atom-core", fill: atomFill, stroke: atomStroke(point.atom.symbol), "stroke-width": 1.65, opacity: 1, "fill-opacity": 1 }));
        group.appendChild(svgElement("ellipse", {
          cx: point.x + point.radius * 0.28,
          cy: point.y + point.radius * 0.28,
          rx: point.radius * 0.48,
          ry: point.radius * 0.34,
          class: "molecule-atom-rim-shade",
          fill: "#0f172a",
          opacity: String(clamp(0.05 + atomDepthFraction * 0.08 + standaloneDepthCueStrength * 0.018, 0.04, 0.18))
        }));
        group.appendChild(svgElement("ellipse", {
          cx: point.x - point.radius * 0.34,
          cy: point.y - point.radius * 0.36,
          rx: point.radius * 0.36,
          ry: point.radius * 0.22,
          class: "molecule-atom-highlight",
          fill: "#ffffff",
          opacity: String(clamp(0.24 + atomDepthFraction * 0.26 - (standaloneDepthCueStrength - 1) * 0.03, 0.18, 0.52))
        }));
        sceneSvg.appendChild(group);
      });
      points.forEach((point) => {
        const atomPlacement = labelLayout.atomLabels.get(point.atom.row);
        if ((labelMode.value === "full" || labelMode.value === "atoms") && atomPlacement) {
          const placement = atomPlacement;
          if (standaloneLeaderNeeded(point, placement, 17)) {
            appendStandaloneLeader(labelLayer, point, placement, "molecule-label-leader");
          }
          appendText(labelLayer, point.atom.label, { x: placement.x, y: placement.y, class: "molecule-label", fill: "#0f172a", "font-size": 11.5, "font-weight": 950, "paint-order": "stroke", stroke: "#ffffff", "stroke-width": 3, "text-anchor": placement.anchor || "start" });
        }
        const propertyPlacement = labelLayout.propertyLabels.get(point.atom.row);
        if ((labelMode.value === "full" || labelMode.value === "values") && point.atom.property_label && propertyPlacement) {
          const placement = propertyPlacement;
          if (standaloneLeaderNeeded(point, placement, 15)) {
            appendStandaloneLeader(labelLayer, point, placement, "molecule-property-label-leader");
          }
          appendText(labelLayer, point.atom.property_label, { x: placement.x, y: placement.y, class: "molecule-property-value-label", fill: "#0f172a", "font-size": 10.5, "font-weight": 950, "text-anchor": placement.anchor || "middle", "paint-order": "stroke", stroke: "#ffffff", "stroke-width": 3 });
        }
      });
      sceneSvg.appendChild(labelLayer);
      renderStandaloneAnnotations(sceneSvg, points);
      renderStandalonePropertyLegend(sceneSvg, points, width, height);
      renderStandaloneElementLegend(sceneSvg, points, width, height);
      applyLabelMode();
    };
    bondClassControls.forEach((control) => {
      const key = control.dataset.bondClass || "inferred";
      if (Object.prototype.hasOwnProperty.call(initialBondClassVisibility, key)) {
        control.checked = Boolean(initialBondClassVisibility[key]);
      }
      const count = document.querySelector("[data-bond-class-count='" + key + "']");
      if (count && Object.prototype.hasOwnProperty.call(standaloneBondClassCounts, key)) {
        count.textContent = String(standaloneBondClassCounts[key]);
      }
    });
    refreshVisibleBondClasses();
    bondClassControls.forEach((control) => {
      control.addEventListener("change", () => {
        refreshVisibleBondClasses();
        renderStandaloneScene();
      });
    });
    if (sceneAvailable && sceneSvg) {
      const fallbackSvg = viewer.querySelector("svg");
      if (fallbackSvg) {
        fallbackSvg.style.display = "none";
      }
      viewer.appendChild(sceneSvg);
      dragMode.value = "rotate";
      renderStandaloneScene();
    } else {
      dragMode.value = "pan";
    }
    const exportedSvgSource = () => {
      const svg = sceneAvailable && sceneSvg ? sceneSvg : viewer.querySelector("svg");
      if (!svg) {
        return "";
      }
      const clone = svg.cloneNode(true);
      clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
      const fill = background.value === "transparent" ? "transparent" : "#ffffff";
      clone.querySelectorAll(".molecule-bg").forEach((node) => {
        node.setAttribute("fill", fill);
        const style = node.getAttribute("style") || "";
        node.setAttribute("style", style.replace(/fill:\\s*[^;]+;?/g, "") + "; fill: " + fill);
      });
      return '<?xml version="1.0" encoding="utf-8"?>\\n' + new XMLSerializer().serializeToString(clone);
    };
    const downloadText = (filename, type, source) => {
      const blob = new Blob([source], { type });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    };
    const exportPng = (scale) => {
      const svg = viewer.querySelector("svg");
      const source = exportedSvgSource();
      if (!svg || !source) {
        return;
      }
      const viewBox = (svg.getAttribute("viewBox") || "").split(/\\s+/).map(Number);
      const width = viewBox.length === 4 ? viewBox[2] : svg.clientWidth || 1200;
      const height = viewBox.length === 4 ? viewBox[3] : svg.clientHeight || 700;
      const image = new Image();
      const blobUrl = URL.createObjectURL(new Blob([source], { type: "image/svg+xml;charset=utf-8" }));
      image.onload = () => {
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(width * scale));
        canvas.height = Math.max(1, Math.round(height * scale));
        const context = canvas.getContext("2d");
        if (!context) {
          URL.revokeObjectURL(blobUrl);
          return;
        }
        if (background.value !== "transparent") {
          context.fillStyle = "#ffffff";
          context.fillRect(0, 0, canvas.width, canvas.height);
        }
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        URL.revokeObjectURL(blobUrl);
        const link = document.createElement("a");
        link.href = canvas.toDataURL("image/png");
        link.download = "orca-molecule-standalone-4x-" + background.value + ".png";
        document.body.appendChild(link);
        link.click();
        link.remove();
      };
      image.onerror = () => URL.revokeObjectURL(blobUrl);
      image.src = blobUrl;
    };
    zoom.addEventListener("input", setZoomFromControl);
    background.addEventListener("change", applyBackground);
    labelMode.addEventListener("change", applyLabelMode);
    document.getElementById("fit").addEventListener("click", fitView);
    document.getElementById("center").addEventListener("click", centerView);
    document.getElementById("exportSvg").addEventListener("click", () => {
      downloadText("orca-molecule-standalone.svg", "image/svg+xml;charset=utf-8", exportedSvgSource());
    });
    document.getElementById("exportPng").addEventListener("click", () => exportPng(4));
    document.getElementById("reset3d").addEventListener("click", () => {
      sceneState.projection = standaloneScene?.projection || "free";
      sceneState.fitFrame = manifest.camera?.live_fit === false ? manifest.camera.fit_frame : null;
      if (!standaloneScene?.rotation_rad) {
        sceneState.rotation = { x: -0.78, y: 0.62, z: -0.22 };
      } else {
        sceneState.rotation = { ...standaloneScene.rotation_rad };
      }
      sceneState.velocity = { x: 0, y: 0, z: 0 };
      if (sceneState.frame !== null) {
        cancelAnimationFrame(sceneState.frame);
        sceneState.frame = null;
      }
      renderStandaloneScene();
    });
    const stopSceneSpin = () => {
      if (sceneState.frame !== null) {
        cancelAnimationFrame(sceneState.frame);
        sceneState.frame = null;
      }
      sceneState.velocity = { x: 0, y: 0, z: 0 };
    };
    const startSceneSpin = () => {
      if (!sceneAvailable) {
        return;
      }
      sceneState.projection = "free";
      if (Math.hypot(sceneState.velocity.x, sceneState.velocity.y, sceneState.velocity.z) < 0.0015) {
        sceneState.velocity = { x: 0, y: 0, z: 0 };
        return;
      }
      if (sceneState.frame !== null) {
        cancelAnimationFrame(sceneState.frame);
      }
      const step = () => {
        sceneState.rotation.x += sceneState.velocity.x;
        sceneState.rotation.y += sceneState.velocity.y;
        sceneState.rotation.z += sceneState.velocity.z;
        sceneState.velocity.x *= 0.92;
        sceneState.velocity.y *= 0.92;
        sceneState.velocity.z *= 0.92;
        renderStandaloneScene();
        if (Math.hypot(sceneState.velocity.x, sceneState.velocity.y, sceneState.velocity.z) < 0.0015) {
          sceneState.frame = null;
          sceneState.velocity = { x: 0, y: 0, z: 0 };
          return;
        }
        sceneState.frame = requestAnimationFrame(step);
      };
      sceneState.frame = requestAnimationFrame(step);
    };
    stage.addEventListener("wheel", (event) => {
      event.preventDefault();
      const oldZoom = state.zoom;
      const rect = stage.getBoundingClientRect();
      const focalX = event.clientX - rect.left - rect.width / 2;
      const focalY = event.clientY - rect.top - rect.height / 2;
      state.zoom = clamp(state.zoom * Math.exp(-event.deltaY * 0.001), 0.35, 4);
      const ratio = state.zoom / oldZoom;
      state.x = focalX - (focalX - state.x) * ratio;
      state.y = focalY - (focalY - state.y) * ratio;
      setView();
    }, { passive: false });
    stage.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) {
        return;
      }
      state.dragging = true;
      state.startX = event.clientX;
      state.startY = event.clientY;
      state.originX = state.x;
      state.originY = state.y;
      state.lastX = event.clientX;
      state.lastY = event.clientY;
      if (dragMode.value === "rotate") {
        stopSceneSpin();
      }
      stage.classList.add("grabbing");
      stage.setPointerCapture(event.pointerId);
    });
    stage.addEventListener("pointermove", (event) => {
      if (!state.dragging) {
        return;
      }
      if (dragMode.value === "rotate" && sceneAvailable) {
        sceneState.projection = "free";
        const dx = event.clientX - state.lastX;
        const dy = event.clientY - state.lastY;
        const roll = event.shiftKey ? dx * 0.006 : 0;
        sceneState.rotation.y += dx * 0.008;
        sceneState.rotation.x += dy * 0.008;
        sceneState.rotation.z += roll;
        sceneState.velocity = { x: dy * 0.0018, y: dx * 0.0018, z: roll * 0.18 };
        state.lastX = event.clientX;
        state.lastY = event.clientY;
        renderStandaloneScene();
        return;
      }
      state.x = state.originX + event.clientX - state.startX;
      state.y = state.originY + event.clientY - state.startY;
      setView();
    });
    const stopDrag = (event) => {
      state.dragging = false;
      stage.classList.remove("grabbing");
      if (stage.hasPointerCapture(event.pointerId)) {
        stage.releasePointerCapture(event.pointerId);
      }
      if (dragMode.value === "rotate") {
        startSceneSpin();
      }
    };
    stage.addEventListener("pointerup", stopDrag);
    stage.addEventListener("pointercancel", stopDrag);
    document.addEventListener("keydown", (event) => {
      if (event.key === "+" || event.key === "=") {
        state.zoom += 0.1;
        setView();
      } else if (event.key === "-") {
        state.zoom -= 0.1;
        setView();
      } else if (event.key === "0") {
        fitView();
      }
    });
    applyBackground();
    applyLabelMode();
    setView();
  </script>
</body>
</html>`;
}

function escapeHtml(value: string) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function filterRows(rows: Record<string, unknown>[], filter: string) {
  const query = filter.trim().toLowerCase();
  if (!query) {
    return rows;
  }
  return rows.filter((row) =>
    Object.values(row).some((value) => shortValue(value).toLowerCase().includes(query))
  );
}

function isComplexValue(value: unknown) {
  return Array.isArray(value) || isPlainObject(value);
}
