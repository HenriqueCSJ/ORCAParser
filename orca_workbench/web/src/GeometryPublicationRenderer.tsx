import { useEffect, useMemo, useState } from "react";
import {
  GeometryRenderOptions,
  GeometryRenderResponse,
  WorkbenchJob,
  getGeometryRenderers,
  renderGeometry
} from "./api";

const PRESETS = ["default", "flat", "paton", "pmol", "skeletal", "bubble", "vdw", "tube", "btube", "mtube", "wire", "graph"];

export function GeometryPublicationRenderer({ job }: { job: WorkbenchJob }) {
  const [preset, setPreset] = useState("pmol");
  const [hydrogenMode, setHydrogenMode] = useState<GeometryRenderOptions["hydrogen_mode"]>("auto");
  const [bondOrders, setBondOrders] = useState(true);
  const [interactions, setInteractions] = useState(true);
  const [showIndices, setShowIndices] = useState(false);
  const [rendererStatus, setRendererStatus] = useState<string>("Checking renderer...");
  const [availablePresets, setAvailablePresets] = useState(PRESETS);
  const [rendered, setRendered] = useState<GeometryRenderResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const svgUri = useMemo(() => rendered?.svg ? `data:image/svg+xml;charset=utf-8,${encodeURIComponent(rendered.svg)}` : "", [rendered]);

  useEffect(() => {
    async function loadRendererStatus() {
      try {
        const status = await getGeometryRenderers();
        const xyzrender = status.renderers.find((renderer) => renderer.id === "xyzrender");
        if (!xyzrender) {
          setRendererStatus("xyzrender renderer is not registered.");
          return;
        }
        setAvailablePresets(xyzrender.presets.length ? xyzrender.presets : PRESETS);
        setRendererStatus(
          xyzrender.available
            ? `xyzrender ${xyzrender.version ?? ""}`.trim()
            : `Optional renderer not installed. ${xyzrender.install_hint}`
        );
      } catch (statusError) {
        setRendererStatus(statusError instanceof Error ? statusError.message : String(statusError));
      }
    }
    loadRendererStatus();
  }, []);

  async function handleRender() {
    setLoading(true);
    setError("");
    try {
      const response = await renderGeometry(job.id, {
        renderer: "xyzrender",
        preset,
        hydrogen_mode: hydrogenMode,
        bond_orders: bondOrders,
        interactions,
        show_indices: showIndices,
        transparent: true
      });
      setRendered(response);
      if (!response.available) {
        setError(response.error || "xyzrender is unavailable.");
      }
    } catch (renderError) {
      setError(renderError instanceof Error ? renderError.message : String(renderError));
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="publication-render-panel">
      <div className="canvas-toolbar compact-toolbar">
        <div>
          <p className="eyebrow">Publication renderer</p>
          <h3>xyzrender SVG</h3>
        </div>
        <button type="button" onClick={handleRender} disabled={loading}>
          {loading ? "Rendering..." : "Render SVG"}
        </button>
      </div>
      <div className="publication-control-grid">
        <label className="inline-toggle" title="Use xyzrender bond-order-aware rendering when available">
          <input type="checkbox" checked={bondOrders} onChange={(event) => setBondOrders(event.target.checked)} />
          Bond orders
        </label>
        <label className="inline-toggle" title="Enable xyzrender intermolecular/NCI interaction detection">
          <input type="checkbox" checked={interactions} onChange={(event) => setInteractions(event.target.checked)} />
          Intermolecular
        </label>
        <label>
          Preset
          <select value={preset} onChange={(event) => setPreset(event.target.value)}>
            {availablePresets.map((item) => <option key={item} value={item}>{item}</option>)}
          </select>
        </label>
        <label>
          Hydrogens
          <select value={hydrogenMode} onChange={(event) => setHydrogenMode(event.target.value as GeometryRenderOptions["hydrogen_mode"])}>
            <option value="auto">auto</option>
            <option value="all">all</option>
            <option value="none">none</option>
          </select>
        </label>
        <label className="inline-toggle">
          <input type="checkbox" checked={showIndices} onChange={(event) => setShowIndices(event.target.checked)} />
          Indices
        </label>
      </div>
      <div className="plot-readout">
        {rendererStatus}
      </div>
      {error && <div className="empty-state small">{error}</div>}
      {rendered?.available && rendered.svg && (
        <div className="publication-render-output">
          <img src={svgUri} alt="xyzrender publication molecule render" />
          <div className="canvas-toolbar compact-toolbar">
            <span className="quiet-text">
              {rendered.atom_count} atom(s), {rendered.bond_orders ? "bond orders on" : "bond orders off"}, {rendered.interactions ? "interactions on" : "interactions off"}
            </span>
            <button type="button" onClick={() => downloadSvg(rendered.svg, `${job.name || "orca-geometry"}.xyzrender.svg`)}>
              Download SVG
            </button>
          </div>
          {rendered.provenance && <div className="plot-readout">{rendered.provenance}</div>}
          {rendered.warnings.map((warning) => <div className="empty-state small" key={warning}>{warning}</div>)}
        </div>
      )}
    </section>
  );
}

function downloadSvg(svg: string, filename: string) {
  const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename.replace(/[\\/:*?"<>|]+/g, "-");
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
