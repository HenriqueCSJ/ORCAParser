import { useRef, useState } from "react";
import { collectColumns, downloadCsv, downloadFile, safeFileName } from "./workbenchShared";
import { serializeSvgElementForExport } from "./workbenchSvgExport";

/** Place inside the same .primary-chart as one SVG. Data must describe that plot. */
export function PlotExportMenu({ filename, data, settings = {} }: {
  filename: string;
  data?: Record<string, unknown>[];
  settings?: Record<string, unknown>;
}) {
  const anchor = useRef<HTMLDivElement>(null);
  const [error, setError] = useState("");
  const [scale, setScale] = useState(2);
  const [background, setBackground] = useState<"white" | "transparent">("white");
  const [busy, setBusy] = useState(false);
  const name = () => {
    const job = document.querySelector<HTMLElement>("[data-job-name]")?.dataset.jobName;
    return safeFileName(`${job ? `${job.replace(/\.[^.]+$/, "")}-` : ""}${filename}`);
  };
  async function exportFigure(format: "svg" | "png") {
    setError("");
    const figures = anchor.current?.closest(".primary-chart")?.querySelectorAll("svg");
    if (!figures || figures.length !== 1) {
      setError("Select a single plot before exporting.");
      return;
    }
    const svg = figures[0];
    const source = serializeSvgElementForExport(svg, { background });
    if (format === "svg") {
      downloadFile(`${name()}.svg`, "image/svg+xml;charset=utf-8", source);
      return;
    }
    setBusy(true);
    const url = URL.createObjectURL(new Blob([source], { type: "image/svg+xml" }));
    try {
      const image = new Image();
      await new Promise<void>((resolve, reject) => {
        image.onload = () => resolve();
        image.onerror = () => reject(new Error("The plot could not be converted to PNG. Try SVG."));
        image.src = url;
      });
      const box = svg.viewBox.baseVal;
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round((box.width || svg.clientWidth) * scale));
      canvas.height = Math.max(1, Math.round((box.height || svg.clientHeight) * scale));
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("PNG export is unavailable in this browser.");
      if (background === "white") { ctx.fillStyle = "white"; ctx.fillRect(0, 0, canvas.width, canvas.height); }
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value => value ? resolve(value) : reject(new Error("PNG export failed.")), "image/png"));
      const output = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = output; link.download = `${name()}.png`; link.click();
      setTimeout(() => URL.revokeObjectURL(output), 1000);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Figure export failed."); }
    finally { URL.revokeObjectURL(url); setBusy(false); }
  }
  return <div className="plot-export-controls" ref={anchor}>
    <details className="plot-export-menu">
      <summary>Export plot</summary>
      <div className="plot-export-options">
        <label>Background <select value={background} onChange={e => setBackground(e.target.value as typeof background)}><option value="white">White</option><option value="transparent">Transparent</option></select></label>
        <label>PNG scale <select value={scale} onChange={e => setScale(Number(e.target.value))}><option value={1}>1×</option><option value={2}>2×</option><option value={4}>4×</option></select></label>
        <button type="button" disabled={busy} onClick={() => void exportFigure("svg")}>SVG figure</button>
        <button type="button" disabled={busy} onClick={() => void exportFigure("png")}>PNG figure</button>
        {data && <button type="button" onClick={() => downloadCsv(`${name()}-data.csv`, data, collectColumns(data))}>Plotted data CSV</button>}
        <button type="button" onClick={() => downloadFile(`${name()}-settings.json`, "application/json", JSON.stringify({ ...settings, export: { background, png_scale: scale }, row_count: data?.length }, null, 2))}>Settings JSON</button>
      </div>
    </details>
    {error && <p role="alert" className="warning-line">{error}</p>}
  </div>;
}
