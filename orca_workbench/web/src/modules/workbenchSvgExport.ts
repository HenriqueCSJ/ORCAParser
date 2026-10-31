import { clamp } from "./workbenchShared";
import { withMaterializedMoleculeScene } from "./moleculeSceneExport";

export type SvgExportBackground = "white" | "transparent";

export type SvgExportOptions = {
  background?: SvgExportBackground;
  rasterScale?: number;
};

const SVG_EXPORT_STYLE_PROPERTIES = [
  "fill",
  "stroke",
  "stroke-width",
  "stroke-dasharray",
  "stroke-linecap",
  "stroke-linejoin",
  "opacity",
  "filter",
  "font-family",
  "font-size",
  "font-style",
  "font-weight",
  "letter-spacing",
  "paint-order",
  // Preserve sample-cell rendering in embedded scientific rasters.
  "image-rendering",
  "text-anchor"
];

export function downloadSvgElement(elementId: string, filename: string) {
  const svg = document.getElementById(elementId);
  if (!(svg instanceof SVGElement)) {
    return;
  }
  const source = serializeSvgElementForExport(svg);
  const blob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function downloadSvgElementAsPng(elementId: string, filename: string, scale = 2, options: SvgExportOptions = {}) {
  const svg = document.getElementById(elementId);
  if (!(svg instanceof SVGElement)) {
    return;
  }
  const background = options.background ?? "white";
  const source = serializeSvgElementForExport(svg, { background, rasterScale: clamp(scale, 1, 8) });
  const svgBlob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(svgBlob);
  const image = new Image();
  image.onload = () => {
    const viewBox = svg.getAttribute("viewBox")?.split(/\s+/).map(Number);
    const width = viewBox && viewBox.length === 4 ? viewBox[2] : svg.clientWidth || 1200;
    const height = viewBox && viewBox.length === 4 ? viewBox[3] : svg.clientHeight || 700;
    const safeScale = clamp(scale, 1, 8);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * safeScale));
    canvas.height = Math.max(1, Math.round(height * safeScale));
    const context = canvas.getContext("2d");
    if (!context) {
      URL.revokeObjectURL(url);
      return;
    }
    if (background !== "transparent") {
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, canvas.width, canvas.height);
    }
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    URL.revokeObjectURL(url);
    const pngUrl = canvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = pngUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };
  image.onerror = () => URL.revokeObjectURL(url);
  image.src = url;
}

export function serializeSvgElementForExport(svg: SVGElement, options: SvgExportOptions = {}) {
  return withMaterializedMoleculeScene(svg, () => {
    const clone = svg.cloneNode(true) as SVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    inlineSvgExportStyles(svg, clone);
    applySvgExportBackground(clone, options.background);
    const viewBox = clone.getAttribute("viewBox")?.split(/\s+/).map(Number);
    if (viewBox && viewBox.length === 4) {
      clone.setAttribute("width", String(viewBox[2]));
      clone.setAttribute("height", String(viewBox[3]));
    }
    const source = new XMLSerializer().serializeToString(clone);
    return `<?xml version="1.0" encoding="utf-8"?>\n${source}`;
  }, options.rasterScale ?? 1);
}

function applySvgExportBackground(svg: SVGElement, background: SvgExportOptions["background"]) {
  if (!background) {
    return;
  }
  const fill = background === "transparent" ? "transparent" : "#ffffff";
  svg.style.background = "transparent";
  for (const node of Array.from(svg.querySelectorAll(".molecule-bg, .chart-bg, .epr-field-bg"))) {
    if (node instanceof SVGElement) {
      node.setAttribute("fill", fill);
      const style = node.getAttribute("style");
      node.setAttribute("style", `${style ? `${style}; ` : ""}fill: ${fill}`);
    }
  }
  if (background === "white") {
    const box = svg.getAttribute("viewBox")?.split(/\s+/).map(Number);
    const backdrop = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    backdrop.setAttribute("x", String(box?.[0] ?? 0));
    backdrop.setAttribute("y", String(box?.[1] ?? 0));
    backdrop.setAttribute("width", box?.length === 4 ? String(box[2]) : "100%");
    backdrop.setAttribute("height", box?.length === 4 ? String(box[3]) : "100%");
    backdrop.setAttribute("fill", "#ffffff");
    svg.insertBefore(backdrop, svg.firstChild);
  }
}

function inlineSvgExportStyles(sourceRoot: SVGElement, targetRoot: SVGElement) {
  const sourceElements = [sourceRoot, ...Array.from(sourceRoot.querySelectorAll("*"))];
  const targetElements = [targetRoot, ...Array.from(targetRoot.querySelectorAll("*"))];
  sourceElements.forEach((sourceElement, index) => {
    const targetElement = targetElements[index] as SVGElement | undefined;
    if (!targetElement) {
      return;
    }
    const computed = window.getComputedStyle(sourceElement);
    const style = SVG_EXPORT_STYLE_PROPERTIES
      .map((property) => `${property}: ${computed.getPropertyValue(property)}`)
      .join("; ");
    targetElement.setAttribute("style", style);
  });
}
