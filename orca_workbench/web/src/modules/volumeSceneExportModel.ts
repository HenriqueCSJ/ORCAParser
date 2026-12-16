import type { SharedVolumeScene } from "./volumeModel";

/** Keep source/channel identity with SVG and HTML exports without copying mesh buffers. */
export function volumeSceneExportMetadata(scene: SharedVolumeScene) {
  return {
    schema: "orca-workbench-volume-scene-v1",
    source: scene.source,
    legend: scene.legend ?? [],
    mapping_label: scene.mappingLabel ?? null,
    clip_plane: scene.clipPlane ?? null,
    show_grid: scene.showGrid ?? false,
    surfaces: scene.surfaces.map(surface => ({
      id: surface.id, color: surface.color, opacity: surface.opacity,
      visible: surface.visible !== false, wireframe: surface.wireframe ?? false,
      mapped_vertex_colors: Boolean(surface.colors)
    }))
  };
}

export function volumeSceneDescription(scene: SharedVolumeScene): string {
  const layers = scene.source.layers;
  return layers?.length
    ? layers.map(layer => `${layer.field.label}; isovalue ${layer.isovalue} ${layer.field.units}`).join("; ")
    : `${scene.source.label}; isovalue ${scene.source.isovalue} ${scene.source.units}`;
}

function wrapLegendText(text: string, characters: number): string[] {
  const lines: string[] = [];
  let rest = text.trim();
  while (rest.length > characters) {
    const space = rest.lastIndexOf(" ", characters);
    const cut = space >= characters / 2 ? space : characters;
    lines.push(rest.slice(0, cut));
    rest = rest.slice(cut).trimStart();
  }
  if (rest || !lines.length) lines.push(rest);
  return lines;
}

/** Multi-orbital keys grow below the existing scene instead of overlapping it. */
export function volumeOverlayLegendLayout(scene: SharedVolumeScene, width: number, height: number) {
  if (!scene.source.layers) return null;
  const margin = 18, textInset = 12, gap = 20;
  const columns = width >= 580 ? 2 : 1;
  const columnWidth = (width - margin * 2 - (columns - 1) * gap) / columns;
  const characters = Math.max(8, Math.floor((columnWidth - textInset) / 7));
  const count = scene.source.layers.length;
  const header = `${count} orbital ${count === 1 ? "amplitude" : "amplitudes"} · |ψ| = ${scene.source.isovalue} ${scene.source.units}`;
  const headerLines = wrapLegendText(header, Math.max(8, Math.floor((width - margin * 2) / 8)));
  const entries = scene.legend ?? [];
  const laidOut: Array<{ color: string; label: string; lines: string[]; x: number; y: number; maxTextWidth: number }> = [];
  let cursor = 41 + (headerLines.length - 1) * 17;
  for (let start = 0; start < entries.length; start += columns) {
    const row = entries.slice(start, start + columns).map(entry => ({ ...entry, lines: wrapLegendText(entry.label, characters) }));
    row.forEach((entry, index) => laidOut.push({ ...entry, x: margin + index * (columnWidth + gap), y: cursor, maxTextWidth: columnWidth - textInset }));
    cursor += Math.max(...row.map(entry => entry.lines.length)) * 15 + 5;
  }
  const footerHeight = Math.max(50, cursor + 7);
  return { top: height - 58, height: footerHeight, sceneHeight: height + footerHeight - 50, headerLines, entries: laidOut };
}
