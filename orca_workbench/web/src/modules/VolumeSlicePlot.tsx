import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { GeometryAtom, GeometryBond } from "../workbenchDomain";
import { decodeVolumeSamples, volumeColor, volumeNumber } from "./volumeModel";
import type { VolumePalette, VolumeSlice } from "./volumeModel";
import { MoleculeProjectedGeometryLayer } from "./MoleculeProjectedGeometryLayer";
import { downloadFile } from "./workbenchShared";
import {
  buildVolumeSlicePlane, volumeSliceContours, volumeSliceProbe, volumeSliceScreenPoint, volumeSliceWorldPoint,
  volumeSliceViewPlane, volumeSliceProjectPoint, volumeSliceInSlab, volumeSliceColorFraction, volumeSliceLegendValue,
  volumeSliceContourLevels, volumeSliceProfile, volumeSliceWrapText, volumeSliceRangeStats, volumeSliceSameFrame,
  volumeSliceLineProfile, volumeSliceGridPoint, volumeSliceContourLabels
} from "./volumeSliceModel";
import type { SliceColorScale, SliceView, SliceGridPoint } from "./volumeSliceModel";
import "./volumeSlicePlot.css";

const INITIAL_VIEW: SliceView = { zoom: 1, panX: 0, panY: 0 };
const EMPTY_ATOMS: GeometryAtom[] = [], EMPTY_BONDS: GeometryBond[] = [];
export type VolumeSlicePlotProps = {
  slice: VolumeSlice; palette: VolumePalette; low: number; high: number; grid: boolean; contours: boolean; cutoff: number; label: string;
  atoms?: GeometryAtom[]; bonds?: GeometryBond[]; showMolecule?: boolean; showAtomLabels?: boolean; slabThickness?: number;
  contourLevels?: number[]; zeroContour?: boolean; displayMode?: "heatmap" | "contours" | "both";
  colorScale?: SliceColorScale; asinhSoftening?: number; planeLabel?: string; pending?: boolean;
  onViewChange?: (state: Record<string, unknown>) => void;
};

export function VolumeSlicePlot({ slice, palette, low, high, grid, contours, cutoff, label,
  atoms = EMPTY_ATOMS, bonds = EMPTY_BONDS, showMolecule = false, showAtomLabels = true, slabThickness = .5,
  contourLevels, zeroContour = false, displayMode, colorScale = "linear", asinhSoftening, planeLabel, onViewChange, pending = false
}: VolumeSlicePlotProps) {
  const uniqueId = useId().replace(/:/g, ""), clipId = `volumeSliceClip-${uniqueId}`, fieldClipId = `volumeSliceField-${uniqueId}`, gradientId = `volumeSliceScale-${uniqueId}`, maskId = `volumeSliceMask-${uniqueId}`;
  const plotHost = useRef<HTMLDivElement>(null);
  const [availableWidth, setAvailableWidth] = useState(680);
  useEffect(() => {
    const host = plotHost.current; if (!host) return;
    const update = (width: number) => { if (width > 0) setAvailableWidth(previous => Math.abs(previous - width) >= 1 ? width : previous); };
    update(host.getBoundingClientRect().width);
    const observer = new ResizeObserver(entries => update(entries[0].contentRect.width)); observer.observe(host);
    return () => observer.disconnect();
  }, []);
  const decoded = useMemo(() => { try { return { values: decodeVolumeSamples(slice.values, slice.value_dtype), error: "" }; } catch { return { values: new Float32Array(), error: "The section samples could not be decoded." }; } }, [slice.values, slice.value_dtype]);
  const values = decoded.values;
  const rangeStats = useMemo(() => volumeSliceRangeStats(values, low, high), [values, low, high]);
  const missingSamples = rangeStats.missing;
  const geometry = useMemo(() => buildVolumeSlicePlane(slice.corners_angstrom ?? [], availableWidth), [slice.corners_angstrom, availableWidth]);
  const base = geometry.ok ? geometry.plane : null;
  const validSamples = Number.isInteger(slice.width) && Number.isInteger(slice.height) && slice.width > 1 && slice.height > 1 && values.length === slice.width * slice.height;
  const [view, setView] = useState<SliceView>(INITIAL_VIEW);
  const [tool, setTool] = useState<"inspect" | "pan" | "line">("inspect");
  const [probe, setProbe] = useState<{ col: number; row: number } | null>(null);
  const [hoverPoint, setHoverPoint] = useState<{ x: number; y: number } | null>(null);
  const [pinned, setPinned] = useState(false);
  const [profileDirection, setProfileDirection] = useState<"u" | "v" | "line">("u");
  const [profileOpen, setProfileOpen] = useState(false);
  const [profilePoints, setProfilePoints] = useState<SliceGridPoint[]>([]);
  const [profileSamples, setProfileSamples] = useState("160");
  const [labelContours, setLabelContours] = useState(true);
  const drag = useRef<{ x: number; y: number; view: SliceView } | null>(null);
  const plane = useMemo(() => base ? volumeSliceViewPlane(base, view) : null, [base, view]);
  const previousSlice = useRef(slice);
  useEffect(() => {
    if (!volumeSliceSameFrame(previousSlice.current, slice)) {
      setView(INITIAL_VIEW); setProbe(null); setPinned(false); setProfilePoints([]); setTool("inspect");
    } else if (!pinned) setProbe(null);
    previousSlice.current = slice; setHoverPoint(null);
    // A pinned row/column follows the new plane; its world position is recomputed.
    // Pin/unpin alone must not trigger plane-change cleanup.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [slice]);
  useEffect(() => { setHoverPoint(null); }, [view, availableWidth]);
  useEffect(() => { onViewChange?.({ zoom: view.zoom, view_width_svg: base?.viewWidth ?? null, pan_svg_units: [view.panX, view.panY], interaction: tool,
    probe: probe && base ? { column: probe.col, row: probe.row, point_angstrom: volumeSliceWorldPoint(base, probe.col / (slice.width - 1), probe.row / (slice.height - 1)), pinned } : null,
    profile: { direction: profileDirection, open: profileOpen, ...(profileDirection === "line" ? { endpoints_grid: profilePoints, samples: Number(profileSamples), interpolation: "bilinear retained section samples" } : {}) },
    contour_labels: labelContours, color_clipping: rangeStats, axis_metric: "orthonormal plane distances; u follows the first grid axis" });
  }, [view, tool, probe, pinned, base, slice.width, slice.height, profileDirection, profileOpen, profilePoints, profileSamples, labelContours, rangeStats, onViewChange]);
  const mode = displayMode ?? (contours ? "both" : "heatmap");
  const softening = asinhSoftening ?? Math.max(Number.MIN_VALUE, Math.max(Math.abs(low), Math.abs(high)) * .01);
  const validScale = colorScale !== "asinh" || Number.isFinite(softening) && softening > 0;
  const colorAt = (value: number) => volumeColor(volumeSliceColorFraction(value, low, high, colorScale, softening, palette === "balance"), 0, 1, palette);
  // Commit raster, contours, coordinates and label together. An effect would
  // briefly paint the previous plane's raster under the next plane's metadata.
  const raster = useMemo(() => {
    if (!validSamples || !geometry.ok || !validScale || !(high > low) || !Number.isFinite(low) || !Number.isFinite(high)) return null;
    const canvas = document.createElement("canvas"); canvas.width = slice.width; canvas.height = slice.height;
    const context = canvas.getContext("2d"); if (!context) return null;
    const pixels = context.createImageData(slice.width, slice.height);
    values.forEach((value, index) => {
      const row = Math.floor(index / slice.width), col = index % slice.width;
      const offset = ((slice.height - 1 - row) * slice.width + col) * 4;
      if (Number.isFinite(value)) pixels.data.set([...volumeColor(volumeSliceColorFraction(value, low, high, colorScale, softening, palette === "balance"), 0, 1, palette), 255], offset);
    });
    context.putImageData(pixels, 0, 0); return canvas.toDataURL("image/png");
  }, [slice.width, slice.height, values, palette, low, high, validSamples, geometry.ok, colorScale, softening, validScale]);
  const levels = useMemo(() => volumeSliceContourLevels(contourLevels, cutoff, zeroContour), [contourLevels, cutoff, zeroContour]);
  const contourSegments = useMemo(() => mode === "heatmap" || !validSamples ? [] : levels.map(level => ({ level, segments: volumeSliceContours(values, slice.width, slice.height, level) })), [mode, validSamples, levels, values, slice.width, slice.height]);
  const contourLabels = useMemo(() => plane && labelContours ? volumeSliceContourLabels(contourSegments.map(path => ({ ...path, text: volumeNumber(path.level) })), plane, slice.width, slice.height) : [], [plane, labelContours, contourSegments, slice.width, slice.height]);
  const projectedAtoms = useMemo(() => {
    if (!base || !showMolecule) return [];
    return atoms.flatMap(atom => {
      const projection = volumeSliceProjectPoint(base, [atom.xAng, atom.yAng, atom.zAng]);
      return projection && volumeSliceInSlab(projection.signedDistance, slabThickness) && projection.u >= 0 && projection.u <= 1 && projection.v >= 0 && projection.v <= 1 ? [{ atom, ...projection }] : [];
    });
  }, [base, atoms, showMolecule, slabThickness]);
  const projectedMolecule = useMemo(() => !plane ? [] : projectedAtoms.map(item => ({
    atom: item.atom, ...volumeSliceScreenPoint(plane, item.u, item.v), depth: 0.5, radius: 4
  })), [plane, projectedAtoms]);
  const distanceByRow = useMemo(() => new Map(projectedAtoms.map(item => [item.atom.row, item.signedDistance])), [projectedAtoms]);
  const profile = useMemo(() => !base ? [] : profileDirection === "line" ? profilePoints.length === 2 ? volumeSliceLineProfile(values, slice.width, slice.height, base, profilePoints[0], profilePoints[1], Number(profileSamples)) : []
    : probe && pinned ? volumeSliceProfile(values, slice.width, slice.height, base, probe, profileDirection) : [], [base, probe, pinned, values, slice.width, slice.height, profileDirection, profilePoints, profileSamples]);
  const profileFinite = profile.map(sample => sample.value).filter(Number.isFinite);
  const profileLow = profileFinite.length ? profileFinite.reduce((a, b) => Math.min(a, b), Infinity) : 0, profileHigh = profileFinite.length ? profileFinite.reduce((a, b) => Math.max(a, b), -Infinity) : 1;
  const profilePadding = profileHigh === profileLow ? Math.max(Math.abs(profileHigh) * .05, 1e-12) : (profileHigh - profileLow) * .06;
  const error = slice.width === 1 || slice.height === 1 ? "This section contains only one row or column. A two-dimensional map needs at least 2 × 2 samples; use another section or export the samples."
    : !geometry.ok ? geometry.reason : decoded.error || (!validSamples ? "The section must contain a complete grid of at least 2 × 2 samples."
    : !Number.isFinite(low) || !Number.isFinite(high) || !Number.isFinite(high - low) || high < low ? "The color scale needs a finite minimum below its maximum."
    : high === low ? `The display interval is zero at ${volumeNumber(low)} ${slice.units}. A constant field still needs an explicit nonzero color-scale interval.`
    : !validScale ? "Asinh scaling needs a finite positive linear width in the field's units."
    : showMolecule && (!Number.isFinite(slabThickness) || slabThickness < 0) ? "Molecular context needs a finite, nonnegative slab thickness in angstrom."
    : missingSamples === values.length ? "This section contains no finite field samples." : "");
  if (error || !plane || !base) return <div ref={plotHost} className="volume-slice-plot" role="status"><p>{error}</p></div>;
  const bottom = base.top + base.height;
  const notes = [(colorScale === "asinh" ? `Asinh · linear width ${volumeNumber(softening)} ${slice.units}` : "Linear color scale") + (mode !== "contours" ? " · nearest samples" : ""),
    `Section range: ${volumeNumber(rangeStats.minimum ?? undefined)} to ${volumeNumber(rangeStats.maximum ?? undefined)} ${slice.units}`,
    ...(mode !== "contours" ? [`Color clipping: ${rangeStats.below} below ${volumeNumber(low)} · ${rangeStats.above} above ${volumeNumber(high)} · ${rangeStats.finite} finite samples; values unchanged`] : []),
    ...(mode !== "heatmap" ? [`Contours: ${levels.map(volumeNumber).join(", ")} ${slice.units}`, "Bilinear contours · negative dashed · positive solid · zero dotted"] : []),
    ...(showMolecule ? [`Near-plane: ${projectedAtoms.length} atoms · ±${volumeNumber(slabThickness / 2)} Å · inferred bonds dashed`] : []),
    ...(missingSamples ? [`Grey: ${missingSamples} unavailable samples`] : [])];
  const noteLines = notes.flatMap(text => volumeSliceWrapText(text, Math.floor((base.viewWidth - 32) / 5.2)));
  const unitLines = volumeSliceWrapText(`Field value / ${slice.units}`, Math.floor((base.viewWidth - 32) / 6));
  const scaleTop = bottom + 80 + (unitLines.length - 1) * 14;
  const viewHeight = scaleTop + 55 + noteLines.length * 14;
  const screen = (u: number, v: number) => volumeSliceScreenPoint(plane, u, v);
  const polygon = [screen(0, 0), screen(1, 0), screen(1, 1), screen(0, 1)].map(point => `${point.x},${point.y}`).join(" ");
  const imageOrigin = screen(0, 1), imageTransform = `matrix(${plane.u.x} ${plane.u.y} ${-plane.v.x} ${-plane.v.y} ${imageOrigin.x} ${imageOrigin.y})`;
  const scaleWidth = Math.min(460, base.viewWidth - 60), scaleLeft = (base.viewWidth - scaleWidth) / 2;
  const point = probe ? volumeSliceWorldPoint(base, probe.col / (slice.width - 1), probe.row / (slice.height - 1)) : null;
  const inspectionPoint = hoverPoint ?? (probe ? screen(probe.col / (slice.width - 1), probe.row / (slice.height - 1)) : null);
  const nearestAtom = inspectionPoint ? projectedAtoms.map(item => ({ ...item, distanceOnScreen: Math.hypot(screen(item.u, item.v).x - inspectionPoint.x, screen(item.u, item.v).y - inspectionPoint.y) })).filter(item => item.distanceOnScreen <= 12).sort((a, b) => a.distanceOnScreen - b.distanceOnScreen)[0] : null;
  const legendValue = (fraction: number) => volumeSliceLegendValue(fraction, low, high, colorScale, softening, palette === "balance");
  const eventPoint = (event: React.PointerEvent<SVGRectElement> | React.MouseEvent<SVGRectElement>) => {
    const matrix = event.currentTarget.ownerSVGElement?.getScreenCTM();
    return matrix ? new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse()) : null;
  };
  const zoom = (factor: number) => setView(previous => ({ ...previous, zoom: Math.max(1, Math.min(16, previous.zoom * factor)) }));
  const downloadProfile = () => {
    const unit = `"${slice.units.replace(/"/g, '""')}"`;
    const rows = [`distance_A,x_A,y_A,z_A,column,row,value,units${profileDirection === "line" ? ",sampling" : ""}`, ...profile.map(sample => [sample.distance, ...sample.point, sample.col, sample.row, Number.isFinite(sample.value) ? sample.value : "", unit, ...(profileDirection === "line" ? ["bilinear_section_grid"] : [])].join(","))];
    downloadFile(`section-profile-${profileDirection}.csv`, "text/csv", rows.join("\n"));
  };
  const titleLength = Math.floor((base.viewWidth - 28) / 7);
  const headerLines = volumeSliceWrapText(`${planeLabel ?? "Field section"} · grid angle ${base.angleDegrees.toFixed(2)}° · ${slice.width} × ${slice.height} samples`, Math.floor((base.viewWidth - 28) / 5.8));
  return <div ref={plotHost} className="volume-slice-plot">
    <div className="volume-section-toolbar">
      <div role="group" aria-label="Section interaction"><button type="button" aria-pressed={tool === "inspect"} onClick={() => setTool("inspect")}>Inspect samples</button><button type="button" aria-pressed={tool === "pan"} onClick={() => setTool("pan")}>Pan section</button></div>
      <div role="group" aria-label="Section magnification"><button type="button" aria-label="Zoom section out" disabled={view.zoom <= 1} onClick={() => zoom(1 / 1.5)}>−</button><output>{Math.round(view.zoom * 100)}%</output><button type="button" aria-label="Zoom section in" disabled={view.zoom >= 16} onClick={() => zoom(1.5)}>+</button><button type="button" aria-label="Reset section view" onClick={() => setView(INITIAL_VIEW)}>Reset view</button></div>
      <button type="button" disabled={!probe} onClick={() => setPinned(value => !value)}>{pinned ? "Unpin sample" : "Pin sample"}</button>
      {mode !== "heatmap" && <label className="volume-section-contour-label-toggle"><input aria-label="Label section contours" type="checkbox" checked={labelContours} onChange={event => setLabelContours(event.target.checked)} />Contour values</label>}
    </div>
    {tool === "line" && <div className="volume-section-pick-status" role="status">{profilePoints.length === 0 ? "Select endpoint A on the section." : "Select endpoint B on the section."}<button type="button" onClick={() => setTool("inspect")}>Stop picking</button></div>}
    <svg id="volumeSlicePlot" data-zoom={view.zoom} data-color-scale={colorScale} viewBox={`0 0 ${base.viewWidth} ${viewHeight}`} style={{ width: "100%", height: "auto", display: "block", fontFamily: "Inter, system-ui, sans-serif" }} role="img" aria-label={`${label}, two-dimensional field section; physical grid angle ${base.angleDegrees.toFixed(2)} degrees`}>
      <title>{`${label} · ${planeLabel ?? "Field section"} · ${slice.units} · physical distances in Å`}</title>
      <desc>{`${planeLabel ?? "Field section"}. ${notes.join(". ")}. Rulers use orthonormal in-plane distances; u follows the first grid axis.`}</desc>
      <defs><clipPath id={clipId}><rect x={base.left} y={base.top} width={base.width} height={base.height} /></clipPath><clipPath id={fieldClipId}><polygon points={polygon} /></clipPath><filter id={maskId} colorInterpolationFilters="sRGB"><feColorMatrix type="matrix" values="0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 1 0" /></filter><linearGradient id={gradientId}>{Array.from({ length: 65 }, (_, index) => <stop key={index} offset={`${index / 64 * 100}%`} stopColor={`rgb(${colorAt(legendValue(index / 64)).join(",")})`} />)}</linearGradient></defs>
      <rect width="100%" height="100%" fill="#ffffff" />
      <text x={base.viewWidth / 2} y="22" textAnchor="middle" fontSize="13" fontWeight="600" fill="#172638">{label.length > titleLength ? `${label.slice(0, titleLength - 1)}…` : label}</text>
      <text x={base.viewWidth / 2} y="41" textAnchor="middle" fontSize="11" fill="#526579">{headerLines.slice(0, 2).map((line, index) => <tspan key={index} x={base.viewWidth / 2} dy={index ? 14 : 0}>{line}{index === 1 && headerLines.length > 2 ? "…" : ""}</tspan>)}</text>
      <g clipPath={`url(#${clipId})`}>
        <rect x={base.left} y={base.top} width={base.width} height={base.height} fill="#edf0f3" />
        <polygon points={polygon} fill="#e0e5ea" />
        {raster && <g clipPath={`url(#${fieldClipId})`}><image data-volume-section-raster={mode !== "contours" ? "true" : undefined} data-volume-section-mask={mode === "contours" ? "true" : undefined} filter={mode === "contours" ? `url(#${maskId})` : undefined} href={raster} x={-.5 / (slice.width - 1)} y={-.5 / (slice.height - 1)} width={slice.width / (slice.width - 1)} height={slice.height / (slice.height - 1)} transform={imageTransform} preserveAspectRatio="none" style={{ imageRendering: "pixelated" }} /></g>}
        {grid && Array.from({ length: 11 }, (_, i) => <g key={i} stroke={mode === "contours" ? "#93a2b1" : "#ffffff"} strokeOpacity=".4" strokeWidth=".7"><line x1={screen(i / 10, 0).x} y1={screen(i / 10, 0).y} x2={screen(i / 10, 1).x} y2={screen(i / 10, 1).y} /><line x1={screen(0, i / 10).x} y1={screen(0, i / 10).y} x2={screen(1, i / 10).x} y2={screen(1, i / 10).y} /></g>)}
        {contourSegments.map(path => {
          const d = path.segments.map(segment => { const a = screen(segment.from.x / (slice.width - 1), segment.from.y / (slice.height - 1)), b = screen(segment.to.x / (slice.width - 1), segment.to.y / (slice.height - 1)); return `M${a.x.toFixed(3)},${a.y.toFixed(3)}L${b.x.toFixed(3)},${b.y.toFixed(3)}`; }).join("");
          const color = path.level < 0 ? "#316c9e" : path.level > 0 ? "#ad5425" : "#374858";
          return <g key={path.level} data-contour-level={path.level} fill="none" strokeLinejoin="round"><title>{`Contour ${volumeNumber(path.level)} ${slice.units}`}</title><path d={d} stroke="#ffffff" strokeOpacity=".8" strokeWidth="2.6" /><path d={d} stroke={color} strokeWidth={path.level === 0 ? 1.5 : 1.1} strokeDasharray={path.level < 0 ? "4 2" : path.level === 0 ? "2 2" : undefined} /></g>;
        })}
        {contourLabels.map(item => <text key={item.level} data-contour-label={item.level} x={item.x} y={item.y + 3.5} textAnchor="middle" fontSize="10" fontWeight="600" fill={item.level < 0 ? "#235d89" : item.level > 0 ? "#8f421a" : "#263746"} stroke="#ffffff" strokeWidth="3.5" paintOrder="stroke" strokeLinejoin="round" pointerEvents="none">{item.text}</text>)}
        {showMolecule && <g pointerEvents="none" aria-label={`Near-plane molecular projection, total slab thickness ${slabThickness} angstrom`}><MoleculeProjectedGeometryLayer
          className="volume-section-molecule"
          projected={projectedMolecule}
          bonds={bonds}
          width={base.viewWidth}
          height={viewHeight}
          bondAppearance={{ glyph: "line", stroke: "#536779", strokeWidth: 1.2, inferredDashArray: "3 2",
            underlay: { stroke: "#ffffff", opacity: .9, strokeWidth: 4 } }}
          atomAppearance={point => {
            const index = point.atom.row - 1;
            const signedDistance = distanceByRow.get(point.atom.row) ?? 0;
            return {
              glyph: "circle", stroke: "#ffffff", strokeWidth: 1.5,
              outerRadius: 4.5, outerStroke: "#34485a", outerStrokeWidth: .6,
              className: "volume-section-atom",
              dataAttributes: { "data-orca-index": index, "data-distance": signedDistance },
              title: `${index}-${point.atom.symbol}; signed distance ${signedDistance.toPrecision(5)} Å; near-plane projection`,
              label: showAtomLabels ? { text: `${index}-${point.atom.symbol}`, mode: "offset" } : undefined
            };
          }}
        /></g>}
        {probe && (() => { const u = probe.col / (slice.width - 1), v = probe.row / (slice.height - 1), p = screen(u, v), a = screen(u, 0), b = screen(u, 1), c = screen(0, v), d = screen(1, v); const path = `M${a.x},${a.y}L${b.x},${b.y}M${c.x},${c.y}L${d.x},${d.y}`; return <g pointerEvents="none" data-pinned-sample={pinned ? "true" : "false"}><path d={path} stroke="#ffffff" strokeWidth="2.4" /><path d={path} stroke="#253746" strokeWidth=".8" strokeDasharray="3 3" /><circle cx={p.x} cy={p.y} r="4" fill={pinned ? "#ffffff" : "none"} stroke="#253746" strokeWidth="1.4" /></g>; })()}
        {profileDirection === "line" && profilePoints.length > 0 && <g pointerEvents="none" data-section-profile-line="true">
          {profilePoints.length === 2 && (() => { const a = screen(profilePoints[0].col / (slice.width - 1), profilePoints[0].row / (slice.height - 1)), b = screen(profilePoints[1].col / (slice.width - 1), profilePoints[1].row / (slice.height - 1)); return <><line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#fff" strokeWidth="3.8" /><line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#233e50" strokeWidth="1.5" strokeDasharray="6 3" /></>; })()}
          {profilePoints.map((endpoint, index) => { const p = screen(endpoint.col / (slice.width - 1), endpoint.row / (slice.height - 1)); return <g key={index}><circle cx={p.x} cy={p.y} r="4" fill="#233e50" stroke="#fff" strokeWidth="1.5" /><text x={p.x + 7} y={p.y - 7} fill="#233e50" fontSize="11" fontWeight="600" stroke="#fff" strokeWidth="3" paintOrder="stroke">{index === 0 ? "A" : "B"}</text></g>; })}
        </g>}
      </g>
      {Array.from({ length: 6 }, (_, index) => {
        const x = base.left + base.width * index / 5, y = bottom - base.height * index / 5;
        const uDistance = (x - plane.origin.x) / plane.scale, vDistance = (plane.origin.y - y) / plane.scale;
        return <g key={index} fill="#334155" fontSize="10.5"><line x1={x} y1={bottom} x2={x} y2={bottom + 5} stroke="#64748b" /><text x={x} y={bottom + 19} textAnchor="middle">{volumeNumber(uDistance)}</text><line x1={base.left - 5} y1={y} x2={base.left} y2={y} stroke="#64748b" /><text x={base.left - 10} y={y + 3.5} textAnchor="end">{volumeNumber(vDistance)}</text></g>;
      })}
      <rect x={base.left} y={base.top} width={base.width} height={base.height} fill="transparent" stroke="#64748b" strokeWidth=".8" tabIndex={0} role="button" aria-label="Inspect section samples. Click to pin; arrow keys move between samples." style={{ cursor: tool === "pan" ? "grab" : "crosshair", touchAction: "none" }}
        onPointerDown={event => { if (tool !== "pan" && event.button !== 1 && !event.shiftKey) return; const p = eventPoint(event); if (p) { drag.current = { x: p.x, y: p.y, view }; event.currentTarget.setPointerCapture(event.pointerId); event.preventDefault(); } }}
        onPointerMove={event => { const p = eventPoint(event); if (!p) return; if (drag.current) setView({ ...drag.current.view, panX: drag.current.view.panX + p.x - drag.current.x, panY: drag.current.view.panY + p.y - drag.current.y }); else if (!pinned && tool === "inspect") { setProbe(volumeSliceProbe(plane, p, slice.width, slice.height)); setHoverPoint(p); } }}
        onPointerUp={event => { if (drag.current) { drag.current = null; event.currentTarget.releasePointerCapture(event.pointerId); } }} onPointerCancel={() => { drag.current = null; }}
        onClick={event => { if (event.shiftKey || pending) return; const p = eventPoint(event); if (tool === "line") { const next = p ? volumeSliceGridPoint(plane, p, slice.width, slice.height) : null; if (next) { if (profilePoints.length === 1) { setProfilePoints([profilePoints[0], next]); setTool("inspect"); } else setProfilePoints([next]); } return; } if (tool !== "inspect") return; const next = p ? volumeSliceProbe(plane, p, slice.width, slice.height) : null; if (next) { setProbe(next); setHoverPoint(p); setPinned(true); } }}
        onKeyDown={event => { setHoverPoint(null); if (event.key === "Escape") { setPinned(false); setProbe(null); return; } if (event.key === "Enter" || event.key === " ") { event.preventDefault(); if (probe) setPinned(value => !value); return; } if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return; event.preventDefault(); setProbe(previous => ({ col: Math.max(0, Math.min(slice.width - 1, (previous?.col ?? Math.floor(slice.width / 2)) + (event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0))), row: Math.max(0, Math.min(slice.height - 1, (previous?.row ?? Math.floor(slice.height / 2)) + (event.key === "ArrowDown" ? -1 : event.key === "ArrowUp" ? 1 : 0))) })); }} />
      <text x={base.left + base.width / 2} y={bottom + 38} textAnchor="middle" fontSize="11.5" fill="#334155">u / Å</text>
      <text x={base.left - 62} y={base.top + base.height / 2} textAnchor="middle" transform={`rotate(-90 ${base.left - 62} ${base.top + base.height / 2})`} fontSize="11.5" fill="#334155">{Math.abs(base.shear) > 1e-8 ? "v⊥ / Å" : "v / Å"}</text>
      <text x={base.viewWidth / 2} y={scaleTop - 12 - (unitLines.length - 1) * 14} textAnchor="middle" fontSize="11.5" fill="#24364b">{unitLines.map((line, index) => <tspan key={index} x={base.viewWidth / 2} dy={index ? 14 : 0}>{line}</tspan>)}</text>
      <rect x={scaleLeft} y={scaleTop} width={scaleWidth} height="12" fill={`url(#${gradientId})`} stroke="#718095" strokeWidth=".5" />
      {mode !== "contours" && rangeStats.below > 0 && <path data-color-clipping="below" d={`M${scaleLeft - 2},${scaleTop}L${scaleLeft - 11},${scaleTop + 6}L${scaleLeft - 2},${scaleTop + 12}Z`} fill={`rgb(${colorAt(low).join(",")})`} stroke="#526579" strokeWidth=".6"><title>{`${rangeStats.below} finite samples below ${volumeNumber(low)} ${slice.units}; displayed with the minimum color`}</title></path>}
      {mode !== "contours" && rangeStats.above > 0 && <path data-color-clipping="above" d={`M${scaleLeft + scaleWidth + 2},${scaleTop}L${scaleLeft + scaleWidth + 11},${scaleTop + 6}L${scaleLeft + scaleWidth + 2},${scaleTop + 12}Z`} fill={`rgb(${colorAt(high).join(",")})`} stroke="#526579" strokeWidth=".6"><title>{`${rangeStats.above} finite samples above ${volumeNumber(high)} ${slice.units}; displayed with the maximum color`}</title></path>}
      {Array.from({ length: 5 }, (_, index) => <g key={index}><line x1={scaleLeft + scaleWidth * index / 4} x2={scaleLeft + scaleWidth * index / 4} y1={scaleTop + 12} y2={scaleTop + 17} stroke="#526579" /><text data-color-tick={legendValue(index / 4)} x={scaleLeft + scaleWidth * index / 4} y={scaleTop + 30} textAnchor="middle" fontSize="10" fill="#334155">{volumeNumber(legendValue(index / 4))}</text></g>)}
      {noteLines.map((line, index) => <text key={index} x={base.viewWidth / 2} y={scaleTop + 50 + index * 14} textAnchor="middle" fontSize="10" fill="#526579">{line}</text>)}
    </svg>
    <div className="volume-section-readout" aria-live="polite">{probe && point ? <><strong>{pinned ? "Pinned sample" : "Nearest sample"} [{probe.col}, {probe.row}]</strong><span>({point.map(v => v.toFixed(4)).join(", ")}) Å</span><b>{Number.isFinite(values[probe.row * slice.width + probe.col]) ? volumeNumber(values[probe.row * slice.width + probe.col]) : "Outside available data"} {Number.isFinite(values[probe.row * slice.width + probe.col]) ? slice.units : ""}</b>{nearestAtom && <span>Projected {nearestAtom.atom.row - 1}-{nearestAtom.atom.symbol} · signed plane distance {nearestAtom.signedDistance >= 0 ? "+" : ""}{nearestAtom.signedDistance.toFixed(4)} Å</span>}</> : <span>Point to inspect a sample; click to pin. Pan with the Pan tool or Shift-drag.</span>}</div>
    <details className="volume-section-profile" open={profileOpen} onToggle={event => setProfileOpen(event.currentTarget.open)}>
      <summary>{profileDirection === "line" ? "Line profile between two points" : "Line profile through pinned sample"}</summary>
      <div className="volume-section-profile-tools">
        <label>Direction <select aria-label="Profile direction" value={profileDirection} onChange={event => { setProfileDirection(event.target.value as "u" | "v" | "line"); setTool("inspect"); }}><option value="u">Along grid u</option><option value="v">Along grid v</option><option value="line">Two points in this plane</option></select></label>
        <button type="button" disabled={pending || !profile.length} onClick={downloadProfile}>Profile data CSV</button>
      </div>
      {profileDirection === "line" ? <>
        <div className="volume-section-profile-tools"><button type="button" aria-pressed={tool === "line"} disabled={pending} onClick={() => { setProfilePoints([]); setTool("line"); }}>Pick two points on section</button>
          <label>Samples<input aria-label="Line profile samples" type="number" min="2" max="2048" step="1" value={profileSamples} onChange={event => setProfileSamples(event.target.value)} /></label></div>
        <div className="volume-section-profile-endpoints">{[0, 1].map(index => <div key={index}><strong>{index === 0 ? "A" : "B"}</strong><span>{profilePoints[index] ? `(${volumeSliceWorldPoint(base, profilePoints[index].col / (slice.width - 1), profilePoints[index].row / (slice.height - 1)).map(value => value.toFixed(4)).join(", ")}) Å` : "Choose a point"}</span><button type="button" disabled={pending || !pinned || !probe || index === 1 && !profilePoints[0]} onClick={() => { if (!probe) return; setProfilePoints(index === 0 ? [probe, ...profilePoints.slice(1)] : [profilePoints[0], probe]); setTool("inspect"); }}>Use pinned sample as {index === 0 ? "A" : "B"}</button></div>)}</div>
        <p>Bilinear interpolation of this section’s retained samples. Extra profile points add no spatial information; unavailable samples remain gaps. This line lies in the section plane.</p>
        {(!Number.isInteger(Number(profileSamples)) || Number(profileSamples) < 2 || Number(profileSamples) > 2048) && <p role="alert">Choose 2–2048 profile samples.</p>}
        {profilePoints.length === 2 && profilePoints[0].col === profilePoints[1].col && profilePoints[0].row === profilePoints[1].row && <p role="alert">Choose two different points for the line profile.</p>}
      </> : !pinned || !probe ? <p>Pin a sample to inspect a row or column without changing the field.</p> : <p>Retained section samples along grid {profileDirection}; values are unchanged by the color scale.</p>}
      {profile.length > 0 && profileFinite.length === 0 && <p role="status">This line contains no available field samples.</p>}
      {profileFinite.length > 0 && <svg viewBox={`0 0 ${base.viewWidth} 210`} role="img" aria-label={profileDirection === "line" ? "Field profile between points A and B" : `Field profile along grid ${profileDirection}`} style={{ width: "100%", display: "block", fontFamily: "Inter, system-ui, sans-serif" }}><rect width={base.viewWidth} height="210" fill="#ffffff" />{(() => { const ylo = profileLow - profilePadding, yhi = profileHigh + profilePadding, span = profile[profile.length - 1]?.distance ?? 1; const xy = (distance: number, value: number) => [84 + distance / span * (base.viewWidth - 106), 160 - (value - ylo) / (yhi - ylo) * 130]; let pen = false; const d = profile.map(sample => { if (!Number.isFinite(sample.value)) { pen = false; return ""; } const [x, y] = xy(sample.distance, sample.value), command = pen ? "L" : "M"; pen = true; return `${command}${x},${y}`; }).join(""); return <><path d={`M84,30V160H${base.viewWidth - 22}`} fill="none" stroke="#748595" /><path data-profile-values="true" d={d} fill="none" stroke="#355f79" strokeWidth="1.5" />{Array.from({ length: 5 }, (_, i) => <g key={i} fontSize="10" fill="#425769"><text x={84 + i / 4 * (base.viewWidth - 106)} y="178" textAnchor="middle">{volumeNumber(span * i / 4)}</text><text x="77" y={164 - i / 4 * 130} textAnchor="end">{volumeNumber(ylo + (yhi - ylo) * i / 4)}</text></g>)}<text x={(base.viewWidth + 62) / 2} y="200" fontSize="11" textAnchor="middle" fill="#334155">{profileDirection === "line" ? "Distance from A toward B" : `Distance along ${profileDirection}`} / Å</text><text x={(base.viewWidth + 62) / 2} y="17" fontSize="11" textAnchor="middle" fill="#334155">Field value / {slice.units}</text></>; })()}</svg>}
    </details>
  </div>;
}

