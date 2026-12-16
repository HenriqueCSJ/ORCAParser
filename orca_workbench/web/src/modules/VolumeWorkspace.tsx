import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { GeometryAtom, MoleculeProjection } from "../workbenchDomain";
import { MoleculeViewer } from "./MoleculeViewer";
import { inferDisplayGeometryBonds } from "./moleculeConnectivity";
import { VolumeSlicePlot } from "./VolumeSlicePlot";
import { VolumeSectionControls, VolumeSectionNavigation } from "./VolumeSectionControls";
import { VolumeSurfaceControls } from "./VolumeSurfaceControls";
import { OrbitalSceneControls } from "./OrbitalSceneControls";
import { orbitalColorIndex, orbitalIdentityLabel, orbitalOverlayIssue, orbitalPhasePair } from "./orbitalSceneModel";
import { useOrbitalOverlays } from "./useOrbitalOverlays";
import { suggestedSurfaceCutoff } from "./volumeSurfaceModel";
import { buildSectionDefinition, initialSectionPlacement, parseSectionContours } from "./volumeSectionModel";
import { createVolumeSectionLoader, EMPTY_SECTION_STATE } from "./volumeSectionLoader";
import { VolumeGenerationControls } from "./VolumeGenerationControls";
import { VolumeGenerationStatus, volumeGenerationActive } from "./VolumeGenerationStatus";
import type { VolumeGenerationActivity } from "./volumeGenerationModel";
import { downloadFile } from "./workbenchShared";
import { downloadSvgElement, downloadSvgElementAsPng } from "./workbenchSvgExport";
import {
  decodeVolumeFloat32, decodeVolumeSamples, decodeVolumeUint32, volumeAtoms, volumeGridCorners, volumeNumber,
  volumeRequest, volumeVertexColors, volumeColorGradient, volumeDisplayDefaults, volumeDisplayRange, VOLUME_SIGN_COLORS
} from "./volumeModel";
import type { SharedVolumeScene, VolumeMetadata, VolumeMeshResult, VolumePalette, VolumeRangeMode, VolumeSlice } from "./volumeModel";
import "./volumeWorkspace.css";

const fieldKinds = [
  ["electron-density", "Electron density", "e/bohr^3"], ["spin-density", "Spin density", "e/bohr^3"],
  ["orbital", "Orbital amplitude", "bohr^-3/2"], ["esp", "Electrostatic potential", "hartree/e"],
  ["difference-density", "Density difference", "e/bohr^3"], ["unknown", "Other scalar field", "unknown"]
];
// Preserve loaded session fields when moving between Workbench instruments.
const volumeSession = {
  fields: [] as VolumeMetadata[], activeId: "", overlayIds: [] as string[], activeSurfaceVisible: true,
  cutoff: "0.002", sign: "positive", opacity: .48, positive: VOLUME_SIGN_COLORS.positive, negative: VOLUME_SIGN_COLORS.negative, showPositive: true, showNegative: true
};

export function VolumeWorkspace({ linkedPaths = [], jobId, resultRevision, hasSavedDensity = false }: {
  linkedPaths?: string[]; jobId?: string | null; resultRevision?: number; hasSavedDensity?: boolean;
}) {
  const [fields, setFields] = useState<VolumeMetadata[]>(volumeSession.fields);
  const [activeId, setActiveId] = useState(volumeSession.activeId);
  const [overlayIds, setOverlayIds] = useState<string[]>(volumeSession.overlayIds);
  const [activeSurfaceVisible, setActiveSurfaceVisible] = useState(volumeSession.activeSurfaceVisible);
  const generationScene = useRef<{ ticket: number; field: VolumeMetadata } | null>(null);
  const [secondId, setSecondId] = useState("");
  const [mappingId, setMappingId] = useState("");
  const [path, setPath] = useState("");
  const [kind, setKind] = useState("unknown");
  const [units, setUnits] = useState("unknown");
  const [label, setLabel] = useState("");
  const [error, setError] = useState("");
  const [meshError, setMeshError] = useState("");
  const [busy, setBusy] = useState("");
  const [panel, setPanel] = useState("Sources");
  const [sourceMode, setSourceMode] = useState(() => jobId ? "generate" : "import");
  const [sourceRecovery, setSourceRecovery] = useState<"import" | "generate" | null>(null);
  const [generationActivity, setGenerationActivity] = useState<VolumeGenerationActivity | null>(null);
  const activity = generationActivity?.jobId === (jobId ?? null)
    && generationActivity.resultRevision === resultRevision ? generationActivity : null;
  const generating = volumeGenerationActive(activity);
  const [view, setView] = useState("3d");
  const [controlsOpen, setControlsOpen] = useState(true);
  const [fullscreen, setFullscreen] = useState(false);
  const workspace = useRef<HTMLElement>(null);
  const cubePicker = useRef<HTMLButtonElement>(null);
  const meshCache = useRef<{ key: string; result: VolumeMeshResult } | null>(null);
  const sectionLoader = useRef<ReturnType<typeof createVolumeSectionLoader> | null>(null);
  const [isovalue, setIsovalue] = useState(volumeSession.cutoff);
  const [sign, setSign] = useState(volumeSession.sign);
  const [step, setStep] = useState(1);
  const [opacity, setOpacity] = useState(volumeSession.opacity);
  const [positive, setPositive] = useState(volumeSession.positive);
  const [negative, setNegative] = useState(volumeSession.negative);
  const [wireframe, setWireframe] = useState(false);
  const [grid, setGrid] = useState(false);
  const [showPositive, setShowPositive] = useState(volumeSession.showPositive);
  const [showNegative, setShowNegative] = useState(volumeSession.showNegative);
  const [projection, setProjection] = useState<MoleculeProjection>("free");
  const [showLabels, setShowLabels] = useState(false);
  const [mesh, setMesh] = useState<VolumeMeshResult | null>(null);
  const [meshBusy, setMeshBusy] = useState(false);
  const [axis, setAxis] = useState(2);
  const [sliceIndex, setSliceIndex] = useState(0);
  const [sectionState, setSectionState] = useState(EMPTY_SECTION_STATE);
  const [palette, setPalette] = useState<VolumePalette>("viridis");
  const [rangeMode, setRangeMode] = useState<VolumeRangeMode>("field");
  const [rangeLow, setRangeLow] = useState("-0.02");
  const [rangeHigh, setRangeHigh] = useState("0.02");
  const [contours, setContours] = useState(false);
  const [placement, setPlacement] = useState(() => initialSectionPlacement());
  const [contourText, setContourText] = useState("-0.01, -0.002, 0.002, 0.01");
  const [zeroContour, setZeroContour] = useState(false);
  const [contourOnly, setContourOnly] = useState(false);
  const [sectionScale, setSectionScale] = useState<"linear" | "asinh">("linear");
  const [sectionSoftening, setSectionSoftening] = useState("0.002");
  const [sectionMolecule, setSectionMolecule] = useState(true);
  const [sectionLabels, setSectionLabels] = useState(true);
  const [sectionSlab, setSectionSlab] = useState("0.5");
  const [clip, setClip] = useState(false);
  const [clipSide, setClipSide] = useState(1);
  const [operation, setOperation] = useState("subtract");
  const [factor, setFactor] = useState("1");
  const [resampleGrid, setResampleGrid] = useState("80");
  const [loadMs, setLoadMs] = useState(0);
  const upload = useRef<HTMLInputElement>(null);
  const selectionEpoch = useRef(0);
  const viewProtocol = useRef<(() => Record<string, unknown>) | null>(null);
  const sectionViewProtocol = useRef<Record<string, unknown> | null>(null);
  const onSectionViewChange = useCallback((state: Record<string, unknown>) => { sectionViewProtocol.current = state; }, []);
  const [surfaceFit, setSurfaceFit] = useState<{ id: string; atoms: GeometryAtom[] } | null>(null);
  const field = fields.find(item => item.id === activeId) ?? null;
  const overlayFields = useMemo(() => field?.kind === "orbital" && !mappingId
    ? overlayIds.map(id => fields.find(item => item.id === id)).filter((item): item is VolumeMetadata => Boolean(item && item.id !== field.id && !orbitalOverlayIssue(field, item))) : [], [field, fields, overlayIds, mappingId]);
  const overlays = useOrbitalOverlays(overlayFields, isovalue, sign, step, view === "3d");
  const fieldValidation = field?.source.field_validation;
  const mapped = fields.find(item => item.id === mappingId);
  const atoms = useMemo(() => field ? volumeAtoms(field) : [], [field]);
  const bonds = useMemo(() => inferDisplayGeometryBonds(atoms), [atoms]);
  const corners = useMemo(() => field ? volumeGridCorners(field) : [], [field]);
  const sectionDefinition = useMemo(() => buildSectionDefinition(field, axis, sliceIndex, placement), [field, axis, sliceIndex, placement]);
  const sectionTarget = useMemo(() => field && sectionDefinition.ok ? {
    key: JSON.stringify([field.id, sectionDefinition.endpoint, sectionDefinition.body]),
    path: `/${field.id}/${sectionDefinition.endpoint}`, body: sectionDefinition.body, label: sectionDefinition.description
  } : null, [field, sectionDefinition]);
  const slice = sectionState.slice?.id === field?.id ? sectionState.slice : null;
  const sliceBusy = view === "2d" && Boolean(sectionTarget) && (sectionState.pending || sectionState.targetKey !== sectionTarget?.key);
  const sliceError = sectionState.targetKey === sectionTarget?.key ? sectionState.error : "";
  const sectionReady = Boolean(slice && sectionTarget && sectionState.key === sectionTarget.key && !sliceBusy && !sliceError);
  const contourDefinition = useMemo(() => parseSectionContours(contourText), [contourText]);
  const decodedMeshes = useMemo(() => mesh?.meshes.map((item, index) => ({
    id: `${activeId}:${index}:${item.level}`, level: item.level,
    positions: decodeVolumeFloat32(item.positions), normals: decodeVolumeFloat32(item.normals), indices: decodeVolumeUint32(item.indices),
    values: item.values ? decodeVolumeFloat32(item.values) : null
  })) ?? [], [mesh, activeId]);
  const displayedCutoff: number | undefined = mesh?.requested_isovalue;
  const decodedOverlays = useMemo(() => overlayFields.flatMap(item => (overlays.results[item.id]?.meshes ?? []).map((surface, index) => ({
    id: `${item.id}:${index}:${surface.level}`, level: surface.level, field: item,
    colors: orbitalPhasePair(orbitalColorIndex(fields, activeId, item.id)), positions: decodeVolumeFloat32(surface.positions),
    normals: decodeVolumeFloat32(surface.normals), indices: decodeVolumeUint32(surface.indices)
  }))), [overlayFields, overlays.results, fields, activeId]);
  const allDecodedMeshes = useMemo(() => [...(activeSurfaceVisible ? decodedMeshes : []), ...decodedOverlays], [decodedMeshes, decodedOverlays, activeSurfaceVisible]);
  useEffect(() => {
    if (!allDecodedMeshes.some(item => item.positions.length)) return;
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (const item of allDecodedMeshes) for (let i = 0; i < item.positions.length; i++) {
      const axis = i % 3; min[axis] = Math.min(min[axis], item.positions[i]); max[axis] = Math.max(max[axis], item.positions[i]);
    }
    for (const atom of atoms) [atom.xAng, atom.yAng, atom.zAng].forEach((value, axis) => { min[axis] = Math.min(min[axis], value); max[axis] = Math.max(max[axis], value); });
    setSurfaceFit({ id: activeId, atoms: Array.from({ length: 8 }, (_, i) => {
      const [x, y, z] = min.map((v, axis) => (i >> axis) & 1 ? max[axis] : v);
      return { row: -i - 1, label: "fit", symbol: "C", x, y, z, xAng: x, yAng: y, zAng: z };
    }) });
  }, [allDecodedMeshes, activeId, atoms]);
  const rangeField = mapped ?? field;
  const { low, high } = volumeDisplayRange(rangeField, null, rangeMode, palette, rangeLow, rangeHigh);
  const validRange = Number.isFinite(low) && Number.isFinite(high) && high > low;
  const { low: sliceLow, high: sliceHigh } = volumeDisplayRange(field, slice, rangeMode, palette, rangeLow, rangeHigh);
  const mappedColors = useMemo(() => decodedMeshes.map(item => item.values && validRange ? volumeVertexColors(item.values, low, high, palette) : undefined), [decodedMeshes, validRange, low, high, palette]);
  useEffect(() => {
    Object.assign(volumeSession, { fields, activeId, overlayIds, activeSurfaceVisible, cutoff: isovalue, sign, opacity, positive, negative, showPositive, showNegative });
  }, [fields, activeId, overlayIds, activeSurfaceVisible, isovalue, sign, opacity, positive, negative, showPositive, showNegative]);
  const selectedUnits = fieldKinds.find(item => item[0] === kind)?.[2] ?? "unknown";

  useLayoutEffect(() => {
    if (!sourceRecovery) return;
    if (sourceRecovery === "import") cubePicker.current?.focus();
    setSourceRecovery(null);
  }, [sourceRecovery]);

  function recoverSource(mode: "import" | "generate") {
    setSourceMode(mode);
    selectPanel("Sources");
    setSourceRecovery(mode);
  }

  function selectPanel(name: string) {
    setPanel(name); setControlsOpen(true);
    if (name === "Surface") setView("3d");
    if (name === "Section") setView("2d");
  }
  function selectView(next: string) {
    setView(next); setPanel(next === "3d" ? "Surface" : "Section");
  }
  useEffect(() => {
    const update = () => setFullscreen(document.fullscreenElement === workspace.current);
    document.addEventListener("fullscreenchange", update);
    return () => document.removeEventListener("fullscreenchange", update);
  }, []);
  async function toggleFullscreen() {
    try {
      if (document.fullscreenElement === workspace.current) await document.exitFullscreen();
      else await workspace.current?.requestFullscreen();
    } catch { setError("Fullscreen is unavailable in this browser. Hide controls to enlarge the view."); }
  }

  function activate(item: VolumeMetadata, keepGenerationTicket = false) {
    if (!keepGenerationTicket) selectionEpoch.current++;
    setOverlayIds([]);
    setActiveSurfaceVisible(true);
    setFields(current => current.some(existing => existing.id === item.id) ? current : [...current, item]);
    setActiveId(item.id); setMesh(null); setSectionState(EMPTY_SECTION_STATE); setMappingId("");
    setIsovalue(String(suggestedSurfaceCutoff(item)));
    const defaults = volumeDisplayDefaults(item);
    setSign(defaults.sign); setPalette(defaults.palette);
    setSliceIndex(Math.floor((item.shape[axis] - 1) / 2));
    setPlacement(initialSectionPlacement(item));
    const peak = Math.max(Math.abs(item.min),Math.abs(item.max));
    // A core peak should not force every initial contour into the core. The
    // source's suggested level is only an initial hint; 2D levels are independent.
    const hint = item.suggested_isovalue && item.suggested_isovalue > 0 ? item.suggested_isovalue : peak*.1;
    const baseLevel = Math.min(peak*.1,hint);
    const levels = [.25,1,4].map(factor => Number((baseLevel*factor).toPrecision(5))).filter(value => value > 0);
    setContourText([...(item.min < 0 ? levels.map(v => -v).reverse() : []), ...(item.max > 0 ? levels : [])].join(", "));
    setSectionSoftening(String(peak > 0 ? Number(Math.min(peak*.01,hint).toPrecision(5)) : .002));
  }
  async function load(source: { path?: string; cube_text?: string }, name = "") {
    const ticket = ++selectionEpoch.current;
    setBusy("Reading field…"); setError(""); const started = performance.now();
    try {
      const item = await volumeRequest<VolumeMetadata>("/load", { ...source, label: label.trim() || name || undefined, kind, units });
      if (ticket === selectionEpoch.current) { activate(item); setLoadMs(performance.now() - started); selectPanel("Surface"); }
      else setFields(current => current.some(value => value.id === item.id) ? current : [...current, item]);
    } catch (cause) { setError(String((cause as Error).message)); }
    finally { setBusy(""); }
  }
  useEffect(() => {
    if (!field) return;
    setSliceIndex(current => Math.max(0, Math.min(field.shape[axis] - 1, current)));
  }, [axis, field]);
  useEffect(() => {
    if (!field || view === "2d") { setMeshBusy(false); return; }
    const level = Number(isovalue);
    if (!(level > 0) || !Number.isFinite(level)) { setMesh(null); setMeshBusy(false); setMeshError("Choose a finite positive absolute cutoff."); return; }
    const key = JSON.stringify([field.id, level, sign, step, mappingId]);
    if (meshCache.current?.key === key) { setMesh(meshCache.current.result); setMeshBusy(false); setMeshError(""); return; }
    const controller = new AbortController();
    setMeshBusy(true);
    // Retain only the same field/sign/mapping/stride while a new cutoff is built.
    // Its displayed/exported metadata continues to name the actual old mesh.
    setMesh(previous => previous?.id === field.id && previous.requested_sign === sign && previous.step_size === step && (previous.mapping_id ?? "") === mappingId ? previous : null);
    setMeshError("");
    const timer = window.setTimeout(() => {
      volumeRequest<VolumeMeshResult>(`/${field.id}/mesh`, { isovalue: level, sign, step_size: step, mapping_id: mappingId || undefined }, controller.signal)
        .then(result => { if (!controller.signal.aborted) { const tagged = { ...result, requested_isovalue: level, requested_sign: sign }; meshCache.current = { key, result: tagged }; setMesh(tagged); setMeshError(""); } })
        .catch(cause => { if (cause.name !== "AbortError") { setMeshError(cause.message); setMesh(null); } })
        .finally(() => { if (!controller.signal.aborted) setMeshBusy(false); });
    }, 180);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [field, isovalue, sign, step, mappingId, view]);
  useEffect(() => {
    const loader = createVolumeSectionLoader((target, signal) => volumeRequest<VolumeSlice>(target.path, target.body, signal), setSectionState);
    sectionLoader.current = loader;
    return () => { loader.dispose(); if (sectionLoader.current === loader) sectionLoader.current = null; };
  }, [field?.id]);
  useEffect(() => {
    if (view !== "2d" || !sectionTarget) sectionLoader.current?.pause();
    else sectionLoader.current?.select(sectionTarget);
  }, [field?.id, sectionTarget, view]);
  const scene = useMemo<SharedVolumeScene | null>(() => {
    if (!field) return null;
    let clipPlane: SharedVolumeScene["clipPlane"];
    if (clip && sectionDefinition.ok) {
      const normal = sectionDefinition.normal.map(value => value * clipSide) as [number, number, number];
      const point = sectionDefinition.point;
      clipPlane = { normal, constant: -normal.reduce((sum, value, i) => sum + value * point[i], 0) };
    }
    const layers = overlayFields.length || !activeSurfaceVisible ? [
      ...(activeSurfaceVisible && mesh && decodedMeshes.some(item => item.positions.length) ? [{ field, isovalue: displayedCutoff!, positive, negative, opacity }] : []),
      ...overlayFields.flatMap(item => decodedOverlays.some(surface => surface.field.id === item.id && surface.positions.length) ? [{ field: item, isovalue: overlays.results[item.id].requested_isovalue as number, ...orbitalPhasePair(orbitalColorIndex(fields, activeId, item.id)), opacity }] : [])
    ] : undefined;
    return {
      exportBlocked: meshBusy || overlays.pending ? "Wait for all selected surfaces to finish loading before exporting." : meshError || Object.keys(overlays.errors).length ? "A selected surface could not be loaded. Retry its selection or hide it before exporting." : undefined,
      surfaces: [...decodedMeshes.map((item, index) => ({ ...item, color: item.level < 0 ? negative : positive, opacity, wireframe,
        visible: activeSurfaceVisible && (item.level < 0 ? showNegative : showPositive),
        colors: mappedColors[index] })), ...decodedOverlays.map(item => ({
          id: item.id, level: item.level, positions: item.positions, normals: item.normals, indices: item.indices,
          color: item.level < 0 ? item.colors.negative : item.colors.positive, opacity, wireframe,
          visible: item.level < 0 ? showNegative : showPositive
        }))],
      gridCorners: corners, showGrid: grid, clipPlane,
      legend: layers ? layers.flatMap(layer => [
        ...(sign !== "negative" && showPositive ? [{ color: layer.positive, label: `${orbitalIdentityLabel(layer.field)} +` }] : []),
        ...(sign !== "positive" && showNegative ? [{ color: layer.negative, label: `${orbitalIdentityLabel(layer.field)} −` }] : [])
      ]) : mappingId ? [] : [
        ...(sign !== "negative" && showPositive ? [{ color: positive, label: field.kind === "spin-density" ? "+ · α excess" : "+" }] : []),
        ...(sign !== "positive" && showNegative ? [{ color: negative, label: field.kind === "spin-density" ? "− · β excess" : "−" }] : [])
      ],
      mappingLabel: mappingId ? `Color: ${mapped?.label} · ${volumeNumber(low)} to ${volumeNumber(high)} ${mapped?.units}` : undefined,
      source: { label: layers ? `${layers.length} orbitals · ${layers.map(layer => orbitalIdentityLabel(layer.field)).join(" / ")}` : field.label, units: field.units, isovalue: displayedCutoff ?? Number(isovalue), equation: field.source.equation, ...(layers ? { layers } : {}) }
    };
  }, [field, fields, activeId, activeSurfaceVisible, decodedMeshes, decodedOverlays, overlayFields, overlays.results, overlays.pending, overlays.errors, meshBusy, meshError, mappedColors, positive, negative, opacity, wireframe, showPositive, showNegative, corners, grid, clip, clipSide, sectionDefinition, isovalue, displayedCutoff, mappingId, mapped, low, high, sign]);

  function saveViewSettings() {
    downloadFile("density-view.json", "application/json", JSON.stringify({
      schema: "orca-workbench-density-view-v1", field, mapped_field: mapped ?? null,
      orbital_layers: scene?.source.layers ?? null,
      orbital_display: { active_visible: activeSurfaceVisible, selected_partner_ids: overlayFields.map(item => item.id) },
      isovalue: Number(isovalue), sign, mesh_step: step, opacity, colors: { positive, negative },
      showPositive, showNegative, wireframe, grid, view, palette,
      color_limits: { mode: rangeMode, minimum: low, maximum: high, slice_minimum: sliceLow, slice_maximum: sliceHigh },
      slice: { axis, index: sliceIndex, placement, definition: sectionDefinition, contours, contour_levels: contourDefinition.levels, zeroContour, contourOnly,
        color_scale: sectionScale, asinh_softening: Number(sectionSoftening), molecule_overlay: sectionMolecule, atom_labels: sectionLabels, atom_overlay_thickness_angstrom: Number(sectionSlab),
        interpolation: slice?.interpolation ?? null, source_warnings: field?.warnings ?? [], plot_view: sectionViewProtocol.current }, clip, clipSide,
      molecule: viewProtocol.current?.() ?? null, fit_reference: surfaceFit?.id === activeId ? surfaceFit.atoms : null,
      equation: field?.source.equation
    }, null, 2));
  }

  async function calculate() {
    if (!field) return;
    setBusy("Calculating field…"); setError("");
    try {
      activate(await volumeRequest<VolumeMetadata>("/operate", { a_id: field.id, b_id: secondId || undefined, operation, factor: Number(factor) }));
    } catch (cause) { setError((cause as Error).message); }
    finally { setBusy(""); }
  }
  async function resample() {
    if (!field) return;
    const n = Number(resampleGrid);
    if (!Number.isInteger(n) || n < 8 || n > 256) { setError("Choose between 8 and 256 grid points per axis."); return; }
    setBusy("Resampling display grid…"); setError("");
    try { activate(await volumeRequest<VolumeMetadata>(`/${field.id}/resample`, { shape: [n, n, n] })); }
    catch (cause) { setError((cause as Error).message); }
    finally { setBusy(""); }
  }
  function exportSliceCsv() {
    if (!slice) return;
    const values = decodeVolumeSamples(slice.values, slice.value_dtype), [a, b, , d] = slice.corners_angstrom;
    const rows = [`column,row,x_A,y_A,z_A,value,units`];
    for (let row = 0; row < slice.height; row++) for (let col = 0; col < slice.width; col++) {
      const xyz = a.map((value, i) => value + col / Math.max(1, slice.width - 1) * (b[i] - value) + row / Math.max(1, slice.height - 1) * (d[i] - value));
      rows.push([col, row, ...xyz, values[row * slice.width + col], `"${slice.units.replace(/"/g, '""')}"`].join(","));
    }
    downloadFile("density-section.csv", "text/csv", rows.join("\n"));
  }
  function exportSliceImage(format: "png" | "svg") {
    const svg = document.querySelector("#volumeSlicePlot"), host = svg?.querySelector("foreignObject"), canvas = host?.querySelector("canvas");
    if (!svg) return;
    const save = () => format === "png" ? downloadSvgElementAsPng("volumeSlicePlot", "density-section.png", 2) : downloadSvgElement("volumeSlicePlot", "density-section.svg");
    if (!host || !canvas) { save(); return; }
    const image = document.createElementNS("http://www.w3.org/2000/svg", "image");
    for (const name of ["x", "y", "width", "height", "transform"]) { const value = host.getAttribute(name); if (value) image.setAttribute(name, value); }
    image.setAttribute("href", canvas.toDataURL("image/png"));
    image.setAttribute("preserveAspectRatio", "none");
    host.replaceWith(image);
    try { save(); }
    finally { image.replaceWith(host); }
  }
  const status = generating ? "Volume calculation in progress…" : busy || (meshBusy || overlays.pending ? "Building surfaces…" : sliceBusy ? "Reading section…" : field ? view === "2d" ? `${slice ? `${slice.width} × ${slice.height} section` : "Section plane"} · ${field.units}` : `${overlayFields.length ? `${overlayFields.length + 1} orbitals · ` : ""}${field.shape.join(" × ")} grid · ${allDecodedMeshes.reduce((sum, item) => sum + item.indices.length / 3, 0).toLocaleString()} triangles` : "Generate from wavefunction data or import a spatial grid");

  return <section ref={workspace} className={`volume-workspace${controlsOpen ? "" : " volume-controls-collapsed"}`} aria-label="Density and orbital field viewer">
    <div className="volume-instrument-bar">
      <div><strong>Fields & surfaces</strong><span>{status}</span></div>
      <div className="volume-view-actions">
        <div className="volume-view-switch" role="group" aria-label="Density representation">{[["3d", "3D surface"], ["2d", "2D section"]].map(([id, text]) => <button key={id} type="button" aria-pressed={view === id} onClick={() => selectView(id)}>{text}</button>)}</div>
        <button type="button" aria-expanded={controlsOpen} aria-controls="density-settings" onClick={() => setControlsOpen(value => !value)}>{controlsOpen ? "Hide controls" : "Show controls"}</button>
        <button type="button" aria-label={fullscreen ? "Exit fullscreen" : "Fullscreen density viewer"} onClick={toggleFullscreen}>{fullscreen ? "Exit fullscreen" : "Fullscreen"}</button>
      </div>
    </div>
    <div className="volume-field-strip">
      <label>Active field <select aria-label="Active density field" value={activeId} onChange={event => { const item = fields.find(value => value.id === event.target.value); if (item) activate(item); }}><option value="" disabled>Select a loaded field</option>{fields.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>
      {field && <span className="volume-field-unit">{field.kind} · {field.units}</span>}
      <button type="button" onClick={() => selectPanel("Sources")}>Add field</button>
    </div>
    {error && <p className="volume-error" role="alert">{error}</p>}
    {view === "3d" && meshError && <p className="volume-error" role="alert">3D surface: {meshError}</p>}
    {view === "3d" && Object.entries(overlays.errors).map(([id, error]) => <p key={id} className="volume-error" role="alert">{fields.find(item => item.id === id)?.label}: {error}</p>)}
    {view === "3d" && overlayFields.flatMap(item => (overlays.results[item.id]?.warnings ?? []).map((warning: string, index: number) => <p key={`${item.id}:${index}`} className="volume-error">{item.label}: {warning}</p>))}
    {view === "2d" && sliceError && <p className="volume-error" role="alert">2D section: {sliceError}</p>}
    {mesh?.warnings?.map((warning: string, index: number) => <p key={index} className="volume-error">{warning}</p>)}
    {rangeMode === "manual" && !validRange && <p className="volume-error" role="alert">Color limits must be finite, with minimum below maximum.</p>}
    {activity && <VolumeGenerationStatus activity={activity} hasField={Boolean(field)} onDismiss={() => setGenerationActivity(null)}
      onImport={() => recoverSource("import")}
      onReviewSource={() => recoverSource("generate")} />}
    <div className="scientific-tabs volume-settings-tabs" role="tablist" aria-label="Density controls">{["Sources", "Surface", "Section", "Operations"].map(name => <button key={name} role="tab" aria-selected={panel === name && controlsOpen} onClick={() => selectPanel(name)}>{name}</button>)}</div>
    <div className="volume-instrument-layout">
      <aside id="density-settings" className="volume-settings" hidden={!controlsOpen}>
        <div className="volume-control-panel" hidden={panel !== "Sources"}>
          <div className="volume-source-switch" role="group" aria-label="Spatial field source"><button type="button" aria-pressed={sourceMode === "import"} onClick={() => setSourceMode("import")}>Import CUBE</button><button type="button" aria-pressed={sourceMode === "generate"} onClick={() => setSourceMode("generate")}>Generate from output</button></div>
          <div className="volume-generation-container" hidden={sourceMode !== "generate"}>
            <VolumeGenerationControls key={`${jobId ?? "no-job"}:${resultRevision ?? "legacy"}`} jobId={jobId} resultRevision={resultRevision} discoverSaved={hasSavedDensity && controlsOpen && panel === "Sources" && sourceMode === "generate"} reviewRequested={sourceRecovery === "generate"} onActivity={setGenerationActivity} onImport={() => recoverSource("import")} onStart={() => ++selectionEpoch.current} onComplete={(item, ticket, options) => {
              if (ticket === selectionEpoch.current) {
                if (options?.appendToScene && item.kind === "orbital") {
                  if (generationScene.current?.ticket !== ticket) {
                    activate(item, true); setSign("both"); generationScene.current = { ticket, field: item }; setView("3d");
                  } else {
                    setFields(current => current.some(value => value.id === item.id) ? current : [...current, item]);
                    const issue = orbitalOverlayIssue(generationScene.current.field, item);
                    if (!issue) setOverlayIds(current => current.includes(item.id) ? current : [...current, item.id]);
                    else { setError(`${item.label} was generated but could not be overlaid: ${issue}`); return false; }
                  }
                } else { activate(item, true); selectPanel(view === "3d" ? "Surface" : "Section"); }
                return true;
              }
              setFields(current => current.some(value => value.id === item.id) ? current : [...current, item]);
              return false;
            }} />
          </div>
          <div className="volume-import-controls" hidden={sourceMode !== "import"}>
          <h4>Load a spatial field</h4>
          <button ref={cubePicker} type="button" className="volume-primary" disabled={Boolean(busy)} onClick={() => upload.current?.click()}>Open cube file</button>
          <label>Field type<select aria-label="Imported field type" value={kind} onChange={event => { setKind(event.target.value); setUnits(fieldKinds.find(item => item[0] === event.target.value)?.[2] ?? "unknown"); }}>{fieldKinds.map(([key, text]) => <option key={key} value={key}>{text}</option>)}</select></label>
          <label>Value units<input aria-label="Imported field units" value={units} onChange={event => setUnits(event.target.value)} placeholder={selectedUnits} /></label>
          <label>Name / state<input aria-label="Imported field label" value={label} onChange={event => setLabel(event.target.value)} placeholder="From file name; include state if known" /></label>
          <input ref={upload} type="file" accept=".cube,.cub" hidden onChange={async event => { const file = event.target.files?.[0]; if (file) await load({ cube_text: await file.text() }, file.name); event.target.value = ""; }} />
          <label>Local cube path<input aria-label="Local cube path" value={path} onChange={event => setPath(event.target.value)} placeholder="Path on the Workbench computer" /></label>
          <button type="button" disabled={!path.trim() || Boolean(busy)} onClick={() => load({ path: path.trim() })}>Load path</button>
          {linkedPaths.length > 0 && <label>Calculation files<select aria-label="Linked density file" defaultValue="" onChange={event => { setPath(event.target.value); }}><option value="" disabled>Choose a linked cube</option>{linkedPaths.map(item => <option key={item} value={item}>{item}</option>)}</select></label>}
          <p>Cube coordinates define the molecule and its frame. Field type and value units are your source declaration; they are not encoded reliably in every cube.</p>
          </div>
          {field && <div className="volume-field-facts"><strong>Grid information</strong><span>{field.shape.join(" × ")} points{field.storage_precision ? ` · ${field.storage_precision}` : ""}</span>{field.axes_angstrom.map((v, i) => <span key={i}>Axis {i + 1}: {v.map(value => volumeNumber(value)).join(", ")} Å</span>)}<span>Range {volumeNumber(field.min)} … {volumeNumber(field.max)}</span>
            {field.orbital_norm != null && <span title={field.orbital_norm_method}>Orbital norm ∫|ψ|² dV = {volumeNumber(field.orbital_norm)} {field.orbital_norm_units}</span>}
            <details><summary>{field.kind.includes("orbital") ? "Amplitude integration" : "Grid integration"}</summary>
              {field.kind.includes("orbital") && <p>The signed amplitude integral is distinct from the orbital norm. Neither includes an electron occupation.</p>}
              {Number.isFinite(fieldValidation?.analytic_integral) && <div title={fieldValidation.method}>
                <div>{fieldValidation.quantity === "orbital_probability_integral" ? "All-space orbital norm" : fieldValidation.quantity === "alpha_minus_beta_electron_integral" ? "All-space α − β integral" : "All-space electron integral"}: {volumeNumber(fieldValidation.analytic_integral)} {fieldValidation.integral_units}</div>
                <div>{fieldValidation.quantity === "orbital_probability_integral" ? "Normalization expectation" : "Occupation expectation"}: {volumeNumber(fieldValidation.expected_integral)} {fieldValidation.integral_units}</div>
              </div>}
              <div>Sample / voxel sum: {volumeNumber(field.integral)} {field.integral_units}</div>
              {field.integral_trapezoid != null && <div title={field.integral_trapezoid_method}>Box trapezoid integral: {volumeNumber(field.integral_trapezoid)} {field.integral_units}</div>}
              <p>{field.sampling_assessment ?? "Finite-grid estimates depend on extent and spacing; no renormalization is applied."}</p>
            </details><span>Read + transfer {Math.round(loadMs)} ms</span></div>}
        </div>
        {panel === "Surface" && <div className="volume-control-panel">
          <h4>Isosurface</h4>
          <label>Mesh sampling<select aria-label="Density mesh sampling" value={step} onChange={event => setStep(Number(event.target.value))}><option value={1}>Every voxel · full grid</option><option value={2}>Every 2 voxels · preview</option><option value={3}>Every 3 voxels · preview</option><option value={4}>Every 4 voxels · preview</option></select></label>
          <div className="volume-color-pair"><label><input aria-label="Show positive density" type="checkbox" checked={showPositive} onChange={event => setShowPositive(event.target.checked)} /> Positive<input aria-label="Positive density color" type="color" value={positive} onChange={event => setPositive(event.target.value)} /></label><label><input aria-label="Show negative density" type="checkbox" checked={showNegative} onChange={event => setShowNegative(event.target.checked)} /> Negative<input aria-label="Negative density color" type="color" value={negative} onChange={event => setNegative(event.target.value)} /></label></div>
          <label className="volume-check"><input type="checkbox" checked={wireframe} onChange={event => setWireframe(event.target.checked)} />Wireframe</label>
          <label className="volume-check"><input type="checkbox" checked={grid} onChange={event => setGrid(event.target.checked)} />Grid boundary</label>
          <label>Color surface by<select aria-label="Mapped surface field" value={mappingId} onChange={event => { selectionEpoch.current++; setMappingId(event.target.value); if (event.target.value) { setOverlayIds([]); setActiveSurfaceVisible(true); } }}><option value="">Signed solid colors</option>{fields.filter(item => item.id !== activeId).map(item => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>
          {mappingId && <><label>Color map<select aria-label="Surface color map" value={palette} onChange={event => setPalette(event.target.value as VolumePalette)}>{Object.keys({ balance: 1, viridis: 1, inferno: 1, gray: 1 }).map(value => <option key={value}>{value}</option>)}</select></label><p>Mapping requires a compatible physical grid and identical atom order. Choose an ESP field to map electrostatic potential.</p></>}
          <details className="volume-clipping-controls"><summary>Clipping plane</summary>
            <label className="volume-check"><input aria-label="Clip density surface" type="checkbox" checked={clip} onChange={event => setClip(event.target.checked)} />Clip the surface</label>
            {clip && placement.mode !== "grid" && <><p>{sectionDefinition.ok ? sectionDefinition.description : "Section plane is invalid."}</p><button type="button" onClick={() => selectPanel("Section")}>Edit section plane</button></>}
            {clip && placement.mode === "grid" && <><label>Plane<select aria-label="3D clipping plane" value={axis} onChange={event => setAxis(Number(event.target.value))}><option value={2}>Grid axes 1–2</option><option value={1}>Grid axes 1–3</option><option value={0}>Grid axes 2–3</option></select></label>
              <label>Slice {sliceIndex + 1} / {field?.shape[axis] ?? 1}<input aria-label="3D clipping slice" type="range" min="0" max={(field?.shape[axis] ?? 1) - 1} step="1" value={sliceIndex} onChange={event => setSliceIndex(Number(event.target.value))} /></label>
              </>}
            {clip && <button type="button" onClick={() => setClipSide(value => -value)}>Reverse retained side</button>}
          </details>
        </div>}
        {panel === "Section" && <div className="volume-control-panel volume-section-settings">
          <VolumeSectionControls field={field} atoms={atoms} placement={placement} onPlacement={setPlacement} axis={axis} index={sliceIndex} onAxis={setAxis} onIndex={setSliceIndex} definition={sectionDefinition} />
          <details className="volume-section-appearance" open><summary>Color and contours</summary>
          <label>Color map<select aria-label="Section color map" value={palette} onChange={event => setPalette(event.target.value as VolumePalette)}><option value="balance">Blue–orange · signed</option><option value="viridis">Viridis · sequential</option><option value="inferno">Inferno · sequential</option><option value="gray">Grayscale</option></select></label>
          {sectionScale === "asinh" && <><label>Linear-region width / {field?.units ?? "field units"}<input aria-label="Section asinh width" type="number" min="0" step="any" value={sectionSoftening} onChange={event => setSectionSoftening(event.target.value)} /></label><p>Asinh changes color contrast, preserving signs and zero. Values, contours and exports retain the original field.</p></>}
          {rangeMode === "section" && <p>Color limits change with each section. Use Whole field or Fixed range to compare values between sections.</p>}
          <label className="volume-check"><input type="checkbox" checked={grid} onChange={event => setGrid(event.target.checked)} />Coordinate grid</label>
          <label className="volume-check"><input aria-label="Density section contours" type="checkbox" checked={contours} onChange={event => setContours(event.target.checked)} />Contours</label>
          {contours && <><label>Levels / {field?.units ?? "field units"}<input aria-label="Section contour levels" value={contourText} onChange={event => setContourText(event.target.value)} placeholder="-0.01, -0.002, 0.002, 0.01" /></label>{contourDefinition.error && <p className="section-validation" role="alert">{contourDefinition.error}</p>}<label className="volume-check"><input aria-label="Section zero contour" type="checkbox" checked={zeroContour} onChange={event => setZeroContour(event.target.checked)} />Include zero contour</label><label className="volume-check"><input aria-label="Section contour-only" type="checkbox" checked={contourOnly} onChange={event => setContourOnly(event.target.checked)} />Contours only</label><p>Levels are field values, independent of the 3D cutoff. Negative levels use dashed lines.</p></>}
          </details>
          <details className="volume-section-context"><summary>Molecular context</summary><label className="volume-check"><input aria-label="Section molecular context" type="checkbox" checked={sectionMolecule} onChange={event => setSectionMolecule(event.target.checked)} />Atoms and bonds near the plane</label>
            {sectionMolecule && <><label className="volume-check"><input aria-label="Section atom labels" type="checkbox" checked={sectionLabels} onChange={event => setSectionLabels(event.target.checked)} />ORCA atom labels</label><label>Atom overlay depth / Å<input aria-label="Section atom slab thickness" type="number" min="0" step="0.1" value={sectionSlab} onChange={event => setSectionSlab(event.target.value)} /></label><p>Atoms within half this depth on either side are projected onto the plane. This does not average the density.</p></>}
          </details>
          <button type="button" disabled={!sectionDefinition.ok} onClick={() => { setClip(true); selectPanel("Surface"); }}>Inspect this plane in 3D</button>
        </div>}
        {panel === "Operations" && <div className="volume-control-panel">
          <h4>Field calculator</h4>
          <p>A = {field?.label ?? "active field"}</p>
          <label>Operation<select aria-label="Density operation" value={operation} onChange={event => setOperation(event.target.value)}>{[["subtract", "A − B"], ["add", "A + B"], ["multiply", "A × B"], ["divide", "A / B"], ["scale", "c × A"], ["absolute", "|A|"], ["square", "A²"]].map(([value, text]) => <option key={value} value={value}>{text}</option>)}</select></label>
          {["add", "subtract", "multiply", "divide"].includes(operation) && <label>Field B<select aria-label="Density operand B" value={secondId} onChange={event => setSecondId(event.target.value)}><option value="">Select field</option>{fields.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>}
          {operation === "scale" && <label>Factor c<input aria-label="Density scale factor" type="number" value={factor} onChange={event => setFactor(event.target.value)} /></label>}
          <button type="button" className="volume-primary" disabled={!field || Boolean(busy) || (["add", "subtract", "multiply", "divide"].includes(operation) && !secondId)} onClick={calculate}>Create derived field</button>
          <p>Binary operations check grids, atom order and units. Derived fields retain their equation and source fields; no automatic normalization.</p>
          <h4>Resample a copy</h4><label>Points per axis<input aria-label="Resampled grid points" type="number" min="8" max="256" value={resampleGrid} onChange={event => setResampleGrid(event.target.value)} /></label>
          <button type="button" disabled={!field || Boolean(busy)} onClick={resample}>Create resampled field</button><p>Trilinear interpolation preserves the grid extent. More points do not add calculated information.</p>
        </div>}
      </aside>
      <div className="volume-displays">
        {(busy || meshBusy || overlays.pending || (sliceBusy && !slice)) && <div className="volume-display-busy" role="status"><span className="volume-activity-spinner" aria-hidden="true" />{busy || (meshBusy || overlays.pending ? "Building 3D surfaces…" : "Preparing 2D section…")}</div>}
        {!field ? <div className={`volume-empty${generating ? " volume-empty-generating" : ""}`} aria-busy={generating}>{generating ? <><span className="volume-activity-spinner" aria-hidden="true" /><strong>{activity?.status === "cancelling" ? "Cancelling volume…" : "Generating volume…"}</strong><p>The field will open here when ready.</p></> : <><strong>No field loaded</strong><p>{jobId ? "Generate a field from this calculation or open a CUBE file." : "Open a CUBE file to view its field, or select an ORCA output to generate one."}</p></>}</div> : <>
          <div className={`volume-viewports volume-view-${view}`}>
            {scene && <div className="volume-3d-view" hidden={view !== "3d"}><div className="volume-viewport-heading"><b>3D isosurface</b><span>{displayedCutoff == null ? "No surface displayed" : `|value| = ${volumeNumber(displayedCutoff)} ${field.units}`}{step > 1 ? " · sampled preview" : ""}</span></div>
              <VolumeSurfaceControls field={field} cutoff={isovalue} onCutoff={setIsovalue} sign={sign} onSign={setSign} opacity={opacity} onOpacity={setOpacity} pending={meshBusy || overlays.pending} displayedCutoff={displayedCutoff} />
              <OrbitalSceneControls field={field} fields={fields} selected={overlayFields.map(item => item.id)} positive={positive} negative={negative} activeVisible={activeSurfaceVisible}
                onToggleActive={() => { selectionEpoch.current++; setActiveSurfaceVisible(value => !value); }}
                onToggle={id => { selectionEpoch.current++; setMappingId(""); setOverlayIds(current => current.includes(id) ? current.filter(item => item !== id) : [...current, id]); }}
                onClear={() => { selectionEpoch.current++; setOverlayIds([]); setActiveSurfaceVisible(true); }} />
              {!activeSurfaceVisible && !overlayFields.length && <p className="orbital-scene-empty" role="status">All orbital surfaces are hidden. Select an orbital above to show it again.</p>}
              <MoleculeViewer job={null} atoms={atoms} bonds={bonds} dipole={null} projection={projection} onProjectionChange={setProjection} showLabels={showLabels} onShowLabelsChange={setShowLabels} initialShowBondOrders={false} volumeScene={scene} fitReferenceAtoms={surfaceFit?.id === activeId ? surfaceFit.atoms : null} viewProtocolRef={viewProtocol} />
              <div className="volume-sign-legend">{scene.legend?.map((item, index) => <span key={`${item.label}:${index}`}><i style={{ background: item.color }} />{item.label}</span>)}</div>
              {mappingId && <div className="volume-scale"><span>{volumeNumber(low)}</span><i style={{ background: volumeColorGradient(palette) }} /><span>{volumeNumber(high)}</span><b>{mapped?.units}</b></div>}
            </div>}
            <div className="volume-2d-view" hidden={view !== "2d"} aria-busy={sliceBusy} data-section-pending={sliceBusy} data-section-index={slice?.index ?? ""} data-section-axis={slice?.axis ?? ""}><div className="volume-viewport-heading"><b>2D section</b><span>{sectionDefinition.ok ? slice?.plane_label ?? sectionDefinition.description : "Plane unavailable"} · {field.units}</span></div>
              <div className="volume-section-quick-controls" role="group" aria-label="Section display controls">
                {placement.mode === "grid" && <VolumeSectionNavigation field={field} axis={axis} index={sliceIndex} onAxis={setAxis} onIndex={setSliceIndex} />}
                <label>Contrast<select aria-label="Section scale transform" value={sectionScale} onChange={event => setSectionScale(event.target.value as "linear" | "asinh")}><option value="linear">Linear</option><option value="asinh">Asinh · weak features</option></select></label>
                <label>Color limits<select aria-label="Density color limits" value={rangeMode} onChange={event => setRangeMode(event.target.value as VolumeRangeMode)}><option value="field">Whole field</option><option value="section">Current section · adaptive</option><option value="manual">Fixed range</option></select></label>
                <button type="button" disabled={!sectionReady || !(sliceHigh > sliceLow)} onClick={() => { setRangeLow(String(sliceLow)); setRangeHigh(String(sliceHigh)); setRangeMode("manual"); }}>Lock current range</button>
                {rangeMode === "manual" && <div className="volume-section-fixed-range"><label>Minimum<input aria-label="Density color minimum" type="number" step="any" value={rangeLow} onChange={event => setRangeLow(event.target.value)} /></label><label>Maximum<input aria-label="Density color maximum" type="number" step="any" value={rangeHigh} onChange={event => setRangeHigh(event.target.value)} /></label><span>{field.units}</span></div>}
                {rangeMode === "section" && <span className="volume-section-adaptive-note">Adaptive colors: the same color can represent different values as the plane moves.</span>}
              </div>
              <div className="volume-section-progress" role="status">{sliceBusy && slice ? `Moving to ${sectionTarget?.label}…` : ""}</div><div hidden={!sectionDefinition.ok}>{slice && <VolumeSlicePlot slice={slice} label={field.label} palette={palette} low={sliceLow} high={sliceHigh} grid={grid} contours={contours} cutoff={Number(isovalue)}
              atoms={atoms} bonds={bonds} showMolecule={sectionMolecule} showAtomLabels={sectionLabels} slabThickness={Number(sectionSlab)}
              contourLevels={contourDefinition.levels} zeroContour={zeroContour} displayMode={contours ? contourOnly ? "contours" : "both" : "heatmap"}
              colorScale={sectionScale} asinhSoftening={Number(sectionSoftening)} onViewChange={onSectionViewChange} planeLabel={slice.plane_label ?? ""} pending={!sectionReady} />}</div>{(!slice || !sectionDefinition.ok) && <p>{sectionDefinition.ok ? sliceError ? "The section could not be loaded." : "Loading section…" : sectionDefinition.error}</p>}</div>
          </div>
          <div className="volume-export-bar"><a href={`/api/volumes/${field.id}/cube`} download>{overlayFields.length ? "Download active orbital cube" : "Download cube"}</a><button type="button" disabled={view === "2d" ? !sectionReady : meshBusy || overlays.pending || Boolean(meshError) || Object.keys(overlays.errors).length > 0} onClick={saveViewSettings}>Save view settings</button>{view === "2d" && <><button type="button" disabled={!sectionReady} onClick={() => exportSliceImage("png")}>Section PNG</button><button type="button" disabled={!sectionReady} onClick={() => exportSliceImage("svg")}>Section SVG</button><button type="button" disabled={!sectionReady} onClick={exportSliceCsv}>Section data CSV</button></>}</div>
          {field.source.equation && <p className="volume-equation">{field.source.equation}</p>}
          {field.warnings?.length > 0 && <details className="volume-source-notes"><summary>Field notes ({field.warnings.length})</summary>{field.warnings.map((warning, i) => <p key={i}>{warning}</p>)}</details>}
        </>}
      </div>
    </div>
  </section>;
}
