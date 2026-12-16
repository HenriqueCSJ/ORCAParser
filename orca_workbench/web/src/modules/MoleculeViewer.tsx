import { MouseEvent as ReactMouseEvent, useEffect, useMemo, useRef, useState } from "react";

import { Maximize, Minimize } from "lucide-react";

import type { PropertiesResponse, WorkbenchJob } from "../api";
import {
  DEFAULT_MOLECULE_ROTATION
} from "../workbenchDomain";
import type {
  BondOrderSource,
  ChargeSpinAtomValue,
  ChargeSpinScheme,
  GeometryAtom,
  GeometryBond,
  GeometryInteraction,
  MoleculeBondDrawingMode,
  MoleculeMeasurementMode,
  MoleculeMeasurementRecord,
  MoleculePropertySchemeId,
  MoleculeProjectedAtom,
  MoleculeProjection,
  MoleculeRadiusModel,
  MoleculeRepresentationMode,
  MoleculeRotation
} from "../workbenchDomain";
import {
  MoleculeInlinePropertyScale,
  MoleculePropertyLegend,
  chargeSpinColor
} from "./ChargeSpinWorkspace";
import { elementColorSchemeInfo } from "./moleculeElementPalettes";
import type { MoleculeElementColorScheme } from "./moleculeElementPalettes";
import {
  atomPairKey,
  buildCovalentComponentBonds,
  buildIntermolecularInteractions
} from "./moleculeConnectivity";
import {
  buildMoleculeLabelPlacements,
  moleculeDipoleArrowLabelReservations,
  selectMoleculeAtomLabelRows,
  selectMoleculePropertyLabelRows
} from "./moleculeLabelLayout";
import {
  clampMoleculeScenePan,
  createMoleculeFitFrame,
  hiddenHydrogenRows,
  projectMoleculeAtoms
} from "./moleculeSceneProjection";
import {
  buildMoleculeMeasurementRecord,
  moleculeMeasurementAtomCount,
  moleculeMeasurementKey
} from "./moleculeMeasurement";
import {
  buildMoleculeFactStrip,
  selectBondOrderLabelBonds
} from "./moleculeReadouts";
import {
  buildAromaticRingOverlays,
  moleculeDepthRange
} from "./moleculeRenderPrimitives";
import {
  DEFAULT_MOLECULE_BOND_CLASS_VISIBILITY,
  MOLECULE_DEPTH_CUE_OPTIONS,
  MOLECULE_DIPOLE_VECTOR_DEFAULT_SCALE,
  MOLECULE_PRIMARY_SCENE_FIT_INSET,
  MOLECULE_PROPERTY_PALETTES,
  effectiveMoleculeRadiusModel,
  moleculeBondClass,
  moleculeBondClassKeys,
  summarizeMoleculeBondClasses
} from "./moleculeViewerModel";
import type {
  MoleculeBackgroundMode,
  MoleculeBondClass,
  MoleculeBondClassVisibility,
  MoleculeCanvasDragMode,
  MoleculeDepthCueMode,
  MoleculeLabelColorMode,
  MoleculeModeDisplacement,
  MoleculePngBackground,
  MoleculePropertyPaletteKey,
  MoleculePropertyLabelMode,
  MoleculeRotationPreset
} from "./moleculeViewerModel";
import {
  moleculeOrientationState,
  projectMoleculePoint
} from "./moleculeViewerMath";
import {
  dipoleVectorDebye,
  hasDrawableVectorMagnitude,
  projectMoleculeDipoleArrow,
  vectorMagnitudeNullable
} from "./MoleculeDipoleVector";
import {
  buildMoleculeAtomEnvironmentAudit,
  buildMoleculeAtomNeighbors
} from "./MoleculeViewerScience";
import {
  buildMoleculeViewProtocolManifest,
  buildMoleculeViewProtocolRows
} from "./MoleculeViewerProtocolExports";
import { useMoleculeCamera } from "./useMoleculeCamera";
import { MoleculeViewerControls } from "./MoleculeViewerControls";
import { useMoleculeMenus } from "./MoleculeMenuBehavior";
import { useMoleculeSvgVisibility } from "./moleculeSvgVisibility";
import { MoleculeViewerScene } from "./MoleculeViewerScene";
import type { MoleculeStructureLayer } from "./MoleculeStructureLayers";
import type { SharedVolumeScene } from "./volumeModel";
import { volumeSceneExportMetadata } from "./volumeSceneExportModel";
import type { MoleculeAnnotation } from "./MoleculeAnnotations";
import {
  MoleculeAtomEnvironmentPanel,
  MoleculeAtomInspector,
  MoleculeElementColorLegend,
  MoleculeOrientationReadout
} from "./MoleculeViewerPanels";
import { clamp, firstNumber } from "./workbenchShared";
export { GeometryBondPanel, GeometrySummaryCards } from "./MoleculeViewerPanels";

type MoleculePropertyLabelStackLine = {
  key: string;
  text: string;
  color: string;
  title: string;
};

type MoleculeModeVectorOverlay = {
  atomRow: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  dx: number;
  dy: number;
  magnitude: number;
};

// Stable empty defaults keep camera-only renders from invalidating overlay caches.
const EMPTY_VIEWER_ITEMS: never[] = [];

// Hover styling is handled by the scene. There is no text readout to update.
const ignoreMoleculeHover = (_readout: string) => {};

function buildModeVectorOverlayMap(
  modeDisplacements: MoleculeModeDisplacement[],
  projected: MoleculeProjectedAtom[],
  projection: MoleculeProjection,
  rotation: MoleculeRotation,
  scale: number
) {
  const vectors = new Map<number, MoleculeModeVectorOverlay>();
  if (!modeDisplacements.length || !projected.length) {
    return vectors;
  }
  const displacementByRow = new Map<number, MoleculeModeDisplacement>();
  for (const displacement of modeDisplacements) {
    if (
      Number.isFinite(displacement.atomRow) &&
      Number.isFinite(displacement.dx) &&
      Number.isFinite(displacement.dy) &&
      Number.isFinite(displacement.dz)
    ) {
      displacementByRow.set(displacement.atomRow, displacement);
    }
  }
  if (!displacementByRow.size) {
    return vectors;
  }
  let maxMagnitude = 1e-6;
  for (const displacement of displacementByRow.values()) {
    const magnitude = displacement.magnitude !== null && Number.isFinite(displacement.magnitude)
      ? Math.abs(displacement.magnitude)
      : Math.hypot(displacement.dx, displacement.dy, displacement.dz);
    maxMagnitude = Math.max(maxMagnitude, magnitude);
  }
  const screenScale = 30 * clamp(scale, 0.05, 5.5) / maxMagnitude;
  for (const point of projected) {
    const displacement = displacementByRow.get(point.atom.row);
    if (!displacement) {
      continue;
    }
    const vector = projectMoleculePoint(displacement.dx, displacement.dy, displacement.dz, projection, rotation);
    const dx = vector.x * screenScale;
    const dy = -vector.y * screenScale;
    const magnitude = displacement.magnitude !== null && Number.isFinite(displacement.magnitude)
      ? Math.abs(displacement.magnitude)
      : Math.hypot(displacement.dx, displacement.dy, displacement.dz);
    if (Math.hypot(dx, dy) < 0.35 || magnitude <= 0) {
      continue;
    }
    vectors.set(point.atom.row, {
      atomRow: point.atom.row,
      x1: point.x,
      y1: point.y,
      x2: point.x + dx,
      y2: point.y + dy,
      dx,
      dy,
      magnitude
    });
  }
  return vectors;
}

export function MoleculeViewer({
  job,
  atoms,
  bonds,
  projection,
  showLabels,
  propertySchemes = EMPTY_VIEWER_ITEMS,
  preferredPropertySchemeId = "",
  bondOrderSources = EMPTY_VIEWER_ITEMS,
  activeBondOrderSource = null,
  activeBondOrderSourceKey = "",
  bondOrderCutoff = 0.05,
  bondOrderCutoffText = "0.05",
  dipole,
  geometrySource = null,
  properties = null,
  fitReferenceAtoms = null,
  modeDisplacements = EMPTY_VIEWER_ITEMS,
  modeVectorScale = 1,
  modeAnimationScale = modeVectorScale,
  modeAnimationSpeed = 1,
  modeAnimationEnabled = true,
  modeAnimateBonds = false,
  showModeVectors = false,
  modeLabel = "",
  controlsVariant = "full",
  sceneVariant = controlsVariant === "full" ? "standard" : "compact",
  initialRepresentationMode = "ball-stick",
  initialShowBondOrders = true,
  initialShowBondOrderLabels = false,
  highlightedAtomRows = EMPTY_VIEWER_ITEMS,
  annotations = EMPTY_VIEWER_ITEMS,
  structureLayers,
  svgId = "moleculeStructurePlot",
  volumeScene = null,
  viewProtocolRef,
  onBondSelect,
  onProjectionChange,
  onShowLabelsChange,
  onBondOrderSourceKeyChange = () => undefined,
  onBondOrderCutoffTextChange = () => undefined
}: {
  job: WorkbenchJob | null;
  geometrySource?: { table_id: string; path: string; association: "explicit" | "unverified" } | null;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  projection: MoleculeProjection;
  showLabels: boolean;
  propertySchemes?: ChargeSpinScheme[];
  preferredPropertySchemeId?: MoleculePropertySchemeId;
  bondOrderSources?: BondOrderSource[];
  activeBondOrderSource?: BondOrderSource | null;
  activeBondOrderSourceKey?: string;
  bondOrderCutoff?: number;
  bondOrderCutoffText?: string;
  dipole: Record<string, unknown> | null;
  properties?: PropertiesResponse | null;
  fitReferenceAtoms?: GeometryAtom[] | null;
  modeDisplacements?: MoleculeModeDisplacement[];
  modeVectorScale?: number;
  modeAnimationScale?: number;
  modeAnimationSpeed?: number;
  modeAnimationEnabled?: boolean;
  modeAnimateBonds?: boolean;
  showModeVectors?: boolean;
  modeLabel?: string;
  controlsVariant?: "full" | "hidden" | "comparison";
  sceneVariant?: "standard" | "compact";
  initialRepresentationMode?: MoleculeRepresentationMode;
  initialShowBondOrders?: boolean;
  initialShowBondOrderLabels?: boolean;
  highlightedAtomRows?: number[];
  annotations?: MoleculeAnnotation[];
  structureLayers?: MoleculeStructureLayer[];
  svgId?: string;
  volumeScene?: SharedVolumeScene | null;
  viewProtocolRef?: { current: (() => Record<string, unknown>) | null };
  onBondSelect?: (fromRow: number, toRow: number) => void;
  onProjectionChange: (projection: MoleculeProjection) => void;
  onShowLabelsChange: (show: boolean) => void;
  onBondOrderSourceKeyChange?: (key: string) => void;
  onBondOrderCutoffTextChange?: (value: string) => void;
}) {
  const [hideHydrogens, setHideHydrogens] = useState(false);
  const [showStructureBonds, setShowStructureBonds] = useState(true);
  const [hideCarbonHydrogens, setHideCarbonHydrogens] = useState(false);
  const [showBondOrders, setShowBondOrders] = useState(initialShowBondOrders);
  const [showBondOrderLabels, setShowBondOrderLabels] = useState(initialShowBondOrderLabels);
  const [bondOrderLabelColor, setBondOrderLabelColor] = useState("#7c3aed");
  const [bondThicknessScale, setBondThicknessScale] = useState(1);
  const [bondDrawingMode, setBondDrawingMode] = useState<MoleculeBondDrawingMode>("multiplicity");
  const [showIntermolecularInteractions, setShowIntermolecularInteractions] = useState(false);
  const [showDipoleVector, setShowDipoleVector] = useState(true);
  const [dipoleVectorScale, setDipoleVectorScale] = useState(MOLECULE_DIPOLE_VECTOR_DEFAULT_SCALE);
  const [activePropertySchemeId, setActivePropertySchemeId] = useState<MoleculePropertySchemeId>("element");
  const [elementColorScheme, setElementColorScheme] = useState<MoleculeElementColorScheme>("cpk");
  const [propertyPaletteKey, setPropertyPaletteKey] = useState<MoleculePropertyPaletteKey>("cyan-rose");
  const [labelDensity, setLabelDensity] = useState(1);
  const [labelSize, setLabelSize] = useState(1);
  const [labelColorMode, setLabelColorMode] = useState<MoleculeLabelColorMode>("auto");
  const [labelCustomColor, setLabelCustomColor] = useState("#0f172a");
  const [propertyLabelMode, setPropertyLabelMode] = useState<MoleculePropertyLabelMode>("active");
  const [labelPropertySchemeId, setLabelPropertySchemeId] = useState<string>("active");
  const [labelPropertySchemeIds, setLabelPropertySchemeIds] = useState<string[]>([]);
  const [labelPropertyColors, setLabelPropertyColors] = useState<Record<string, string>>({});
  const [showPropertyScale, setShowPropertyScale] = useState(true);
  const [showAxes, setShowAxes] = useState(true);
  const [showAromaticRingCircles, setShowAromaticRingCircles] = useState(false);
  const [moleculeBackgroundMode, setMoleculeBackgroundMode] = useState<MoleculeBackgroundMode>("light");
  const [visibleBondClasses, setVisibleBondClasses] = useState<MoleculeBondClassVisibility>(DEFAULT_MOLECULE_BOND_CLASS_VISIBILITY);
  const [representationMode, setRepresentationMode] = useState<MoleculeRepresentationMode>(initialRepresentationMode);
  const [radiusModel, setRadiusModel] = useState<MoleculeRadiusModel>("auto");
  const [depthCueMode, setDepthCueMode] = useState<MoleculeDepthCueMode>("balanced");
  const [measurementEnabled, setMeasurementEnabled] = useState(false);
  const [showMeasurementLabels, setShowMeasurementLabels] = useState(true);
  const [measurementColor, setMeasurementColor] = useState("#1d4ed8");
  const [measurementMode, setMeasurementMode] = useState<MoleculeMeasurementMode>("distance");
  const [measurementRows, setMeasurementRows] = useState<number[]>([]);
  const [measurementRecords, setMeasurementRecords] = useState<MoleculeMeasurementRecord[]>([]);
  const [selectedAtomRow, setSelectedAtomRow] = useState<number | null>(null);
  const [moleculeDragMode, setMoleculeDragMode] = useState<MoleculeCanvasDragMode>("rotate");
  const [isFocusMode, setIsFocusMode] = useState(false);
  const canvasShell = useRef<HTMLDivElement>(null);
  const canvasFrame = useRef<HTMLDivElement>(null);
  const fullscreenControl = useRef<HTMLButtonElement>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [fullscreenSize, setFullscreenSize] = useState<{ width: number; height: number } | null>(null);
  const [fullscreenError, setFullscreenError] = useState(false);
  const [liveFit, setLiveFit] = useState(false);
  const [fitRevision, setFitRevision] = useState(0);
  const [pngExportScale, setPngExportScale] = useState(6);
  const [pngExportBackground, setPngExportBackground] = useState<MoleculePngBackground>("white");
  const commandDockRef = useRef<HTMLDivElement | null>(null);
  const { closeMenus: closeMoleculeToolMenus, onToggle: handleMoleculeToolMenuToggle } = useMoleculeMenus(commandDockRef);
  const moleculeSvgRef = useRef<SVGSVGElement | null>(null);
  const lastAppliedPreferredPropertySchemeIdRef = useRef<MoleculePropertySchemeId>("");
  const depthCueStrength = MOLECULE_DEPTH_CUE_OPTIONS[depthCueMode].strength;
  const effectiveRadiusModel = effectiveMoleculeRadiusModel(representationMode, radiusModel);
  const compactScene = sceneVariant === "compact";
  const dockedWidth = isFocusMode ? 1360 : volumeScene ? 720 : compactScene ? 920 : 1040;
  const dockedHeight = Math.round(clamp(
    compactScene
      ? 310 + Math.sqrt(atoms.length || 1) * 14
      : volumeScene && !isFocusMode ? 540 : (isFocusMode ? 560 : 420) + Math.sqrt(atoms.length || 1) * (isFocusMode ? 30 : 24),
    compactScene ? 330 : isFocusMode ? 660 : 460,
    compactScene ? 460 : isFocusMode ? 860 : 660
  ));
  const width = isFullscreen ? fullscreenSize?.width ?? dockedWidth : dockedWidth;
  const height = isFullscreen ? fullscreenSize?.height ?? dockedHeight : dockedHeight;

  useEffect(() => {
    const shell = canvasShell.current;
    if (!shell || volumeScene) return;
    const syncFullscreen = (event: Event) => {
      if (event.target !== shell) return;
      setIsFullscreen(document.fullscreenElement === shell);
      fullscreenControl.current?.focus({ preventScroll: true });
    };
    shell.addEventListener("fullscreenchange", syncFullscreen);
    return () => shell.removeEventListener("fullscreenchange", syncFullscreen);
  }, [Boolean(volumeScene)]);

  useEffect(() => {
    const frame = canvasFrame.current;
    if (!isFullscreen || !frame) return;
    const observer = new ResizeObserver(([entry]) => {
      const width = Math.max(1, Math.round(entry.contentRect.width));
      const height = Math.max(1, Math.round(entry.contentRect.height));
      setFullscreenSize(current => current?.width === width && current.height === height ? current : { width, height });
    });
    observer.observe(frame);
    return () => observer.disconnect();
  }, [isFullscreen]);

  async function toggleFullscreen() {
    const shell = canvasShell.current;
    if (!shell) return;
    setFullscreenError(false);
    try {
      if (document.fullscreenElement === shell) await document.exitFullscreen();
      else await shell.requestFullscreen();
    } catch {
      setFullscreenError(true);
    }
  }

  const sceneFitInset = useMemo(() => compactScene
    ? { left: 26, right: 26, top: 22, bottom: 22 }
    : MOLECULE_PRIMARY_SCENE_FIT_INSET, [compactScene]);
  const hiddenRows = useMemo(
    () => hiddenHydrogenRows(atoms, bonds, hideHydrogens, hideCarbonHydrogens),
    [atoms, bonds, hideHydrogens, hideCarbonHydrogens]
  );
  const visibleAtoms = useMemo(
    () => atoms.filter((atom) => !hiddenRows.has(atom.row)),
    [atoms, hiddenRows]
  );
  const fitVisibleAtoms = useMemo(
    () => fitReferenceAtoms?.length ? fitReferenceAtoms.filter((atom) => !hiddenRows.has(atom.row)) : null,
    [fitReferenceAtoms, hiddenRows]
  );
  const visibleStructureLayers = useMemo(() => structureLayers?.map(layer => {
    const hidden = hiddenHydrogenRows(layer.atoms, layer.bonds, hideHydrogens, hideCarbonHydrogens);
    return {
      ...layer,
      hiddenAtomRows: Array.from(hidden),
      atoms: layer.atoms.filter(atom => !hidden.has(atom.row)),
      bonds: layer.bonds.filter(bond => !hidden.has(bond.from.row) && !hidden.has(bond.to.row)
        && visibleBondClasses[moleculeBondClass(bond)])
    };
  }), [structureLayers, hideHydrogens, hideCarbonHydrogens, visibleBondClasses]);
  const {
    rotation, setRotation, sceneZoom, setSceneZoom, scenePan, setScenePan,
    isDragging, dragDidMoveRef, startMoleculeCanvasDrag, stopGesture, currentCamera
  } = useMoleculeCamera({
    svgRef: moleculeSvgRef, active: visibleAtoms.length > 0 || Boolean(volumeScene), width, height,
    projection, dragMode: moleculeDragMode, onProjectionChange, onGestureStart: closeMoleculeToolMenus
  });
  const clampedSceneZoom = sceneZoom;
  const isMomentumRotating = false;
  const atomIdentityByRow = useMemo(
    () => new Map(visibleAtoms.map((atom) => [atom.row, `${atom.symbol}${atom.row}`])),
    [visibleAtoms]
  );
  const visibleBonds = useMemo(
    () => bonds.filter((bond) =>
      !hiddenRows.has(bond.from.row) &&
      !hiddenRows.has(bond.to.row) &&
      visibleBondClasses[moleculeBondClass(bond)]
    ),
    [bonds, hiddenRows, visibleBondClasses]
  );
  const activePropertyScheme = activePropertySchemeId === "element"
    ? null
    : propertySchemes.find((scheme) => scheme.id === activePropertySchemeId) ?? null;
  const propertyPalette = MOLECULE_PROPERTY_PALETTES[propertyPaletteKey] ?? MOLECULE_PROPERTY_PALETTES["cyan-rose"];
  const propertyValuesByAtom = useMemo(() => {
    const values = new Map<number, ChargeSpinAtomValue>();
    if (!activePropertyScheme) {
      return values;
    }
    for (const row of activePropertyScheme.rows) {
      if (!hiddenRows.has(row.atomRow) && !values.has(row.atomRow)) {
        values.set(row.atomRow, row);
      }
    }
    return values;
  }, [activePropertyScheme, hiddenRows]);
  const labelTextColors = useMemo(
    () => moleculeLabelContrastColors(moleculeBackgroundMode, labelColorMode, labelCustomColor),
    [labelColorMode, labelCustomColor, moleculeBackgroundMode]
  );
  const measurementTextColors = useMemo(() => moleculeCustomAnnotationColors(measurementColor), [measurementColor]);
  const bondOrderLabelTextColors = useMemo(() => moleculeCustomAnnotationColors(bondOrderLabelColor), [bondOrderLabelColor]);
  const labelPropertyScheme = useMemo(() => {
    if (labelPropertySchemeId === "active") {
      return activePropertyScheme;
    }
    return propertySchemes.find((scheme) => scheme.id === labelPropertySchemeId) ?? activePropertyScheme;
  }, [activePropertyScheme, labelPropertySchemeId, propertySchemes]);
  const labelPropertySchemes = useMemo(() => {
    if (propertyLabelMode === "none") {
      return [];
    }
    if (propertyLabelMode === "active" || propertyLabelMode === "selected-atom") {
      return labelPropertyScheme ? [labelPropertyScheme] : [];
    }
    return labelPropertySchemeIds
      .map((schemeId) => propertySchemes.find((scheme) => scheme.id === schemeId) ?? null)
      .filter((scheme): scheme is ChargeSpinScheme => scheme !== null)
      .slice(0, 5);
  }, [labelPropertyScheme, labelPropertySchemeIds, propertyLabelMode, propertySchemes]);
  const labelPropertyEntries = useMemo(() => labelPropertySchemes.map((scheme, index) => ({
    scheme,
    valuesByAtom: moleculeValuesByAtomForScheme(scheme, hiddenRows),
    color: labelPropertyColors[scheme.id] ?? defaultMoleculePropertyLabelColor(index, scheme.kind, moleculeBackgroundMode)
  })), [hiddenRows, labelPropertyColors, labelPropertySchemes, moleculeBackgroundMode]);
  const propertyLabelScoreByAtom = useMemo(() => {
    const scores = new Map<number, { value: number }>();
    for (const entry of labelPropertyEntries) {
      const normalizer = entry.scheme.maxAbs || Math.max(Math.abs(entry.scheme.min), Math.abs(entry.scheme.max), 1);
      for (const row of entry.valuesByAtom.values()) {
        const score = Math.abs(row.value) / normalizer;
        const existing = scores.get(row.atomRow);
        if (!existing || score > existing.value) {
          scores.set(row.atomRow, { value: score });
        }
      }
    }
    return scores;
  }, [labelPropertyEntries]);
  const propertyLabelStacksByAtom = useMemo(() => {
    const stacks = new Map<number, MoleculePropertyLabelStackLine[]>();
    const compactLabels = labelPropertyEntries.length > 1 || propertyLabelMode === "selected" || propertyLabelMode === "selected-atom";
    for (const entry of labelPropertyEntries) {
      for (const row of entry.valuesByAtom.values()) {
        const lines = stacks.get(row.atomRow) ?? [{
          key: `${row.atomRow}-identity`,
          text: atomIdentityByRow.get(row.atomRow) ?? `Atom ${row.atomRow}`,
          color: labelTextColors.fill,
          title: "Atom identity"
        }];
        lines.push({
          key: `${entry.scheme.id}-${row.key}`,
          text: compactLabels
            ? `${moleculePropertyLabelPrefix(entry.scheme)} ${moleculePropertyLabelValue(row.value)}`
            : moleculePropertyLabelValue(row.value),
          color: entry.color,
          title: `${entry.scheme.label} ${entry.scheme.kind} ${row.value.toFixed(6)} (${row.provenance})`
        });
        stacks.set(row.atomRow, lines);
      }
    }
    return stacks;
  }, [atomIdentityByRow, labelPropertyEntries, labelTextColors.fill, propertyLabelMode]);
  const propertyLabelTextByAtom = useMemo(() => {
    const labels = new Map<number, string[]>();
    for (const [atomRow, lines] of propertyLabelStacksByAtom) {
      labels.set(atomRow, lines.map((line) => line.text));
    }
    return labels;
  }, [propertyLabelStacksByAtom]);
  const covalentComponentBonds = useMemo(
    () => buildCovalentComponentBonds(atoms, bonds),
    [atoms, bonds]
  );
  const interactions = useMemo(
    () => buildIntermolecularInteractions(atoms, bonds, covalentComponentBonds),
    [atoms, bonds, covalentComponentBonds]
  );
  const visibleInteractions = useMemo(
    () => showIntermolecularInteractions && visibleBondClasses.intermolecular
      ? interactions.filter((interaction) => !hiddenRows.has(interaction.from.row) && !hiddenRows.has(interaction.to.row))
      : [],
    [hiddenRows, interactions, showIntermolecularInteractions, visibleBondClasses]
  );
  const hiddenHydrogenCount = atoms.length - visibleAtoms.length;
  const isFreeProjection = projection === "free";
  const rotationMotion = isFreeProjection
    ? isDragging
      ? "dragging"
      : isMomentumRotating
        ? "glide"
        : "free"
    : "fixed";
  const orientationState = useMemo(
    () => moleculeOrientationState(projection, rotation),
    [projection, rotation]
  );
  const fitAtoms = useMemo(() => {
    const layerAtoms = visibleStructureLayers?.filter(layer => layer.visible !== false).flatMap(layer => layer.atoms);
    if (layerAtoms?.length) return layerAtoms;
    if (fitVisibleAtoms?.length) return fitVisibleAtoms;
    if (visibleAtoms.length) return visibleAtoms;
    if (fitReferenceAtoms?.length) return fitReferenceAtoms;
    if (atoms.length) return atoms;
    return (volumeScene?.gridCorners ?? []).map(([x, y, z], i) => ({
      row: i + 1, symbol: "X", label: "grid", x, y, z, xAng: x, yAng: y, zAng: z
    }));
  }, [visibleStructureLayers, fitVisibleAtoms, visibleAtoms, fitReferenceAtoms, atoms, volumeScene?.gridCorners]);
  // The fitted camera is intentionally independent of rotation and visibility.
  // Capture the first arriving surface bounds, then retain the camera through
  // cutoff/visibility changes. New molecular geometry, viewport changes and Fit
  // explicitly establish a new frame; Live fit follows the current bounds.
  const fixedFitFrame = useMemo(() => createMoleculeFitFrame(
    structureLayers && fitRevision === 0 && fitReferenceAtoms?.length ? fitReferenceAtoms : fitAtoms,
    projection, dockedWidth, dockedHeight, currentCamera.current.rotation, sceneFitInset
  ), [atoms, Boolean(fitReferenceAtoms?.length), dockedWidth, dockedHeight, sceneFitInset, fitRevision]);
  const fitFrame = useMemo(() => {
    if (liveFit) return createMoleculeFitFrame(fitAtoms, projection, width, height, rotation, sceneFitInset);
    if (!isFullscreen) return fixedFitFrame;
    // Resize the existing fit without changing its molecular pivot or camera state.
    const scale = Math.min(width / dockedWidth, height / dockedHeight);
    return {
      ...fixedFitFrame,
      scale: fixedFitFrame.scale * scale,
      screenOffset: {
        x: width / 2 + (fixedFitFrame.screenOffset.x - dockedWidth / 2) * scale,
        y: height / 2 + (fixedFitFrame.screenOffset.y - dockedHeight / 2) * scale
      }
    };
  }, [liveFit, fitAtoms, projection, width, height, rotation, sceneFitInset, fixedFitFrame, isFullscreen, dockedWidth, dockedHeight]);
  const projected = useMemo(
    () => projectMoleculeAtoms(visibleAtoms, projection, width, height, rotation, representationMode, 1, sceneFitInset, radiusModel, fitVisibleAtoms, Boolean(volumeScene), fitFrame),
    [Boolean(volumeScene), fitFrame, fitVisibleAtoms, height, projection, radiusModel, representationMode, rotation, sceneFitInset, visibleAtoms, width]
  );
  const projectedStructureLayers = useMemo(() => visibleStructureLayers?.filter(layer => layer.visible !== false).map(layer => ({
    ...layer,
    projected: projectMoleculeAtoms(layer.atoms, projection, width, height, rotation, "licorice", 1, sceneFitInset, "auto", null, false, fitFrame)
  })), [visibleStructureLayers, projection, width, height, rotation, sceneFitInset, fitFrame]);
  const moleculeSceneTransform = `translate(${(width / 2 + scenePan.x).toFixed(2)} ${(height / 2 + scenePan.y).toFixed(2)}) scale(${clampedSceneZoom.toFixed(4)}) translate(${(-width / 2).toFixed(2)} ${(-height / 2).toFixed(2)})`;
  const volumeWorldToScene = useMemo(() => {
    if (!volumeScene) return null;
    const reference = fitVisibleAtoms?.length ? fitVisibleAtoms : visibleAtoms.length ? visibleAtoms : (volumeScene.gridCorners ?? []).map(([x, y, z], i) => ({ row: i + 1, symbol: "X", label: "grid", x, y, z, xAng: x, yAng: y, zAng: z }));
    if (!reference.length) return null;
    // Probe the very same affine projection used by atoms. This preserves the
    // molecular frame for arbitrary field origins, rotations and axis views.
    const probes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]].map(([xAng, yAng, zAng], index) => ({ ...reference[0], row: -(index + 1), xAng, yAng, zAng }));
    const projectedProbes = projectMoleculeAtoms(probes, projection, width, height, rotation, representationMode, 1, sceneFitInset, radiusModel, reference, false, fitFrame);
    const origin = projectedProbes[0];
    const scale = Math.hypot(...projectedProbes.slice(1).map(point => point.x - origin.x));
    return [
      projectedProbes[1].x - origin.x, projectedProbes[1].y - origin.y, (projectedProbes[1].depth - origin.depth) * scale, 0,
      projectedProbes[2].x - origin.x, projectedProbes[2].y - origin.y, (projectedProbes[2].depth - origin.depth) * scale, 0,
      projectedProbes[3].x - origin.x, projectedProbes[3].y - origin.y, (projectedProbes[3].depth - origin.depth) * scale, 0,
      origin.x, origin.y, origin.depth * scale, 1
    ];
  }, [Boolean(volumeScene), volumeScene?.gridCorners, visibleAtoms, fitVisibleAtoms, projection, width, height, rotation, representationMode, sceneFitInset, radiusModel, fitFrame]);
  const projectedDepthRange = useMemo(() => moleculeDepthRange(projected), [projected]);
  const propertyLabelRows = useMemo(() => {
    if (!showLabels || !labelPropertyEntries.length) {
      return new Set<number>();
    }
    if (propertyLabelMode === "selected-atom") {
      return selectedAtomRow !== null && propertyLabelScoreByAtom.has(selectedAtomRow)
        ? new Set([selectedAtomRow])
        : new Set<number>();
    }
    return selectMoleculePropertyLabelRows(projected, propertyLabelScoreByAtom, labelDensity);
  }, [labelDensity, labelPropertyEntries.length, projected, propertyLabelMode, propertyLabelScoreByAtom, selectedAtomRow, showLabels]);
  const atomLabelRows = useMemo(
    () => {
      if (!showLabels) {
        return new Set<number>();
      }
      if (propertyLabelMode === "selected-atom") {
        return selectedAtomRow !== null && !propertyLabelRows.has(selectedAtomRow)
          ? new Set([selectedAtomRow])
          : new Set<number>();
      }
      if (propertyLabelRows.size) {
        const rows = new Set<number>();
        if (selectedAtomRow !== null && !propertyLabelRows.has(selectedAtomRow)) {
          rows.add(selectedAtomRow);
        }
        for (const row of measurementRows) {
          if (!propertyLabelRows.has(row)) {
            rows.add(row);
          }
        }
        return rows;
      }
      const rows = selectMoleculeAtomLabelRows(projected, selectedAtomRow, measurementRows, propertyLabelRows, labelDensity);
      return rows;
    },
    [labelDensity, measurementRows, projected, propertyLabelMode, propertyLabelRows, selectedAtomRow, showLabels]
  );
  const atomMap = useMemo(() => new Map(projected.map((point) => [point.atom.row, point])), [projected]);
  const modeVectorByRow = useMemo(() => {
    return buildModeVectorOverlayMap(modeDisplacements, projected, projection, rotation, modeVectorScale);
  }, [modeDisplacements, modeVectorScale, projected, projection, rotation]);
  const modeAnimationVectorByRow = useMemo(() => {
    return buildModeVectorOverlayMap(modeDisplacements, projected, projection, rotation, modeAnimationScale);
  }, [modeDisplacements, modeAnimationScale, projected, projection, rotation]);
  const modeVectorItems = useMemo(
    () => Array.from(modeVectorByRow.values()).sort((a, b) => a.magnitude - b.magnitude),
    [modeVectorByRow]
  );
  const modeAnimationVectorItems = useMemo(
    () => Array.from(modeAnimationVectorByRow.values()).sort((a, b) => a.magnitude - b.magnitude),
    [modeAnimationVectorByRow]
  );
  const modeAnimationDuration = `${(2.2 / clamp(modeAnimationSpeed, 0.2, 3)).toFixed(2)}s`;
  const modeAnimationActive = Boolean(modeAnimationEnabled && modeAnimationVectorItems.length);
  const modeBondAnimationActive = Boolean(modeAnimationActive && modeAnimateBonds);
  useMoleculeSvgVisibility(moleculeSvgRef, modeAnimationActive, visibleAtoms.length > 0);
  const aromaticRingOverlays = useMemo(
    () => controlsVariant === "hidden" && !showAromaticRingCircles
      ? []
      : buildAromaticRingOverlays(visibleBonds, atomMap),
    [atomMap, controlsVariant, showAromaticRingCircles, visibleBonds]
  );
  const parserBondOrderCount = useMemo(
    () => visibleBonds.reduce((count, bond) => count + Number(bond.bondOrder !== null), 0),
    [visibleBonds]
  );
  const showBondLabels = showBondOrders && showBondOrderLabels && parserBondOrderCount > 0;
  const labeledBondKeys = useMemo(
    () => new Set(showBondLabels
      ? selectBondOrderLabelBonds(visibleBonds).map((bond) => atomPairKey(bond.from, bond.to))
      : []),
    [showBondLabels, visibleBonds]
  );
  const projectedBondLabelItems = useMemo(
    () => !showBondLabels ? [] : visibleBonds
      .map((bond) => ({
        bond,
        from: atomMap.get(bond.from.row),
        to: atomMap.get(bond.to.row),
        key: atomPairKey(bond.from, bond.to)
      }))
      .filter((item): item is { bond: GeometryBond; from: MoleculeProjectedAtom; to: MoleculeProjectedAtom; key: string } =>
        Boolean(item.from && item.to && item.bond.bondOrder !== null && labeledBondKeys.has(item.key))
      ),
    [atomMap, labeledBondKeys, showBondLabels, visibleBonds]
  );
  const hiddenVisibleBondClassCount = moleculeBondClassKeys().filter((key) => !visibleBondClasses[key]).length;
  const enabledBondClassCount = moleculeBondClassKeys().length - hiddenVisibleBondClassCount;
  const bondClassCounts = useMemo(
    () => summarizeMoleculeBondClasses(bonds, interactions),
    [bonds, interactions]
  );
  const moleculeFacts = useMemo(
    () => buildMoleculeFactStrip({
      job,
      properties,
      atoms,
      visibleAtoms,
      visibleBonds,
      interactions,
      activePropertyScheme,
      mappedPropertyAtoms: propertyValuesByAtom.size
    }),
    [activePropertyScheme, atoms, interactions, job, properties, propertyValuesByAtom.size, visibleAtoms, visibleBonds]
  );
  const sortedAtoms = useMemo(() => projected.slice().sort((a, b) => a.depth - b.depth), [projected]);
  const sortedBonds = useMemo(() => visibleBonds
    .map((bond) => ({ bond, from: atomMap.get(bond.from.row), to: atomMap.get(bond.to.row) }))
    .filter((item): item is { bond: GeometryBond; from: MoleculeProjectedAtom; to: MoleculeProjectedAtom } => Boolean(item.from && item.to))
    .sort((a, b) => ((a.from.depth + a.to.depth) / 2) - ((b.from.depth + b.to.depth) / 2)),
    [atomMap, visibleBonds]);
  const sortedInteractions = useMemo(() => visibleInteractions
    .map((interaction) => ({ interaction, from: atomMap.get(interaction.from.row), to: atomMap.get(interaction.to.row) }))
    .filter((item): item is { interaction: GeometryInteraction; from: MoleculeProjectedAtom; to: MoleculeProjectedAtom } => Boolean(item.from && item.to))
    .sort((a, b) => ((a.from.depth + a.to.depth) / 2) - ((b.from.depth + b.to.depth) / 2)),
    [atomMap, visibleInteractions]);
  const measurementAtomCount = moleculeMeasurementAtomCount(measurementMode);
  const atomsByRow = useMemo(() => new Map(atoms.map((atom) => [atom.row, atom])), [atoms]);
  const selectedMeasurementAtoms = useMemo(() => measurementRows
    .map((row) => atomsByRow.get(row) ?? null)
    .filter((atom): atom is GeometryAtom => atom !== null), [atomsByRow, measurementRows]);
  const nextMeasurementSequence = useMemo(
    () => measurementRecords.reduce((max, record) => Math.max(max, record.sequence), 0) + 1,
    [measurementRecords]
  );
  const measurement = useMemo(() => selectedMeasurementAtoms.length === measurementAtomCount
    ? buildMoleculeMeasurementRecord(measurementMode, selectedMeasurementAtoms, nextMeasurementSequence)
    : null, [measurementAtomCount, measurementMode, nextMeasurementSequence, selectedMeasurementAtoms]);
  const projectedMeasurementRecords = useMemo(() => measurementRecords
    .map((record) => ({
      measurement: record,
      projectedAtoms: record.atoms
        .map((atom) => atomMap.get(atom.row) ?? null)
        .filter((point): point is MoleculeProjectedAtom => point !== null)
    }))
    .filter((record) => record.projectedAtoms.length === record.measurement.atoms.length),
    [atomMap, measurementRecords]);
  const latestMeasurement = measurement ?? measurementRecords[measurementRecords.length - 1] ?? null;
  const showInteractionLabels = showLabels && showIntermolecularInteractions && visibleAtoms.length <= 48 && sortedInteractions.length <= 48;
  const selectedAtom = useMemo(() => selectedAtomRow === null
    ? null
    : visibleAtoms.find((atom) => atom.row === selectedAtomRow) ?? null, [selectedAtomRow, visibleAtoms]);
  const selectedAtomProperty = selectedAtom ? propertyValuesByAtom.get(selectedAtom.row) ?? null : null;
  const selectedAtomBonds = useMemo(() => selectedAtom
    ? visibleBonds.filter((bond) => bond.from.row === selectedAtom.row || bond.to.row === selectedAtom.row)
    : [], [selectedAtom, visibleBonds]);
  const selectedAtomContacts = useMemo(() => selectedAtom
    ? visibleInteractions.filter((interaction) => interaction.from.row === selectedAtom.row || interaction.to.row === selectedAtom.row)
    : [], [selectedAtom, visibleInteractions]);
  const selectedAtomNeighbors = useMemo(() => selectedAtom
    ? buildMoleculeAtomNeighbors(selectedAtom, visibleAtoms, selectedAtomBonds, selectedAtomContacts)
    : [], [selectedAtom, selectedAtomBonds, selectedAtomContacts, visibleAtoms]);
  const selectedAtomEnvironment = useMemo(() => selectedAtom
    ? buildMoleculeAtomEnvironmentAudit(
        selectedAtom,
        activePropertyScheme,
        selectedAtomProperty,
        selectedAtomBonds,
        selectedAtomContacts,
        selectedAtomNeighbors,
        propertyValuesByAtom
      )
    : null, [activePropertyScheme, propertyValuesByAtom, selectedAtom, selectedAtomBonds, selectedAtomContacts, selectedAtomNeighbors, selectedAtomProperty]);
  const selectedNeighborToneByRow = useMemo(
    () => new Map(selectedAtomNeighbors.map((neighbor) => [neighbor.atom.row, neighbor.tone])),
    [selectedAtomNeighbors]
  );
  const dipoleVector = useMemo(() => dipoleVectorDebye(dipole), [dipole]);
  const dipoleVectorMagnitude = vectorMagnitudeNullable(dipoleVector);
  const dipoleMagnitude = firstNumber(dipole?.magnitude_Debye, dipoleVectorMagnitude);
  const hasDrawableDipoleVector = hasDrawableVectorMagnitude(dipoleMagnitude, dipoleVectorMagnitude);
  const visibleDipoleVector = showDipoleVector && hasDrawableDipoleVector;
  const moleculeExportReadout = [
    `${visibleAtoms.length} visible atom(s)`,
    `${visibleBonds.length} visible bond(s)`,
    `${representationMode} representation`,
    `${projection} projection`,
    `zoom ${Math.round(clampedSceneZoom * 100)}%`,
    activePropertyScheme ? `${activePropertyScheme.label} ${activePropertyScheme.kind}` : `${elementColorScheme} element colors`,
    visibleDipoleVector ? `dipole |μ| ${dipoleMagnitude?.toFixed(4) ?? "unknown"} D` : null
  ].filter(Boolean).join("; ");
  const dipoleArrow = useMemo(() => visibleDipoleVector
    ? projectMoleculeDipoleArrow(dipoleVector, projection, projected, width, height, dipoleMagnitude, dipoleVectorScale, rotation)
    : null, [dipoleMagnitude, dipoleVector, dipoleVectorScale, height, projected, projection, rotation, visibleDipoleVector, width]);
  const labelPlacements = useMemo(
    () => !atomLabelRows.size && !propertyLabelRows.size && !projectedBondLabelItems.length
      ? { atomLabels: new Map(), propertyLabels: new Map(), bondLabels: new Map() }
      : buildMoleculeLabelPlacements(
      projected,
      atomLabelRows,
      propertyLabelRows,
      propertyLabelScoreByAtom,
      propertyLabelTextByAtom,
      projectedBondLabelItems,
      width,
      height,
      dipoleArrow ? moleculeDipoleArrowLabelReservations(dipoleArrow) : undefined,
      labelSize
    ),
    [atomLabelRows, dipoleArrow, height, labelSize, projected, projectedBondLabelItems, propertyLabelRows, propertyLabelScoreByAtom, propertyLabelTextByAtom, width]
  );
  // Build export-only rows and atom/bond copies when requested, never while dragging.
  function getMoleculeViewProtocolManifest() {
    const input = {
      geometrySource,
      bonds,
      atoms,
      visibleAtoms,
      visibleBonds,
      interactions,
      visibleInteractions,
      activePropertyScheme,
      mappedPropertyAtoms: propertyValuesByAtom.size,
      propertyPaletteKey,
      elementColorScheme,
      projection,
      rotation,
      representationMode,
      radiusModel,
      hideHydrogens,
      hideCarbonHydrogens,
      hiddenHydrogenCount,
      showLabels,
      showBondOrders,
      showBondOrderLabels,
      bondOrderLabelColor,
      bondDrawingMode,
      depthCueMode,
      depthCueStrength,
      showIntermolecularInteractions,
      visibleBondClasses,
      activeBondOrderSource,
      bondOrderCutoff,
      dipole,
      showDipoleVector: visibleDipoleVector,
      dipoleVectorScale,
      parserBondOrderCount,
      measurementMode,
      measurementRows,
      measurement: latestMeasurement,
      measurementRecords,
      showMeasurementLabels,
      measurementColor,
      selectedAtom,
      width,
      height,
      sceneFitInset,
      sceneZoom: clampedSceneZoom,
      scenePan,
      focusMode: isFocusMode,
      inertialRotation: false,
      rotationMotion
    };
    const manifest = buildMoleculeViewProtocolManifest({ ...input, rows: buildMoleculeViewProtocolRows(input) });
    return {
      ...manifest,
      camera: { ...manifest.camera, live_fit: liveFit, fit_frame: fitFrame },
      ...(visibleStructureLayers ? { structure_layers: visibleStructureLayers.map(layer => ({
        key: layer.key, label: layer.label, color: layer.color, opacity: layer.opacity,
        visible: layer.visible !== false, visible_atom_rows: layer.atoms.map(atom => atom.row),
        hidden_atom_rows: layer.hiddenAtomRows, bonds_visible: showStructureBonds,
        atoms: layer.atoms, bonds: layer.bonds
      })) } : {}),
      annotations,
      ...(volumeScene ? { volume: volumeSceneExportMetadata(volumeScene) } : {})
    };
  }
  useEffect(() => {
    if (viewProtocolRef) viewProtocolRef.current = getMoleculeViewProtocolManifest;
    return () => { if (viewProtocolRef) viewProtocolRef.current = null; };
  });
  useEffect(() => {
    setScenePan((current) => {
      const next = clampMoleculeScenePan(current, width, height, clampedSceneZoom);
      return next.x === current.x && next.y === current.y ? current : next;
    });
  }, [clampedSceneZoom, height, width]);

  useEffect(() => {
    const preferredIsAvailable = Boolean(preferredPropertySchemeId) && propertySchemes.some((scheme) => scheme.id === preferredPropertySchemeId);
    if (preferredIsAvailable && lastAppliedPreferredPropertySchemeIdRef.current !== preferredPropertySchemeId) {
      lastAppliedPreferredPropertySchemeIdRef.current = preferredPropertySchemeId;
      setActivePropertySchemeId(preferredPropertySchemeId);
      return;
    }
    if (!preferredIsAvailable) lastAppliedPreferredPropertySchemeIdRef.current = "";
    if (activePropertySchemeId !== "element" && !propertySchemes.some((scheme) => scheme.id === activePropertySchemeId)) {
      setActivePropertySchemeId(preferredIsAvailable ? preferredPropertySchemeId : "element");
    }
  }, [activePropertySchemeId, preferredPropertySchemeId, propertySchemes]);

  useEffect(() => {
    if (labelPropertySchemeId !== "active" && !propertySchemes.some((scheme) => scheme.id === labelPropertySchemeId)) {
      setLabelPropertySchemeId("active");
    }
  }, [labelPropertySchemeId, propertySchemes]);

  useEffect(() => {
    setMeasurementRows([]);
  }, [measurementMode]);

  useEffect(() => {
    if (!measurementEnabled && measurementRows.length) {
      setMeasurementRows([]);
    }
  }, [measurementEnabled, measurementRows.length]);

  useEffect(() => {
    if (selectedAtomRow !== null && !visibleAtoms.some((atom) => atom.row === selectedAtomRow)) {
      setSelectedAtomRow(null);
    }
  }, [selectedAtomRow, visibleAtoms]);

  function toggleSelectedAtomRow(atomRow: number) {
    setSelectedAtomRow((current) => current === atomRow ? null : atomRow);
  }

  function fitMoleculeView() {
    stopGesture();
    setSceneZoom(1);
    setScenePan({ x: 0, y: 0 });
    setFitRevision(current => current + 1);
  }

  function changeLiveFit(enabled: boolean) {
    stopGesture();
    setLiveFit(enabled);
    setFitRevision(current => current + 1);
  }

  function resetMoleculeView() {
    stopGesture();
    setRotation(DEFAULT_MOLECULE_ROTATION);
    fitMoleculeView();
  }

  function activateMoleculeRotationMode() {
    stopGesture();
    setMoleculeDragMode("rotate");
    if (!isFreeProjection) onProjectionChange("free");
  }

  function appendMeasurementRecord(mode: MoleculeMeasurementMode, pickedAtoms: GeometryAtom[]) {
    setMeasurementRecords((records) => {
      const nextSequence = records.reduce((max, record) => Math.max(max, record.sequence), 0) + 1;
      const record = buildMoleculeMeasurementRecord(mode, pickedAtoms, nextSequence);
      if (!record) {
        return records;
      }
      const recordKey = moleculeMeasurementKey(record);
      if (records.some((existing) => moleculeMeasurementKey(existing) === recordKey)) {
        return records;
      }
      return records.concat(record);
    });
  }

  function selectMeasurementAtom(event: ReactMouseEvent<SVGGElement>, atom: GeometryAtom) {
    if (!measurementEnabled || (dragDidMoveRef.current && event.type !== "keydown")) {
      return;
    }
    event.stopPropagation();
    if (measurementRows.includes(atom.row)) {
      setMeasurementRows(measurementRows.filter((row) => row !== atom.row));
      return;
    }
    const nextRows = measurementRows.length >= measurementAtomCount
      ? [atom.row]
      : [...measurementRows, atom.row];
    if (nextRows.length === measurementAtomCount) {
      const pickedAtoms = nextRows
        .map((row) => atoms.find((candidate) => candidate.row === row) ?? null)
        .filter((candidate): candidate is GeometryAtom => candidate !== null);
      appendMeasurementRecord(measurementMode, pickedAtoms);
      setMeasurementRows([]);
      return;
    }
    setMeasurementRows(nextRows);
  }

  function toggleBondClass(key: MoleculeBondClass, checked: boolean) {
    setVisibleBondClasses((current) => ({
      ...current,
      [key]: checked
    }));
  }

  function toggleLabelPropertyScheme(schemeId: string, checked: boolean) {
    setLabelPropertySchemeIds((current) => {
      if (checked) {
        return current.includes(schemeId) ? current : current.concat(schemeId);
      }
      return current.filter((id) => id !== schemeId);
    });
  }

  function setLabelPropertyColor(schemeId: string, color: string) {
    setLabelPropertyColors((current) => ({
      ...current,
      [schemeId]: color
    }));
  }

  function applyRotationPreset(preset: MoleculeRotationPreset) {
    stopGesture();
    onProjectionChange("free");
    setRotation(preset.rotation);
  }

  function rollMolecule(delta: number) {
    stopGesture();
    onProjectionChange("free");
    setRotation((current) => ({
      ...current,
      z: current.z + delta
    }));
  }

  const fullscreenAction = !volumeScene && atoms.length > 0 && (
    <button ref={fullscreenControl} type="button" className="secondary-action"
      aria-label={isFullscreen ? "Exit molecular fullscreen" : "Fullscreen molecular viewer"}
      onClick={toggleFullscreen}>
      {isFullscreen ? <Minimize size={15} aria-hidden="true" /> : <Maximize size={15} aria-hidden="true" />}
      {isFullscreen ? "Exit fullscreen" : "Fullscreen"}
    </button>
  );

  const moleculeInspectorContent = (
    <div className="molecule-inspection-grid molecule-inspection-menu-grid" aria-label="Molecular inspection">
      {activePropertyScheme ? (
        <MoleculePropertyLegend
          scheme={activePropertyScheme}
          mappedCount={propertyValuesByAtom.size}
          atomCount={visibleAtoms.length}
          paletteKey={propertyPaletteKey}
        />
      ) : (
        <MoleculeElementColorLegend atoms={visibleAtoms} scheme={elementColorScheme} />
      )}
      <MoleculeOrientationReadout state={orientationState} motion={rotationMotion} />
      <MoleculeAtomInspector
        atom={selectedAtom}
        propertyScheme={activePropertyScheme}
        propertyRow={selectedAtomProperty}
        bonds={selectedAtomBonds}
        contacts={selectedAtomContacts}
        neighbors={selectedAtomNeighbors}
        measurementRows={measurementRows}
        onClear={() => setSelectedAtomRow(null)}
      />
      <MoleculeAtomEnvironmentPanel atom={selectedAtom} environment={selectedAtomEnvironment} />
    </div>
  );

  return (
    <section
      className="molecule-viewer-panel"
      data-shared-molecule-source="orca-workbench-molecule-viewer"
      data-shared-molecule-scene="full-molecule-viewer"
    >
      <div className={`molecule-primary-layout${isFocusMode ? " focus-mode" : ""}`}>
        <div className="molecule-canvas-shell" ref={canvasShell}>
          {controlsVariant === "full" && <MoleculeViewerControls
            svgId={svgId}
            hasVolumeScene={Boolean(volumeScene)}
            fullscreenAction={fullscreenAction}
            volumeExportBlocked={volumeScene?.exportBlocked}
            activeBondOrderSource={activeBondOrderSource}
            activeBondOrderSourceKey={activeBondOrderSourceKey}
            activePropertyScheme={activePropertyScheme}
            activePropertySchemeId={activePropertySchemeId}
            activateMoleculeRotationMode={activateMoleculeRotationMode}
            applyRotationPreset={applyRotationPreset}
            aromaticRingOverlays={aromaticRingOverlays}
            bondClassCounts={bondClassCounts}
            bondDrawingMode={bondDrawingMode}
            bondThicknessScale={bondThicknessScale}
            bondOrderCutoffText={bondOrderCutoffText}
            bondOrderSources={bondOrderSources}
            clampedSceneZoom={clampedSceneZoom}
            commandDockRef={commandDockRef}
            depthCueMode={depthCueMode}
            dipoleVectorScale={dipoleVectorScale}
            elementColorScheme={elementColorScheme}
            enabledBondClassCount={enabledBondClassCount}
            fitMoleculeView={fitMoleculeView}
            liveFit={liveFit}
            setLiveFit={changeLiveFit}
            handleMoleculeToolMenuToggle={handleMoleculeToolMenuToggle}
            hasDrawableDipoleVector={hasDrawableDipoleVector}
            hideCarbonHydrogens={hideCarbonHydrogens}
            hideHydrogens={hideHydrogens}
            isFocusMode={isFocusMode}
            isFreeProjection={isFreeProjection}
            measurementEnabled={measurementEnabled}
            measurementMode={measurementMode}
            measurementRecords={measurementRecords}
            measurementRows={measurementRows}
            moleculeBackgroundMode={moleculeBackgroundMode}
            setMoleculeBackgroundMode={setMoleculeBackgroundMode}
            moleculeDragMode={moleculeDragMode}
            moleculeInspectorContent={moleculeInspectorContent}
            getMoleculeViewProtocolManifest={getMoleculeViewProtocolManifest}
            onBondOrderCutoffTextChange={onBondOrderCutoffTextChange}
            onBondOrderSourceKeyChange={onBondOrderSourceKeyChange}
            onProjectionChange={onProjectionChange}
            onShowLabelsChange={onShowLabelsChange}
            labelColorMode={labelColorMode}
            labelCustomColor={labelCustomColor}
            labelDensity={labelDensity}
            labelPropertyColors={labelPropertyColors}
            labelPropertySchemeId={labelPropertySchemeId}
            labelPropertySchemeIds={labelPropertySchemeIds}
            labelSize={labelSize}
            pngExportBackground={pngExportBackground}
            pngExportScale={pngExportScale}
            projection={projection}
            propertyPalette={propertyPalette}
            propertyLabelMode={propertyLabelMode}
            propertyPaletteKey={propertyPaletteKey}
            readout={moleculeExportReadout}
            propertySchemes={propertySchemes}
            radiusModel={radiusModel}
            representationMode={representationMode}
            resetMoleculeView={resetMoleculeView}
            rollMolecule={rollMolecule}
            setActivePropertySchemeId={setActivePropertySchemeId}
            setBondDrawingMode={setBondDrawingMode}
            setBondThicknessScale={setBondThicknessScale}
            setDepthCueMode={setDepthCueMode}
            setDipoleVectorScale={setDipoleVectorScale}
            setElementColorScheme={setElementColorScheme}
            setHideCarbonHydrogens={setHideCarbonHydrogens}
            setHideHydrogens={setHideHydrogens}
            setIsFocusMode={setIsFocusMode}
            setLabelColorMode={setLabelColorMode}
            setLabelCustomColor={setLabelCustomColor}
            setLabelDensity={setLabelDensity}
            setLabelPropertyColor={setLabelPropertyColor}
            setLabelPropertySchemeId={setLabelPropertySchemeId}
            setLabelSize={setLabelSize}
            setMeasurementColor={setMeasurementColor}
            setMeasurementEnabled={setMeasurementEnabled}
            setMeasurementRecords={setMeasurementRecords}
            setMeasurementMode={setMeasurementMode}
            setMeasurementRows={setMeasurementRows}
            setMoleculeDragMode={setMoleculeDragMode}
            setPngExportBackground={setPngExportBackground}
            setPngExportScale={setPngExportScale}
            setPropertyLabelMode={setPropertyLabelMode}
            setPropertyPaletteKey={setPropertyPaletteKey}
            setRadiusModel={setRadiusModel}
            setRepresentationMode={setRepresentationMode}
            setSceneZoom={setSceneZoom}
            setShowAromaticRingCircles={setShowAromaticRingCircles}
            setShowAxes={setShowAxes}
            setShowBondOrderLabels={setShowBondOrderLabels}
            setShowBondOrders={setShowBondOrders}
            setShowDipoleVector={setShowDipoleVector}
            setShowIntermolecularInteractions={setShowIntermolecularInteractions}
            setShowMeasurementLabels={setShowMeasurementLabels}
            setShowPropertyScale={setShowPropertyScale}
            showAromaticRingCircles={showAromaticRingCircles}
            showAxes={showAxes}
            showBondOrderLabels={showBondOrderLabels}
            showBondOrders={showBondOrders}
            showIntermolecularInteractions={showIntermolecularInteractions}
            showLabels={showLabels}
            showMeasurementLabels={showMeasurementLabels}
            showPropertyScale={showPropertyScale}
            toggleBondClass={toggleBondClass}
            toggleLabelPropertyScheme={toggleLabelPropertyScheme}
            visibleBondClasses={visibleBondClasses}
            visibleDipoleVector={visibleDipoleVector}
            bondOrderLabelColor={bondOrderLabelColor}
            measurementColor={measurementColor}
            parserBondOrderCount={parserBondOrderCount}
            setBondOrderLabelColor={setBondOrderLabelColor}
          />}
          {controlsVariant === "comparison" && <div className="molecule-command-dock molecule-quick-actions" role="group" aria-label="Molecule comparison controls">
            <label>Projection <select aria-label="Projection" value={projection} onChange={event => { stopGesture(); onProjectionChange(event.target.value as MoleculeProjection); }}>
              <option value="iso">Iso</option><option value="xy">XY</option><option value="xz">XZ</option><option value="yz">YZ</option><option value="free">Free</option>
            </select></label>
            <label>Drag <select aria-label="Drag" value={moleculeDragMode} onChange={event => { stopGesture(); setMoleculeDragMode(event.target.value as MoleculeCanvasDragMode); }}>
              <option value="rotate">Rotate</option><option value="pan">Pan</option>
            </select></label>
            <label className="inline-toggle"><input aria-label="Bonds" type="checkbox" checked={showStructureBonds} onChange={event => setShowStructureBonds(event.target.checked)} />Bonds</label>
            <button type="button" className="secondary-action" aria-label="Zoom out" onClick={() => setSceneZoom(current => current - .12)}>−</button>
            <label>Zoom <input aria-label="Zoom" type="range" min={.65} max={1.8} step={.01} value={clampedSceneZoom} onChange={event => setSceneZoom(Number(event.target.value))} /></label>
            <button type="button" className="secondary-action" aria-label="Zoom in" onClick={() => setSceneZoom(current => current + .12)}>+</button>
            <label className="inline-toggle"><input aria-label="Hide H" type="checkbox" checked={hideHydrogens} onChange={event => setHideHydrogens(event.target.checked)} />Hide H</label>
            <label className="inline-toggle"><input aria-label="Hide C-H" type="checkbox" checked={hideCarbonHydrogens} onChange={event => setHideCarbonHydrogens(event.target.checked)} />Hide C-H</label>
            <label className="inline-toggle"><input aria-label="Atom labels" type="checkbox" checked={showLabels} onChange={event => onShowLabelsChange(event.target.checked)} />Labels</label>
            <button type="button" className="secondary-action" aria-label="Fit molecule view" onClick={fitMoleculeView}>Fit</button>
            {fullscreenAction}
            <label className="inline-toggle" title="Continuously resize and recenter the structure as its orientation changes"><input type="checkbox" aria-label="Live fit" checked={liveFit} onChange={event => changeLiveFit(event.target.checked)} />Live fit</label>
            <button type="button" className="secondary-action" aria-label="Reset view" onClick={() => { onProjectionChange("iso"); setMoleculeDragMode("rotate"); setHideHydrogens(false); setHideCarbonHydrogens(false); setShowStructureBonds(true); resetMoleculeView(); }}>Reset</button>
          </div>}
          {controlsVariant === "hidden" && <div className="molecule-command-dock molecule-quick-actions" role="group" aria-label="Molecule camera controls">
            <button type="button" className="secondary-action" aria-label="Fit molecule view" onClick={fitMoleculeView}>Fit</button>
            {fullscreenAction}
            <label className="inline-toggle" title="Continuously resize and recenter the structure as its orientation changes">
              <input type="checkbox" aria-label="Live fit" checked={liveFit} onChange={event => changeLiveFit(event.target.checked)} />Live fit
            </label>
          </div>}
          {controlsVariant === "full" && <div className="molecule-fact-strip" aria-label="Molecular facts">
            {moleculeFacts.map((fact) => (
              <span key={fact.key} title={fact.title}>
                <strong>{fact.label}</strong> {fact.value}
              </span>
            ))}
          </div>}
          {activePropertyScheme && showPropertyScale && (
            <MoleculeInlinePropertyScale
              scheme={activePropertyScheme}
              mappedCount={propertyValuesByAtom.size}
              atomCount={visibleAtoms.length}
              paletteKey={propertyPaletteKey}
            />
          )}
          {fullscreenError && <p className="volume-error" role="alert">This browser could not switch the molecular viewer to fullscreen.</p>}
          <div className="molecule-canvas-frame" ref={canvasFrame}>
          <MoleculeViewerScene
            svgId={svgId}
            structureLayers={projectedStructureLayers}
            showStructureBonds={showStructureBonds}
            volumeScene={volumeScene}
            volumeWorldToScene={volumeWorldToScene}
            activePropertyScheme={activePropertyScheme}
            aromaticRingOverlays={aromaticRingOverlays}
            atomLabelRows={atomLabelRows}
            atoms={atoms}
            bondDrawingMode={bondDrawingMode}
            bondThicknessScale={bondThicknessScale}
            chargeSpinColor={chargeSpinColor}
            clampedSceneZoom={clampedSceneZoom}
            depthCueStrength={depthCueStrength}
            dipoleArrow={dipoleArrow}
            dipoleMagnitude={dipoleMagnitude}
            dipoleVector={dipoleVector}
            dragDidMoveRef={dragDidMoveRef}
            effectiveRadiusModel={effectiveRadiusModel}
            elementColorScheme={elementColorScheme}
            height={height}
            isDragging={isDragging}
            isFreeProjection={isFreeProjection}
            isMomentumRotating={isMomentumRotating}
            labelPlacements={labelPlacements}
            labelDensity={labelDensity}
            labelSize={labelSize}
            labelTextColors={labelTextColors}
            bondOrderLabelTextColors={bondOrderLabelTextColors}
            labeledBondKeys={labeledBondKeys}
            measurementColor={measurementColor}
            measurementRecords={measurementRecords}
            measurementRows={measurementRows}
            measurementTextColors={measurementTextColors}
            modeAnimationDuration={modeAnimationDuration}
            modeAnimationActive={modeAnimationActive}
            modeBondAnimationActive={modeBondAnimationActive}
            modeAnimationVectorByRow={modeAnimationVectorByRow}
            modeAnimationVectorItems={modeAnimationVectorItems}
            modeLabel={modeLabel}
            modeVectorByRow={modeVectorByRow}
            modeVectorItems={modeVectorItems}
            moleculeBackgroundMode={moleculeBackgroundMode}
            moleculeDragMode={moleculeDragMode}
            moleculeSceneTransform={moleculeSceneTransform}
            moleculeSvgRef={moleculeSvgRef}
            projectedDepthRange={projectedDepthRange}
            projectedMeasurementRecords={projectedMeasurementRecords}
            projection={projection}
            propertyLabelRows={propertyLabelRows}
            propertyLabelStacksByAtom={propertyLabelStacksByAtom}
            propertyPaletteKey={propertyPaletteKey}
            propertyValuesByAtom={propertyValuesByAtom}
            radiusModel={radiusModel}
            representationMode={representationMode}
            rotation={rotation}
            rotationMotion={rotationMotion}
            scenePan={scenePan}
            selectMeasurementAtom={selectMeasurementAtom}
            selectedAtom={selectedAtom}
            selectedNeighborToneByRow={selectedNeighborToneByRow}
            setHovered={ignoreMoleculeHover}
            setSelectedAtomRow={toggleSelectedAtomRow}
            highlightedAtomRows={highlightedAtomRows}
            annotations={annotations}
            onBondSelect={onBondSelect}
            showAromaticRingCircles={showAromaticRingCircles}
            showAxes={showAxes}
            showBondLabels={showBondLabels}
            showBondOrders={showBondOrders}
            showInteractionLabels={showInteractionLabels}
            showLabels={showLabels}
            showMeasurementLabels={showMeasurementLabels}
            showModeVectors={showModeVectors}
            showPropertyScale={showPropertyScale}
            sortedAtoms={sortedAtoms}
            sortedBonds={sortedBonds}
            sortedInteractions={sortedInteractions}
            startMoleculeCanvasDrag={startMoleculeCanvasDrag}
            liveFit={liveFit}
            fitScale={fitFrame?.scale}
            visibleAtoms={visibleAtoms}
            width={width}
          />
          </div>
        </div>
      </div>
    </section>
  );
}

function moleculeValuesByAtomForScheme(scheme: ChargeSpinScheme, hiddenRows: Set<number>) {
  const values = new Map<number, ChargeSpinAtomValue>();
  for (const row of scheme.rows) {
    if (!hiddenRows.has(row.atomRow) && !values.has(row.atomRow)) {
      values.set(row.atomRow, row);
    }
  }
  return values;
}

function moleculePropertyLabelValue(value: number) {
  return value.toFixed(Math.abs(value) >= 10 ? 2 : 3);
}

function moleculePropertyLabelPrefix(scheme: ChargeSpinScheme) {
  const shortKind = scheme.kind === "spin" ? "s" : "q";
  return `${scheme.label} ${shortKind}`;
}

function defaultMoleculePropertyLabelColor(index: number, kind: string, background: MoleculeBackgroundMode) {
  const lightScene = kind === "spin"
    ? ["#be123c", "#7c2d12", "#6d28d9", "#0f766e", "#a16207"]
    : ["#0e7490", "#7c3aed", "#be123c", "#166534", "#b45309"];
  const darkScene = kind === "spin"
    ? ["#f9a8d4", "#fdba74", "#c4b5fd", "#5eead4", "#fde68a"]
    : ["#67e8f9", "#c4b5fd", "#fda4af", "#86efac", "#fcd34d"];
  const palette = background === "dark" ? darkScene : lightScene;
  return palette[index % palette.length];
}

function moleculeLabelContrastColors(
  background: MoleculeBackgroundMode,
  mode: MoleculeLabelColorMode,
  customColor: string
) {
  const fill = mode === "custom"
    ? normalizeMoleculeHexColor(customColor, background === "dark" ? "#e5edf7" : "#0f172a")
    : mode === "light"
      ? "#f8fafc"
      : mode === "dark"
        ? "#0f172a"
        : background === "dark"
          ? "#e5edf7"
          : "#0f172a";
  return {
    fill,
    stroke: moleculeLabelStrokeForFill(fill)
  };
}

function moleculeLabelStrokeForFill(fill: string) {
  return moleculeHexLuminance(fill) > 0.55 ? "#101827" : "#ffffff";
}

function moleculeCustomAnnotationColors(color: string) {
  const fill = normalizeMoleculeHexColor(color, "#0f172a");
  return {
    fill,
    stroke: moleculeLabelStrokeForFill(fill)
  };
}

function normalizeMoleculeHexColor(value: string, fallback: string) {
  const trimmed = value.trim();
  return /^#[0-9a-f]{6}$/i.test(trimmed) ? trimmed : fallback;
}

function moleculeHexLuminance(hex: string) {
  const normalized = normalizeMoleculeHexColor(hex, "#0f172a").slice(1);
  const channels = [0, 2, 4].map((offset) => parseInt(normalized.slice(offset, offset + 2), 16) / 255);
  const linear = channels.map((channel) => channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4);
  return linear[0] * 0.2126 + linear[1] * 0.7152 + linear[2] * 0.0722;
}
