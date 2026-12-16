import { CSSProperties, MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent, SyntheticEvent as ReactSyntheticEvent, useCallback, useLayoutEffect, useEffect, useMemo, useRef, useState, lazy, Suspense } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MoleculeCanvasLayer, MOLECULE_CANVAS_ATOM_THRESHOLD } from "./MoleculeCanvasLayer";
import { registerMoleculeSceneExport } from "./moleculeSceneExport";
import { volumeOverlayLegendLayout, volumeSceneDescription, volumeSceneExportMetadata } from "./volumeSceneExportModel";
import type { VolumeLayerHandle } from "./MoleculeVolumeLayer";
const MoleculeVolumeLayer = lazy(() => import("./MoleculeVolumeLayer").then(module => ({ default: module.MoleculeVolumeLayer })));

import type { PropertiesResponse, WorkbenchJob } from "../api";
import { GeometryPublicationRenderer } from "../GeometryPublicationRenderer";
import type { TableDataset } from "../workbenchModules/types";
import {
  DIPOLE_AU_TO_DEBYE,
  DEFAULT_MOLECULE_ROTATION,
  MOLECULE_ROTATION_SENSITIVITY,
  MOLECULE_ROTATION_MOMENTUM_DECAY,
  MOLECULE_ROTATION_MOMENTUM_MIN_STEP,
  MOLECULE_ROTATION_MOMENTUM_MAX_STEP,
  MOLECULE_FULL_LABEL_LIMIT,
  MOLECULE_SVG_COMFORT_NODE_LIMIT,
  MOLECULE_SVG_WARN_NODE_LIMIT,
  MOLECULE_WEBGL_ATOM_HINT,
  MOLECULE_WEBGL_NODE_HINT
} from "../workbenchDomain";
import type {
  BondOrderSource,
  ChargeSpinAtomValue,
  ChargeSpinScheme,
  GeometryAtom,
  GeometryBond,
  GeometryInteraction,
  MoleculeBondDrawingMode,
  MoleculeAtomEnvironmentAudit,
  MoleculeAtomEnvironmentRow,
  MoleculeAtomNeighbor,
  MoleculeMeasurement,
  MoleculeMeasurementMode,
  MoleculePropertySchemeId,
  MoleculeProjectedAtom,
  MoleculeProjection,
  MoleculeRadiusModel,
  MoleculeRepresentationMode,
  MoleculeRenderBudgetManifest,
  MoleculeRenderBudgetRow,
  MoleculeRotation,
  MoleculeSurfaceReadinessManifest,
  MoleculeSurfaceReadinessRow,
  MoleculeViewProtocolInput,
  MoleculeViewProtocolManifest,
  MoleculeViewerCapabilityManifest,
  MoleculeViewerCapabilityRow,
  MoleculeViewerDiagnostic,
  MoleculeViewerGate,
  MoleculeViewerGateRow,
  MoleculeViewerHandoffManifest,
  MoleculeViewerHandoffRow,
  ProvenanceAuditStatus
} from "../workbenchDomain";
import { buildBondOrderSources } from "./BondingWorkspace";
import {
  MoleculeInlinePropertyScale,
  MoleculePropertyLegend,
  buildChargeSpinSchemes,
  chargeSpinColor,
  moleculePropertyPaletteExport
} from "./ChargeSpinWorkspace";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { extractGeometryAtoms, geometryUnitLabel, isGeometryTable } from "./geometryTables";
import {
  isElectronDensitySurfaceArtifact,
  isEspSurfaceArtifact,
  isMoleculeSurfaceArtifact,
  isOrbitalSurfaceArtifact,
  isSpinDensitySurfaceArtifact
} from "./moleculeSurfaceArtifacts";
import {
  compactPathLabel,
  compactTableTitle,
  downloadFile,
  downloadJson,
  firstNumber,
  clamp,
  finiteOr,
  formatNullableNumber,
  formatNumber,
  getArray,
  getRecord,
  isPlainObject,
  joinLimitedFileNames,
  orbitalFileName,
  parseFiniteNumberInput,
  safeFileName,
  shortValue,
  summarizeStringList,
  toNumber
} from "./workbenchShared";
import { ANGSTROM } from "./workbenchUnits";
import {
  MOLECULE_ELEMENT_COLOR_SCHEME_INFO,
  MOLECULE_ELEMENT_COLOR_SCHEME_ORDER,
  elementColor,
  elementColorSchemeInfo,
  elementLegendRows,
  elementStroke,
  moleculeElementColorPalette,
  normalizeElementSymbol
} from "./moleculeElementPalettes";
import type {
  MoleculeElementColorScheme,
  MoleculeElementLegendRow
} from "./moleculeElementPalettes";
import {
  atomPairKey,
  buildCovalentComponentBonds,
  buildIntermolecularInteractions,
  distanceBetweenAtoms,
  molecularComponents
} from "./moleculeConnectivity";
import { atomFromParsedBondIndex, inferParserBondIndexBase } from "./moleculeAtomIndexing";
import {
  buildMoleculeLabelPlacements,
  buildSharedMoleculePropertyLabelPlacements,
  moleculeDipoleArrowLabelReservations,
  moleculeLabelLeader,
  selectMoleculeAtomLabelRows,
  selectMoleculePropertyLabelRows,
  selectSharedMoleculePropertyLabelRows
} from "./moleculeLabelLayout";
import {
  clampMoleculeScenePan,
  hiddenHydrogenRows,
  projectMoleculeAtoms
} from "./moleculeSceneProjection";
import {
  buildMoleculeMeasurement,
  formatAngleDegrees,
  measurementModeLabel,
  moleculeMeasurementColor,
  moleculeMeasurementAtomCount
} from "./moleculeMeasurement";
import {
  bondLabel,
  bondReadout,
  bondSourceCardText,
  bondSourceCardTitle,
  bondValueLabel,
  buildMoleculeFactStrip,
  coordinateRanges,
  inferMolecularCharge,
  inferMolecularMultiplicity,
  interactionReadout,
  selectBondOrderLabelBonds,
  shortInteractionLabel,
  summarizeBondSources,
  summarizeComposition
} from "./moleculeReadouts";
import {
  MoleculeAtomSurface,
  MoleculeBondClassGlyph,
  buildAromaticRingOverlays,
  moleculeDepthRange,
  moleculeInteractionWidth,
  renderMoleculeBondSegments
} from "./moleculeRenderPrimitives";
import { buildGeometryBonds } from "./MoleculeGeometryBonds";
import {
  DEFAULT_MOLECULE_BOND_CLASS_VISIBILITY,
  MOLECULE_BACKGROUND_LABELS,
  MOLECULE_BACKGROUND_ORDER,
  MOLECULE_BOND_CLASS_DESCRIPTIONS,
  MOLECULE_BOND_CLASS_LABELS,
  MOLECULE_BOND_CLASS_SHORT_LABELS,
  MOLECULE_BOND_DRAWING_DESCRIPTIONS,
  MOLECULE_BOND_DRAWING_LABELS,
  MOLECULE_DEPTH_CUE_OPTIONS,
  MOLECULE_DIPOLE_VECTOR_DEFAULT_SCALE,
  MOLECULE_PRIMARY_SCENE_FIT_INSET,
  MOLECULE_PROPERTY_PALETTES,
  MOLECULE_PROPERTY_PALETTE_ORDER,
  MOLECULE_RADIUS_MODEL_DESCRIPTIONS,
  MOLECULE_RADIUS_MODEL_LABELS,
  MOLECULE_ROTATION_PRESETS,
  covalentRadiusAngstrom,
  effectiveMoleculeRadiusModel,
  elementRadius,
  hiddenMoleculeBondClassLabels,
  inferredBondCutoff,
  isMetalAtom,
  moleculeAtomBaseRadiusAngstrom,
  moleculeAtomDisplayRadiusPx,
  moleculeAtomRadius,
  moleculeBondClass,
  moleculeBondClassCountRecord,
  moleculeBondClassKeys,
  moleculeBondClassVisibilityRecord,
  moleculeBondWidth,
  moleculeRadiusModelDescription,
  summarizeMoleculeBondClasses,
  vdwRadiusAngstrom,
  visibleMoleculeBondClassLabels
} from "./moleculeViewerModel";
import type {
  MoleculeBackgroundMode,
  MoleculeBondClass,
  MoleculeBondClassVisibility,
  MoleculeCanvasDragMode,
  MoleculeDepthCueMode,
  MoleculeLabelBox,
  MoleculeLabelPlacement,
  MoleculeLabelPlacementMaps,
  MoleculeLabelReservedGeometry,
  MoleculeLabelSegment,
  MoleculePngBackground,
  MoleculePropertyPaletteKey,
  MoleculeRotationPreset
} from "./moleculeViewerModel";
import {
  formatOrientationSignedNumber,
  applyMoleculeScreenRotation,
  moleculeOrientationExport,
  moleculeOrientationState,
  orientationAxisText,
  projectMoleculePoint
} from "./moleculeViewerMath";
import type { MoleculeOrientationState } from "./moleculeViewerMath";
import { downloadSvgElement, downloadSvgElementAsPng } from "./workbenchSvgExport";
import { downloadStandaloneSvgViewer } from "./MoleculeStandaloneExport";
import {
  MoleculeDipoleArrowDefs,
  MoleculeDipoleArrowOverlay,
  dipoleVectorDebye,
  formatVectorComponents,
  hasDrawableVectorMagnitude,
  projectMoleculeDipoleArrow,
  vectorMagnitudeNullable
} from "./MoleculeDipoleVector";
import {
  getDipoleObject,
  getScfObject
} from "../workbenchModules/moduleSelectors";
import {
  buildMoleculeAtomEnvironmentAudit,
  buildMoleculeAtomNeighbors,
  buildMoleculeViewerDiagnostics,
  buildMoleculeViewerGate,
  moleculeNeighborAtom,
  moleculeReadoutText,
  moleculeRepresentationLabel,
  moleculeRepresentationProtocolRows
} from "./MoleculeViewerScience";
import {
  buildMoleculeRenderBudgetManifest,
  buildMoleculeRenderBudgetRows,
  buildMoleculeSurfaceReadinessManifest,
  buildMoleculeSurfaceReadinessRecipe,
  buildMoleculeSurfaceReadinessRows,
  buildMoleculeViewProtocolManifest,
  buildMoleculeViewProtocolRows,
  buildMoleculeViewerCapabilityManifest,
  buildMoleculeViewerCapabilityRows,
  buildMoleculeViewerHandoffManifest,
  buildMoleculeViewerHandoffRows,
  buildMoleculeXyz
} from "./MoleculeViewerProtocolExports";
import { MoleculeViewerControls } from "./MoleculeViewerControls";
import {
  MoleculeAtomEnvironmentPanel,
  MoleculeAtomInspector,
  MoleculeElementColorLegend,
  MoleculeMeasurementOverlay,
  MoleculeOrientationReadout,
  MoleculeOrientationTriad,
  MoleculeRenderBudgetPanel,
  MoleculeRepresentationProtocolPanel,
  MoleculeSceneQualityPanel,
  MoleculeSurfaceReadinessPanel,
  MoleculeViewProtocolPanel,
  MoleculeViewerCapabilityPanel,
  MoleculeViewerDiagnostics,
  MoleculeViewerGatePanel,
  MoleculeViewerHandoffPanel
} from "./MoleculeViewerPanels";
export { GeometryBondPanel, GeometrySummaryCards } from "./MoleculeViewerPanels";

import { MoleculeAnnotations } from "./MoleculeAnnotations";
import { MoleculeStructureLayers } from "./MoleculeStructureLayers";
import type { ProjectedMoleculeStructureLayer } from "./MoleculeStructureLayers";

type MoleculeViewerSceneProps = Record<string, any>;

export function MoleculeViewerScene(props: MoleculeViewerSceneProps) {
  const {
    svgId = "moleculeStructurePlot",
    structureLayers,
    showStructureBonds = true,
    volumeScene,
    volumeWorldToScene,
    activePropertyScheme,
    aromaticRingOverlays,
    atomLabelRows,
    atoms,
    bondDrawingMode,
    bondThicknessScale,
    chargeSpinColor,
    clampedSceneZoom,
    depthCueStrength,
    dipoleArrow,
    dipoleMagnitude,
    dipoleVector,
    dragDidMoveRef,
    effectiveRadiusModel,
    elementColorScheme,
    height,
    highlightedAtomRows = [],
    annotations = [],
    onBondSelect,
    isDragging,
    isFreeProjection,
    isMomentumRotating,
    bondOrderLabelTextColors,
    labelDensity,
    labelPlacements,
    labelSize,
    labelTextColors,
    labeledBondKeys,
    measurementColor,
    measurementRows,
    measurementTextColors,
    modeAnimationActive,
    modeBondAnimationActive,
    modeAnimationDuration,
    modeAnimationVectorByRow,
    modeAnimationVectorItems,
    modeLabel,
    modeVectorByRow,
    modeVectorItems,
    moleculeBackgroundMode,
    moleculeDragMode,
    moleculeSceneTransform,
    moleculeSvgRef,
    projectMoleculePoint,
    projectedDepthRange,
    projectedMeasurementRecords,
    projection,
    propertyLabelRows,
    propertyLabelStacksByAtom,
    propertyPaletteKey,
    propertyValuesByAtom,
    radiusModel,
    representationMode,
    rotation,
    rotationMotion,
    scenePan,
    selectMeasurementAtom,
    selectedAtom,
    selectedNeighborToneByRow,
    setHovered,
    setSelectedAtomRow,
    showAromaticRingCircles,
    showAxes,
    showBondLabels,
    showBondOrders,
    showInteractionLabels,
    showLabels,
    showMeasurementLabels,
    showModeVectors,
    showPropertyScale,
    sortedAtoms,
    sortedBonds,
    sortedInteractions,
    startMoleculeCanvasDrag,
    liveFit,
    fitScale,
    visibleAtoms,
    width
  } = props;
  const measurementLabelLimit = showMeasurementLabels
    ? Math.min(
      projectedMeasurementRecords.length,
      Math.max(0, Math.ceil(projectedMeasurementRecords.length * clamp(Number(labelDensity) || 1, 0, 1)))
    )
    : 0;
  const firstMeasurementLabelIndex = Math.max(0, projectedMeasurementRecords.length - measurementLabelLimit);
  const moleculeGeometryItems = useMemo(() => {
    const bondItems = sortedBonds.map(({ bond, from, to }: any) => ({
      kind: "bond" as const,
      key: `bond-${bond.from.row}-${bond.to.row}`,
      depth: finiteOr((from.depth + to.depth) / 2, 0),
      bond,
      from,
      to
    }));
    const atomItems = sortedAtoms.map((point: MoleculeProjectedAtom) => ({
      kind: "atom" as const,
      key: `atom-${point.atom.row}`,
      depth: finiteOr(point.depth, 0),
      point
    }));
    return [...bondItems, ...atomItems].sort((left, right) => {
      const depthDelta = left.depth - right.depth;
      if (Math.abs(depthDelta) > 0.0001) {
        return depthDelta;
      }
      return left.kind === right.kind ? 0 : left.kind === "bond" ? -1 : 1;
    });
  }, [sortedAtoms, sortedBonds]);

  const [canvasUnavailable, setCanvasUnavailable] = useState(false);
  const [volumeError, setVolumeError] = useState("");
  const volumeHandle = useRef<VolumeLayerHandle | null>(null);
  const useVolume = Boolean(volumeScene && volumeWorldToScene && !volumeError);
  const volumeFooter = useMemo(() => volumeScene ? volumeOverlayLegendLayout(volumeScene, width, height) : null, [volumeScene, width, height]);
  const volumeMetadata = useMemo(() => volumeScene ? JSON.stringify(volumeSceneExportMetadata(volumeScene)) : null, [volumeScene]);
  const sceneHeight = volumeFooter?.sceneHeight ?? height;
  const vectorLayerRef = useRef<SVGGElement>(null);
  const useCanvas = !structureLayers && !useVolume && !canvasUnavailable && (visibleAtoms.length >= MOLECULE_CANVAS_ATOM_THRESHOLD || modeAnimationVectorItems?.length > 0);
  const atomAppearance = useCallback((point: MoleculeProjectedAtom) => {
    const propertyRow = propertyValuesByAtom.get(point.atom.row) ?? null;
    return {
      fill: activePropertyScheme && propertyRow ? chargeSpinColor(propertyRow.value, activePropertyScheme.maxAbs, propertyPaletteKey) : elementColor(point.atom.symbol, elementColorScheme),
      stroke: activePropertyScheme && propertyRow ? "#102033" : elementStroke(point.atom.symbol),
      classes: `molecule-atom${modeAnimationVectorByRow?.has(point.atom.row) ? " molecule-mode-animated-atom" : ""}${measurementRows.includes(point.atom.row) ? " selected" : ""}${selectedAtom?.row === point.atom.row ? " inspected" : ""}${propertyRow ? " property-mapped" : ""}`
    };
  }, [propertyValuesByAtom, activePropertyScheme, chargeSpinColor, propertyPaletteKey, elementColorScheme, modeAnimationVectorByRow, measurementRows, selectedAtom]);
  const renderBondGeometryItem = ({ bond, from, to, key }: any, layer: "full" | "overlay" | "geometry" = "full") => {
    const bondKey = atomPairKey(bond.from, bond.to);
    const bondLabelPlacement = labelPlacements.bondLabels.get(bondKey);
    const bondLabelMidpoint = { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 };
    const showThisBondLabel = showBondLabels && bond.bondOrder !== null && labeledBondKeys.has(bondKey);
    const fromModeVector = modeAnimationVectorByRow?.get(bond.from.row) ?? null;
    const toModeVector = modeAnimationVectorByRow?.get(bond.to.row) ?? null;
    const bondAnimation = modeBondAnimationActive && (fromModeVector || toModeVector)
      ? {
        fromDx: fromModeVector?.dx ?? 0,
        fromDy: fromModeVector?.dy ?? 0,
        toDx: toModeVector?.dx ?? 0,
        toDy: toModeVector?.dy ?? 0,
        duration: modeAnimationDuration || "1.80s"
      }
      : null;
    const bondLabelDistance = bondLabelPlacement
      ? Math.hypot(bondLabelPlacement.x - bondLabelMidpoint.x, bondLabelPlacement.y - bondLabelMidpoint.y)
      : 0;
    return (
      <g
        key={key}
        className={`molecule-bond-group molecule-bond-class-${moleculeBondClass(bond)}`}
        data-depth={finiteOr((from.depth + to.depth) / 2, 0).toFixed(5)}
        onMouseEnter={() => setHovered(bondReadout(bond, showBondOrders))}
        onMouseLeave={() => setHovered("")}
        role={onBondSelect ? "button" : undefined}
        tabIndex={onBondSelect ? 0 : undefined}
        aria-label={onBondSelect ? `Inspect bond ${bond.from.symbol}${bond.from.row}-${bond.to.symbol}${bond.to.row}` : undefined}
        onClick={(event) => { if (onBondSelect && !dragDidMoveRef.current) { event.stopPropagation(); onBondSelect(bond.from.row, bond.to.row); } }}
        onKeyDown={(event) => { if (onBondSelect && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); onBondSelect(bond.from.row, bond.to.row); } }}
      >
        {layer !== "overlay" && renderMoleculeBondSegments(bond, from, to, showBondOrders, bondDrawingMode, representationMode, projectedDepthRange, depthCueStrength, bondAnimation, bondThicknessScale)}
        {layer !== "geometry" && showThisBondLabel && bond.bondOrder !== null && (
          <>
            {bondLabelPlacement && bondLabelDistance > 11 && (
              <line
                className="molecule-bond-label-leader"
                x1={bondLabelMidpoint.x}
                y1={bondLabelMidpoint.y}
                x2={bondLabelPlacement.x}
                y2={bondLabelPlacement.y - 4}
              />
            )}
            <text
              x={bondLabelPlacement?.x ?? bondLabelMidpoint.x}
              y={bondLabelPlacement?.y ?? bondLabelMidpoint.y + 4}
              textAnchor={bondLabelPlacement?.anchor ?? "middle"}
              className="molecule-bond-order-label"
            >
              {bondValueLabel(bond)}
            </text>
          </>
        )}
      </g>
    );
  };

  const renderAtomGeometryItem = (point: MoleculeProjectedAtom, layer: "full" | "overlay" | "geometry" = "full") => {
    const propertyRow = propertyValuesByAtom.get(point.atom.row) ?? null;
    const propertyFill = activePropertyScheme && propertyRow
      ? chargeSpinColor(propertyRow.value, activePropertyScheme.maxAbs, propertyPaletteKey)
      : elementColor(point.atom.symbol, elementColorScheme);
    const modeVector = modeAnimationVectorByRow?.get(point.atom.row) ?? null;
    const propertyLabelLines = propertyLabelRows.has(point.atom.row)
      ? propertyLabelStacksByAtom?.get(point.atom.row) ?? []
      : [];
    const localEnvironmentTone = selectedAtom?.row === point.atom.row ? "center" : selectedNeighborToneByRow.get(point.atom.row) ?? "";
    const atomReadout = [
      `${point.atom.row} ${point.atom.symbol}: x ${point.atom.xAng.toFixed(3)}, y ${point.atom.yAng.toFixed(3)}, z ${point.atom.zAng.toFixed(3)} ${ANGSTROM}`,
      propertyRow ? `${propertyRow.schemeLabel} ${propertyRow.kind} ${propertyRow.value.toFixed(6)} (${propertyRow.provenance})` : ""
    ].filter(Boolean).join(" / ");
    return (
      <g
        key={`atom-${point.atom.row}`}
        data-atom-row={point.atom.row}
        className={`molecule-atom${modeVector ? " molecule-mode-animated-atom" : ""}${measurementRows.includes(point.atom.row) ? " selected" : ""}${selectedAtom?.row === point.atom.row ? " inspected" : ""}${propertyRow ? " property-mapped" : ""}`}
        data-depth={finiteOr(point.depth, 0).toFixed(5)}
        onMouseEnter={() => setHovered(atomReadout)}
        onMouseLeave={() => setHovered("")}
        onClick={(event) => {
          if (dragDidMoveRef.current) {
            event.preventDefault();
            event.stopPropagation();
            return;
          }
          setSelectedAtomRow(point.atom.row);
          selectMeasurementAtom(event, point.atom);
        }}
      >
        {modeAnimationActive && modeVector && (
          <animateTransform
            attributeName="transform"
            type="translate"
            values={`0 0;${modeVector.dx.toFixed(3)} ${modeVector.dy.toFixed(3)};${(-modeVector.dx).toFixed(3)} ${(-modeVector.dy).toFixed(3)};0 0`}
            dur={modeAnimationDuration || "1.80s"}
            repeatCount="indefinite"
          />
        )}
        {layer !== "geometry" && (localEnvironmentTone || highlightedAtomRows.includes(point.atom.row)) && (
          <ellipse
            className={`molecule-local-env-ring ${localEnvironmentTone || "center"}`}
            data-linked-selection={highlightedAtomRows.includes(point.atom.row) ? "true" : undefined}
            cx={point.x}
            cy={point.y}
            rx={point.radius + (localEnvironmentTone === "center" ? 7 : 5)}
            ry={point.radius + (localEnvironmentTone === "center" ? 7 : 5)}
            fill="none"
          />
        )}
        {layer !== "overlay" && <MoleculeAtomSurface
          point={point}
          fill={propertyFill}
          stroke={activePropertyScheme && propertyRow ? "#102033" : elementStroke(point.atom.symbol)}
          projectedDepthRange={projectedDepthRange}
          depthCueStrength={depthCueStrength}
          representation={representationMode}
        />}
        {layer !== "geometry" && showLabels && atomLabelRows.has(point.atom.row) && (() => {
          const placement = labelPlacements.atomLabels.get(point.atom.row) ?? {
            x: point.x + point.radius + 3,
            y: point.y + 4,
            anchor: "start" as const
          };
          const leader = moleculeLabelLeader(point, placement, "atom");
          return (
            <>
              {leader && (
                <line
                  className="molecule-label-leader"
                  x1={leader.x1}
                  y1={leader.y1}
                  x2={leader.x2}
                  y2={leader.y2}
                />
              )}
              <text
                x={placement.x}
                y={placement.y}
                textAnchor={placement.anchor}
                className="molecule-label"
              >
                {point.atom.symbol}{point.atom.row}
              </text>
            </>
          );
        })()}
        {layer !== "geometry" && propertyLabelLines.length > 0 && (() => {
          const placement = labelPlacements.propertyLabels.get(point.atom.row);
          if (!placement) {
            return null;
          }
          const leader = moleculeLabelLeader(point, placement, "property");
          return (
            <>
              {leader && (
                <line
                  className="molecule-property-label-leader"
                  x1={leader.x1}
                  y1={leader.y1}
                  x2={leader.x2}
                  y2={leader.y2}
                />
              )}
              <text
                x={placement.x}
                y={placement.y}
                textAnchor={placement.anchor}
                className={`molecule-property-value-label${propertyLabelLines.length > 1 ? " stacked" : ""}`}
              >
                {propertyLabelLines.map((line: any, index: number) => (
                  <tspan
                    key={line.key ?? `${point.atom.row}-${index}`}
                    x={placement.x}
                    dy={index === 0 ? 0 : "1.18em"}
                    fill={line.color}
                  >
                    {line.text}
                  </tspan>
                ))}
              </text>
            </>
          );
        })()}
      </g>
    );
  };

  const modeVectors = useMemo(() => showModeVectors && modeVectorItems?.map((vector: any) => (
    <g key={`mode-vector-${vector.atomRow}`} className="molecule-mode-vector-group">
      <line className="molecule-mode-vector-halo" x1={vector.x1} y1={vector.y1} x2={vector.x2} y2={vector.y2} />
      <line className="molecule-mode-vector" x1={vector.x1} y1={vector.y1} x2={vector.x2} y2={vector.y2} />
      <circle className="molecule-mode-vector-tip" cx={vector.x2} cy={vector.y2} r={4.6} />
    </g>
  )), [showModeVectors, modeVectorItems]);
  // Export temporarily materializes the complete original vector scene. Canvas is
  // only an interactive display backend; scientific exports keep every vector.
  useLayoutEffect(() => {
    const svg = moleculeSvgRef.current as SVGSVGElement | null;
    if (svg && volumeScene) return registerMoleculeSceneExport(svg, (scale) => {
      const handle = volumeHandle.current, host = svg.querySelector(".molecule-volume-layer");
      if (!handle || !host) throw new Error("The density surface is not ready for export.");
      const raster = document.createElementNS("http://www.w3.org/2000/svg", "image");
      for (const [name, value] of Object.entries(handle.bounds)) raster.setAttribute(name, String(value));
      raster.setAttribute("href", handle.captureDataUrl(scale));
      raster.setAttribute("data-density-raster", "true");
      raster.setAttribute("aria-label", volumeSceneDescription(volumeScene));
      host.replaceWith(raster);
      return () => raster.replaceWith(host);
    });
    if (!svg || !useCanvas) return;
    return registerMoleculeSceneExport(svg, () => {
      const canvas = svg.querySelector(".molecule-canvas-layer");
      if (!canvas) return () => {};
      const markup = renderToStaticMarkup(<svg xmlns="http://www.w3.org/2000/svg"><g>
        {moleculeGeometryItems.map((item: any) => item.kind === "bond" ? renderBondGeometryItem(item, "geometry") : renderAtomGeometryItem(item.point, "geometry"))}
      </g><g>{modeVectors}</g></svg>);
      const parsed = new DOMParser().parseFromString(markup, "image/svg+xml").documentElement;
      const geometry = document.importNode(parsed.children[0], true);
      const vectorHost = vectorLayerRef.current;
      const vectorChildren = vectorHost ? Array.from(vectorHost.childNodes) : [];
      canvas.replaceWith(geometry);
      if (vectorHost) vectorHost.replaceChildren(document.importNode(parsed.children[1], true));
      return () => { geometry.replaceWith(canvas); vectorHost?.replaceChildren(...vectorChildren); };
    });
  });

  return (
    <>
      {volumeError && <p className="volume-error" role="alert">{volumeError} The molecular structure is shown without a density surface.</p>}
      {visibleAtoms.length || volumeScene ? (
            <svg
            id={svgId}
            ref={moleculeSvgRef}
            className={`molecule-svg molecule-representation-${representationMode} molecule-bg-${moleculeBackgroundMode}${moleculeDragMode === "rotate" && isFreeProjection ? " rotatable" : ""}${moleculeDragMode === "pan" ? " pan-mode" : ""}${isDragging ? " dragging" : ""}${isMomentumRotating ? " gliding" : ""}`}
            data-rotation-mode={rotationMotion}
            data-live-fit={liveFit ? "true" : "false"}
            data-fit-scale={fitScale}
            data-drag-mode={moleculeDragMode}
            data-right-button-pan="true"
            data-right-button-pan-start="capture"
            data-bond-drawing-mode={bondDrawingMode}
            data-show-bond-orders={showBondOrders ? "true" : "false"}
            data-show-bond-order-labels={showBondLabels ? "true" : "false"}
            data-radius-model={radiusModel}
            data-effective-radius-model={effectiveRadiusModel}
            data-geometry-depth-sort="atoms-bonds"
            data-renderer={useVolume ? "webgl-volume" : useCanvas ? "canvas" : "svg"}
            data-volume-label={volumeScene?.source.label}
            data-volume-layer-count={volumeScene ? volumeScene.source.layers?.length ?? 1 : undefined}
            data-visible-atom-count={structureLayers ? structureLayers.reduce((count: number, layer: ProjectedMoleculeStructureLayer) => count + layer.projected.length, 0) : visibleAtoms.length}
            data-visible-bond-count={structureLayers ? showStructureBonds ? structureLayers.reduce((count: number, layer: ProjectedMoleculeStructureLayer) => count + layer.bonds.length, 0) : 0 : sortedBonds.length}
            data-structure-layer-count={structureLayers?.length}
            data-projection={projection}
            data-molecule-engine="shared"
            data-background-mode={moleculeBackgroundMode}
            data-show-axes={showAxes ? "true" : "false"}
            data-show-aromatic-rings={showAromaticRingCircles ? "true" : "false"}
            data-aromatic-rings={aromaticRingOverlays.length}
            data-mode-overlay={modeVectorItems?.length ? "shown" : "hidden"}
            data-mode-animation-vector-count={modeAnimationVectorItems?.length ?? 0}
            data-mode-animation={modeAnimationActive ? "running" : "paused"}
            data-mode-bond-animation={modeBondAnimationActive ? "running" : "paused"}
            data-mode-label={modeLabel || ""}
            data-property-scale={activePropertyScheme && showPropertyScale ? "shown" : "hidden"}
            data-rotation-x={rotation.x.toFixed(5)}
            data-rotation-y={rotation.y.toFixed(5)}
            data-rotation-z={rotation.z.toFixed(5)}
            data-scene-zoom={clampedSceneZoom.toFixed(3)}
            data-scene-pan={`${scenePan.x.toFixed(1)},${scenePan.y.toFixed(1)}`}
            viewBox={`0 0 ${width} ${sceneHeight}`}
            preserveAspectRatio="xMidYMid meet"
            style={{
              height: sceneHeight,
              touchAction: "none",
              userSelect: "none",
              "--molecule-label-scale": Number(labelSize || 1).toFixed(2),
              "--molecule-label-fill": labelTextColors?.fill ?? "#0f172a",
              "--molecule-label-stroke": labelTextColors?.stroke ?? "#ffffff",
              "--molecule-bond-order-label-fill": bondOrderLabelTextColors?.fill ?? "var(--molecule-label-fill, #102033)",
              "--molecule-bond-order-label-stroke": bondOrderLabelTextColors?.stroke ?? "var(--molecule-label-stroke, #ffffff)",
              "--molecule-measurement-label-fill": measurementTextColors?.fill ?? "var(--molecule-measurement-color, #111827)",
              "--molecule-measurement-label-stroke": measurementTextColors?.stroke ?? "var(--molecule-label-stroke, #ffffff)"
            } as CSSProperties}
            role="img"
            aria-label={volumeScene ? `Molecular structure with ${volumeScene.source.label}` : "Molecular structure"}
            onPointerDownCapture={startMoleculeCanvasDrag}
            onMouseDownCapture={(event) => {
              if (event.button === 2) {
                event.preventDefault();
              }
            }}
            onAuxClick={(event) => {
              if (event.button === 2) {
                event.preventDefault();
              }
            }}
            onContextMenuCapture={(event) => event.preventDefault()}
            onContextMenu={(event) => event.preventDefault()}
          >
            {volumeMetadata && <metadata data-volume-scene="true">{volumeMetadata}</metadata>}
            {dipoleArrow && <MoleculeDipoleArrowDefs />}
            <rect x="0" y="0" width={width} height={sceneHeight} className="molecule-bg" />
            {showAxes && <MoleculeOrientationTriad projection={projection} rotation={rotation} viewportHeight={height} />}
            <g className="molecule-scene-camera" transform={moleculeSceneTransform}>
              {structureLayers ? <MoleculeStructureLayers layers={structureLayers} width={width} height={height} showBonds={showStructureBonds} showLabels={showLabels} /> : <>
              {dipoleArrow && (
                <MoleculeDipoleArrowOverlay
                  arrow={dipoleArrow}
                  label={`μ ${formatNullableNumber(dipoleMagnitude, 2)} D`}
                  className={representationMode === "schematic" ? "schematic" : ""}
                  onMouseEnter={() => setHovered(`Total dipole ${formatVectorComponents(dipoleVector, 4, "D")}; |μ| ${formatNullableNumber(dipoleMagnitude, 4)} D. Chemistry glyph: crossed positive tail, arrowhead toward negative.`)}
                  onMouseLeave={() => setHovered("")}
                />
              )}
              {sortedInteractions.map(({ interaction, from, to }: any) => (
                <g key={`interaction-${interaction.from.row}-${interaction.to.row}`} className="molecule-interaction-group">
                  <line
                    x1={from.x}
                    y1={from.y}
                    x2={to.x}
                    y2={to.y}
                    className={`molecule-interaction molecule-interaction-${interaction.kind}`}
                    strokeWidth={moleculeInteractionWidth(interaction)}
                    onMouseEnter={() => setHovered(interactionReadout(interaction))}
                    onMouseLeave={() => setHovered("")}
                  />
                  {showInteractionLabels && (
                    <text
                      x={(from.x + to.x) / 2}
                      y={(from.y + to.y) / 2 - 6}
                      className="molecule-interaction-label"
                    >
                      {shortInteractionLabel(interaction)}
                    </text>
                  )}
                </g>
              ))}
              {showAromaticRingCircles && aromaticRingOverlays.map((ring: any) => (
                <ellipse
                  key={ring.key}
                  className="molecule-aromatic-ring-circle"
                  cx={ring.cx}
                  cy={ring.cy}
                  rx={ring.rx}
                  ry={ring.ry}
                  transform={`rotate(${ring.angleDegrees} ${ring.cx} ${ring.cy})`}
                  data-ring-angle={ring.angleDegrees}
                  opacity={Number(clamp(0.42 + ring.depth * 0.26, 0.34, 0.72).toFixed(3))}
                  onMouseEnter={() => setHovered(`Aromatic ring circuit: ${ring.atomRows.map((row: number) => `atom ${row}`).join(", ")}`)}
                  onMouseLeave={() => setHovered("")}
                />
              ))}
              {useVolume && <Suspense fallback={null}><MoleculeVolumeLayer width={width} height={height}
                projectedAtoms={sortedAtoms} sortedBonds={sortedBonds} atomAppearance={atomAppearance}
                representation={representationMode} depthRange={projectedDepthRange} depthCueStrength={depthCueStrength}
                showBondOrders={showBondOrders} bondDrawingMode={bondDrawingMode} bondThicknessScale={bondThicknessScale}
                background={moleculeBackgroundMode} zoom={clampedSceneZoom} surfaces={volumeScene.surfaces}
                worldToScene={volumeWorldToScene} gridCorners={volumeScene.gridCorners} showGrid={volumeScene.showGrid} clipPlane={volumeScene.clipPlane}
                onUnavailable={setVolumeError} onReady={handle => { volumeHandle.current = handle; }}
                dragDidMoveRef={dragDidMoveRef} onBondSelect={onBondSelect}
                onAtomSelect={(event, point) => { setSelectedAtomRow(point.atom.row); selectMeasurementAtom(event, point.atom); }} /></Suspense>}
              {useCanvas && <MoleculeCanvasLayer width={width} height={height} items={moleculeGeometryItems}
                depthRange={projectedDepthRange} depthCueStrength={depthCueStrength} representation={representationMode}
                background={moleculeBackgroundMode} showBondOrders={showBondOrders} bondDrawingMode={bondDrawingMode} bondThicknessScale={bondThicknessScale}
                atomAppearance={atomAppearance} animation={modeAnimationActive} animateBonds={modeBondAnimationActive}
                duration={modeAnimationDuration} vectorsByRow={modeAnimationVectorByRow} modeVectors={modeVectors}
                onUnavailable={() => setCanvasUnavailable(true)}
                vectorLayerRef={vectorLayerRef} zoom={clampedSceneZoom}
                dragDidMoveRef={dragDidMoveRef} onBondSelect={onBondSelect}
                onAtomSelect={(event, point) => { setSelectedAtomRow(point.atom.row); selectMeasurementAtom(event, point.atom); }} />}
              {useCanvas || useVolume ? moleculeGeometryItems.filter((item: any) => item.kind === "bond"
                ? showBondLabels && labeledBondKeys.has(atomPairKey(item.bond.from, item.bond.to))
                : (showLabels && atomLabelRows.has(item.point.atom.row)) || propertyLabelRows.has(item.point.atom.row) || selectedAtom?.row === item.point.atom.row || selectedNeighborToneByRow.has(item.point.atom.row) || highlightedAtomRows.includes(item.point.atom.row)
              ).map((item: any) => item.kind === "bond" ? renderBondGeometryItem(item, "overlay") : renderAtomGeometryItem(item.point, "overlay"))
              : moleculeGeometryItems.map((item: any) => item.kind === "bond"
                ? renderBondGeometryItem(item)
                : renderAtomGeometryItem(item.point)
              )}
              {projectedMeasurementRecords.map((record: any, index: number) => (
                <MoleculeMeasurementOverlay
                  key={record.measurement.id}
                  measurement={record.measurement}
                  projectedAtoms={record.projectedAtoms}
                  collisionAtoms={sortedAtoms}
                  color={measurementColor || moleculeMeasurementColor(record.measurement.sequence, moleculeBackgroundMode)}
                  labelColor={measurementTextColors?.fill}
                  labelStroke={measurementTextColors?.stroke}
                  index={index}
                  showLabel={showMeasurementLabels && index >= firstMeasurementLabelIndex}
                />
              ))}
              <MoleculeAnnotations annotations={annotations} projected={sortedAtoms} />
              <g ref={vectorLayerRef} className="molecule-mode-vector-layer">{!useCanvas && modeVectors}</g>
              </>}
            </g>
            {structureLayers && <g className="molecule-structure-legend" pointerEvents="none">
              {structureLayers.map((layer: ProjectedMoleculeStructureLayer, index: number) => <text key={layer.key}
                x={28} y={34 + index * 23} fill={layer.color} fontSize={14}>{layer.label}</text>)}
            </g>}
            {volumeScene && volumeFooter ? <g className="volume-export-legend" pointerEvents="none" data-volume-overlay-legend="true" transform={`translate(0,${volumeFooter.top})`}>
              <title>{volumeSceneDescription(volumeScene)}</title>
              <rect x={8} y={0} width={width - 16} height={volumeFooter.height} rx={3} fill={moleculeBackgroundMode === "dark" ? "#162432" : "#ffffff"} opacity={.9} />
              <text x={18} y={20} fontSize={13} fill={moleculeBackgroundMode === "dark" ? "#e5eef5" : "#334b5d"}>{volumeFooter.headerLines.map((line, index) => <tspan key={index} x={18} dy={index ? 17 : 0}>{line}</tspan>)}</text>
              {volumeFooter.entries.map((item, index) => <g key={`${index}:${item.label}`} transform={`translate(${item.x},${item.y})`}>
                <title>{item.label}</title><circle r={5} fill={item.color} />
                <text x={12} y={4} fontSize={12} fontFamily="Arial, sans-serif" fill={moleculeBackgroundMode === "dark" ? "#e5eef5" : "#334b5d"}>{item.lines.map((line, row) => <tspan key={row} x={12} dy={row ? 15 : 0} textLength={Math.min(line.length * 7, item.maxTextWidth)} lengthAdjust="spacingAndGlyphs">{line}</tspan>)}</text>
              </g>)}
            </g> : volumeScene && <g className="volume-export-legend" pointerEvents="none">
              <rect x={8} y={height - 58} width={width - 16} height={50} rx={3} fill={moleculeBackgroundMode === "dark" ? "#162432" : "#ffffff"} opacity={.9} />
              <text x={18} y={height - 38} fontSize={13} fill={moleculeBackgroundMode === "dark" ? "#e5eef5" : "#334b5d"}>{volumeScene.source.label.slice(0, 95)} · |value| = {volumeScene.source.isovalue} {volumeScene.source.units}</text>
              {volumeScene.mappingLabel ? <text x={18} y={height - 18} fontSize={12} fill={moleculeBackgroundMode === "dark" ? "#e5eef5" : "#334b5d"}>{volumeScene.mappingLabel.slice(0, 130)}</text> : volumeScene.legend?.map((item: { color: string; label: string }, index: number) => <g key={item.label} transform={`translate(${18 + index * 160},${height - 21})`}><circle r={5} fill={item.color} /><text x={12} y={4} fontSize={12} fill={moleculeBackgroundMode === "dark" ? "#e5eef5" : "#334b5d"}>{item.label}</text></g>)}
            </g>}
            </svg>
          ) : (
            <div className="empty-state small">
              {atoms.length ? "All atoms are hidden by the current molecule visibility controls." : "No numeric atom coordinates are available for structure rendering."}
            </div>
          )}
    </>
  );
}
