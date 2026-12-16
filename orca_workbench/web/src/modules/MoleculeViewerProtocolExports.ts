import { exportMoleculeMeasurements } from "./moleculeMeasurement";
import { CSSProperties, MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent, SyntheticEvent as ReactSyntheticEvent, useEffect, useMemo, useRef, useState } from "react";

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
  moleculeRepresentationLabel,
  moleculeRepresentationScientificUse
} from "./MoleculeViewerScience";
export function buildMoleculeRenderBudgetRows({
  visibleAtoms,
  visibleBonds,
  visibleInteractions,
  representationMode,
  projection,
  showLabels,
  displayedAtomLabelCount,
  propertyLabelCount,
  measurementPickCount,
  activePropertyScheme,
  width,
  height
}: {
  visibleAtoms: GeometryAtom[];
  visibleBonds: GeometryBond[];
  visibleInteractions: GeometryInteraction[];
  representationMode: MoleculeRepresentationMode;
  projection: MoleculeProjection;
  showLabels: boolean;
  displayedAtomLabelCount: number;
  propertyLabelCount: number;
  measurementPickCount: number;
  activePropertyScheme: ChargeSpinScheme | null;
  width: number;
  height: number;
}): MoleculeRenderBudgetRow[] {
  const estimatedSvgElements = estimateMoleculeSvgElements(
    visibleAtoms.length,
    visibleBonds.length,
    visibleInteractions.length,
    displayedAtomLabelCount,
    propertyLabelCount,
    measurementPickCount
  );
  const complexityScore = moleculeRenderComplexityScore(
    visibleAtoms.length,
    visibleBonds.length,
    visibleInteractions.length,
    displayedAtomLabelCount,
    propertyLabelCount
  );
  const webglHandoff = shouldUseWebglMoleculeHandoff(visibleAtoms.length, estimatedSvgElements);
  const labelPolicy = moleculeAtomLabelPolicy(showLabels, visibleAtoms.length, displayedAtomLabelCount, propertyLabelCount);
  const rendererStatus: ProvenanceAuditStatus = !visibleAtoms.length
    ? "missing"
    : webglHandoff
      ? "warn"
      : estimatedSvgElements > MOLECULE_SVG_COMFORT_NODE_LIMIT
        ? "warn"
        : "ok";
  return [
    {
      key: "pickable-loci",
      label: "Pickable loci",
      value: `${visibleAtoms.length} atom / ${visibleBonds.length} bond / ${visibleInteractions.length} contact`,
      detail: `Every atom remains a click target for inspector and measurements; projection ${projection === "free" ? "free rotation" : projection.toUpperCase()}.`,
      action: visibleAtoms.length ? "Keep atom row identity in hover, selection, exported SVG, and protocol JSON." : `Provide ${ANGSTROM} coordinates before rendering a molecule.`,
      status: visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "svg-element-budget",
      label: "SVG element budget",
      value: `${estimatedSvgElements} estimated SVG nodes`,
      detail: `Comfort ${MOLECULE_SVG_COMFORT_NODE_LIMIT}; warning ${MOLECULE_SVG_WARN_NODE_LIMIT}; score ${complexityScore.toFixed(1)} for ${width} x ${height} scene.`,
      action: webglHandoff ? "Use WebGL viewer handoff for dense interactive inspection." : "SVG remains the fast protocol viewer for this parsed ORCA scene.",
      status: rendererStatus
    },
    {
      key: "label-policy",
      label: "Label policy",
      value: `${displayedAtomLabelCount}/${visibleAtoms.length} atom labels`,
      detail: labelPolicy,
      action: showLabels ? "Archive the label policy with the view; dense scenes keep selected, measured, property-extreme, and stride labels." : "Export a label-free figure only with an atom-index map or protocol JSON.",
      status: showLabels ? "ok" : "warn"
    },
    {
      key: "property-value-load",
      label: "Property labels",
      value: activePropertyScheme ? `${propertyLabelCount} extrema label(s)` : "element coloring",
      detail: activePropertyScheme
        ? `${activePropertyScheme.label} ${activePropertyScheme.kind} is shown as atom colors; numeric labels are limited to extrema so the scalar field stays readable.`
        : "No atom-indexed scalar property is active; element colors carry identity only.",
      action: activePropertyScheme ? "Keep scheme, net sum, signed scale, and non-observable caveat beside the view." : "Select a parser-backed charge/spin scheme when atom colors should carry property meaning.",
      status: activePropertyScheme ? "ok" : "warn"
    },
    {
      key: "webgl-handoff",
      label: "WebGL handoff",
      value: webglHandoff ? "recommended" : "not required",
      detail: `NGL/Mol*/3Dmol-style viewers are the handoff target for large atom counts, dense labels, trajectories, and true surfaces/volumes.`,
      action: webglHandoff ? "Use the Workbench protocol as the scientific state record and render dense scenes in WebGL." : "Keep WebGL reserved for cube/plt surfaces, trajectories, or larger systems.",
      status: webglHandoff ? "warn" : "ok"
    },
    {
      key: "publication-budget",
      label: "Publication budget",
      value: moleculeRepresentationLabel(representationMode),
      detail: "Final figures need representation, labels, projection, property legend, surface files, isovalue/color convention, and image export settings.",
      action: "Export SVG, view protocol, render budget, and surface-readiness recipe before making a publication panel.",
      status: "ok"
    }
  ];
}

export function buildMoleculeRenderBudgetManifest({
  rows,
  visibleAtoms,
  visibleBonds,
  visibleInteractions,
  representationMode,
  projection,
  showLabels,
  displayedAtomLabelCount,
  propertyLabelCount,
  measurementPickCount,
  width,
  height
}: {
  rows: MoleculeRenderBudgetRow[];
  visibleAtoms: GeometryAtom[];
  visibleBonds: GeometryBond[];
  visibleInteractions: GeometryInteraction[];
  representationMode: MoleculeRepresentationMode;
  projection: MoleculeProjection;
  showLabels: boolean;
  displayedAtomLabelCount: number;
  propertyLabelCount: number;
  measurementPickCount: number;
  width: number;
  height: number;
}): MoleculeRenderBudgetManifest {
  const estimatedSvgElements = estimateMoleculeSvgElements(
    visibleAtoms.length,
    visibleBonds.length,
    visibleInteractions.length,
    displayedAtomLabelCount,
    propertyLabelCount,
    measurementPickCount
  );
  const complexityScore = moleculeRenderComplexityScore(
    visibleAtoms.length,
    visibleBonds.length,
    visibleInteractions.length,
    displayedAtomLabelCount,
    propertyLabelCount
  );
  return {
    schema: "orca-workbench.molecule-render-budget.v1",
    renderer: {
      engine: "SVG protocol viewer",
      representation: representationMode,
      projection,
      width,
      height
    },
    scene: {
      atomsVisible: visibleAtoms.length,
      bondsVisible: visibleBonds.length,
      contactsVisible: visibleInteractions.length,
      atomLabelsDisplayed: displayedAtomLabelCount,
      propertyLabelsDisplayed: propertyLabelCount,
      measurementPicks: measurementPickCount,
      estimatedSvgElements,
      complexityScore
    },
    policy: {
      atomLabelPolicy: moleculeAtomLabelPolicy(showLabels, visibleAtoms.length, displayedAtomLabelCount, propertyLabelCount),
      webglHandoff: shouldUseWebglMoleculeHandoff(visibleAtoms.length, estimatedSvgElements),
      thresholds: {
        fullLabelAtomLimit: MOLECULE_FULL_LABEL_LIMIT,
        svgComfortNodeLimit: MOLECULE_SVG_COMFORT_NODE_LIMIT,
        svgWarnNodeLimit: MOLECULE_SVG_WARN_NODE_LIMIT,
        webglAtomHint: MOLECULE_WEBGL_ATOM_HINT,
        webglNodeHint: MOLECULE_WEBGL_NODE_HINT
      }
    },
    rows,
    researchAnchors: [
      "NGL: WebGL viewer with representations, picking, labels, distance/contact representations, and CUBE/volume/surface support.",
      "Mol*: 3D canvas, selection mode, measurements panel, screenshot/state snapshot, and volume/segmentation workflows.",
      "3Dmol.js: GLViewer style, label, shape, surface, volume-data, and explicit render APIs.",
      "ORCA: cube/plt generation through orca_plot/%plots is required before volumetric property rendering."
    ],
    exports: [
      "orca-molecule-structure.svg",
      "orca-molecule-view-protocol.json",
      "orca-molecule-render-budget.json",
      "orca-molecule-surface-readiness.json"
    ]
  };
}

export function estimateMoleculeSvgElements(
  atomCount: number,
  bondCount: number,
  contactCount: number,
  atomLabelCount: number,
  propertyLabelCount: number,
  measurementPickCount: number
) {
  return 7 + atomCount * 3 + bondCount * 2 + contactCount * 2 + atomLabelCount + propertyLabelCount + measurementPickCount * 3;
}

export function moleculeRenderComplexityScore(
  atomCount: number,
  bondCount: number,
  contactCount: number,
  atomLabelCount: number,
  propertyLabelCount: number
) {
  return atomCount + bondCount * 0.55 + contactCount * 0.45 + atomLabelCount * 0.65 + propertyLabelCount * 1.2;
}

export function shouldUseWebglMoleculeHandoff(atomCount: number, estimatedSvgElements: number) {
  return atomCount >= MOLECULE_WEBGL_ATOM_HINT || estimatedSvgElements >= MOLECULE_WEBGL_NODE_HINT;
}

export function moleculeAtomLabelPolicy(showLabels: boolean, atomCount: number, displayedAtomLabelCount: number, propertyLabelCount: number) {
  if (!showLabels) {
    return "Atom labels are hidden; the exported view protocol remains the atom-index map.";
  }
  if (atomCount <= MOLECULE_FULL_LABEL_LIMIT) {
    return "Full atom labels are shown because the scene is small enough for readable inspection.";
  }
  return `${displayedAtomLabelCount} adaptive labels: selected/measured atoms, property extrema (${propertyLabelCount}), and a stride-sampled atom-index scaffold.`;
}

export function buildMoleculeViewerCapabilityRows({
  job,
  atoms,
  visibleAtoms,
  visibleBonds,
  visibleInteractions,
  activePropertyScheme,
  mappedPropertyAtoms,
  projection,
  representationMode,
  showLabels,
  measurementMode,
  measurement,
  dipole,
  showDipoleVector
}: {
  job: WorkbenchJob | null;
  atoms: GeometryAtom[];
  visibleAtoms: GeometryAtom[];
  visibleBonds: GeometryBond[];
  visibleInteractions: GeometryInteraction[];
  activePropertyScheme: ChargeSpinScheme | null;
  mappedPropertyAtoms: number;
  projection: MoleculeProjection;
  representationMode: MoleculeRepresentationMode;
  showLabels: boolean;
  measurementMode: MoleculeMeasurementMode;
  measurement: MoleculeMeasurement | null;
  dipole: Record<string, unknown> | null;
  showDipoleVector: boolean;
}): MoleculeViewerCapabilityRow[] {
  const inventory = moleculeSurfaceArtifactInventory(job);
  const hasAnySurface = inventory.surfaceFiles.length > 0;
  const hasWavefunctionSource = inventory.wavefunctionFiles.length > 0 || inventory.densityContainerFiles.length > 0;
  const dipoleVector = dipoleVectorDebye(dipole);
  const hasDipoleVector = vectorMagnitudeNullable(dipoleVector) !== null || firstNumber(dipole?.magnitude_Debye) !== null;
  const projectionLabel = projection === "free" ? "free rotation" : projection.toUpperCase();
  const propertyEvidence = activePropertyScheme
    ? `${activePropertyScheme.label} ${activePropertyScheme.kind}; ${mappedPropertyAtoms}/${visibleAtoms.length} mapped atom(s).`
    : "element colors only; no atom-property scheme active.";
  const volumeEvidence = hasAnySurface
    ? `${inventory.surfaceFiles.length} cube/plt artifact(s): ${joinLimitedFileNames(inventory.surfaceFiles, 2)}`
    : hasWavefunctionSource
      ? `plot source available: ${joinLimitedFileNames([...inventory.wavefunctionFiles, ...inventory.densityContainerFiles], 2)}`
      : "no cube/plt or wavefunction sidecar detected.";
  const measurementEvidence = measurement
    ? `${measurementModeLabel(measurementMode)} ${measurement.valueLabel}; atom order ${measurement.atoms.map((atom) => `${atom.symbol}${atom.row}`).join("-")}.`
    : `${measurementModeLabel(measurementMode)} tool ready; no complete ordered measurement selected.`;
  const performanceStatus: ProvenanceAuditStatus = visibleAtoms.length >= 500 ? "warn" : visibleAtoms.length ? "ok" : "missing";
  const surfaceStatus: ProvenanceAuditStatus = hasAnySurface ? "ok" : hasWavefunctionSource ? "warn" : "missing";
  const publicationStatus: ProvenanceAuditStatus = hasAnySurface ? "ok" : visibleAtoms.length ? "warn" : "missing";
  return [
    {
      key: "fast-protocol-viewer",
      label: "Fast SVG protocol viewer",
      bestPractice: "Interactive viewers should keep the molecular structure pickable, labelled, measurable, and exportable with explicit display state.",
      currentEvidence: `${visibleAtoms.length}/${atoms.length} atom(s), ${visibleBonds.length} bond(s), ${visibleInteractions.length} contact(s); ${projectionLabel}; ${moleculeRepresentationLabel(representationMode)}.`,
      workbenchRole: "Use Workbench as the authoritative parser-backed coordinate, picking, measurement, and protocol scene.",
      handoff: "Use WebGL only when atom count, volumetric surfaces, animation, or depth complexity exceeds the SVG scene.",
      source: "NGL, Mol*, and 3Dmol.js expose representations, labels, selections, measurements, surfaces, and display state.",
      status: visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "representation-stack",
      label: "Representation stack",
      bestPractice: "First-class molecular viewers offer multiple representations and make the chosen representation part of the scientific figure contract.",
      currentEvidence: `${moleculeRepresentationLabel(representationMode)} active; labels ${showLabels ? "on" : "off"}; bond/contact layers remain visible in the readout.`,
      workbenchRole: "Workbench supports ball-and-stick, licorice, spacefill, and 2D schematic modes with depth cueing and orientation axes.",
      handoff: "Use external WebGL for cartoon/polymer-specific presets, advanced clipping, depth fog, or multi-representation component styling.",
      source: "NGL representation docs; Mol* display management; 3Dmol.js style APIs.",
      status: visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "label-pick-measure",
      label: "Labels, picking, measurements",
      bestPractice: "Viewer measurements should preserve atom order and distinguish atom-center distances, angles, and dihedrals from higher-level geometric objects.",
      currentEvidence: measurementEvidence,
      workbenchRole: "Workbench supports atom picking, local atom inspection, and ordered distance/angle/dihedral measurement export.",
      handoff: "Use Mol*/ChimeraX-style tools for planes, axes, centroids, orientation RMSD, or measurement annotations beyond atom centers.",
      source: "Mol* measurement tips and ChimeraX label/measurement command model.",
      status: visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "atom-property-overlay",
      label: "Atom-property overlay",
      bestPractice: "Atomic scalar coloring must identify the property source and must not be confused with volumetric density, ESP, spin density, or orbital surfaces.",
      currentEvidence: propertyEvidence,
      workbenchRole: "Use Workbench for parser-indexed charge/spin overlays, signed labels, net checks, and local contrast around selected atoms.",
      handoff: "For electrostatic potential or density maps, generate cube/plt grids and load them as true volumes/surfaces.",
      source: "ORCA plotting/ESP workflow plus WebGL surface-volume viewer patterns.",
      status: activePropertyScheme ? "warn" : "ok"
    },
    {
      key: "global-vector-layer",
      label: "Global vector layer",
      bestPractice: "Vector overlays should remain frame/provenance-aware and separate from local scalar fields.",
      currentEvidence: hasDipoleVector ? `dipole vector ${showDipoleVector ? "visible" : "available"} on molecular frame.` : "no parsed total dipole vector.",
      workbenchRole: "Workbench can place the parsed total dipole vector into the same coordinate frame as the molecule.",
      handoff: "Use ESP surfaces for spatial potential, not a dipole arrow or atom-color proxy.",
      source: "ORCA electrostatic and ESP plotting guidance.",
      status: hasDipoleVector ? "ok" : "warn"
    },
    {
      key: "volume-surface-rendering",
      label: "Surface and volume rendering",
      bestPractice: "Density, ESP, spin-density, and orbital claims require volumetric artifacts with grid, isovalue, color, phase, and file provenance.",
      currentEvidence: volumeEvidence,
      workbenchRole: "Workbench gates volume claims and exports the ORCA surface recipe and readiness JSON.",
      handoff: "Use NGL/Mol*/3Dmol.js/ChimeraX-style volume rendering for cube/plt inspection and publication surface figures.",
      source: "NGL surface/volume docs, 3Dmol.js GLViewer surface APIs, Mol* volume display, and ORCA orca_plot/%plots.",
      status: surfaceStatus
    },
    {
      key: "performance-boundary",
      label: "Performance boundary",
      bestPractice: "Large molecular scenes should state renderer limits and degrade gracefully into coarser or WebGL-backed display modes.",
      currentEvidence: visibleAtoms.length >= 500 ? `${visibleAtoms.length} atom SVG scene; WebGL recommended.` : `${visibleAtoms.length} atom SVG scene remains interactive.`,
      workbenchRole: "Workbench keeps a fast parser-backed SVG scene for ordinary quantum-chemistry molecules and records the render budget.",
      handoff: "For biomolecular or very large clusters, use WebGL rendering and keep the Workbench protocol as provenance.",
      source: "Mol* and NGL viewer designs separate display presets/representations from data provenance.",
      status: performanceStatus
    },
    {
      key: "publication-image-handoff",
      label: "Publication image handoff",
      bestPractice: "Publication figures need display state, labels, surface files, isovalues, color convention, resolution, and the final image archived together.",
      currentEvidence: hasAnySurface
        ? "surface artifacts plus Workbench SVG/protocol export are available."
        : "Workbench SVG/protocol export ready; volumetric figure sidecars still missing.",
      workbenchRole: "Export the structure SVG, view protocol, surface readiness, and recipe from Workbench before making final figures.",
      handoff: "Use ray tracing or high-quality WebGL image export for transparent surfaces, anti-aliasing, and final publication panels.",
      source: "Mol* image/movie export docs, ChimeraX image workflow, Avogadro/NGL/3Dmol-style surface visualization.",
      status: publicationStatus
    }
  ];
}

export function buildMoleculeViewerCapabilityManifest({
  job,
  rows,
  visibleAtoms,
  visibleBonds,
  visibleInteractions,
  activePropertyScheme,
  projection,
  representationMode,
  showLabels,
  dipole,
  showDipoleVector
}: {
  job: WorkbenchJob | null;
  rows: MoleculeViewerCapabilityRow[];
  visibleAtoms: GeometryAtom[];
  visibleBonds: GeometryBond[];
  visibleInteractions: GeometryInteraction[];
  activePropertyScheme: ChargeSpinScheme | null;
  projection: MoleculeProjection;
  representationMode: MoleculeRepresentationMode;
  showLabels: boolean;
  dipole: Record<string, unknown> | null;
  showDipoleVector: boolean;
}): MoleculeViewerCapabilityManifest {
  const dipoleVector = dipoleVectorDebye(dipole);
  const hasDipoleVector = vectorMagnitudeNullable(dipoleVector) !== null || firstNumber(dipole?.magnitude_Debye) !== null;
  return {
    schema: "orca-workbench.molecule-viewer-capability-matrix.v1",
    source: {
      name: orbitalFileName(job?.path || job?.name || "orca_job.out"),
      path: job?.path ?? ""
    },
    renderer: {
      engine: "SVG protocol viewer",
      role: "fast parser-backed coordinate, picking, measurement, property-overlay, and provenance scene",
      atomsVisible: visibleAtoms.length,
      bondsVisible: visibleBonds.length,
      contactsVisible: visibleInteractions.length,
      projection,
      representation: representationMode,
      labels: showLabels,
      propertyOverlay: activePropertyScheme ? `${activePropertyScheme.label} ${activePropertyScheme.kind}` : "element colors",
      dipoleVector: hasDipoleVector && showDipoleVector
    },
    capabilityRows: rows,
    researchAnchors: [
      "NGL and 3Dmol.js: WebGL molecular viewers expose representation styles, labels, selection, and surface/volume APIs.",
      "Mol*: display presets, measurements, and image/movie export make view state and output quality explicit.",
      "ChimeraX: label, measurement, electrostatic-coloring, and image workflows separate annotation from volumetric data.",
      "ORCA: orca_plot/%plots and ESP workflows create cube/plt artifacts required for density, spin-density, ESP, and orbital surfaces."
    ],
    exports: [
      "orca-molecule-viewer-capabilities.json",
      "orca-molecule-view-protocol.json",
      "orca-molecule-render-budget.json",
      "orca-molecule-surface-readiness.json",
      "orca-molecule-surface-recipe.txt",
      "orca-molecule-structure.svg"
    ]
  };
}

export function buildMoleculeViewerHandoffRows({
  job,
  atoms,
  visibleAtoms,
  visibleBonds,
  activePropertyScheme,
  mappedPropertyAtoms,
  projection,
  representationMode,
  showLabels,
  dipole,
  showDipoleVector,
  measurement
}: {
  job: WorkbenchJob | null;
  atoms: GeometryAtom[];
  visibleAtoms: GeometryAtom[];
  visibleBonds: GeometryBond[];
  activePropertyScheme: ChargeSpinScheme | null;
  mappedPropertyAtoms: number;
  projection: MoleculeProjection;
  representationMode: MoleculeRepresentationMode;
  showLabels: boolean;
  dipole: Record<string, unknown> | null;
  showDipoleVector: boolean;
  measurement: MoleculeMeasurement | null;
}): MoleculeViewerHandoffRow[] {
  const inventory = moleculeSurfaceArtifactInventory(job);
  const hasAnySurface = inventory.surfaceFiles.length > 0;
  const hasWavefunctionSource = inventory.wavefunctionFiles.length > 0 || inventory.densityContainerFiles.length > 0;
  const hasDipoleVector = vectorMagnitudeNullable(dipoleVectorDebye(dipole)) !== null || firstNumber(dipole?.magnitude_Debye) !== null;
  const hiddenCount = Math.max(0, atoms.length - visibleAtoms.length);
  const sourceName = orbitalFileName(job?.path || job?.name || "orca_job.out");
  const propertyLabel = activePropertyScheme
    ? `${activePropertyScheme.label} ${activePropertyScheme.kind}`
    : "element colors";
  const measurementLabel = measurement
    ? `${measurement.label} ${measurement.valueLabel}`
    : "no complete measurement";
  return [
    {
      key: "xyz-coordinate-package",
      target: "XYZ coordinate package",
      useCase: `${visibleAtoms.length}/${atoms.length} atom(s), ${ANGSTROM}`,
      recipe: `3Dmol.js: viewer.addModel(xyzText, "xyz"); viewer.setStyle({}, {${representationMode === "spacefill" ? "sphere" : representationMode === "licorice" || representationMode === "schematic" ? "stick" : "stick"}:{}});`,
      evidence: `${hiddenCount} hidden atom(s); ${visibleBonds.length} displayed bond(s); source ${sourceName}.`,
      reportingRule: "XYZ is coordinate-only: keep charge, spin, bond-source, property, and view-state metadata in the JSON handoff.",
      status: visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "webgl-viewer-routing",
      target: "NGL / Mol* / 3Dmol.js route",
      useCase: "WebGL inspection, clipping, high-density scenes",
      recipe: "Use Workbench JSON for scene state; load XYZ directly in 3Dmol/Avogadro or convert coordinates to PDB/SDF/MOL2/mmCIF for NGL/Mol* workflows.",
      evidence: `${projection === "free" ? "free rotation" : projection.toUpperCase()} projection; ${moleculeRepresentationLabel(representationMode)}; labels ${showLabels ? "on" : "off"}.`,
      reportingRule: "State the external viewer, imported coordinate format, representation, camera, and whether bonds were inferred or parser-backed.",
      status: visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "property-overlay-handoff",
      target: "Atom-property handoff",
      useCase: propertyLabel,
      recipe: activePropertyScheme
        ? "Map signed atom-indexed scalar values from the handoff JSON; keep a diverging palette and scheme/non-observable caveat."
        : "Use element coloring only until a parser-backed charge or spin scheme is selected.",
      evidence: activePropertyScheme
        ? `${mappedPropertyAtoms}/${visibleAtoms.length} visible atom(s) mapped; net ${activePropertyScheme.net.toFixed(5)}.`
        : "No parser-backed atom property overlay is active.",
      reportingRule: "Do not present atom-color charge/spin maps as ESP, density, spin-density, or orbital surfaces.",
      status: activePropertyScheme ? "warn" : "ok"
    },
    {
      key: "volume-surface-handoff",
      target: "Volume / surface handoff",
      useCase: hasAnySurface ? `${inventory.surfaceFiles.length} surface artifact(s)` : hasWavefunctionSource ? "plot source present" : "surface sidecars needed",
      recipe: hasAnySurface
        ? `Load ${joinLimitedFileNames(inventory.surfaceFiles, 2)} with cube/plt isovalue and color rules.`
        : "Generate Gaussian cube or gOpenMol plt files with ORCA orca_plot/%plots before volume rendering.",
      evidence: hasAnySurface
        ? "cube/plt-like artifacts were listed by the parser output inventory."
        : hasWavefunctionSource
          ? `source files: ${joinLimitedFileNames([...inventory.wavefunctionFiles, ...inventory.densityContainerFiles], 2)}`
          : "no wavefunction, density container, cube, or plt sidecar is listed.",
      reportingRule: "Archive grid format, isovalue, opacity, palette, phase/sign colors, and source density/operator beside the rendered image.",
      status: hasAnySurface ? "ok" : hasWavefunctionSource ? "warn" : "missing"
    },
    {
      key: "selection-state-handoff",
      target: "Selection / measurement state",
      useCase: measurementLabel,
      recipe: "Use atom row labels from XYZ comment + JSON selected measurement order to reconstruct focus, labels, and local environment.",
      evidence: measurement
        ? `atom order ${measurement.atoms.map((atom) => `${atom.symbol}${atom.row}`).join("-")}; ${measurement.valueLabel}.`
        : "measurement tool is ready; no distance/angle/dihedral is complete.",
      reportingRule: "Distances, angles, and dihedrals are atom-center measurements; preserve selected atom order and units.",
      status: measurement ? "ok" : "warn"
    },
    {
      key: "global-vector-handoff",
      target: "Global vector handoff",
      useCase: hasDipoleVector ? "dipole vector" : "no vector",
      recipe: hasDipoleVector
        ? "Recreate the dipole as an arrow/shape layer from the JSON vector; do not treat it as local ESP."
        : "Use the Electrostatics module or density/ESP cubes when vector or potential context is needed.",
      evidence: hasDipoleVector ? `dipole ${showDipoleVector ? "visible" : "available"} in the Workbench scene.` : "no parsed dipole vector reached Geometry.",
      reportingRule: "A dipole arrow is a global moment overlay, not a surface potential or atom-local charge claim.",
      status: hasDipoleVector ? "ok" : "warn"
    }
  ];
}

export function buildMoleculeViewerHandoffManifest({
  job,
  rows,
  atoms,
  visibleAtoms,
  activePropertyScheme,
  mappedPropertyAtoms,
  projection,
  representationMode,
  showLabels,
  dipole,
  showDipoleVector,
  measurement
}: {
  job: WorkbenchJob | null;
  rows: MoleculeViewerHandoffRow[];
  atoms: GeometryAtom[];
  visibleAtoms: GeometryAtom[];
  activePropertyScheme: ChargeSpinScheme | null;
  mappedPropertyAtoms: number;
  projection: MoleculeProjection;
  representationMode: MoleculeRepresentationMode;
  showLabels: boolean;
  dipole: Record<string, unknown> | null;
  showDipoleVector: boolean;
  measurement: MoleculeMeasurement | null;
}): MoleculeViewerHandoffManifest {
  const xyz = buildMoleculeXyz(visibleAtoms, job?.name ?? "ORCA Workbench molecule");
  const dipoleVector = dipoleVectorDebye(dipole);
  const hasDipoleVector = vectorMagnitudeNullable(dipoleVector) !== null || firstNumber(dipole?.magnitude_Debye) !== null;
  return {
    schema: "orca-workbench.molecule-viewer-handoff.v1",
    source: {
      name: job?.name ?? "ORCA job",
      path: job?.path ?? ""
    },
    coordinatePackage: {
      format: "xyz",
      atomCount: atoms.length,
      visibleAtomCount: visibleAtoms.length,
      hiddenAtomCount: Math.max(0, atoms.length - visibleAtoms.length),
      file: "orca-molecule-viewer-handoff.xyz",
      unit: "angstrom"
    },
    sceneState: {
      projection,
      representation: representationMode,
      labels: showLabels,
      propertyOverlay: activePropertyScheme
        ? `${activePropertyScheme.label} ${activePropertyScheme.kind}; ${mappedPropertyAtoms} mapped atom(s)`
        : "element colors",
      dipoleVector: hasDipoleVector && showDipoleVector,
      measurement: measurement ? `${measurement.label}: ${measurement.valueLabel}` : "none"
    },
    rows,
    xyzPreview: xyz.split("\n").slice(0, 8).join("\n"),
    researchAnchors: [
      "NGL: WebGL molecular representations plus density-volume, picking, selection, trajectory, and image-export workflows.",
      "3Dmol.js: XYZ/CUBE-capable WebGL viewer with atom-property styling, labels, clickable atoms, arrows/shapes, and surface APIs.",
      "Mol*: 3D canvas with camera reset, screenshot/state snapshot, selection/focus modes, measurements, density panel, and session controls.",
      "Avogadro 2: modern fast molecular renderer, broad file-format support, ORCA parsing, surfaces/orbitals, plugins, and publication graphics."
    ],
    exports: [
      "orca-molecule-viewer-handoff.json",
      "orca-molecule-viewer-handoff.xyz",
      "orca-molecule-view-protocol.json",
      "orca-molecule-surface-readiness.json"
    ]
  };
}

export function buildMoleculeXyz(atoms: GeometryAtom[], title: string) {
  const safeTitle = title.replace(/\s+/g, " ").trim() || "ORCA Workbench molecule";
  const lines = [
    String(atoms.length),
    `${safeTitle} | ORCA Workbench viewer handoff | ${ANGSTROM} coordinates | atom order preserved`
  ];
  for (const atom of atoms) {
    lines.push([
      atom.symbol,
      atom.xAng.toFixed(8),
      atom.yAng.toFixed(8),
      atom.zAng.toFixed(8)
    ].join(" "));
  }
  return `${lines.join("\n")}\n`;
}

export function buildMoleculeSurfaceReadinessRows({
  job,
  atoms,
  activePropertyScheme,
  dipole
}: {
  job: WorkbenchJob | null;
  atoms: GeometryAtom[];
  activePropertyScheme: ChargeSpinScheme | null;
  dipole: Record<string, unknown> | null;
}): MoleculeSurfaceReadinessRow[] {
  const inventory = moleculeSurfaceArtifactInventory(job);
  const hasCoordinateSidecar = inventory.xyzFiles.length > 0;
  const hasParsedCoordinates = atoms.length > 0;
  const hasWavefunctionSource = inventory.wavefunctionFiles.length > 0 || inventory.densityContainerFiles.length > 0;
  const hasElectronDensity = inventory.electronDensityFiles.length > 0;
  const hasSpinDensity = inventory.spinDensityFiles.length > 0;
  const hasEsp = inventory.espFiles.length > 0;
  const hasOrbitalSurface = inventory.orbitalSurfaceFiles.length > 0;
  const hasAnySurface = inventory.surfaceFiles.length > 0;
  const hasDipoleVector = vectorMagnitudeNullable(dipoleVectorDebye(dipole)) !== null;
  const electronDensityEvidence = hasElectronDensity
    ? joinLimitedFileNames(inventory.electronDensityFiles, 2)
    : hasWavefunctionSource
      ? `source ready: ${joinLimitedFileNames([...inventory.wavefunctionFiles, ...inventory.densityContainerFiles], 2)}`
      : "no density cube or wavefunction sidecar";
  const espEvidence = hasEsp && hasElectronDensity
    ? `${joinLimitedFileNames(inventory.electronDensityFiles, 1)} + ${joinLimitedFileNames(inventory.espFiles, 1)}`
    : hasEsp
      ? `${joinLimitedFileNames(inventory.espFiles, 2)} without matched electron-density surface`
      : hasWavefunctionSource
        ? "generate electron density and ESP cubes from the same ORCA density"
        : "no ESP cube or density source";
  const activePropertyEvidence = activePropertyScheme
    ? `${activePropertyScheme.label} ${activePropertyScheme.kind}, ${activePropertyScheme.rows.length} atom row(s)`
    : "element colors only";
  return [
    {
      key: "structure-coordinate",
      target: "Structure coordinates",
      requirement: `A molecular surface handoff must keep the coordinate file or parsed ${ANGSTROM} geometry with the scene.`,
      currentEvidence: hasParsedCoordinates
        ? `${atoms.length} parsed atom(s)${hasCoordinateSidecar ? `; ${joinLimitedFileNames(inventory.xyzFiles, 1)}` : ""}`
        : hasCoordinateSidecar
          ? joinLimitedFileNames(inventory.xyzFiles, 2)
          : "no coordinate artifact",
      viewerAction: "Use the current pickable SVG scene for geometry, atom order, labels, measurements, and view-state export.",
      reportingRule: "Report coordinate source, units, atom order, and hidden-atom state before discussing any surface.",
      status: hasParsedCoordinates || hasCoordinateSidecar ? "ok" : "missing"
    },
    {
      key: "electron-density-surface",
      target: "Electron-density surface",
      requirement: "ORCA electron-density figures need an ElDens cube/plt/grid artifact and a recorded isovalue or cutoff.",
      currentEvidence: electronDensityEvidence,
      viewerAction: hasElectronDensity
        ? "Hand off the density cube/plt to a volumetric viewer and keep the Workbench molecule view as coordinate/protocol context."
        : "Run orca_plot on the gbw/density source and export a Gaussian cube or gOpenMol plt before drawing a surface.",
      reportingRule: "Report density source, cube/grid format, grid intervals, isovalue, opacity, and color map.",
      status: hasElectronDensity ? "ok" : hasWavefunctionSource ? "warn" : "missing"
    },
    {
      key: "esp-density-map",
      target: "ESP mapped to density",
      requirement: "A molecular ESP picture needs both an electron-density surface and a separate ESP cube from the same state density.",
      currentEvidence: espEvidence,
      viewerAction: hasEsp && hasElectronDensity
        ? "Map the ESP cube onto the electron-density isosurface; do not substitute atom charges for the ESP."
        : "Generate both electron-density and electrostatic-potential cubes before using electrostatic surface language.",
      reportingRule: "Report density isovalue, ESP range, palette, transparency, and density provenance.",
      status: hasEsp && hasElectronDensity ? "ok" : hasWavefunctionSource || hasEsp || hasElectronDensity ? "warn" : "missing"
    },
    {
      key: "spin-density-surface",
      target: "Spin-density surface",
      requirement: "Spin localization figures require a spin-density cube/plt, not only atom-indexed spin populations.",
      currentEvidence: hasSpinDensity
        ? joinLimitedFileNames(inventory.spinDensityFiles, 2)
        : hasWavefunctionSource
          ? "spin-density plot can be generated if the ORCA density is available"
          : "no spin-density artifact",
      viewerAction: hasSpinDensity
        ? "Render signed positive/negative spin-density isosurfaces and keep local spin populations as annotations only."
        : "Use the active atom-color overlay only as population evidence until a spin-density cube is generated.",
      reportingRule: "Report spin-density source, signed isovalues, colors, grid, and whether the wavefunction is unrestricted/open-shell.",
      status: hasSpinDensity ? "ok" : hasWavefunctionSource || activePropertyScheme?.kind === "spin" ? "warn" : "missing"
    },
    {
      key: "orbital-natural-orbital-surface",
      target: "MO / natural-orbital surface",
      requirement: "Orbital pictures require cube/plt files with MO number or natural-orbital source plus ORCA operator.",
      currentEvidence: hasOrbitalSurface
        ? joinLimitedFileNames(inventory.orbitalSurfaceFiles, 2)
        : hasWavefunctionSource
          ? `plot source ready: ${joinLimitedFileNames([...inventory.wavefunctionFiles, ...inventory.densityContainerFiles], 2)}`
          : hasAnySurface
            ? "surface files exist but orbital identity is not obvious from filenames"
            : "no orbital cube/plt or wavefunction sidecar",
      viewerAction: hasOrbitalSurface
        ? "Load signed orbital surfaces and keep MO index/operator in the exported protocol."
        : "Use orca_plot or %plots to generate Gaussian cube/gOpenMol plt surfaces for selected orbitals.",
      reportingRule: "Report orbital index, spin operator, occupation context, isovalue, phase colors, and grid resolution.",
      status: hasOrbitalSurface ? "ok" : hasWavefunctionSource || hasAnySurface ? "warn" : "missing"
    },
    {
      key: "atom-property-boundary",
      target: "Atom-color boundary",
      requirement: "Atom-indexed charge/spin colors are population partitions; they are not volumetric ESP, density, or orbital surfaces.",
      currentEvidence: activePropertyEvidence,
      viewerAction: activePropertyScheme
        ? "Use the overlay for local population contrast while keeping ESP/density/orbital claims gated by cube artifacts."
        : "Keep element colors as identity only; select a charge/spin scheme for atom-indexed population inspection.",
      reportingRule: "Report scheme, net sum, mapped atoms, and non-observable status whenever atom colors encode population values.",
      status: activePropertyScheme ? "warn" : "ok"
    },
    {
      key: "publication-viewer-handoff",
      target: "Publication viewer handoff",
      requirement: "First-class molecular viewers combine representation state, picking/measurement state, labels, surfaces, and image export.",
      currentEvidence: hasAnySurface
        ? `${inventory.surfaceFiles.length} cube/plt surface artifact(s)`
        : hasDipoleVector
          ? "pickable molecule plus global dipole vector; no volumetric surface files"
          : "pickable molecule; no volumetric surface files",
      viewerAction: hasAnySurface
        ? "Use NGL/Mol*/ChimeraX/Molekel-style surface rendering for volumes; keep Workbench JSON beside the figure."
        : "Export the view protocol now and generate cube/plt sidecars before publication surface figures.",
      reportingRule: "Archive view protocol, surface readiness JSON, surface recipe, cube/plt files, and final rendered image together.",
      status: hasAnySurface ? "ok" : "warn"
    }
  ];
}

export function buildMoleculeSurfaceReadinessManifest({
  job,
  atoms,
  activePropertyScheme,
  rows,
  recipe
}: {
  job: WorkbenchJob | null;
  atoms: GeometryAtom[];
  activePropertyScheme: ChargeSpinScheme | null;
  rows: MoleculeSurfaceReadinessRow[];
  recipe: string;
}): MoleculeSurfaceReadinessManifest {
  const inventory = moleculeSurfaceArtifactInventory(job);
  return {
    schema: "orca-workbench.molecule-surface-readiness.v1",
    source: {
      name: orbitalFileName(job?.path || job?.name || "orca_job.out"),
      path: job?.path ?? "",
      outputFileCount: job?.output_paths?.length ?? 0
    },
    coordinateEvidence: {
      parsedAtomCount: atoms.length,
      xyzArtifacts: inventory.xyzFiles
    },
    volumetricArtifacts: {
      surfaceFiles: inventory.surfaceFiles,
      electronDensityFiles: inventory.electronDensityFiles,
      spinDensityFiles: inventory.spinDensityFiles,
      espFiles: inventory.espFiles,
      orbitalSurfaceFiles: inventory.orbitalSurfaceFiles,
      wavefunctionFiles: inventory.wavefunctionFiles,
      densityContainerFiles: inventory.densityContainerFiles
    },
    activeAtomOverlay: activePropertyScheme
      ? {
          label: activePropertyScheme.label,
          kind: activePropertyScheme.kind,
          caveat: "Atom-indexed charge/spin colors are population partitions, not volumetric surfaces."
        }
      : {
          label: "element colors",
          kind: "identity",
          caveat: "No charge/spin population overlay is active."
        },
    readinessRows: rows,
    recipeLines: recipe.split("\n"),
    researchAnchors: [
      "ORCA 6.1 manual: %plots/orca_plot produce MO, natural-orbital, electron-density, and spin-density contour/surface artifacts.",
      "ORCA 6.1 ESP tutorial: ESP surface visualization needs electron-density and ESP cube files from the same state density.",
      "NGL and Mol* viewer docs: molecular viewers expose representations, labels, measurements, surfaces, volume data, and display state.",
      "Avogadro orbital workflow: checkpoint/wavefunction sidecars are required before high-quality orbital surfaces can be rendered."
    ],
    exports: [
      "orca-molecule-view-protocol.json",
      "orca-molecule-surface-readiness.json",
      "orca-molecule-surface-recipe.txt",
      "orca-molecule-structure.svg"
    ]
  };
}

export function buildMoleculeSurfaceReadinessRecipe(job: WorkbenchJob | null, rows: MoleculeSurfaceReadinessRow[]) {
  const sourceName = orbitalFileName(job?.path || job?.name || "orca_job.out");
  const baseName = sourceName.replace(/\.(out|log)$/i, "");
  const missingTargets = rows
    .filter((row) => row.status !== "ok" && row.key !== "atom-property-boundary" && row.key !== "publication-viewer-handoff")
    .map((row) => row.target)
    .join(", ") || "none";
  return [
    "# ORCA Workbench molecular surface readiness recipe",
    `# Source: ${sourceName}`,
    "# Keep the Workbench molecule view protocol with every rendered surface figure.",
    `# Surface targets still needing attention: ${missingTargets}`,
    "",
    "# Launch ORCA's plot utility on the wavefunction/density sidecar:",
    `orca_plot ${baseName}.gbw -i`,
    "",
    "# Electron density surface:",
    "#   plot type: (scf) electron density or the chosen correlated/relaxed density",
    "#   format: 3D Gaussian cube or gOpenMol plt",
    "#   grid: 100 x 100 x 100 is a useful publication inspection starting point",
    "#   report: density source, grid, isovalue, opacity, and color map",
    "",
    "# ESP mapped to electron density:",
    "#   generate electron-density cube and ESP cube from the same ORCA state density",
    "#   render the density isosurface and color it by the ESP cube",
    "#   example ChimeraX pattern: volume #3 hide; volume #2 level 0.001; color electrostatic #2 map #3 range full palette ^rainbow key true transparency 60",
    "",
    "# Spin density:",
    "#   generate the spin-density cube/plt when available",
    "#   render signed positive/negative isosurfaces; do not replace this with atom spin populations",
    "",
    "# Molecular orbitals / natural orbitals:",
    "#   record MO number and operator: 0 for restricted/alpha, 1 for beta in UHF/UKS",
    "#   record natural-orbital source (UNO/UCO/localized/NBO) when not plotting canonical MOs",
    "#   report isovalue, phase colors, grid, and file format"
  ].join("\n");
}

export function moleculeSurfaceArtifactInventory(job: WorkbenchJob | null) {
  const paths = job?.output_paths ?? [];
  const xyzFiles = paths.filter((path) => /\.(xyz)$/i.test(path));
  const surfaceFiles = paths.filter(isMoleculeSurfaceArtifact);
  const electronDensityFiles = surfaceFiles.filter(isElectronDensitySurfaceArtifact);
  const spinDensityFiles = surfaceFiles.filter(isSpinDensitySurfaceArtifact);
  const espFiles = surfaceFiles.filter(isEspSurfaceArtifact);
  const orbitalSurfaceFiles = surfaceFiles.filter(isOrbitalSurfaceArtifact);
  const wavefunctionFiles = paths.filter((path) => /\.(gbw|molden|molden\.input|mkl|uno|uco|loc)$/i.test(path));
  const densityContainerFiles = paths.filter((path) => /(^|[\\/])[^\\/]*\.densities$/i.test(path) || /(^|[\\/])orca\.densities$/i.test(path));
  return {
    xyzFiles,
    surfaceFiles,
    electronDensityFiles,
    spinDensityFiles,
    espFiles,
    orbitalSurfaceFiles,
    wavefunctionFiles,
    densityContainerFiles
  };
}

export function buildMoleculeViewProtocolRows(input: MoleculeViewProtocolInput): MoleculeViewerGateRow[] {
  const projectionLabel = input.projection === "free" ? "free rotation" : input.projection.toUpperCase();
  const orientationState = moleculeOrientationState(input.projection, input.rotation);
  const rotationLabel = input.projection === "free"
    ? `rotation x ${formatAngleDegrees(input.rotation.x)}, y ${formatAngleDegrees(input.rotation.y)}, z ${formatAngleDegrees(input.rotation.z)}`
    : "fixed projection";
  const motionLabel = input.projection === "free"
    ? `motion ${input.rotationMotion}; deterministic drag ${input.inertialRotation ? "off" : "on"}`
    : "fixed projection";
  const hiddenDetail = input.hiddenHydrogenCount
    ? `${input.hiddenHydrogenCount} atom(s) hidden; all-H ${input.hideHydrogens ? "on" : "off"}; C-H ${input.hideCarbonHydrogens ? "on" : "off"}`
    : "all parser atoms are visible";
  const propertyStatus: ProvenanceAuditStatus = input.activePropertyScheme
    ? input.mappedPropertyAtoms === input.visibleAtoms.length && input.visibleAtoms.length ? "ok" : "warn"
    : "warn";
  const propertyValue = input.activePropertyScheme
    ? `${input.activePropertyScheme.label} ${input.activePropertyScheme.kind}`
    : "element colors";
  const propertyPalette = MOLECULE_PROPERTY_PALETTES[input.propertyPaletteKey as MoleculePropertyPaletteKey] ?? MOLECULE_PROPERTY_PALETTES["cyan-rose"];
  const propertyDetail = input.activePropertyScheme
    ? `${input.mappedPropertyAtoms}/${input.visibleAtoms.length} visible atom(s) mapped; signed scale ${input.activePropertyScheme.min.toFixed(3)} to ${input.activePropertyScheme.max.toFixed(3)}; palette ${propertyPalette.label}; not an ESP/density surface`
    : "no atom-indexed property overlay; use density/ESP cubes for surface claims";
  const measurementExpected = moleculeMeasurementAtomCount(input.measurementMode);
  const measurementStatus: ProvenanceAuditStatus = input.measurement
    ? "ok"
    : input.measurementRows.length ? "warn" : "ok";
  const measurementValue = input.measurement
    ? input.measurement.valueLabel
    : `${input.measurementRows.length}/${measurementExpected} selected`;
  const measurementDetail = input.measurement
    ? `${measurementModeLabel(input.measurementMode)} from atom centers in ordered selection ${input.measurement.atoms.map((atom) => `${atom.symbol}${atom.row}`).join("-")}`
    : `${measurementModeLabel(input.measurementMode)} tool uses ${measurementExpected} atom-center selections before a value is reportable`;
  const parserBonds = input.visibleBonds.filter((bond) => bond.source === "parser").length;
  const inferredBonds = input.visibleBonds.length - parserBonds;
  const activeSourceLabel = input.activeBondOrderSource?.shortLabel ?? (parserBonds ? "Parser" : "Display");
  const visibleBondClassLabels = visibleMoleculeBondClassLabels(input.visibleBondClasses);
  const hiddenBondClassLabels = hiddenMoleculeBondClassLabels(input.visibleBondClasses);
  const activeSourceDetail = input.activeBondOrderSource
    ? `${input.activeBondOrderSource.label}; ${parserBonds} structural scaffold pair(s) annotated from ${input.activeBondOrderSource.rows.length} raw row(s) at cutoff |BO| >= ${formatNullableNumber(input.bondOrderCutoff, 2)}; off-scaffold matrix entries are not drawn as structural bonds; ${input.activeBondOrderSource.provenance}`
    : "parser/default connectivity; no alternate calculated bond-order source selected";
  const dipoleVector = dipoleVectorDebye(input.dipole);
  const dipoleMagnitude = firstNumber(input.dipole?.magnitude_Debye, vectorMagnitudeNullable(dipoleVector));
  const hasDipoleVector = dipoleMagnitude !== null && vectorMagnitudeNullable(dipoleVector) !== null;
  return [
    {
      key: "camera-view-state",
      label: "Camera/view state",
      value: `${projectionLabel}; ${input.width}x${input.height}; ${Math.round(input.sceneZoom * 100)}%`,
      detail: `${rotationLabel}; ${motionLabel}; pan ${input.scenePan.x.toFixed(1)}, ${input.scenePan.y.toFixed(1)} view-box unit(s); fit inset top ${input.sceneFitInset.top}px/right ${input.sceneFitInset.right}px/bottom ${input.sceneFitInset.bottom}px/left ${input.sceneFitInset.left}px; axes ${orientationState.axes.map(orientationAxisText).join(" / ")}; ${input.focusMode ? "focused standalone-style canvas" : "docked module canvas"}; view box, zoom, pan, projection, fit inset, and orientation matrix belong in any figure handoff`,
      status: input.visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "orientation-matrix",
      label: "Orientation matrix",
      value: orientationState.axes.map((axis) => `${axis.label}:${axis.facing}`).join(" "),
      detail: `${orientationState.convention} Matrix rows: ${orientationState.matrix.map((row) => `[${row.map(formatOrientationSignedNumber).join(", ")}]`).join(" ")}`,
      status: input.visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "visible-atom-set",
      label: "Visible atom set",
      value: `${input.visibleAtoms.length}/${input.atoms.length} atom(s)`,
      detail: hiddenDetail,
      status: input.hiddenHydrogenCount ? "warn" : input.visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "selection-focus",
      label: "Selection focus",
      value: input.selectedAtom ? `${input.selectedAtom.symbol}${input.selectedAtom.row}` : "no atom",
      detail: input.selectedAtom
        ? `atom-level picking; inspector and local environment rows are tied to parser row ${input.selectedAtom.row}`
        : "select an atom before reporting local coordination or property contrast",
      status: input.selectedAtom ? "ok" : "warn"
    },
    {
      key: "representation-stack",
      label: "Representation stack",
      value: moleculeRepresentationLabel(input.representationMode),
      detail: `${moleculeRadiusModelDescription(input.representationMode, input.radiusModel)}; atom/property labels ${input.showLabels ? "on" : "off"}; measurement values ${input.showMeasurementLabels ? "on" : "off"}; BO values ${input.showBondOrderLabels ? "on" : "off"}; depth cue ${input.depthCueMode} (${input.depthCueStrength.toFixed(2)}); bond-order display ${input.showBondOrders ? "on" : "off"}; bond drawing ${MOLECULE_BOND_DRAWING_LABELS[input.bondDrawingMode]}; visible bond layers ${visibleBondClassLabels.join(", ") || "none"}; interfragment contacts ${input.showIntermolecularInteractions ? "on" : "off"}`,
      status: input.visibleAtoms.length ? "ok" : "missing"
    },
    {
      key: "connectivity-layer",
      label: "Connectivity layer",
      value: parserBonds ? `${parserBonds} ${activeSourceLabel} bond(s)` : `${inferredBonds} inferred stick(s)`,
      detail: `${input.parserBondOrderCount} visible scaffold bond-order value(s); hidden bond layers ${hiddenBondClassLabels.join(", ") || "none"}; ${activeSourceDetail}; inferred sticks are display-only and should not be cited as calculated bonds`,
      status: parserBonds ? "ok" : inferredBonds ? "warn" : "missing"
    },
    {
      key: "property-coloring",
      label: "Property coloring",
      value: propertyValue,
      detail: propertyDetail,
      status: propertyStatus
    },
    {
      key: "global-vector-overlay",
      label: "Global vector overlay",
      value: hasDipoleVector ? `dipole ${input.showDipoleVector ? "visible" : "hidden"}` : "no dipole vector",
      detail: hasDipoleVector
        ? `${formatVectorComponents(dipoleVector, 4, "D")}; |μ| ${formatNullableNumber(dipoleMagnitude, 4)} D; visual scale ${input.dipoleVectorScale.toFixed(2)}x; crossed-tail chemistry dipole glyph, not an ESP/density surface`
        : "view protocol records the missing dipole layer so polarity is not inferred from element or population colors",
      status: hasDipoleVector ? "ok" : "warn"
    },
    {
      key: "measurement-protocol",
      label: "Measurement protocol",
      value: measurementValue,
      detail: measurementDetail,
      status: measurementStatus
    },
    {
      key: "publication-export-state",
      label: "Publication/export state",
      value: "SVG + PNG + standalone HTML",
      detail: `${input.visibleAtoms.length} atom(s), ${input.visibleBonds.length} bond(s), ${input.visibleInteractions.length}/${input.interactions.length} contact(s); export SVG, high-resolution PNG, standalone HTML, and view protocol with the figure`,
      status: "ok"
    }
  ];
}

export function buildMoleculeViewProtocolManifest(input: MoleculeViewProtocolInput & { rows: MoleculeViewerGateRow[] }): MoleculeViewProtocolManifest {
  const parserBonds = input.visibleBonds.filter((bond) => bond.source === "parser").length;
  const dipoleVector = dipoleVectorDebye(input.dipole);
  const dipoleMagnitude = firstNumber(input.dipole?.magnitude_Debye, vectorMagnitudeNullable(dipoleVector));
  const hasDipoleVector = dipoleMagnitude !== null && vectorMagnitudeNullable(dipoleVector) !== null;
  const orientation = moleculeOrientationExport(input.projection, input.rotation);
  const bondClassCounts = moleculeBondClassCountRecord(input.bonds ?? input.visibleBonds, input.interactions);
  const propertyOverlay = input.activePropertyScheme
    ? {
        id: input.activePropertyScheme.id,
        label: input.activePropertyScheme.label,
        kind: input.activePropertyScheme.kind,
        mapped_atoms: input.mappedPropertyAtoms,
        min: input.activePropertyScheme.min,
        max: input.activePropertyScheme.max,
        net: input.activePropertyScheme.net,
        palette: moleculePropertyPaletteExport(input.propertyPaletteKey),
        provenance: input.activePropertyScheme.provenance,
        caveat: "Atom-indexed charge/spin colors are population partitions, not observable ESP/density surfaces."
      }
    : {
        id: "element",
        label: "element colors",
        kind: "identity",
        mapped_atoms: 0,
        min: null,
        max: null,
        net: null,
        provenance: "element symbols from parsed geometry",
        caveat: "No charge/spin property overlay is active."
      };
  return {
    schema: "orca-workbench.molecule-view-protocol.v1",
    coordinate_unit: ANGSTROM,
    geometry_source: input.geometrySource ?? null,
    camera: {
      projection: input.projection,
      view_box: `0 0 ${input.width} ${input.height}`,
      fit_inset: input.sceneFitInset,
      free_rotation_rad: input.projection === "free" ? input.rotation : null,
      zoom: input.sceneZoom,
      pan: input.scenePan,
      focused_view: input.focusMode,
      inertial_rotation: input.inertialRotation,
      motion_state: input.rotationMotion,
      orientation_convention: orientation.convention,
      orientation_matrix: orientation.matrix,
      orientation_axes: orientation.axes.map(({ color, ...axis }) => axis)
    },
    scene: {
      representation: moleculeRepresentationLabel(input.representationMode),
      atoms_total: input.atoms.length,
      atoms_visible: input.visibleAtoms.length,
      hidden_atoms: input.hiddenHydrogenCount,
      hide_all_hydrogen: input.hideHydrogens,
      hide_carbon_hydrogen: input.hideCarbonHydrogens,
      labels: input.showLabels,
      orientation_triad: true,
      depth_cueing: "depth-sorted opaque atom draw order with shade/highlight depth cues",
      depth_cue_mode: input.depthCueMode,
      depth_cue_strength: input.depthCueStrength,
      selection_model: "atom, bond, contact, local-environment, and ordered measurement picking",
      render_budget: "Shared Canvas/SVG viewer; raster acceleration preserves every visible atom and bond, with complete vector geometry materialized for export",
      element_color_scheme: input.elementColorScheme,
      radius_model: input.radiusModel,
      effective_radius_model: effectiveMoleculeRadiusModel(input.representationMode, input.radiusModel),
      element_color_palette: moleculeElementColorPalette(input.visibleAtoms, input.elementColorScheme)
    },
    connectivity: {
      bonds_total: input.bonds?.length ?? input.visibleBonds.length,
      bonds_visible: input.visibleBonds.length,
      parser_bonds: parserBonds,
      inferred_display_bonds: input.visibleBonds.length - parserBonds,
      parser_bond_order_values: input.parserBondOrderCount,
      bond_order_widths: input.showBondOrders,
      bond_order_value_labels: input.showBondOrderLabels,
      bond_order_value_label_color: input.bondOrderLabelColor,
      bond_drawing_mode: input.bondDrawingMode,
      visible_bond_classes: visibleMoleculeBondClassLabels(input.visibleBondClasses),
      hidden_bond_classes: hiddenMoleculeBondClassLabels(input.visibleBondClasses),
      bond_class_counts: bondClassCounts,
      selected_bond_order_source: input.activeBondOrderSource
        ? {
            key: input.activeBondOrderSource.key,
            kind: input.activeBondOrderSource.kind,
            label: input.activeBondOrderSource.label,
            short_label: input.activeBondOrderSource.shortLabel,
            rows_total: input.activeBondOrderSource.rows.length,
            cutoff_abs_bo: input.bondOrderCutoff,
            provenance: input.activeBondOrderSource.provenance
          }
        : null
    },
    contacts: {
      contacts_total: input.interactions.length,
      contacts_visible: input.visibleInteractions.length,
      interfragment_layer: input.showIntermolecularInteractions
    },
    property_overlay: propertyOverlay,
    global_vector_overlay: {
      dipole: {
        available: hasDipoleVector,
        visible: hasDipoleVector && input.showDipoleVector,
        visual_scale: input.dipoleVectorScale,
        magnitude_Debye: dipoleMagnitude,
        vector_Debye: dipoleVector,
        method: shortValue(input.dipole?.method ?? "method not parsed"),
        density_type: shortValue(input.dipole?.density_type ?? "density type not parsed"),
        caveat: "The dipole layer is a global vector on the molecular frame, not an ESP/density surface or local atomic property."
      }
    },
    selected_atom: input.selectedAtom
      ? {
          row: input.selectedAtom.row,
          symbol: input.selectedAtom.symbol,
          coordinates_A: [input.selectedAtom.xAng, input.selectedAtom.yAng, input.selectedAtom.zAng]
        }
      : null,
    measurement: {
      mode: input.measurementMode,
      value: input.measurement?.value ?? null,
      value_label: input.measurement?.valueLabel ?? null,
      labels_visible: input.showMeasurementLabels,
      value_color: input.measurementColor,
      atom_order: input.measurement?.atoms.map((atom) => `${atom.symbol}${atom.row}`) ?? [],
      selected_rows: input.measurementRows
    },
    measurements: exportMoleculeMeasurements(input.measurementRecords ?? []),
    standalone_scene: buildStandaloneMoleculeScene(input, propertyOverlay, dipoleVector, dipoleMagnitude, hasDipoleVector),
    protocol_rows: input.rows
  };
}

export function buildStandaloneMoleculeScene(
  input: MoleculeViewProtocolInput,
  propertyOverlay: MoleculeViewProtocolManifest["property_overlay"],
  dipoleVector: { x: number | null; y: number | null; z: number | null },
  dipoleMagnitude: number | null,
  hasDipoleVector: boolean
): NonNullable<MoleculeViewProtocolManifest["standalone_scene"]> {
  const propertyRows = new Map<number, ChargeSpinAtomValue>();
  const orientation = moleculeOrientationExport(input.projection, input.projection === "free" ? input.rotation : DEFAULT_MOLECULE_ROTATION);
  const bondClassCounts = moleculeBondClassCountRecord(input.bonds ?? input.visibleBonds, input.interactions);
  if (input.activePropertyScheme) {
    for (const row of input.activePropertyScheme.rows) {
      propertyRows.set(row.atomRow, row);
    }
  }
  return {
    schema: "orca-workbench.standalone-molecule-scene.v1",
    width: input.width,
    height: input.height,
    fit_inset: input.sceneFitInset,
    projection: input.projection,
    rotation_rad: input.projection === "free" ? input.rotation : DEFAULT_MOLECULE_ROTATION,
    zoom: input.sceneZoom,
    pan: input.scenePan,
    orientation_convention: orientation.convention,
    orientation_matrix: orientation.matrix,
    orientation_axes: orientation.axes,
    representation: input.representationMode,
    radius_model: input.radiusModel,
    effective_radius_model: effectiveMoleculeRadiusModel(input.representationMode, input.radiusModel),
    bond_drawing_mode: input.bondDrawingMode,
    depth_cue_mode: input.depthCueMode,
    depth_cue_strength: input.depthCueStrength,
    element_color_scheme: input.elementColorScheme,
    element_color_palette: moleculeElementColorPalette(input.visibleAtoms, input.elementColorScheme),
    property_overlay: {
      id: propertyOverlay.id,
      label: propertyOverlay.label,
      kind: propertyOverlay.kind,
      max_abs: input.activePropertyScheme?.maxAbs ?? null,
      palette: input.activePropertyScheme ? moleculePropertyPaletteExport(input.propertyPaletteKey) : undefined,
      provenance: propertyOverlay.provenance
    },
    atoms: input.visibleAtoms.map((atom) => {
      const propertyRow = propertyRows.get(atom.row) ?? null;
      const effectiveRadius = effectiveMoleculeRadiusModel(input.representationMode, input.radiusModel);
      return {
        row: atom.row,
        label: `${atom.symbol}${atom.row}`,
        symbol: atom.symbol,
        x: atom.xAng,
        y: atom.yAng,
        z: atom.zAng,
        fill: propertyRow && input.activePropertyScheme
          ? chargeSpinColor(propertyRow.value, input.activePropertyScheme.maxAbs, input.propertyPaletteKey as MoleculePropertyPaletteKey)
          : elementColor(atom.symbol, input.elementColorScheme as MoleculeElementColorScheme),
        covalent_radius_A: covalentRadiusAngstrom(atom.symbol),
        vdw_radius_A: vdwRadiusAngstrom(atom.symbol),
        display_radius_px: moleculeAtomDisplayRadiusPx(atom.symbol, input.representationMode, effectiveRadius),
        property_value: propertyRow?.value ?? null,
        property_label: propertyRow ? propertyRow.value.toFixed(Math.abs(propertyRow.value) >= 10 ? 2 : 3) : null
      };
    }),
    bonds: input.visibleBonds.map((bond) => ({
      from: bond.from.row,
      to: bond.to.row,
      bond_order: bond.bondOrder,
      source: bond.source,
      class: moleculeBondClass(bond),
      is_intermolecular: Boolean(bond.isIntermolecular)
    })),
    bond_class_visibility: moleculeBondClassVisibilityRecord(input.visibleBondClasses),
    bond_class_counts: bondClassCounts,
    dipole: {
      available: hasDipoleVector,
      visible: hasDipoleVector && input.showDipoleVector,
      visual_scale: input.dipoleVectorScale,
      magnitude_Debye: dipoleMagnitude,
      vector_Debye: dipoleVector
    }
  };
}
