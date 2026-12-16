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
import { ANGSTROM, formatAngstrom, formatDegrees } from "./workbenchUnits";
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
  moleculeMeasurementAnnotationLabel,
  moleculeMeasurementAtomCount,
  moleculeMeasurementKey
} from "./moleculeMeasurement";
import { moleculeMeasurementLabelPlacement } from "./moleculeMeasurementLayout";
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
export function MoleculeViewerGatePanel({ gate }: { gate: MoleculeViewerGate }) {
  return (
    <section className={`molecule-gate-panel ${gate.status}`} aria-label="Molecular viewer interpretation gate">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Molecular viewer interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Coordinates, connectivity, atom overlays, measurements, and figure settings stay reportable together.</span>
      </div>
      <div className="molecule-gate-summary-grid">
        <article className={`molecule-gate-card ${gate.status}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="molecule-gate-card warn">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="molecule-gate-card missing">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="molecule-gate-evidence-grid" aria-label="Molecular viewer evidence gate">
        {gate.evidence.map((row) => (
          <article className={`molecule-gate-evidence-row ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
      <div className="molecule-gate-report-grid" aria-label="Molecular viewer reporting protocol">
        {gate.reportRows.map((row) => (
          <article className={`molecule-gate-report-row ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

export function MoleculeViewerDiagnostics({ diagnostics }: { diagnostics: MoleculeViewerDiagnostic[] }) {
  return (
    <div className="molecule-diagnostics-grid" aria-label="Molecular viewer diagnostics">
      {diagnostics.map((diagnostic) => (
        <article key={diagnostic.label} className={`molecule-diagnostic-card ${diagnostic.status}`}>
          <span>{diagnostic.label}</span>
          <strong>{diagnostic.value}</strong>
          <small>{diagnostic.detail}</small>
        </article>
      ))}
    </div>
  );
}

export function MoleculeRepresentationProtocolPanel({
  representation,
  atomCount,
  bondCount,
  contactCount,
  activePropertyScheme,
  showLabels,
  showBondOrders
}: {
  representation: MoleculeRepresentationMode;
  atomCount: number;
  bondCount: number;
  contactCount: number;
  activePropertyScheme: ChargeSpinScheme | null;
  showLabels: boolean;
  showBondOrders: boolean;
}) {
  const rows = moleculeRepresentationProtocolRows({
    representation,
    atomCount,
    bondCount,
    contactCount,
    activePropertyScheme,
    showLabels,
    showBondOrders
  });
  return (
    <section className="molecule-representation-panel" aria-label="Molecular representation protocol">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Representation protocol</p>
          <h3>{moleculeRepresentationLabel(representation)} molecular scene</h3>
        </div>
        <span className="quiet-text">Representation, labels, bonds, contacts, and property color scale remain part of the figure contract.</span>
      </div>
      <div className="molecule-representation-grid">
        {rows.map((row) => (
          <article className={`molecule-representation-card ${row.status}`} key={row.label}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

export function MoleculeViewProtocolPanel({
  rows,
  manifest
}: {
  rows: MoleculeViewerGateRow[];
  manifest: MoleculeViewProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="molecule-view-protocol-panel" aria-label="Molecular view protocol">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">View protocol</p>
          <h3>Reproducible molecular figure state</h3>
        </div>
        <button
          type="button"
          className="secondary-action"
          onClick={() => downloadFile("orca-molecule-view-protocol.json", "application/json", manifestText)}
        >
          Export view protocol
        </button>
      </div>
      <div className="molecule-view-protocol-grid">
        {rows.map((row) => (
          <article className={`molecule-view-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

export function MoleculeSceneQualityPanel({
  projection,
  representation,
  visibleAtomCount,
  visibleBondCount,
  contactCount,
  activePropertyScheme,
  showLabels,
  displayedAtomLabelCount,
  measurementRows,
  hasDipoleVector,
  showDipoleVector
}: {
  projection: MoleculeProjection;
  representation: MoleculeRepresentationMode;
  visibleAtomCount: number;
  visibleBondCount: number;
  contactCount: number;
  activePropertyScheme: ChargeSpinScheme | null;
  showLabels: boolean;
  displayedAtomLabelCount: number;
  measurementRows: number;
  hasDipoleVector: boolean;
  showDipoleVector: boolean;
}) {
  const cards = [
    {
      label: "Orientation triad",
      value: projection === "free" ? "free camera" : projection.toUpperCase(),
      detail: "X/Y/Z axes stay inside the scene so screenshots keep camera/view state readable.",
      status: "ok" as ProvenanceAuditStatus
    },
    {
      label: "Depth cueing",
      value: moleculeRepresentationLabel(representation),
      detail: `${visibleAtomCount} atom(s) depth-sorted with opaque cores plus shade/highlight cues for front/back readability.`,
      status: visibleAtomCount ? "ok" as ProvenanceAuditStatus : "missing" as ProvenanceAuditStatus
    },
    {
      label: "Picking model",
      value: measurementRows ? "ordered picks" : "atom loci ready",
      detail: `${visibleBondCount} bond(s), ${contactCount} contact(s); atom clicks drive inspector, local environment, and ordered measurements.`,
      status: visibleAtomCount ? "ok" as ProvenanceAuditStatus : "missing" as ProvenanceAuditStatus
    },
    {
      label: "Surface handoff",
      value: activePropertyScheme ? `${activePropertyScheme.label} overlay` : "structure overlay",
      detail: `${showLabels ? `${displayedAtomLabelCount}/${visibleAtomCount} atom labels displayed` : "labels off"}; scalar atom colors are not density/ESP/orbital surfaces until cube/grid artifacts are present.`,
      status: activePropertyScheme ? "warn" as ProvenanceAuditStatus : "ok" as ProvenanceAuditStatus
    },
    {
      label: "Dipole vector layer",
      value: hasDipoleVector ? (showDipoleVector ? "visible" : "available") : "not parsed",
      detail: hasDipoleVector
        ? "global moment arrow stays tied to the molecular frame; it is polarity context, not a local charge or ESP surface."
        : "no parsed total dipole vector is available for this scene.",
      status: hasDipoleVector ? "ok" as ProvenanceAuditStatus : "warn" as ProvenanceAuditStatus
    }
  ];

  return (
    <section className="molecule-scene-quality-panel" aria-label="Molecular scene quality">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Scene quality</p>
          <h3>Readable, pickable, protocol-backed molecule view</h3>
        </div>
        <span className="quiet-text">Selection, labels, axes, depth, and surface boundaries stay visible for scientific screenshots.</span>
      </div>
      <div className="molecule-scene-quality-grid">
        {cards.map((card) => (
          <article className={`molecule-scene-quality-card ${card.status}`} key={card.label}>
            <span>{card.label}</span>
            <strong>{card.value}</strong>
            <small>{card.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

export function MoleculeRenderBudgetPanel({
  rows,
  manifest
}: {
  rows: MoleculeRenderBudgetRow[];
  manifest: MoleculeRenderBudgetManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const budgetStatus = rows.some((row) => row.status === "missing")
    ? "missing"
    : rows.some((row) => row.status === "warn")
      ? "warn"
      : "ok";
  return (
    <section className={`molecule-render-budget-panel ${budgetStatus}`} aria-label="Molecular render budget">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Render budget</p>
          <h3>Fast scene, explicit label policy, WebGL handoff</h3>
        </div>
        <button
          type="button"
          className="secondary-action"
          onClick={() => downloadFile("orca-molecule-render-budget.json", "application/json", manifestText)}
        >
          Export render budget
        </button>
      </div>
      <span className="quiet-text">
        The molecule stays pickable first: labels, property values, contacts, and SVG node count are budgeted before the view becomes a figure.
      </span>
      <div className="molecule-render-budget-grid">
        {rows.map((row) => (
          <article className={`molecule-render-budget-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
            <em>{row.action}</em>
          </article>
        ))}
      </div>
    </section>
  );
}

export function MoleculeViewerCapabilityPanel({
  rows,
  manifest
}: {
  rows: MoleculeViewerCapabilityRow[];
  manifest: MoleculeViewerCapabilityManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="molecule-capability-panel" aria-label="Molecular viewer capability matrix">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Viewer capability matrix</p>
          <h3>Workbench scene versus WebGL/volume handoff</h3>
        </div>
        <button
          type="button"
          className="secondary-action"
          onClick={() => downloadFile("orca-molecule-viewer-capabilities.json", "application/json", manifestText)}
        >
          Export capability matrix
        </button>
      </div>
      <span className="quiet-text">
        This separates the fast SVG protocol viewer from NGL/Mol*/3Dmol-style WebGL representations, surface/volume rendering, measurements, labels, and publication image handoff.
      </span>
      <div className="molecule-capability-grid">
        {rows.map((row) => (
          <article className={`molecule-capability-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.currentEvidence}</strong>
            <small>{row.bestPractice}</small>
            <em>{row.workbenchRole}</em>
            <i>{row.handoff}</i>
            <b>{row.source}</b>
          </article>
        ))}
      </div>
    </section>
  );
}

export function MoleculeViewerHandoffPanel({
  rows,
  manifest,
  xyz
}: {
  rows: MoleculeViewerHandoffRow[];
  manifest: MoleculeViewerHandoffManifest;
  xyz: string;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="molecule-handoff-panel" aria-label="Molecular viewer handoff package">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Viewer handoff package</p>
          <h3>XYZ coordinates, WebGL recipes, and reproducible scene state</h3>
        </div>
        <div className="molecule-handoff-actions">
          <button type="button" onClick={() => downloadFile("orca-molecule-viewer-handoff.json", "application/json", manifestText)}>
            Export viewer handoff
          </button>
          <button type="button" onClick={() => downloadFile("orca-molecule-viewer-handoff.xyz", "chemical/x-xyz", xyz)}>
            Export viewer XYZ
          </button>
        </div>
      </div>
      <span className="quiet-text">
        This keeps the Workbench as the ORCA Parser-backed protocol viewer while making the molecule portable to NGL, 3Dmol.js, Mol*, Avogadro, or ChimeraX for WebGL, surfaces, clipping, and publication rendering.
      </span>
      <div className="molecule-handoff-grid">
        {rows.map((row) => (
          <article className={`molecule-handoff-card ${row.status}`} key={row.key}>
            <span>{row.target}</span>
            <strong>{row.useCase}</strong>
            <code>{row.recipe}</code>
            <small>{row.evidence}</small>
            <em>{row.reportingRule}</em>
          </article>
        ))}
      </div>
    </section>
  );
}

export function MoleculeSurfaceReadinessPanel({
  rows,
  manifest,
  recipe
}: {
  rows: MoleculeSurfaceReadinessRow[];
  manifest: MoleculeSurfaceReadinessManifest;
  recipe: string;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="molecule-surface-readiness-panel" aria-label="Molecular surface readiness and volumetric handoff">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Surface readiness</p>
          <h3>Volumetric property handoff</h3>
        </div>
        <div className="molecule-surface-actions">
          <button
            type="button"
            onClick={() => downloadFile("orca-molecule-surface-readiness.json", "application/json", manifestText)}
          >
            Export surface readiness
          </button>
          <button
            type="button"
            className="secondary-action"
            onClick={() => downloadFile("orca-molecule-surface-recipe.txt", "text/plain", recipe)}
          >
            Export surface recipe
          </button>
        </div>
      </div>
      <div className="molecule-surface-grid">
        {rows.map((row) => (
          <article className={`molecule-surface-card ${row.status}`} key={row.key}>
            <span>{row.target}</span>
            <strong>{row.currentEvidence}</strong>
            <small>{row.requirement}</small>
            <em>{row.viewerAction}</em>
            <i>{row.reportingRule}</i>
          </article>
        ))}
      </div>
    </section>
  );
}

export function MoleculeOrientationTriad({
  projection,
  rotation,
  viewportHeight
}: {
  projection: MoleculeProjection;
  rotation: MoleculeRotation;
  viewportHeight: number;
}) {
  const origin = { x: 58, y: 58 };
  const length = 34;
  const triadOffsetY = Math.max(0, viewportHeight - 116);
  const axes = [
    { key: "x", label: "X", vector: projectMoleculePoint(1, 0, 0, projection, rotation), color: "#dc2626" },
    { key: "y", label: "Y", vector: projectMoleculePoint(0, 1, 0, projection, rotation), color: "#15803d" },
    { key: "z", label: "Z", vector: projectMoleculePoint(0, 0, 1, projection, rotation), color: "#2563eb" }
  ].map((axis, index) => {
    const magnitude = Math.hypot(axis.vector.x, axis.vector.y);
    const isInPlane = magnitude > 0.05;
    const depthCue = clamp((axis.vector.depth + 1) / 2, 0, 1);
    const dx = isInPlane ? (axis.vector.x / magnitude) * length : index * 10 - 10;
    const dy = isInPlane ? -(axis.vector.y / magnitude) * length : 21;
    const facing = axis.vector.depth > 0.35 ? "toward" : axis.vector.depth < -0.35 ? "away" : "in-plane";
    return { ...axis, isInPlane, dx, dy, depthCue, facing };
  }).sort((left, right) => left.vector.depth - right.vector.depth);

  return (
    <g className="molecule-orientation-triad" aria-label="Molecule orientation triad" transform={`translate(0 ${triadOffsetY.toFixed(1)})`}>
      <defs>
        <radialGradient id="moleculeOrientationCapGradient" cx="35%" cy="28%" r="75%">
          <stop offset="0%" stopColor="#ffffff" stopOpacity="1" />
          <stop offset="55%" stopColor="#dbeafe" stopOpacity="0.95" />
          <stop offset="100%" stopColor="#64748b" stopOpacity="0.88" />
        </radialGradient>
      </defs>
      <rect x="16" y="16" width="94" height="82" rx="12" className="molecule-orientation-bg" />
      <circle cx={origin.x} cy={origin.y} r="6.4" className="molecule-orientation-origin" />
      {axes.map((axis) => axis.isInPlane ? (() => {
        const end = { x: origin.x + axis.dx, y: origin.y + axis.dy };
        const axisLength = Math.hypot(axis.dx, axis.dy) || 1;
        const ux = axis.dx / axisLength;
        const uy = axis.dy / axisLength;
        const px = -uy;
        const py = ux;
        const headLength = 8.5 + axis.depthCue * 3;
        const shaftWidth = 3.1 + axis.depthCue * 1.8;
        const headWidth = 8.8 + axis.depthCue * 3.2;
        const shaftStart = { x: origin.x + ux * 6.8, y: origin.y + uy * 6.8 };
        const headBase = { x: end.x - ux * headLength, y: end.y - uy * headLength };
        const shaftPoints = [
          `${(shaftStart.x + px * shaftWidth / 2).toFixed(1)},${(shaftStart.y + py * shaftWidth / 2).toFixed(1)}`,
          `${(headBase.x + px * shaftWidth / 2).toFixed(1)},${(headBase.y + py * shaftWidth / 2).toFixed(1)}`,
          `${(headBase.x - px * shaftWidth / 2).toFixed(1)},${(headBase.y - py * shaftWidth / 2).toFixed(1)}`,
          `${(shaftStart.x - px * shaftWidth / 2).toFixed(1)},${(shaftStart.y - py * shaftWidth / 2).toFixed(1)}`
        ].join(" ");
        const headPoints = [
          `${end.x.toFixed(1)},${end.y.toFixed(1)}`,
          `${(headBase.x + px * headWidth / 2).toFixed(1)},${(headBase.y + py * headWidth / 2).toFixed(1)}`,
          `${(headBase.x - px * headWidth / 2).toFixed(1)},${(headBase.y - py * headWidth / 2).toFixed(1)}`
        ].join(" ");
        const labelX = origin.x + axis.dx * 1.18;
        const labelY = origin.y + axis.dy * 1.18 + 4;
        return (
          <g
            key={axis.key}
            className={`molecule-orientation-axis molecule-orientation-axis-${axis.key} molecule-orientation-axis-${axis.facing}`}
            style={{ "--axis-color": axis.color, "--axis-depth-opacity": (0.58 + axis.depthCue * 0.38).toFixed(2) } as CSSProperties}
          >
            <line
              x1={shaftStart.x + 2.5}
              y1={shaftStart.y + 3}
              x2={end.x + 2.5}
              y2={end.y + 3}
              className="molecule-orientation-shadow"
            />
            <polygon points={shaftPoints} className="molecule-orientation-shaft" />
            <polygon points={headPoints} className="molecule-orientation-head" />
            <line
              x1={shaftStart.x + px * shaftWidth * 0.14}
              y1={shaftStart.y + py * shaftWidth * 0.14}
              x2={headBase.x + px * shaftWidth * 0.14}
              y2={headBase.y + py * shaftWidth * 0.14}
              className="molecule-orientation-highlight"
            />
            <circle cx={headBase.x} cy={headBase.y} r={Math.max(2.2, shaftWidth * 0.45)} className="molecule-orientation-cone-base" />
            <text x={labelX} y={labelY} className="molecule-orientation-label">
              {axis.label}
            </text>
          </g>
        );
      })() : (
        <g
          key={axis.key}
          className={`molecule-orientation-axis molecule-orientation-axis-${axis.key} molecule-orientation-axis-${axis.facing}`}
          style={{ "--axis-color": axis.color, "--axis-depth-opacity": (0.58 + axis.depthCue * 0.38).toFixed(2) } as CSSProperties}
        >
          <circle
            cx={origin.x + axis.dx}
            cy={origin.y + axis.dy}
            r={axis.facing === "toward" ? 8.4 : 7.2}
            className={`molecule-orientation-depth-dot ${axis.facing}`}
          />
          {axis.facing === "toward" ? (
            <circle
              cx={origin.x + axis.dx}
              cy={origin.y + axis.dy}
              r="3.2"
              className="molecule-orientation-depth-mark"
            />
          ) : (
            <>
              <line
                x1={origin.x + axis.dx - 4}
                y1={origin.y + axis.dy - 4}
                x2={origin.x + axis.dx + 4}
                y2={origin.y + axis.dy + 4}
                className="molecule-orientation-depth-cross"
              />
              <line
                x1={origin.x + axis.dx + 4}
                y1={origin.y + axis.dy - 4}
                x2={origin.x + axis.dx - 4}
                y2={origin.y + axis.dy + 4}
                className="molecule-orientation-depth-cross"
              />
            </>
          )}
          <text x={origin.x + axis.dx} y={origin.y + axis.dy + 18} className="molecule-orientation-label">
            {axis.label}
          </text>
        </g>
      ))}
    </g>
  );
}

export function MoleculeOrientationReadout({
  state,
  motion
}: {
  state: MoleculeOrientationState;
  motion: string;
}) {
  return (
    <section className="molecule-orientation-readout-panel" aria-label="Molecular orientation matrix">
      <div className="molecule-orientation-readout-head">
        <div>
          <p className="eyebrow">Orientation</p>
          <h3>{state.projectionLabel}</h3>
        </div>
        <span>{motion}</span>
      </div>
      <div className="molecule-orientation-euler">
        <span>pitch {formatDegrees(state.eulerDegrees.x, 1)}</span>
        <span>yaw {formatDegrees(state.eulerDegrees.y, 1)}</span>
        <span>roll {formatDegrees(state.eulerDegrees.z, 1)}</span>
      </div>
      <div className="molecule-orientation-matrix" aria-label="Rows are molecular X Y Z axes as screen-right screen-up toward-viewer components">
        {state.axes.map((axis) => (
          <div className={`molecule-orientation-row ${axis.facing}`} key={axis.key}>
            <i style={{ background: axis.color }} />
            <strong>{axis.label}</strong>
            <code>{formatOrientationSignedNumber(axis.screenRight)}</code>
            <code>{formatOrientationSignedNumber(axis.screenUp)}</code>
            <code>{formatOrientationSignedNumber(axis.towardViewer)}</code>
            <em>{axis.facing}</em>
          </div>
        ))}
      </div>
      <small>right / up / toward-viewer unit-vector rows</small>
    </section>
  );
}

export function MoleculeAtomInspector({
  atom,
  propertyScheme,
  propertyRow,
  bonds,
  contacts,
  neighbors,
  measurementRows,
  onClear
}: {
  atom: GeometryAtom | null;
  propertyScheme: ChargeSpinScheme | null;
  propertyRow: ChargeSpinAtomValue | null;
  bonds: GeometryBond[];
  contacts: GeometryInteraction[];
  neighbors: MoleculeAtomNeighbor[];
  measurementRows: number[];
  onClear: () => void;
}) {
  if (!atom) {
    return (
      <section className="molecule-atom-inspector-panel">
        <div className="empty-state small">No atom is selected. Click an atom in the molecule viewer to inspect atom-level parser evidence.</div>
      </section>
    );
  }
  const bondOrders = bonds
    .map((bond) => bond.bondOrder)
    .filter((value): value is number => value !== null);
  const valenceSum = bondOrders.length ? bondOrders.reduce((sum, value) => sum + value, 0) : null;
  const strongestBond = bonds
    .filter((bond) => bond.bondOrder !== null)
    .sort((left, right) => (right.bondOrder ?? 0) - (left.bondOrder ?? 0))[0] ?? null;
  const strongestNeighbor = strongestBond ? moleculeNeighborAtom(atom, strongestBond) : null;
  const measurementSlot = measurementRows.indexOf(atom.row);
  return (
    <section className="molecule-atom-inspector-panel" aria-label="Selected atom scientific inspector">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Selected atom inspector</p>
          <h3>{atom.symbol}{atom.row} parser row {atom.row}</h3>
        </div>
        <button type="button" className="secondary-action" onClick={onClear}>Clear atom</button>
      </div>
      <div className="molecule-atom-inspector-grid">
        <article className="molecule-atom-inspector-card">
          <span>Coordinates</span>
          <strong>{atom.xAng.toFixed(3)}, {atom.yAng.toFixed(3)}, {atom.zAng.toFixed(3)} {ANGSTROM}</strong>
          <small>parser coordinates; row label {atom.label}</small>
        </article>
        <article className={`molecule-atom-inspector-card ${propertyRow ? "" : "warn"}`}>
          <span>Active property</span>
          <strong>{propertyRow ? `${propertyRow.schemeLabel} ${formatNullableNumber(propertyRow.value, 5)}` : propertyScheme ? "not mapped" : "element display"}</strong>
          <small>{propertyRow ? `${propertyRow.kind}; ${propertyRow.provenance}` : propertyScheme ? `${propertyScheme.label} has no row mapped to this visible atom` : "select a charge/spin property to inspect atom-level values"}</small>
        </article>
        <article className={`molecule-atom-inspector-card ${bondOrders.length ? "" : "warn"}`}>
          <span>Bond-order neighborhood</span>
          <strong>{valenceSum !== null ? `sum ${formatNullableNumber(valenceSum, 3)}` : `${bonds.length} display bond(s)`}</strong>
          <small>{strongestBond && strongestNeighbor ? `strongest ${strongestNeighbor.symbol}${strongestNeighbor.row} BO ${formatNullableNumber(strongestBond.bondOrder, 3)}` : "no parser bond-order value attached to this atom"}</small>
        </article>
        <article className={`molecule-atom-inspector-card ${contacts.length ? "" : "warn"}`}>
          <span>Contacts and measure</span>
          <strong>{contacts.length} contact(s)</strong>
          <small>{measurementSlot >= 0 ? `measurement atom ${measurementSlot + 1}/${measurementRows.length}` : "click atom sequences to measure distance, angle, or dihedral"}</small>
        </article>
      </div>
      <div className="molecule-atom-neighbor-list" aria-label="Selected atom neighbors">
        {neighbors.slice(0, 8).map((neighbor) => (
          <div className={`molecule-atom-neighbor-row ${neighbor.tone}`} key={neighbor.key}>
            <strong>{neighbor.label}</strong>
            <span>{formatAngstrom(neighbor.distanceAng, 3)}</span>
            <small>{neighbor.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

export function MoleculeAtomEnvironmentPanel({
  atom,
  environment
}: {
  atom: GeometryAtom | null;
  environment: MoleculeAtomEnvironmentAudit | null;
}) {
  if (!atom || !environment) {
    return null;
  }
  return (
    <section className={`molecule-local-env-panel ${environment.status}`} aria-label="Selected atom local environment audit">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Local environment audit</p>
          <h3>{atom.symbol}{atom.row} coordination and property contrast</h3>
        </div>
        <span className="quiet-text">The selected atom, bonded shell, contacts, and active charge/spin scheme are audited as one local chemical environment.</span>
      </div>
      <div className="molecule-local-env-grid">
        {environment.cards.map((card) => (
          <article className={`molecule-local-env-card ${card.status}`} key={card.key}>
            <span>{card.label}</span>
            <strong>{card.value}</strong>
            <small>{card.detail}</small>
          </article>
        ))}
      </div>
      <div className="molecule-local-env-list" aria-label="Selected atom neighbor property audit">
        {environment.rows.map((row) => (
          <div className={`molecule-local-env-row ${row.status}`} key={row.key}>
            <strong>{row.label}</strong>
            <span>{row.relation}</span>
            <em>{formatAngstrom(row.distanceAng, 3)}</em>
            <small>{row.valueLabel}</small>
            <i>{row.detail}</i>
          </div>
        ))}
      </div>
    </section>
  );
}

export function MoleculeElementColorLegend({
  atoms,
  scheme
}: {
  atoms: GeometryAtom[];
  scheme: MoleculeElementColorScheme;
}) {
  const schemeInfo = elementColorSchemeInfo(scheme);
  const rows = elementLegendRows(atoms, scheme);
  const displayedRows = rows.slice(0, 12);
  const hiddenCount = rows.length - displayedRows.length;
  return (
    <div className="molecule-element-legend">
      <div className="molecule-element-legend-head">
        <div>
          <p className="eyebrow">Element palette</p>
          <h3>{schemeInfo.label}</h3>
        </div>
        <span>{atoms.length} atom(s)</span>
      </div>
      <div className="molecule-element-swatch-grid" aria-label={`${schemeInfo.label} element color key`}>
        {displayedRows.map((row) => (
          <span key={row.symbol} className="molecule-element-swatch-row">
            <i style={{ background: row.color, borderColor: row.stroke }} />
            <strong>{row.symbol}</strong>
            <em>{row.count}</em>
          </span>
        ))}
        {hiddenCount > 0 && <span className="molecule-element-swatch-row more">+{hiddenCount} more element(s)</span>}
      </div>
      <small>{schemeInfo.provenance}</small>
    </div>
  );
}

export function MoleculeMeasurementOverlay({
  measurement,
  projectedAtoms,
  collisionAtoms,
  color,
  labelColor,
  labelStroke,
  index = 0,
  showLabel = true
}: {
  measurement: MoleculeMeasurement;
  projectedAtoms: MoleculeProjectedAtom[];
  collisionAtoms?: MoleculeProjectedAtom[];
  color?: string;
  labelColor?: string;
  labelStroke?: string;
  index?: number;
  showLabel?: boolean;
}) {
  const centroid = {
    x: projectedAtoms.reduce((sum, point) => sum + point.x, 0) / projectedAtoms.length,
    y: projectedAtoms.reduce((sum, point) => sum + point.y, 0) / projectedAtoms.length
  };
  const pairs = measurement.kind === "distance"
    ? [[projectedAtoms[0], projectedAtoms[1]]]
    : measurement.kind === "angle"
      ? [[projectedAtoms[0], projectedAtoms[1]], [projectedAtoms[1], projectedAtoms[2]]]
      : [[projectedAtoms[0], projectedAtoms[1]], [projectedAtoms[1], projectedAtoms[2]], [projectedAtoms[2], projectedAtoms[3]]];
  const label = moleculeMeasurementAnnotationLabel(measurement);
  const placement = moleculeMeasurementLabelPlacement(
    measurement.kind,
    projectedAtoms,
    index,
    label,
    collisionAtoms?.length ? collisionAtoms : projectedAtoms
  );
  const leaderDistance = Math.hypot(placement.x - centroid.x, placement.y - centroid.y);
  return (
    <g
      className={`molecule-measurement molecule-measurement-${measurement.kind}`}
      data-measurement-key={moleculeMeasurementKey(measurement)}
      style={{
        "--molecule-measurement-color": color ?? "var(--molecule-label-fill, #111827)",
        "--molecule-measurement-label-fill": labelColor ?? color ?? "var(--molecule-label-fill, #111827)",
        "--molecule-measurement-label-stroke": labelStroke ?? "var(--molecule-label-stroke, #ffffff)"
      } as CSSProperties}
    >
      {pairs.map(([from, to], index) => (
        <line
          key={`${from.atom.row}-${to.atom.row}-${index}`}
          x1={from.x}
          y1={from.y}
          x2={to.x}
          y2={to.y}
        />
      ))}
      {showLabel && leaderDistance > 18 && (
        <line
          className="molecule-measurement-label-leader"
          x1={centroid.x}
          y1={centroid.y}
          x2={placement.x}
          y2={placement.y - 5}
        />
      )}
      {showLabel && (
        <text x={placement.x} y={placement.y} textAnchor={placement.anchor} className="molecule-measurement-label">
          {label}
        </text>
      )}
    </g>
  );
}

export function GeometrySummaryCards({ atoms, bonds, table }: { atoms: GeometryAtom[]; bonds: GeometryBond[]; table: TableDataset }) {
  const composition = summarizeComposition(atoms);
  const ranges = coordinateRanges(atoms);
  return (
    <div className="geometry-summary-grid">
      <article className="metric-card">
        <span>Atoms</span>
        <strong>{atoms.length}</strong>
        <small>{composition || "No element symbols detected"}</small>
      </article>
      <article className="metric-card">
        <span>{bondSourceCardTitle(bonds)}</span>
        <strong>{bonds.length}</strong>
        <small>{bondSourceCardText(bonds)}</small>
      </article>
      <article className="metric-card">
        <span>Coordinate units</span>
        <strong>{geometryUnitLabel(table)}</strong>
        <small>Distances below are normalized to {ANGSTROM}</small>
      </article>
      <article className="metric-card">
        <span>Extent</span>
        <strong>{ranges}</strong>
        <small>Bounding box in {ANGSTROM}</small>
      </article>
    </div>
  );
}

export function GeometryBondPanel({ atoms, bonds }: { atoms: GeometryAtom[]; bonds: GeometryBond[] }) {
  const visible = bonds.slice(0, 90);
  const hasParserBonds = bonds.some((bond) => bond.source === "parser");
  const title = hasParserBonds ? "Bond distances and orders" : "Display connectivity distances";
  const count = visible.length ? `${visible.length} ${hasParserBonds ? "bond order" : "display bond"} pair(s)` : "No display bonds";
  const note = hasParserBonds
    ? "Parser-reported bond-order pairs are used when available."
    : "Connectivity is inferred from parsed coordinates and covalent-radius cutoffs for display only.";
  return (
    <section className="geometry-bond-panel">
      <div className="canvas-toolbar compact-toolbar">
        <div>
          <p className="eyebrow">{title}</p>
          <h3>{count}</h3>
        </div>
        <span className="quiet-text">{note}</span>
      </div>
      {!atoms.length && <div className="empty-state small">The coordinate table did not contain numeric atom rows.</div>}
      {atoms.length > 0 && !visible.length && (
        <div className="empty-state small">
          No parser-provided or coordinate-inferred connectivity was available for this coordinate table.
        </div>
      )}
      <div className="bond-distance-list">
        {visible.map((bond) => (
          <div className="bond-row" key={`${bond.from.row}-${bond.to.row}`}>
            <span>{bondLabel(bond)}</span>
            <strong>{formatAngstrom(bond.distanceAng, 3)}</strong>
            <em>{bondValueLabel(bond)}</em>
          </div>
        ))}
      </div>
    </section>
  );
}
