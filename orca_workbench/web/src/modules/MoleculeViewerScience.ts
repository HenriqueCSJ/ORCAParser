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
import { ANGSTROM, DEGREE } from "./workbenchUnits";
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
export function moleculeReadoutText(
  isFreeProjection: boolean,
  representation: MoleculeRepresentationMode,
  hiddenHydrogenCount: number,
  bonds: GeometryBond[],
  interactions: GeometryInteraction[],
  showBondOrders: boolean,
  showIntermolecularInteractions: boolean,
  activeBondOrderSource: BondOrderSource | null,
  bondOrderCutoff: number
) {
  const hasInferred = bonds.some((bond) => bond.source === "inferred");
  const representationLabel = moleculeRepresentationLabel(representation);
  const sourceText = activeBondOrderSource
    ? `structural scaffold annotated by ${activeBondOrderSource.shortLabel} values at |BO| >= ${formatNullableNumber(bondOrderCutoff, 2)}`
    : "parser/default connectivity source";
  const base = isFreeProjection
    ? hasInferred
      ? `Drag the ${representationLabel} molecule to rotate; connectivity is inferred from parsed coordinates for display only.`
      : `Drag the ${representationLabel} molecule to rotate; ${sourceText}; fixed projection options remain available in the projection menu.`
    : hasInferred
      ? `${representationLabel} display from parser coordinates with covalent-radius inferred connectivity; no bond order is implied.`
      : `${representationLabel} projection from parser coordinates and ${sourceText}.`;
  const bondOrderText = bonds.some((bond) => bond.bondOrder !== null)
    ? showBondOrders
      ? " Bond-order weighting is on."
      : " Bond-order weighting is off."
    : "";
  const interactionText = interactions.length
    ? showIntermolecularInteractions
      ? ` ${interactions.length} interfragment contact(s) shown.`
      : ` ${interactions.length} interfragment contact(s) hidden.`
    : " No interfragment contacts pass the display cutoff.";
  const hydrogenText = hiddenHydrogenCount ? ` ${hiddenHydrogenCount} hydrogen atom(s) hidden in this display.` : "";
  return `${base}${bondOrderText}${interactionText}${hydrogenText}`;
}

export function buildMoleculeAtomNeighbors(
  atom: GeometryAtom,
  visibleAtoms: GeometryAtom[],
  bonds: GeometryBond[],
  contacts: GeometryInteraction[]
): MoleculeAtomNeighbor[] {
  const rows = new Map<string, MoleculeAtomNeighbor>();
  for (const bond of bonds) {
    const other = moleculeNeighborAtom(atom, bond);
    const key = `bond-${atomPairKey(atom, other)}`;
    rows.set(key, {
      key,
      atom: other,
      label: `${other.symbol}${other.row}`,
      distanceAng: bond.distanceAng,
      detail: bond.bondOrder !== null
        ? `${bond.source} bond; BO ${formatNullableNumber(bond.bondOrder, 3)}`
        : `${bond.source} display bond; no calculated bond order`,
      tone: "bond"
    });
  }
  for (const contact of contacts) {
    const other = contact.from.row === atom.row ? contact.to : contact.from;
    const key = `contact-${atomPairKey(atom, other)}-${contact.kind}`;
    rows.set(key, {
      key,
      atom: other,
      label: `${other.symbol}${other.row}`,
      distanceAng: contact.distanceAng,
      detail: `${shortInteractionLabel(contact)}; ${contact.source}${contact.bondOrder !== null ? ` BO ${formatNullableNumber(contact.bondOrder, 3)}` : ""}`,
      tone: "contact"
    });
  }
  const occupiedPairs = new Set(
    Array.from(rows.values()).map((neighbor) => neighbor.label)
  );
  const nearest = visibleAtoms
    .filter((candidate) => candidate.row !== atom.row && !occupiedPairs.has(`${candidate.symbol}${candidate.row}`))
    .map((candidate) => ({
      atom: candidate,
      distanceAng: distanceBetweenAtoms(atom, candidate)
    }))
    .sort((left, right) => left.distanceAng - right.distanceAng)
    .slice(0, Math.max(0, 5 - rows.size));
  for (const item of nearest) {
    const key = `near-${atomPairKey(atom, item.atom)}`;
    rows.set(key, {
      key,
      atom: item.atom,
      label: `${item.atom.symbol}${item.atom.row}`,
      distanceAng: item.distanceAng,
      detail: "nearest nonbonded atom in the visible scene",
      tone: "near"
    });
  }
  return Array.from(rows.values()).sort((left, right) => {
    const toneRank = { bond: 0, contact: 1, near: 2 } as const;
    return toneRank[left.tone] - toneRank[right.tone] || left.distanceAng - right.distanceAng;
  });
}

export function buildMoleculeAtomEnvironmentAudit(
  atom: GeometryAtom,
  propertyScheme: ChargeSpinScheme | null,
  propertyRow: ChargeSpinAtomValue | null,
  bonds: GeometryBond[],
  contacts: GeometryInteraction[],
  neighbors: MoleculeAtomNeighbor[],
  valuesByAtom: Map<number, ChargeSpinAtomValue>
): MoleculeAtomEnvironmentAudit {
  const bondOrders = bonds
    .map((bond) => bond.bondOrder)
    .filter((value): value is number => value !== null);
  const valenceSum = bondOrders.length ? bondOrders.reduce((sum, value) => sum + value, 0) : null;
  const bondedNeighbors = neighbors.filter((neighbor) => neighbor.tone === "bond");
  const propertyNeighbors = neighbors
    .map((neighbor) => {
      const neighborProperty = valuesByAtom.get(neighbor.atom.row) ?? null;
      const delta = propertyRow && neighborProperty ? neighborProperty.value - propertyRow.value : null;
      return { neighbor, neighborProperty, delta };
    })
    .filter((item): item is { neighbor: MoleculeAtomNeighbor; neighborProperty: ChargeSpinAtomValue; delta: number } => item.delta !== null);
  const strongestContrast = propertyNeighbors
    .slice()
    .sort((left, right) => Math.abs(right.delta) - Math.abs(left.delta))[0] ?? null;
  const localPropertyRows = [
    propertyRow,
    ...bondedNeighbors.map((neighbor) => valuesByAtom.get(neighbor.atom.row) ?? null)
  ].filter((row): row is ChargeSpinAtomValue => row !== null);
  const localPropertySum = localPropertyRows.reduce((sum, row) => sum + row.value, 0);
  const localAbsSum = localPropertyRows.reduce((sum, row) => sum + Math.abs(row.value), 0);
  const selectedShare = propertyRow && localAbsSum > 0 ? Math.abs(propertyRow.value) / localAbsSum : null;
  const mappedBondedNeighbors = bondedNeighbors.filter((neighbor) => valuesByAtom.has(neighbor.atom.row)).length;
  const hasParserBondOrders = bondOrders.length > 0;
  const propertyStatus: ProvenanceAuditStatus = propertyScheme
    ? propertyRow
      ? propertyNeighbors.length
        ? "ok"
        : "warn"
      : "missing"
    : "warn";
  const coordinationStatus: ProvenanceAuditStatus = bonds.length
    ? hasParserBondOrders
      ? "ok"
      : "warn"
    : "missing";
  const status: ProvenanceAuditStatus = propertyStatus === "missing" || coordinationStatus === "missing"
    ? "warn"
    : propertyStatus === "warn" || coordinationStatus === "warn"
      ? "warn"
      : "ok";
  const cards: MoleculeViewerGateRow[] = [
    {
      key: "coordination-shell",
      label: "Coordination shell",
      value: `${bonds.length} bond(s), ${contacts.length} contact(s)`,
      detail: valenceSum !== null
        ? `parser bond-order sum ${formatNullableNumber(valenceSum, 3)} over ${bondOrders.length} valued neighbor(s)`
        : "display connectivity is geometry-inferred; use Bond orders when a calculated valence index is needed",
      status: coordinationStatus
    },
    {
      key: "property-contrast",
      label: "Property contrast",
      value: strongestContrast
        ? `max delta ${formatNullableNumber(strongestContrast.delta, 5)}`
        : propertyScheme
          ? "no neighbor contrast"
          : "no property overlay",
      detail: strongestContrast
        ? `${atom.symbol}${atom.row} versus ${strongestContrast.neighbor.label} in ${propertyScheme?.label ?? "active"} ${propertyScheme?.kind ?? "property"}`
        : propertyScheme
          ? "the selected atom or its displayed neighbors are not all mapped in this scheme"
          : "select a charge or spin overlay to audit local property gradients",
      status: propertyStatus
    },
    {
      key: "local-balance",
      label: propertyScheme ? `${propertyScheme.kind} shell balance` : "Property shell balance",
      value: propertyScheme && localPropertyRows.length ? formatNullableNumber(localPropertySum, 5) : "N/A",
      detail: propertyRow && selectedShare !== null
        ? `${mappedBondedNeighbors}/${bondedNeighbors.length} bonded neighbor(s) mapped; selected atom carries ${(selectedShare * 100).toFixed(1)}% of local absolute ${propertyScheme?.kind ?? "property"}`
        : "local balance needs an active atom-indexed property row for the selected atom",
      status: propertyScheme && propertyRow ? "ok" : "warn"
    },
    {
      key: "scheme-qualified-use",
      label: "Scheme-qualified use",
      value: propertyScheme ? propertyScheme.label : "element display",
      detail: propertyScheme
        ? `${propertyScheme.provenance}; local charge/spin claims should still cite scheme, net sum, and non-observable status`
        : "geometry, labels, and distances are reportable; local charge/spin language needs a selected parser scheme",
      status: propertyScheme ? "ok" : "warn"
    }
  ];
  const rows = neighbors.slice(0, 10).map((neighbor): MoleculeAtomEnvironmentRow => {
    const neighborProperty = valuesByAtom.get(neighbor.atom.row) ?? null;
    const delta = propertyRow && neighborProperty ? neighborProperty.value - propertyRow.value : null;
    return {
      key: neighbor.key,
      label: neighbor.label,
      relation: moleculeNeighborRelationLabel(neighbor.tone),
      distanceAng: neighbor.distanceAng,
      valueLabel: propertyScheme && neighborProperty
        ? `${propertyScheme.kind} ${formatNullableNumber(neighborProperty.value, 5)}${delta !== null ? ` / delta ${formatNullableNumber(delta, 5)}` : ""}`
        : propertyScheme
          ? "not mapped in active scheme"
          : "geometry neighbor",
      detail: neighbor.detail,
      status: neighbor.tone === "bond" ? "ok" : neighbor.tone === "contact" ? "warn" : "missing"
    };
  });
  return { status, cards, rows };
}

export function moleculeNeighborRelationLabel(tone: MoleculeAtomNeighbor["tone"]) {
  if (tone === "bond") {
    return "bonded shell";
  }
  if (tone === "contact") {
    return "contact shell";
  }
  return "nearest shell";
}

export function moleculeNeighborAtom(atom: GeometryAtom, bond: GeometryBond) {
  return bond.from.row === atom.row ? bond.to : bond.from;
}

export function buildMoleculeViewerGate({
  atoms,
  visibleAtoms,
  bonds,
  visibleBonds,
  interactions,
  visibleInteractions,
  propertySchemes,
  activePropertyScheme,
  mappedPropertyAtoms,
  projection,
  hiddenHydrogenCount,
  hideHydrogens,
  hideCarbonHydrogens,
  showLabels,
  showBondOrders,
  showIntermolecularInteractions,
  dipole,
  showDipoleVector,
  representationMode,
  parserBondOrderCount,
  measurementMode,
  measurementRows,
  measurement,
  covalentComponentBonds
}: {
  atoms: GeometryAtom[];
  visibleAtoms: GeometryAtom[];
  bonds: GeometryBond[];
  visibleBonds: GeometryBond[];
  interactions: GeometryInteraction[];
  visibleInteractions: GeometryInteraction[];
  propertySchemes: ChargeSpinScheme[];
  activePropertyScheme: ChargeSpinScheme | null;
  mappedPropertyAtoms: number;
  projection: MoleculeProjection;
  hiddenHydrogenCount: number;
  hideHydrogens: boolean;
  hideCarbonHydrogens: boolean;
  showLabels: boolean;
  showBondOrders: boolean;
  showIntermolecularInteractions: boolean;
  dipole: Record<string, unknown> | null;
  showDipoleVector: boolean;
  representationMode: MoleculeRepresentationMode;
  parserBondOrderCount: number;
  measurementMode: MoleculeMeasurementMode;
  measurementRows: number[];
  measurement: MoleculeMeasurement | null;
  covalentComponentBonds: GeometryBond[];
}): MoleculeViewerGate {
  const parserBondCount = bonds.filter((bond) => bond.source === "parser").length;
  const inferredBondCount = bonds.length - parserBondCount;
  const components = atoms.length ? new Set(molecularComponents(atoms, covalentComponentBonds).values()).size : 0;
  const hiddenCount = hiddenHydrogenCount;
  const projectionLabel = projection === "free" ? "free rotation" : projection.toUpperCase();
  const representationLabel = moleculeRepresentationLabel(representationMode);
  const propertyMappedAll = activePropertyScheme !== null && visibleAtoms.length > 0 && mappedPropertyAtoms === visibleAtoms.length;
  const partialPropertyMap = activePropertyScheme !== null && mappedPropertyAtoms > 0 && mappedPropertyAtoms < visibleAtoms.length;
  const propertyStatus: ProvenanceAuditStatus = activePropertyScheme
    ? propertyMappedAll ? "ok" : partialPropertyMap ? "warn" : "missing"
    : propertySchemes.length ? "warn" : "missing";
  const connectivityStatus: ProvenanceAuditStatus = parserBondCount ? "ok" : bonds.length ? "warn" : "missing";
  const sceneStatus: ProvenanceAuditStatus = visibleAtoms.length ? "ok" : atoms.length ? "warn" : "missing";
  const contactStatus: ProvenanceAuditStatus = components > 1 && !showIntermolecularInteractions
    ? "warn"
    : components > 1 && interactions.length && !visibleInteractions.length
      ? "warn"
      : "ok";
  const expectedMeasurementAtoms = moleculeMeasurementAtomCount(measurementMode);
  const measurementStatus: ProvenanceAuditStatus = measurement
    ? "ok"
    : measurementRows.length
      ? "warn"
      : "ok";
  const rendererStatus: ProvenanceAuditStatus = atoms.length ? atoms.length >= 500 ? "warn" : "ok" : "missing";
  const visibilityStatus: ProvenanceAuditStatus = hiddenCount ? "warn" : "ok";
  const dipoleVector = dipoleVectorDebye(dipole);
  const dipoleMagnitude = firstNumber(dipole?.magnitude_Debye, vectorMagnitudeNullable(dipoleVector));
  const hasDipoleVector = dipoleMagnitude !== null && vectorMagnitudeNullable(dipoleVector) !== null;
  const dipoleStatus: ProvenanceAuditStatus = hasDipoleVector ? "ok" : "warn";
  const hasWarnings = [
    sceneStatus,
    connectivityStatus,
    propertyStatus,
    contactStatus,
    measurementStatus,
    rendererStatus,
    visibilityStatus,
    dipoleStatus
  ].includes("warn");
  const hasMissingCritical = !atoms.length || !visibleAtoms.length || connectivityStatus === "missing";
  const status: ProvenanceAuditStatus = hasMissingCritical ? "missing" : hasWarnings ? "warn" : "ok";
  const propertyLabel = activePropertyScheme
    ? `${activePropertyScheme.label} ${activePropertyScheme.kind}`
    : propertySchemes.length
      ? `${propertySchemes.length} charge/spin scheme(s) available`
      : "element colors only";
  const propertyDetail = activePropertyScheme
    ? `${mappedPropertyAtoms}/${visibleAtoms.length} visible atom(s) mapped; signed scale ${activePropertyScheme.min.toFixed(3)} to ${activePropertyScheme.max.toFixed(3)}; net ${activePropertyScheme.net.toFixed(4)}; ${activePropertyScheme.provenance}`
    : propertySchemes.length
      ? "select a charge or spin scheme to inspect signed atom-indexed values and provenance"
      : "no atom-indexed charge/spin table was matched to the current geometry";
  const visibilityDetail = hiddenCount
    ? `${hiddenCount} atom(s) hidden; hide all H ${hideHydrogens ? "on" : "off"}; hide C-H ${hideCarbonHydrogens ? "on" : "off"}`
    : "all parsed atoms are visible in the molecular scene";
  const bondValue = parserBondCount
    ? `${parserBondCount} parser bond(s)`
    : inferredBondCount
      ? `${inferredBondCount} inferred display bond(s)`
      : "no connectivity";
  const bondDetail = parserBondCount
    ? `${parserBondOrderCount} visible scaffold bond-order value(s); width/labels ${showBondOrders ? "active" : "hidden"}; ${visibleBonds.length}/${bonds.length} bond(s) shown`
    : "covalent-radius inference is a display convenience, not calculated bonding evidence";
  const contactKinds = Array.from(new Set(visibleInteractions.map(shortInteractionLabel))).join(", ") || "none";
  const measurementValue = measurement
    ? measurement.valueLabel
    : `${measurementRows.length}/${expectedMeasurementAtoms} atom(s) selected`;
  const measurementDetail = measurement
    ? `${measurement.label} from ${measurement.atoms.map((atom) => `${atom.symbol}${atom.row}`).join("-")}; report in ${ANGSTROM} or ${DEGREE} with atom order`
    : `${measurementModeLabel(measurementMode)} tool ready; click ${expectedMeasurementAtoms} visible atom(s) in order`;
  const dipoleValue = hasDipoleVector
    ? `${showDipoleVector ? "shown" : "hidden"} / ${formatNullableNumber(dipoleMagnitude, 4)} D`
    : "not parsed";
  const dipoleDetail = hasDipoleVector
    ? `${formatVectorComponents(dipoleVector, 4, "D")}; chemistry glyph uses crossed positive tail and arrowhead toward negative, not an ESP surface`
    : "no total dipole vector reached the Geometry scene; use Electrostatics when only component tables exist";
  const verdict = status === "missing"
    ? "Molecular scene needs parser evidence"
    : status === "warn"
      ? "Reportable with explicit viewer caveats"
      : "Scientifically annotated molecule ready";
  const claim = status === "missing"
    ? "Do not treat this as a molecular figure until coordinates and connectivity are available."
    : activePropertyScheme
      ? `${propertyLabel} can be inspected on the parsed geometry with scheme and net value attached.`
      : "Parsed coordinates and connectivity can be inspected; atom colors are elemental unless a charge/spin scheme is selected.";
  const recommendation = status === "missing"
    ? "Reparse with geometry/bond-order sections or inspect the raw coordinate table."
    : activePropertyScheme
      ? "Export the figure with coordinate units, property scheme, hidden-atom state, and bond/contact layer choices."
      : propertySchemes.length
        ? "Select a charge or spin overlay before making atom-property claims."
        : "Use the geometry for structure and measurements; generate density/ESP cubes for electrostatic surfaces.";
  const caveat = "Atom-indexed charge and spin colors are model-dependent population partitions, not an observable ESP/density surface.";
  const evidence: MoleculeViewerGateRow[] = [
    {
      key: "coordinates",
      label: "Coordinate provenance",
      value: atoms.length ? `${visibleAtoms.length}/${atoms.length} atom(s)` : "missing",
      detail: atoms.length ? `${ANGSTROM} display; ${coordinateRanges(visibleAtoms)}; projection ${projectionLabel}` : "no numeric coordinate table reached the molecule viewer",
      status: sceneStatus
    },
    {
      key: "representation",
      label: "Representation protocol",
      value: representationLabel,
      detail: moleculeRepresentationScientificUse(representationMode),
      status: sceneStatus
    },
    {
      key: "connectivity",
      label: "Connectivity source",
      value: bondValue,
      detail: bondDetail,
      status: connectivityStatus
    },
    {
      key: "property",
      label: "Property overlay",
      value: propertyLabel,
      detail: propertyDetail,
      status: propertyStatus
    },
    {
      key: "visibility",
      label: "Hidden atoms",
      value: hiddenCount ? `${hiddenCount} hidden` : "none hidden",
      detail: visibilityDetail,
      status: visibilityStatus
    },
    {
      key: "contacts",
      label: "Fragment and contacts",
      value: components ? `${components} component(s)` : "N/A",
      detail: components > 1
        ? `${visibleInteractions.length}/${interactions.length} contact(s) visible; ${contactKinds}; layer ${showIntermolecularInteractions ? "active" : "hidden"}`
        : "single covalent component; interfragment contact screening is idle",
      status: contactStatus
    },
    {
      key: "measurement",
      label: "Measurement state",
      value: measurementValue,
      detail: measurementDetail,
      status: measurementStatus
    },
    {
      key: "dipole-vector-overlay",
      label: "Dipole vector overlay",
      value: dipoleValue,
      detail: dipoleDetail,
      status: dipoleStatus
    },
    {
      key: "renderer",
      label: "Renderer load",
      value: atoms.length >= 500 ? "large SVG scene" : "interactive SVG",
      detail: `${visibleAtoms.length} atom(s), ${visibleBonds.length} bond(s), ${visibleInteractions.length} contact(s); depth sorted; labels ${showLabels ? "on" : "off"}`,
      status: rendererStatus
    }
  ];
  const reportRows: MoleculeViewerGateRow[] = [
    {
      key: "structure-report",
      label: "Structure report",
      value: `${representationLabel}, ${projectionLabel}`,
      detail: `Report coordinate source, ${ANGSTROM} units, atom count, representation mode, projection, and whether ${visibilityDetail}.`,
      status: sceneStatus
    },
    {
      key: "bond-report",
      label: "Bond/contact report",
      value: parserBondCount ? "parser bond orders" : "display inference",
      detail: parserBondCount
        ? "Name the bond-order source and whether line width/labels were enabled; contacts are dashed and distance screened."
        : "Do not cite inferred sticks as calculated bond orders; use the Bond orders module for Mayer/Wiberg/NBI evidence.",
      status: connectivityStatus
    },
    {
      key: "property-report",
      label: "Property report",
      value: activePropertyScheme ? `${activePropertyScheme.label} ${activePropertyScheme.kind}` : "no active property",
      detail: activePropertyScheme
        ? "Quote the population scheme, net sum, signed scale, mapped atom count, and state that charges/spins are not observables."
        : "Use Densities for a verified electron-density grid. ESP mapping also needs a matching external potential grid.",
      status: propertyStatus
    },
    {
      key: "dipole-report",
      label: "Dipole vector report",
      value: hasDipoleVector ? `${formatNullableNumber(dipoleMagnitude, 4)} D` : "missing",
      detail: hasDipoleVector
        ? "Report ORCA vector components, molecular frame, method/density provenance, and note that this is a global moment."
        : "Dipole arrows require parsed total vector components; do not infer polarity from atom colors alone.",
      status: dipoleStatus
    },
    {
      key: "measurement-report",
      label: "Measurement report",
      value: measurement ? measurement.valueLabel : `${measurementModeLabel(measurementMode)} ready`,
      detail: measurement
        ? `Report ordered atoms ${measurement.atoms.map((atom) => `${atom.symbol}${atom.row}`).join("-")} with units.`
        : "Measurements should cite selected atom order and units; partial selections are not reportable values.",
      status: measurementStatus
    },
    {
      key: "figure-report",
      label: "Publication handoff",
      value: `${representationLabel} SVG plus xyzrender`,
      detail: "Export with representation mode, property legend, label state, hidden-atom state, bond/contact layers, and the publication renderer when a ray-traced figure is needed.",
      status: rendererStatus
    }
  ];
  return {
    status,
    verdict,
    claim,
    recommendation,
    caveat,
    evidence,
    reportRows
  };
}

export function buildMoleculeViewerDiagnostics(
  atoms: GeometryAtom[],
  visibleAtoms: GeometryAtom[],
  bonds: GeometryBond[],
  visibleBonds: GeometryBond[],
  interactions: GeometryInteraction[],
  visibleInteractions: GeometryInteraction[],
  propertySchemes: ChargeSpinScheme[],
  activePropertyScheme: ChargeSpinScheme | null,
  mappedPropertyAtoms: number,
  projection: MoleculeProjection,
  hiddenHydrogenCount: number,
  showBondOrders: boolean,
  showIntermolecularInteractions: boolean,
  dipole: Record<string, unknown> | null,
  showDipoleVector: boolean,
  representationMode: MoleculeRepresentationMode,
  covalentComponentBonds: GeometryBond[]
): MoleculeViewerDiagnostic[] {
  const parserBondCount = bonds.filter((bond) => bond.source === "parser").length;
  const inferredBondCount = bonds.length - parserBondCount;
  const parserBondOrderCount = bonds.filter((bond) => bond.bondOrder !== null).length;
  const components = atoms.length ? new Set(molecularComponents(atoms, covalentComponentBonds).values()).size : 0;
  const projectionLabel = projection === "free" ? "free rotation" : projection.toUpperCase();
  const interactionKinds = Array.from(new Set(visibleInteractions.map(shortInteractionLabel))).join(", ") || "none";
  const propertyValue = activePropertyScheme
    ? `${activePropertyScheme.label} ${activePropertyScheme.kind}`
    : `${propertySchemes.length} scheme(s)`;
  const propertyDetail = activePropertyScheme
    ? `${mappedPropertyAtoms}/${visibleAtoms.length} atom(s) mapped; net ${activePropertyScheme.net.toFixed(4)}; extrema ${activePropertyScheme.min.toFixed(3)} to ${activePropertyScheme.max.toFixed(3)}`
    : propertySchemes.length
      ? "atom-indexed charge/spin schemes are available for overlay"
      : "no atom-indexed charge or spin scheme was matched";
  const dipoleVector = dipoleVectorDebye(dipole);
  const dipoleMagnitude = firstNumber(dipole?.magnitude_Debye, vectorMagnitudeNullable(dipoleVector));
  const hasDipoleVector = dipoleMagnitude !== null && vectorMagnitudeNullable(dipoleVector) !== null;
  return [
    {
      label: "Scene",
      value: projectionLabel,
      detail: `${visibleAtoms.length}/${atoms.length} atom(s) drawn; ${coordinateRanges(visibleAtoms)}; ${hiddenHydrogenCount ? `${hiddenHydrogenCount} H hidden` : "all atoms visible"}`,
      status: visibleAtoms.length ? "ok" : atoms.length ? "warn" : "missing"
    },
    {
      label: "Representation",
      value: moleculeRepresentationLabel(representationMode),
      detail: moleculeRepresentationScientificUse(representationMode),
      status: visibleAtoms.length ? "ok" : atoms.length ? "warn" : "missing"
    },
    {
      label: "Connectivity",
      value: parserBondCount ? `${parserBondCount} parser bond(s)` : `${inferredBondCount} display bond(s)`,
      detail: parserBondCount
        ? `${parserBondOrderCount} bond-order value(s); weighting ${showBondOrders ? "active" : "hidden"}`
        : "covalent-radius inference is used for display, not as calculated bonding evidence",
      status: parserBondCount ? "ok" : bonds.length ? "warn" : "missing"
    },
    {
      label: "Properties",
      value: propertyValue,
      detail: propertyDetail,
      status: activePropertyScheme ? "ok" : propertySchemes.length ? "warn" : "missing"
    },
    {
      label: "Fragments",
      value: components ? `${components} component(s)` : "N/A",
      detail: components > 1
        ? `${visibleInteractions.length}/${interactions.length} contact(s) visible; ${interactionKinds}; contact layer ${showIntermolecularInteractions ? "active" : "hidden"}`
        : "single covalent component; interfragment contact screening is idle",
      status: components > 1 ? "ok" : "warn"
    },
    {
      label: "Dipole vector",
      value: hasDipoleVector ? `${showDipoleVector ? "shown" : "hidden"} / ${formatNullableNumber(dipoleMagnitude, 4)} D` : "not parsed",
      detail: hasDipoleVector
        ? `${formatVectorComponents(dipoleVector, 3, "D")}; crossed-tail chemistry dipole glyph, not ESP surface`
        : "no total dipole vector is available for this molecular scene",
      status: hasDipoleVector ? "ok" : "warn"
    },
    {
      label: "Renderer load",
      value: atoms.length >= 500 ? "500 atom cap" : "interactive",
      detail: `${visibleBonds.length}/${bonds.length} bond(s), ${visibleInteractions.length}/${interactions.length} contact(s); depth-sorted SVG scene`,
      status: atoms.length >= 500 ? "warn" : "ok"
    }
  ];
}

export function moleculeRepresentationLabel(mode: MoleculeRepresentationMode) {
  if (mode === "licorice") {
    return "licorice";
  }
  if (mode === "spacefill") {
    return "spacefill";
  }
  if (mode === "schematic") {
    return "2D schematic";
  }
  return "ball and stick";
}

export function moleculeRepresentationScientificUse(mode: MoleculeRepresentationMode) {
  if (mode === "licorice") {
    return "compact bond-topology view for crowded structures; atom radii follow covalent-radius scaling and are deliberately reduced.";
  }
  if (mode === "spacefill") {
    return "steric envelope view from van der Waals radius scaling; bond lines remain thin so interatomic distances and overlays stay inspectable.";
  }
  if (mode === "schematic") {
    return "flat publication-style connectivity view with uniform depth, opaque atoms, and clean dark bonds; useful for planarized figures, endofullerene sketches, and property overlays where charm matters more than depth.";
  }
  return "default covalent-radius-scaled atom identity plus connectivity view; best for charge/spin overlays and measurements.";
}

export function moleculeRepresentationProtocolRows({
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
}): MoleculeViewerGateRow[] {
  const renderBudgetStatus: ProvenanceAuditStatus = atomCount >= 500 ? "warn" : atomCount ? "ok" : "missing";
  return [
    {
      key: "representation-mode",
      label: "Mode",
      value: moleculeRepresentationLabel(representation),
      detail: moleculeRepresentationScientificUse(representation),
      status: atomCount ? "ok" : "missing"
    },
    {
      key: "property-coupling",
      label: "Property coupling",
      value: activePropertyScheme ? `${activePropertyScheme.label} ${activePropertyScheme.kind}` : "element colors",
      detail: activePropertyScheme
        ? "signed diverging scale is tied to atom-indexed parser values and remains separate from ESP/density surfaces"
        : "select a charge or spin scheme before using color as a chemical-property statement",
      status: activePropertyScheme ? "ok" : "warn"
    },
    {
      key: "bond-layer",
      label: "Bond layer",
      value: `${bondCount} bond(s)`,
      detail: showBondOrders
        ? "bond geometry encodes single/double/triple/aromatic classes when available; inferred sticks remain display-only"
        : "bond order weighting is hidden; representation should be reported as an unweighted display",
      status: bondCount ? "ok" : "warn"
    },
    {
      key: "label-policy",
      label: "Label policy",
      value: showLabels ? "labels on" : "labels off",
      detail: showLabels ? "atom labels and selected property labels can be audited in exports" : "label-free figures need a companion atom-index map",
      status: showLabels ? "ok" : "warn"
    },
    {
      key: "performance-budget",
      label: "Render budget",
      value: atomCount >= 500 ? "large scene" : "interactive scene",
      detail: `${atomCount} atom(s), ${bondCount} bond(s), ${contactCount} contact(s); SVG keeps property overlays fast for small ORCA jobs`,
      status: renderBudgetStatus
    }
  ];
}
