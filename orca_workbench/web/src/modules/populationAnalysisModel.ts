import type { PropertiesResponse } from "../api";
import type {
  BondOrderSource,
  ChargeSpinAtomValue,
  ChargeSpinKind,
  ChargeSpinScheme,
  GeometryAtom,
  GeometryBond,
  ProvenanceAuditStatus
} from "../workbenchDomain";
import { getPopulationColumns, isPopulationTable } from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
import { buildChargeSpinSchemes } from "./ChargeSpinWorkspace";
import {
  buildCovalentComponentBonds,
  distanceBetweenAtoms,
  molecularComponents
} from "./moleculeConnectivity";
import { normalizeElementSymbol } from "./moleculeElementPalettes";
import { summarizeComposition } from "./moleculeReadouts";
import { buildPopulationPoints, populationKindLabel, populationSchemeLabel, populationValueSign } from "./PopulationShared";
import {
  compactTableTitle,
  firstNumber,
  formatNullableNumber,
  medianNumber,
  safeFileName,
  toNumber
} from "./workbenchShared";
import { pearsonCorrelation, rankValues } from "./workbenchStats";

export type PopulationFamilyKey = "ao" | "stockholder" | "esp" | "natural" | "spin" | "generic";

export type PopulationSchemeContext = {
  scheme: ChargeSpinScheme;
  familyKey: PopulationFamilyKey;
  familyLabel: string;
  boundary: string;
  handoff: "NBO" | "Spin" | "Bond Analysis" | "Population";
  scope: string;
  caveat: string;
};

export type PopulationPairMetric = {
  key: string;
  leftScheme: string;
  rightScheme: string;
  sharedAtoms: number;
  pearson: number | null;
  spearman: number | null;
  meanAbsDelta: number | null;
  rmsDelta: number | null;
  maxAbsDelta: number | null;
  maxDeltaAtom: string;
  signFlipCount: number;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type PopulationConsensusRow = {
  key: string;
  atomRow: number;
  label: string;
  symbol: string;
  schemeCount: number;
  mean: number;
  median: number | null;
  spread: number;
  standardDeviation: number;
  mad: number | null;
  signClass: "consistent" | "sign-flip" | "near-zero";
  values: ChargeSpinAtomValue[];
};

export type PopulationGroupRow = {
  key: string;
  groupKind: "element" | "component";
  label: string;
  atomCount: number;
  mappedCount: number;
  sum: number;
  absSum: number;
  share: number;
  positiveCount: number;
  negativeCount: number;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type PopulationRelationshipRow = {
  key: string;
  atomRow: number;
  label: string;
  symbol: string;
  value: number;
  coordinationNumber: number;
  parserBondCount: number;
  meanBondOrder: number | null;
  maxBondOrder: number | null;
  strongestBondPartner: string;
  largestBondChargeDelta: number | null;
  referenceDistanceAng: number | null;
  detail: string;
};

export type PopulationDescriptorRow = {
  key: string;
  tableId: string;
  tableTitle: string;
  kind: string;
  label: string;
  value: number;
  source: string;
};

export type PopulationExplorerManifest = {
  schema: "orca-population-analysis-workbench.v1";
  activeScheme: {
    id: string;
    label: string;
    kind: ChargeSpinKind;
    family: string;
    provenance: string;
    rowCount: number;
    net: number;
    min: number;
    max: number;
  } | null;
  schemeUniverse: {
    chargeSchemes: string[];
    spinSchemes: string[];
    naturalPopulationSchemes: string[];
    spinPopulationSchemes: string[];
  };
  calculations: {
    pairwiseMetricCount: number;
    consensusAtomCount: number;
    groupCount: number;
    relationshipRowCount: number;
    descriptorRowCount: number;
    bondContextSourceCount: number;
  };
  analysisModes: string[];
  caveats: string[];
  exports: string[];
};

export function buildPopulationSchemeContexts(
  properties: PropertiesResponse | null,
  tables: TableDataset[],
  atoms: GeometryAtom[]
): PopulationSchemeContext[] {
  return buildChargeSpinSchemes(properties, tables, atoms).map((scheme) => ({
    scheme,
    ...populationSchemeContextMetadata(scheme)
  }));
}

export function buildPopulationPairMetrics(schemes: ChargeSpinScheme[]): PopulationPairMetric[] {
  const rows: PopulationPairMetric[] = [];
  for (let leftIndex = 0; leftIndex < schemes.length; leftIndex += 1) {
    for (let rightIndex = leftIndex + 1; rightIndex < schemes.length; rightIndex += 1) {
      const left = schemes[leftIndex];
      const right = schemes[rightIndex];
      const leftByAtom = new Map(left.rows.map((row) => [row.atomRow, row]));
      const pairs = right.rows
        .map((rightRow) => {
          const leftRow = leftByAtom.get(rightRow.atomRow);
          return leftRow ? { atomRow: rightRow.atomRow, label: rightRow.label, left: leftRow.value, right: rightRow.value } : null;
        })
        .filter((pair): pair is { atomRow: number; label: string; left: number; right: number } => pair !== null)
        .sort((leftPair, rightPair) => leftPair.atomRow - rightPair.atomRow);
      if (pairs.length < 2) {
        continue;
      }
      const leftValues = pairs.map((pair) => pair.left);
      const rightValues = pairs.map((pair) => pair.right);
      const deltas = pairs.map((pair) => pair.left - pair.right);
      const meanAbsDelta = deltas.reduce((sum, delta) => sum + Math.abs(delta), 0) / deltas.length;
      const rmsDelta = Math.sqrt(deltas.reduce((sum, delta) => sum + delta * delta, 0) / deltas.length);
      const maxDeltaPair = pairs
        .map((pair, index) => ({ pair, delta: Math.abs(deltas[index]) }))
        .sort((a, b) => b.delta - a.delta)[0];
      const signFlipCount = pairs.filter((pair) => {
        const leftSign = populationValueSign(pair.left);
        const rightSign = populationValueSign(pair.right);
        return leftSign !== 0 && rightSign !== 0 && leftSign !== rightSign;
      }).length;
      const pearson = pearsonCorrelation(leftValues, rightValues);
      const spearman = pearsonCorrelation(rankValues(leftValues), rankValues(rightValues));
      rows.push({
        key: `${left.id}__${right.id}`,
        leftScheme: left.label,
        rightScheme: right.label,
        sharedAtoms: pairs.length,
        pearson,
        spearman,
        meanAbsDelta,
        rmsDelta,
        maxAbsDelta: maxDeltaPair?.delta ?? null,
        maxDeltaAtom: maxDeltaPair?.pair.label ?? "N/A",
        signFlipCount,
        detail: `${pairs.length} shared atom(s); worst ${maxDeltaPair?.pair.label ?? "N/A"}; signs flip on ${signFlipCount} atom(s).`,
        status: signFlipCount || (pearson !== null && pearson < 0.75) || rmsDelta > 0.25 ? "warn" : "ok"
      });
    }
  }
  return rows.sort((left, right) =>
    Number(right.status === "warn") - Number(left.status === "warn") ||
    (right.rmsDelta ?? 0) - (left.rmsDelta ?? 0) ||
    right.signFlipCount - left.signFlipCount
  );
}

export function buildPopulationConsensusRows(schemes: ChargeSpinScheme[]): PopulationConsensusRow[] {
  const valuesByAtom = new Map<number, ChargeSpinAtomValue[]>();
  for (const scheme of schemes) {
    const seen = new Set<number>();
    for (const row of scheme.rows) {
      if (seen.has(row.atomRow)) {
        continue;
      }
      seen.add(row.atomRow);
      const rows = valuesByAtom.get(row.atomRow) ?? [];
      rows.push(row);
      valuesByAtom.set(row.atomRow, rows);
    }
  }
  return Array.from(valuesByAtom.entries())
    .map(([atomRow, values]) => {
      if (values.length < 2) {
        return null;
      }
      const numeric = values.map((row) => row.value);
      const mean = numeric.reduce((sum, value) => sum + value, 0) / numeric.length;
      const spread = Math.max(...numeric) - Math.min(...numeric);
      const sd = Math.sqrt(numeric.reduce((sum, value) => sum + (value - mean) ** 2, 0) / numeric.length);
      const median = medianNumber(numeric);
      const mad = median === null ? null : medianNumber(numeric.map((value) => Math.abs(value - median)));
      const signs = new Set(numeric.map(populationValueSign).filter((sign) => sign !== 0));
      const hasNearZero = numeric.some((value) => Math.abs(value) < 1e-5);
      return {
        key: `atom-${atomRow}`,
        atomRow,
        label: values[0].label,
        symbol: values[0].symbol,
        schemeCount: values.length,
        mean,
        median,
        spread,
        standardDeviation: sd,
        mad,
        signClass: signs.size > 1 ? "sign-flip" as const : hasNearZero || signs.size === 0 ? "near-zero" as const : "consistent" as const,
        values
      };
    })
    .filter((row): row is PopulationConsensusRow => row !== null)
    .sort((left, right) =>
      Number(right.signClass === "sign-flip") - Number(left.signClass === "sign-flip") ||
      right.spread - left.spread ||
      right.standardDeviation - left.standardDeviation
    );
}

export function buildPopulationGroupRows(activeScheme: ChargeSpinScheme | null, atoms: GeometryAtom[], bonds: GeometryBond[]): PopulationGroupRow[] {
  if (!activeScheme) {
    return [];
  }
  const atomByRow = new Map(atoms.map((atom) => [atom.row, atom]));
  const totalAbs = Math.max(activeScheme.rows.reduce((sum, row) => sum + Math.abs(row.value), 0), 1e-8);
  const groups = new Map<string, { label: string; groupKind: "element" | "component"; atomCount: number; values: ChargeSpinAtomValue[]; detailPrefix: string }>();

  for (const row of activeScheme.rows) {
    const atom = atomByRow.get(row.atomRow);
    const symbol = normalizeElementSymbol(atom?.symbol ?? row.symbol) || row.symbol || "Atom";
    const key = `element-${symbol}`;
    const existing = groups.get(key) ?? {
      label: symbol,
      groupKind: "element" as const,
      atomCount: atoms.length ? atoms.filter((candidate) => normalizeElementSymbol(candidate.symbol) === symbol).length : 0,
      values: [],
      detailPrefix: "element-summed active population rows"
    };
    existing.values.push(row);
    existing.atomCount = Math.max(existing.atomCount, new Set(existing.values.map((value) => value.atomRow)).size);
    groups.set(key, existing);
  }

  if (atoms.length) {
    const covalentBonds = buildCovalentComponentBonds(atoms, bonds);
    const components = molecularComponents(atoms, covalentBonds);
    const componentAtoms = new Map<number, GeometryAtom[]>();
    for (const atom of atoms) {
      const component = components.get(atom.row) ?? atom.row;
      const rows = componentAtoms.get(component) ?? [];
      rows.push(atom);
      componentAtoms.set(component, rows);
    }
    Array.from(componentAtoms.entries())
      .sort((left, right) => left[1][0].row - right[1][0].row)
      .forEach(([component, componentRows], index) => {
        const atomRows = new Set(componentRows.map((atom) => atom.row));
        const values = activeScheme.rows.filter((row) => atomRows.has(row.atomRow));
        if (!values.length) {
          return;
        }
        groups.set(`component-${component}`, {
          label: `Component ${index + 1}`,
          groupKind: "component",
          atomCount: componentRows.length,
          values,
          detailPrefix: `${summarizeComposition(componentRows) || "geometry component"}; connectivity-derived context, not an explicit ORCA fragment unless fragment rows are parsed`
        });
      });
  }

  return Array.from(groups.entries())
    .map(([key, group]) => populationGroupRowFromValues(key, group, totalAbs))
    .sort((left, right) =>
      left.groupKind.localeCompare(right.groupKind) ||
      right.absSum - left.absSum ||
      left.label.localeCompare(right.label, undefined, { numeric: true })
    );
}

export function buildPopulationRelationshipRows(
  activeScheme: ChargeSpinScheme | null,
  atoms: GeometryAtom[],
  bonds: GeometryBond[]
): PopulationRelationshipRow[] {
  if (!activeScheme) {
    return [];
  }
  const atomByRow = new Map(atoms.map((atom) => [atom.row, atom]));
  const valuesByAtom = new Map(activeScheme.rows.map((row) => [row.atomRow, row]));
  const referenceAtomRow = activeScheme.rows.slice().sort((left, right) => Math.abs(right.value) - Math.abs(left.value))[0]?.atomRow ?? null;
  const referenceAtom = referenceAtomRow !== null ? atomByRow.get(referenceAtomRow) ?? null : null;
  return activeScheme.rows
    .map((row) => {
      const atom = atomByRow.get(row.atomRow);
      const atomBonds = bonds.filter((bond) => bond.from.row === row.atomRow || bond.to.row === row.atomRow);
      const parserBonds = atomBonds.filter((bond) => bond.bondOrder !== null);
      const bondOrders = parserBonds.map((bond) => Math.abs(bond.bondOrder ?? 0));
      const strongestBond = parserBonds.slice().sort((left, right) => Math.abs(right.bondOrder ?? 0) - Math.abs(left.bondOrder ?? 0))[0] ?? null;
      const partner = strongestBond
        ? strongestBond.from.row === row.atomRow ? strongestBond.to : strongestBond.from
        : null;
      const partnerValue = partner ? valuesByAtom.get(partner.row)?.value ?? null : null;
      return {
        key: `${activeScheme.id}-${row.atomRow}`,
        atomRow: row.atomRow,
        label: row.label,
        symbol: row.symbol,
        value: row.value,
        coordinationNumber: atomBonds.length,
        parserBondCount: parserBonds.length,
        meanBondOrder: bondOrders.length ? bondOrders.reduce((sum, value) => sum + value, 0) / bondOrders.length : null,
        maxBondOrder: bondOrders.length ? Math.max(...bondOrders) : null,
        strongestBondPartner: partner ? partner.label : "N/A",
        largestBondChargeDelta: partnerValue === null ? null : row.value - partnerValue,
        referenceDistanceAng: atom && referenceAtom ? distanceBetweenAtoms(atom, referenceAtom) : null,
        detail: strongestBond
          ? `strongest context bond ${partner?.label ?? "N/A"} with BO ${formatNullableNumber(strongestBond.bondOrder, 3)}`
          : "no parser bond-order context for this atom"
      };
    })
    .sort((left, right) => Math.abs(right.value) - Math.abs(left.value));
}

export function buildPopulationDescriptorRows(tables: TableDataset[]): PopulationDescriptorRow[] {
  const rows: PopulationDescriptorRow[] = [];
  for (const table of tables.filter(isPopulationTable)) {
    const columns = getPopulationColumns(table);
    if (!columns) {
      continue;
    }
    const kind = populationKindLabel(table, columns.value);
    const context = `${table.title} ${table.path} ${table.propertyKey} ${table.columns.join(" ")}`.toLowerCase();
    if (!/reduced|orbital|frontier|homo|lumo|shell|population|s_|p_|d_|f_|g_/.test(context)) {
      continue;
    }
    if (kind === "Atomic charge" || kind === "Spin population") {
      if (!/reduced|orbital|frontier|homo|lumo|shell/.test(context)) {
        continue;
      }
    }
    const points = buildPopulationPoints(table).points.slice(0, 80);
    for (const point of points) {
      rows.push({
        key: `${table.id}-${point.row}-${rows.length}`,
        tableId: table.id,
        tableTitle: compactTableTitle(table.title),
        kind,
        label: point.label,
        value: point.value,
        source: `${populationSchemeLabel(table)}: ${columns.value}`
      });
    }
  }
  return rows.slice(0, 160);
}

export function buildPopulationExplorerManifest({
  activeContext,
  contexts,
  pairMetrics,
  consensusRows,
  groupRows,
  relationshipRows,
  descriptorRows,
  bondSources
}: {
  activeContext: PopulationSchemeContext | null;
  contexts: PopulationSchemeContext[];
  pairMetrics: PopulationPairMetric[];
  consensusRows: PopulationConsensusRow[];
  groupRows: PopulationGroupRow[];
  relationshipRows: PopulationRelationshipRow[];
  descriptorRows: PopulationDescriptorRow[];
  bondSources: BondOrderSource[];
}): PopulationExplorerManifest {
  return {
    schema: "orca-population-analysis-workbench.v1",
    activeScheme: activeContext ? {
      id: activeContext.scheme.id,
      label: activeContext.scheme.label,
      kind: activeContext.scheme.kind,
      family: activeContext.familyLabel,
      provenance: activeContext.scheme.provenance,
      rowCount: activeContext.scheme.rows.length,
      net: activeContext.scheme.net,
      min: activeContext.scheme.min,
      max: activeContext.scheme.max
    } : null,
    schemeUniverse: {
      chargeSchemes: contexts.filter((context) => context.scheme.kind === "charge").map((context) => context.scheme.label),
      spinSchemes: contexts.filter((context) => context.scheme.kind === "spin").map((context) => context.scheme.label),
      naturalPopulationSchemes: contexts.filter((context) => context.familyKey === "natural").map((context) => context.scheme.label),
      spinPopulationSchemes: contexts.filter((context) => context.familyKey === "spin").map((context) => context.scheme.label)
    },
    calculations: {
      pairwiseMetricCount: pairMetrics.length,
      consensusAtomCount: consensusRows.length,
      groupCount: groupRows.length,
      relationshipRowCount: relationshipRows.length,
      descriptorRowCount: descriptorRows.length,
      bondContextSourceCount: bondSources.length
    },
    analysisModes: [
      "primary atom value map",
      "primary-minus-reference deviation map",
      "cross-scheme spread and uncertainty",
      "within-element z-score",
      "sign-stability screening",
      "group sums and bond-context relationships"
    ],
    caveats: [
      "Partial charges, spin populations, and population indices are model-dependent descriptors, not observables.",
      "Atom-colored overlays are atom-indexed population maps, not ESP, electron-density, or spin-density surfaces.",
      "Group sums are geometry-derived unless explicit parser fragment rows are present."
    ],
    exports: [
      "orca-population-filtered-atom-comparison.csv",
      "orca-population-active-atoms.csv",
      "orca-population-pairwise-metrics.csv",
      "orca-population-consensus.csv",
      "orca-population-groups.csv",
      "orca-population-relationships.csv",
      "orca-population-analysis-workbench.json"
    ]
  };
}

export function populationAtomExportRows(activeContext: PopulationSchemeContext | null) {
  if (!activeContext) {
    return [];
  }
  return activeContext.scheme.rows.map((row) => ({
    scheme: activeContext.scheme.label,
    kind: activeContext.scheme.kind,
    family: activeContext.familyLabel,
    atom_row: row.atomRow,
    atom_index_raw: row.atomIndex,
    atom: row.label,
    symbol: row.symbol,
    value: row.value,
    provenance: row.provenance,
    handoff: activeContext.handoff,
    boundary: activeContext.boundary
  }));
}

export function populationPairMetricExportRows(rows: PopulationPairMetric[]) {
  return rows.map((row) => ({
    left_scheme: row.leftScheme,
    right_scheme: row.rightScheme,
    shared_atoms: row.sharedAtoms,
    pearson: row.pearson,
    spearman: row.spearman,
    mean_abs_delta: row.meanAbsDelta,
    rms_delta: row.rmsDelta,
    max_abs_delta: row.maxAbsDelta,
    max_delta_atom: row.maxDeltaAtom,
    sign_flip_count: row.signFlipCount,
    status: row.status,
    detail: row.detail
  }));
}

export function populationConsensusExportRows(rows: PopulationConsensusRow[]) {
  return rows.map((row) => ({
    atom_row: row.atomRow,
    atom: row.label,
    symbol: row.symbol,
    scheme_count: row.schemeCount,
    mean: row.mean,
    median: row.median,
    spread: row.spread,
    standard_deviation: row.standardDeviation,
    mad: row.mad,
    sign_class: row.signClass,
    values: row.values.map((value) => `${value.schemeLabel}:${value.value}`).join("; ")
  }));
}

export function populationGroupExportRows(activeContext: PopulationSchemeContext | null, rows: PopulationGroupRow[]) {
  return rows.map((row) => ({
    scheme: activeContext?.scheme.label ?? "",
    kind: activeContext?.scheme.kind ?? "",
    group_kind: row.groupKind,
    group: row.label,
    atom_count: row.atomCount,
    mapped_count: row.mappedCount,
    sum: row.sum,
    absolute_sum: row.absSum,
    absolute_share: row.share,
    positive_rows: row.positiveCount,
    negative_rows: row.negativeCount,
    status: row.status,
    detail: row.detail
  }));
}

export function populationRelationshipExportRows(activeContext: PopulationSchemeContext | null, rows: PopulationRelationshipRow[]) {
  return rows.map((row) => ({
    scheme: activeContext?.scheme.label ?? "",
    kind: activeContext?.scheme.kind ?? "",
    atom_row: row.atomRow,
    atom: row.label,
    symbol: row.symbol,
    value: row.value,
    coordination_number: row.coordinationNumber,
    parser_bond_count: row.parserBondCount,
    mean_bond_order: row.meanBondOrder,
    max_bond_order: row.maxBondOrder,
    strongest_bond_partner: row.strongestBondPartner,
    largest_bond_population_delta: row.largestBondChargeDelta,
    reference_distance_A: row.referenceDistanceAng,
    detail: row.detail
  }));
}

export function populationDescriptorExportRows(rows: PopulationDescriptorRow[]) {
  return rows.map((row) => ({
    table: row.tableTitle,
    kind: row.kind,
    label: row.label,
    value: row.value,
    source: row.source
  }));
}

export function populationSchemeSortLabel(context: PopulationSchemeContext) {
  return `${context.familyLabel}: ${context.scheme.label} ${context.scheme.kind}`;
}

export function populationBalanceLabel(activeContext: PopulationSchemeContext | null, expectedCharge: number | null, expectedSpin: number | null) {
  if (!activeContext) {
    return "No active population scheme";
  }
  if (activeContext.scheme.kind === "charge") {
    return expectedCharge === null
      ? `net ${formatNullableNumber(activeContext.scheme.net, 4)} e`
      : `net ${formatNullableNumber(activeContext.scheme.net, 4)} e vs molecular charge ${formatNullableNumber(expectedCharge, 0)}`;
  }
  return expectedSpin === null
    ? `sum ${formatNullableNumber(activeContext.scheme.net, 4)}`
    : `sum ${formatNullableNumber(activeContext.scheme.net, 4)} vs expected 2S ${formatNullableNumber(expectedSpin, 3)}`;
}

export function populationDescriptorFileStem(activeContext: PopulationSchemeContext | null) {
  return activeContext
    ? `orca-${safeFileName(`${activeContext.scheme.label}-${activeContext.scheme.kind}`)}`
    : "orca-population";
}

function populationSchemeContextMetadata(scheme: ChargeSpinScheme): Omit<PopulationSchemeContext, "scheme"> {
  const label = `${scheme.label} ${scheme.provenance}`.toLowerCase();
  if (scheme.kind === "spin" || /spin/.test(label)) {
    return {
      familyKey: "spin",
      familyLabel: "spin population descriptor",
      boundary: "Use here for atom-indexed spin-population comparison only.",
      handoff: "Spin",
      scope: "local alpha-beta population descriptor",
      caveat: "Spin populations partition the total spin density and are not independent local spin quantum numbers."
    };
  }
  if (/npa|natural/.test(label)) {
    return {
      familyKey: "natural",
      familyLabel: "natural population summary",
      boundary: "NPA is comparable here; full NBO interpretation stays in the NBO plugin.",
      handoff: "NBO",
      scope: "natural atomic population summary",
      caveat: "Natural charges are population descriptors, not formal charges or oxidation states."
    };
  }
  if (/chelpg|resp|mk|esp/.test(label)) {
    return {
      familyKey: "esp",
      familyLabel: "ESP-fit charge",
      boundary: "Use here for atom charge comparison; electrostatic potential surfaces need density/grid provenance.",
      handoff: "Population",
      scope: "electrostatic-potential fitted atom charges",
      caveat: "ESP-fit charges can depend on grid, radii, orientation, symmetry, and buried atoms."
    };
  }
  if (/hirshfeld|mbis|stockholder/.test(label)) {
    return {
      familyKey: "stockholder",
      familyLabel: "density/stockholder partition",
      boundary: "Use here for density-partition charge comparison.",
      handoff: "Population",
      scope: "stockholder-style density partition",
      caveat: "Stockholder charges answer a density-partition question distinct from ESP fits or AO populations."
    };
  }
  if (/mulliken|loewdin|lowdin|ao|orbital/.test(label)) {
    return {
      familyKey: "ao",
      familyLabel: "AO population partition",
      boundary: "Use here for same-basis screening and cross-scheme comparison.",
      handoff: "Population",
      scope: "basis-sensitive AO population partition",
      caveat: "AO population charges are basis and overlap sensitive; compare schemes before chemical claims."
    };
  }
  return {
    familyKey: "generic",
    familyLabel: "population descriptor",
    boundary: "Use here as a parser-provenance descriptor.",
    handoff: "Population",
    scope: "parser-provided atom population value",
    caveat: "Keep the scheme and parser path with any reported value."
  };
}

function populationGroupRowFromValues(
  key: string,
  group: { label: string; groupKind: "element" | "component"; atomCount: number; values: ChargeSpinAtomValue[]; detailPrefix: string },
  totalAbs: number
): PopulationGroupRow {
  const sum = group.values.reduce((current, row) => current + row.value, 0);
  const absSum = group.values.reduce((current, row) => current + Math.abs(row.value), 0);
  const positiveCount = group.values.filter((row) => row.value > 1e-8).length;
  const negativeCount = group.values.filter((row) => row.value < -1e-8).length;
  const mappedCount = new Set(group.values.map((row) => row.atomRow)).size;
  const strongest = group.values.slice().sort((left, right) => Math.abs(right.value) - Math.abs(left.value))[0] ?? null;
  return {
    key,
    groupKind: group.groupKind,
    label: group.label,
    atomCount: group.atomCount || mappedCount,
    mappedCount,
    sum,
    absSum,
    share: absSum / totalAbs,
    positiveCount,
    negativeCount,
    detail: `${group.detailPrefix}; strongest ${strongest?.label ?? "N/A"} ${formatNullableNumber(strongest?.value, 4)}`,
    status: group.atomCount && mappedCount < group.atomCount ? "warn" : "ok"
  };
}

export function populationMultiplicitySpinTarget(multiplicity: number | null) {
  return multiplicity === null ? null : Math.max(0, multiplicity - 1);
}

export function populationTableValueSummary(table: TableDataset) {
  const columns = getPopulationColumns(table);
  if (!columns) {
    return "";
  }
  const values = table.rows.map((row) => toNumber(row[columns.value])).filter((value): value is number => value !== null);
  if (!values.length) {
    return "";
  }
  const strongest = table.rows
    .map((row, index) => ({ row, index, value: toNumber(row[columns.value]) }))
    .filter((row): row is { row: Record<string, unknown>; index: number; value: number } => row.value !== null)
    .sort((left, right) => Math.abs(right.value) - Math.abs(left.value))[0];
  const label = strongest ? String(firstNumber(strongest.row.atom_index, strongest.row.index, strongest.row.n) ?? strongest.index + 1) : "N/A";
  return `${values.length} value(s); range ${formatNullableNumber(Math.min(...values), 4)} to ${formatNullableNumber(Math.max(...values), 4)}; strongest row ${label}.`;
}
