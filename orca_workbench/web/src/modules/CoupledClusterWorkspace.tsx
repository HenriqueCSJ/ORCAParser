import { useEffect, useMemo, useState } from "react";
import type { PropertiesResponse } from "../api";
import type { TableDataset } from "../workbenchModules/types";
import { DomainWorkspace } from "./DataWorkspaces";
import { PlotExportMenu } from "./PlotExportMenu";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { getCoupledObject, getEomSteomObject, keyMatchesView } from "../workbenchModules/moduleSelectors";
import { findAssignedNtoState, stateBrightnessLabel } from "./excitedStateShared";
import {
  downloadFile,
  firstNumber,
  formatNumber,
  formatNullableNumber,
  formatScientificNumber,
  getArray,
  getRecord,
  isPlainObject,
  shortValue,
  toNumber
} from "./workbenchShared";
import {
  BRIGHT_OSCILLATOR_CUTOFF,
  EV_NM_PRODUCT,
  getBasisSetObject,
  getContextObject,
  getJobSnapshotObject,
  getMetadataObject
} from "../workbenchDomain";
import type {
  CoupledGateRow,
  CoupledGateTone,
  CoupledInterpretationGate,
  CoupledIterationPoint,
  CoupledProtocolRow,
  CoupledReportProtocolManifest,
  EomSteomRootPoint
} from "../workbenchDomain";
export function CoupledClusterWorkspace({
  properties,
  visibleKeys,
  tables
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
}) {
  const [eomBlockIndex, setEomBlockIndex] = useState(-1);
  const coupled = getCoupledObject(properties);
  const eomSteom = getEomSteomObject(properties);
  const metadata = getMetadataObject(properties);
  const context = getContextObject(properties);
  const basis = getBasisSetObject(properties);
  const snapshot = getJobSnapshotObject(properties);
  const ccTables = tables.filter((table) => keyMatchesView(table.propertyKey, "coupled"));
  if (!coupled && !eomSteom) {
    return (
      <DomainEmpty
        title="No coupled-cluster payload was detected"
        body="The Workbench could not find CC iterations, energies, diagnostics, amplitudes, EOM/STEOM roots, F12, triples, or natural occupations."
        fallback={properties ? <DomainWorkspace view="coupled" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }
  const summary = getRecord(coupled?.summary);
  const wavefunction = getRecord(coupled?.wavefunction);
  const iterations = getArray(getRecord(coupled?.iterations).rows).filter(isPlainObject);
  const triples = getRecord(coupled?.triples_correction);
  const f12 = getRecord(coupled?.f12_correction);
  const amplitudes = getArray(coupled?.largest_amplitudes).filter(isPlainObject);
  const eomSummary = getRecord(eomSteom?.summary);
  const steomBlock = getRecord(eomSteom?.steom);
  const eomBlocks = [
    ...(getArray(steomBlock.roots).length ? [steomBlock] : []),
    ...getArray(eomSteom?.eom_blocks).filter(isPlainObject).filter((block) => getArray(block.roots).length)
  ];
  const eomDisplayBlock = eomBlocks[eomBlockIndex] ?? (eomSteom ? chooseEomSteomDisplayBlock(eomSteom) : null);
  const eomRoots = eomSteom ? buildEomSteomRootPoints(eomSteom, eomDisplayBlock) : [];
  const interpretationGate = buildCoupledInterpretationGate(coupled, eomSteom, iterations, amplitudes, eomRoots, ccTables);
  const protocolRows = buildCoupledProtocolRows(coupled, eomSteom, metadata, context, basis, snapshot, iterations, amplitudes, eomRoots, ccTables, interpretationGate);
  const protocolManifest = buildCoupledReportProtocolManifest(coupled, eomSteom, metadata, context, basis, snapshot, iterations, amplitudes, eomRoots, ccTables, interpretationGate, protocolRows);
  return (
    <div className="domain-visual-workspace coupled-workspace">
      <section className="cc-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Coupled cluster</p>
            <h3>Ground-state CC diagnostics and EOM/STEOM excited roots</h3>
          </div>
          <span className={summary.cc_converged === true ? "density-badge good" : "density-badge"}>
            {summary.cc_converged === true ? "CC converged" : eomSteom ? "EOM/STEOM parsed" : "CC parsed"}
          </span>
        </div>
        <div className="density-metric-grid">
          <article className="metric-card">
            <span>Treatment</span>
            <strong>{shortValue(summary.correlation_treatment ?? wavefunction.correlation_treatment ?? "EOM/STEOM")}</strong>
            <small>{shortValue(wavefunction.reference_wavefunction)}</small>
          </article>
          <article className="metric-card">
            <span>Final energy</span>
            <strong>{formatNumber(summary.total_energy_after_f12_Eh ?? summary.total_energy_Eh, 8, " Eh")}</strong>
            <small>{summary.has_f12_correction ? "F12-corrected" : "reported total"}</small>
          </article>
          <article className="metric-card">
            <span>T1 diagnostic</span>
            <strong>{formatNullableNumber(summary.t1_diagnostic, 6)}</strong>
            <small>singles norm {formatNullableNumber(summary.singles_norm, 6)}</small>
          </article>
          <article className="metric-card">
            <span>Iterations</span>
            <strong>{shortValue(summary.cc_iterations ?? iterations.length)}</strong>
            <small>{summary.cc_converged === true ? "converged" : "status unknown"}</small>
          </article>
          <article className="metric-card">
            <span>Triples / F12</span>
            <strong>{formatNullableNumber(firstNumber(summary.triples_correction_Eh, triples.triples_correction_Eh), 8)}</strong>
            <small>F12 sum {formatNullableNumber(f12.sum_correction_Eh, 8)} Eh</small>
          </article>
          <article className="metric-card">
            <span>EOM/STEOM roots</span>
            <strong>{shortValue(eomSummary.steom_root_count ?? eomSummary.eom_root_count)}</strong>
            <small>{eomSummary.lowest_steom_root_eV !== undefined ? `STEOM min ${formatNumber(eomSummary.lowest_steom_root_eV, 3, " eV")}` : eomSummary.lowest_eom_root_eV !== undefined ? `EOM min ${formatNumber(eomSummary.lowest_eom_root_eV, 3, " eV")}` : "no root ladder"}</small>
          </article>
        </div>
      </section>
      {eomBlocks.length > 1 && <div className="scientific-toolbar">
        <label>Excited-state block<select aria-label="EOM STEOM block" value={eomBlocks.indexOf(eomDisplayBlock as Record<string, unknown>)} onChange={(event) => setEomBlockIndex(Number(event.target.value))}>
          {eomBlocks.map((block, index) => <option key={index} value={index}>{index + 1} · {String(block.eom_type ?? block.title ?? "EOM/STEOM")} · {String(getRecord(block.settings).eigenvectors ?? "")} · {getArray(block.roots).length} roots</option>)}
        </select></label>
      </div>}
      {eomSteom && <EomSteomPanel eomSteom={eomSteom} rootBlock={eomDisplayBlock} roots={eomRoots} />}
      <CoupledIterationChart iterations={iterations} />
      <CoupledDiagnosticsPanel summary={summary} iterations={iterations} amplitudes={amplitudes} />
      <CoupledAmplitudePanel amplitudes={amplitudes} />
      {ccTables[0] && <TablePreview table={ccTables[0]} maxRows={12} />}
      <ModuleAuditDrawer
        title="Coupled-cluster method notes and exports"
        summary="Interpretation gate, report protocol, and correlated-method caveats."
      >
        <CoupledInterpretationGatePanel gate={interpretationGate} />
        <CoupledReportProtocolPanel rows={protocolRows} manifest={protocolManifest} />
      </ModuleAuditDrawer>
    </div>
  );
}

function CoupledInterpretationGatePanel({ gate }: { gate: CoupledInterpretationGate }) {
  return (
    <section className={`cc-gate-panel ${gate.tone}`}>
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Coupled-cluster interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Reference quality, amplitude convergence, triples/F12/DLPNO choices, and EOM/STEOM root evidence stay together.</span>
      </div>
      <div className="cc-gate-summary-grid">
        <article className={`cc-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="cc-gate-card">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="cc-gate-card warn">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="cc-gate-evidence-grid" aria-label="Coupled-cluster evidence">
        {gate.evidence.map((row) => (
          <div className={`cc-gate-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
      <div className="cc-gate-report-grid" aria-label="Coupled-cluster reporting checklist">
        {gate.reportRows.map((row) => (
          <div className={`cc-gate-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function CoupledReportProtocolPanel({
  rows,
  manifest
}: {
  rows: CoupledProtocolRow[];
  manifest: CoupledReportProtocolManifest;
}) {
  const manifestText = useMemo(() => JSON.stringify(manifest, null, 2), [manifest]);
  const status = rows.some((row) => row.status === "warn")
    ? "warn"
    : rows.some((row) => row.status === "muted")
      ? "muted"
      : "good";
  return (
    <section className={`cc-protocol-panel ${status}`} aria-label="Coupled-cluster report protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Coupled-cluster report protocol</p>
          <h3>{manifest.scientificScope.method} | reference-conditioned evidence</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-coupled-cluster-report-protocol.json", "application/json", manifestText)}
        >
          Export CC protocol
        </button>
      </div>
      <span className="quiet-text">
        CC, DLPNO, EOM, and STEOM numbers are report-ready only when the reference determinant, basis/core policy,
        convergence, diagnostics, correction stack, root solver, and transition evidence remain attached.
      </span>
      <div className="cc-protocol-grid">
        {rows.map((row) => (
          <article className={`cc-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function buildCoupledProtocolRows(
  coupled: Record<string, unknown> | null,
  eomSteom: Record<string, unknown> | null,
  metadata: Record<string, unknown> | null,
  context: Record<string, unknown> | null,
  basis: Record<string, unknown> | null,
  snapshot: Record<string, unknown> | null,
  iterations: Record<string, unknown>[],
  amplitudes: Record<string, unknown>[],
  roots: EomSteomRootPoint[],
  ccTables: TableDataset[],
  gate: CoupledInterpretationGate
): CoupledProtocolRow[] {
  const summary = getRecord(coupled?.summary);
  const finalEnergy = getRecord(coupled?.final_energy);
  const wavefunction = getRecord(coupled?.wavefunction);
  const inputSettings = getRecord(getRecord(coupled?.input).settings);
  const dlpno = getRecord(coupled?.dlpno_settings);
  const triples = getRecord(coupled?.triples_correction);
  const f12 = getRecord(coupled?.f12_correction);
  const eomSummary = getRecord(eomSteom?.summary);
  const eomInputSettings = getRecord(getRecord(eomSteom?.input).settings);
  const calculationBlocks = getArray(eomSteom?.calculation_blocks).filter(isPlainObject);
  const activeSpace = getRecord(eomSteom?.active_space_selection);
  const spectra = getRecord(eomSteom?.spectra);
  const spectraTables = getArray(spectra.tables).filter(isPlainObject);
  const ntoStates = getArray(eomSteom?.nto_states).filter(isPlainObject);
  const points = buildCoupledIterationPoints(iterations);
  const finalPoint = points[points.length - 1] ?? null;
  const residuals = points.map((point) => point.residual).filter((value): value is number => value !== null);
  const largestAmplitude = amplitudes
    .map((row) => toNumber(row.amplitude))
    .filter((value): value is number => value !== null)
    .sort((left, right) => Math.abs(right) - Math.abs(left))[0] ?? null;
  const method = shortValue(summary.correlation_treatment ?? wavefunction.correlation_treatment ?? eomSummary.method ?? snapshot?.method_header_label ?? metadata?.level_of_theory);
  const reference = shortValue(wavefunction.reference_wavefunction ?? snapshot?.reference_type ?? context?.reference_type ?? metadata?.reference_type);
  const basisName = shortValue(metadata?.basis_set ?? snapshot?.basis_set ?? metadata?.reported_basis_set);
  const nBasis = firstNumber(metadata?.n_basis_functions, basis?.n_basis_functions);
  const basisLooksSmall = /(?:^|[^a-z])(svp|dz|vdz|pvdz|def2-svp|ano-pvdz)(?:$|[^a-z])/i.test(basisName);
  const frozenCore = shortValue(inputSettings.frozencore ?? inputSettings.frozen_core ?? summary.frozen_core ?? "not parsed");
  const t1 = firstNumber(summary.t1_diagnostic, finalEnergy.t1_diagnostic);
  const singlesNorm = firstNumber(summary.singles_norm, finalEnergy.singles_norm);
  const sDiagnostic = firstNumber(summary.s_diagnostic, summary.sdiagnostic, finalEnergy.s_diagnostic);
  const hasTriples = summary.has_perturbative_triples === true || Object.keys(triples).length > 0 || firstNumber(summary.triples_correction_Eh, triples.triples_correction_Eh) !== null;
  const hasF12 = summary.has_f12_correction === true || Object.keys(f12).length > 0;
  const hasDlpno = Object.keys(dlpno).length > 0 || /dlpno/i.test(`${method} ${shortValue(inputSettings.method)} ${shortValue(eomInputSettings.method)} ${shortValue(eomSummary.method)}`);
  const tCutPno = firstNumber(dlpno.tcutpno, inputSettings.tcutpno, eomInputSettings.tcutpno);
  const tCutPnoSingles = firstNumber(dlpno.tcutpnosingles, inputSettings.tcutpnosingles, eomInputSettings.tcutpnosingles);
  const traceRetained = firstNumber(dlpno.av_of_trace_dij_retained, dlpno.av_of_trace_di_retained);
  const rootHistoryFinalResiduals = calculationBlocks
    .flatMap((block) => getArray(block.root_histories).filter(isPlainObject))
    .map((history) => toNumber(getRecord(history.final).residual))
    .filter((value): value is number => value !== null);
  const rootHomingBlocks = calculationBlocks.filter((block) => getRecord(block.settings).root_homing === true).length;
  const convergenceThresholds = calculationBlocks
    .map((block) => toNumber(getRecord(block.settings).convergence_threshold))
    .filter((value): value is number => value !== null);
  const finalRootResidual = rootHistoryFinalResiduals.length ? Math.max(...rootHistoryFinalResiduals) : null;
  const singlesRows = roots.map((root) => root.singlesCharacterPercent).filter((value): value is number => value !== null);
  const activeRows = roots.map((root) => root.activeCharacterPercent).filter((value): value is number => value !== null);
  const rootWarnings = roots.reduce((sum, root) => sum + root.warnings.length, 0);
  const brightRoots = roots.filter((root) => (root.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF).length;
  const hasSteom = /steom/i.test(`${shortValue(eomInputSettings.method)} ${shortValue(eomSummary.method)} ${calculationBlocks.map((block) => `${shortValue(block.eom_type)} ${shortValue(block.calculation_kind)} ${shortValue(block.title)}`).join(" ")}`) || getArray(eomSteom?.steom_blocks).length > 0;
  const activeCharacterThreshold = activeRows.length && hasSteom ? (hasDlpno ? 96 : 98) : null;
  const lowSingles = singlesRows.filter((value) => value < 80).length;
  const lowActive = activeCharacterThreshold !== null ? activeRows.filter((value) => value < activeCharacterThreshold).length : 0;
  const minSingles = singlesRows.length ? Math.min(...singlesRows) : null;
  const minActive = activeRows.length ? Math.min(...activeRows) : null;
  const momentContexts = spectraTables
    .map((table) => shortValue(table.moment_context ?? table.transition_moment_context))
    .filter((value) => value !== "N/A");
  const doLeft = eomInputSettings.doleft === true || inputSettings.doleft === true;
  const doTdm = eomInputSettings.dotdm === true || inputSettings.dotdm === true;
  const hasGroundStateEvidence = Boolean(coupled) && Object.keys(summary).length > 0;
  const hasExcitedEvidence = Boolean(eomSteom) && (roots.length > 0 || spectraTables.length > 0);

  const mk = (
    key: string,
    label: string,
    value: string,
    detail: string,
    status: CoupledGateTone
  ): CoupledProtocolRow => ({ key, label, value, detail, tone: status, status });

  return [
    mk(
      "reference-determinant",
      "Reference determinant",
      reference !== "N/A" ? reference : method,
      `Single-reference CC is conditioned on this zeroth-order determinant; method ${method}.`,
      reference !== "N/A" || method !== "N/A" ? "good" : "warn"
    ),
    mk(
      "basis-core-policy",
      "Basis and core policy",
      basisName,
      `${formatNullableNumber(nBasis, 0)} basis functions; frozen core ${frozenCore}; double-zeta CCSD(T) benchmark language should be avoided.`,
      basisName === "N/A" ? "warn" : basisLooksSmall && hasTriples ? "warn" : "good"
    ),
    mk(
      "cc-convergence",
      "CC convergence",
      summary.cc_converged === true ? "converged" : summary.cc_converged === false ? "not converged" : points.length ? "iterations parsed" : "not parsed",
      `${points.length} iteration row(s); final residual ${formatScientificNumber(finalPoint?.residual)}; max residual ${formatScientificNumber(residuals.length ? Math.max(...residuals) : null)}.`,
      summary.cc_converged === false ? "warn" : points.length || summary.cc_converged === true ? "good" : hasGroundStateEvidence ? "warn" : "muted"
    ),
    mk(
      "single-reference-screen",
      "T1 / S diagnostic screen",
      `T1 ${formatNullableNumber(t1, 5)}; S ${sDiagnostic !== null ? formatNullableNumber(sDiagnostic, 5) : "not parsed"}`,
      `Singles norm ${formatNullableNumber(singlesNorm, 5)}. T1 is a useful screen; S/D diagnostics should be added when printed, not inferred.`,
      t1 === null ? (hasGroundStateEvidence ? "warn" : "muted") : t1 > 0.02 ? "warn" : "good"
    ),
    mk(
      "amplitude-sanity",
      "Amplitude sanity",
      largestAmplitude !== null ? formatNullableNumber(largestAmplitude, 5) : "not parsed",
      `${amplitudes.length} largest-amplitude row(s); large T amplitudes indicate possible non-single-reference character.`,
      largestAmplitude === null ? "muted" : Math.abs(largestAmplitude) > 0.2 ? "warn" : "good"
    ),
    mk(
      "correction-stack",
      "Triples / F12 stack",
      `${hasTriples ? "(T)" : "no triples"}; ${hasF12 ? "F12" : "no F12"}`,
      `Triples ${formatNullableNumber(firstNumber(summary.triples_correction_Eh, triples.triples_correction_Eh), 8)} Eh; scaled triples ${formatNullableNumber(triples.scaled_triples_correction_Eh, 8)} Eh; F12 sum ${formatNullableNumber(f12.sum_correction_Eh, 8)} Eh.`,
      hasTriples || hasF12 ? "good" : hasGroundStateEvidence ? "warn" : "muted"
    ),
    mk(
      "dlpno-pno-policy",
      "DLPNO / PNO policy",
      hasDlpno ? `TCutPNO ${formatScientificNumber(tCutPno)}` : "canonical or not parsed",
      hasDlpno
        ? `TCutPNOSingles ${formatScientificNumber(tCutPnoSingles)}; retained trace ${formatNullableNumber(traceRetained, 2)}%; local thresholds must travel with energies and roots.`
        : "Canonical CC avoids PNO cutoffs; any local approximation needs threshold and auxiliary-basis provenance.",
      hasDlpno ? "good" : "muted"
    ),
    mk(
      "eom-steom-solver",
      "EOM/STEOM solver",
      roots.length ? `${roots.length} root(s)` : hasExcitedEvidence ? "spectra only" : "not active",
      roots.length
        ? `${calculationBlocks.length} block(s); root homing ${rootHomingBlocks}; threshold ${formatScientificNumber(convergenceThresholds[0])}; final residual max ${formatScientificNumber(finalRootResidual)}.`
        : "Excited-state CC claims need root ladders, residuals, solver settings, and root selection context.",
      roots.length ? (rootHomingBlocks ? "good" : "warn") : hasExcitedEvidence ? "warn" : "muted"
    ),
    mk(
      "root-character",
      "Root character / active space",
      roots.length ? `${brightRoots} bright; ${rootWarnings} warning(s)` : "not parsed",
      roots.length
        ? `Min singles ${formatNullableNumber(minSingles, 2)}%; min active ${formatNullableNumber(minActive, 2)}%; STEOM active threshold ${activeCharacterThreshold !== null ? `${activeCharacterThreshold}%` : "N/A"}; low singles ${lowSingles}, low active ${lowActive}.`
        : "Assignments need dominant amplitudes and singles/active character before chemical labels.",
      roots.length ? (rootWarnings || lowSingles || lowActive ? "warn" : "good") : "muted"
    ),
    mk(
      "transition-evidence",
      "Transition evidence handoff",
      `${spectraTables.length} spectra; ${ntoStates.length} NTO state(s)`,
      `${momentContexts.join(", ") || "moment context not parsed"}; DoLeft ${doLeft ? "true" : "false/unknown"}, DoTDM ${doTdm ? "true" : "false/unknown"}; spectra broadening remains a separate simulation assumption.`,
      spectraTables.length || ntoStates.length ? "good" : hasExcitedEvidence ? "warn" : "muted"
    ),
    mk(
      "minimum-report",
      "Minimum report package",
      "protocol JSON + parser payload",
      `${gate.reportRows.length} reporting checklist row(s), ${ccTables.length} CC table(s); export this protocol with reference, corrections, diagnostics, and root evidence.`,
      hasGroundStateEvidence || hasExcitedEvidence ? "good" : "warn"
    )
  ];
}

function buildCoupledReportProtocolManifest(
  coupled: Record<string, unknown> | null,
  eomSteom: Record<string, unknown> | null,
  metadata: Record<string, unknown> | null,
  context: Record<string, unknown> | null,
  basis: Record<string, unknown> | null,
  snapshot: Record<string, unknown> | null,
  iterations: Record<string, unknown>[],
  amplitudes: Record<string, unknown>[],
  roots: EomSteomRootPoint[],
  ccTables: TableDataset[],
  gate: CoupledInterpretationGate,
  protocolRows: CoupledProtocolRow[]
): CoupledReportProtocolManifest {
  const summary = getRecord(coupled?.summary);
  const finalEnergy = getRecord(coupled?.final_energy);
  const wavefunction = getRecord(coupled?.wavefunction);
  const inputSettings = getRecord(getRecord(coupled?.input).settings);
  const dlpno = getRecord(coupled?.dlpno_settings);
  const triples = getRecord(coupled?.triples_correction);
  const f12 = getRecord(coupled?.f12_correction);
  const eomSummary = getRecord(eomSteom?.summary);
  const eomInputSettings = getRecord(getRecord(eomSteom?.input).settings);
  const calculationBlocks = getArray(eomSteom?.calculation_blocks).filter(isPlainObject);
  const activeSpace = getRecord(eomSteom?.active_space_selection);
  const spectra = getRecord(eomSteom?.spectra);
  const spectraTables = getArray(spectra.tables).filter(isPlainObject);
  const ntoStates = getArray(eomSteom?.nto_states).filter(isPlainObject);
  const points = buildCoupledIterationPoints(iterations);
  const finalPoint = points[points.length - 1] ?? null;
  const residuals = points.map((point) => point.residual).filter((value): value is number => value !== null);
  const largestAmplitude = amplitudes
    .map((row) => toNumber(row.amplitude))
    .filter((value): value is number => value !== null)
    .sort((left, right) => Math.abs(right) - Math.abs(left))[0] ?? null;
  const rootHistoryFinalResiduals = calculationBlocks
    .flatMap((block) => getArray(block.root_histories).filter(isPlainObject))
    .map((history) => toNumber(getRecord(history.final).residual))
    .filter((value): value is number => value !== null);
  const rootHomingBlocks = calculationBlocks.filter((block) => getRecord(block.settings).root_homing === true).length;
  const singlesRows = roots.map((root) => root.singlesCharacterPercent).filter((value): value is number => value !== null);
  const activeRows = roots.map((root) => root.activeCharacterPercent).filter((value): value is number => value !== null);
  const rootWarnings = roots.reduce((sum, root) => sum + root.warnings.length, 0);
  const brightRoots = roots.filter((root) => (root.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF).length;
  const method = shortValue(summary.correlation_treatment ?? wavefunction.correlation_treatment ?? eomSummary.method ?? snapshot?.method_header_label ?? metadata?.level_of_theory);
  const reference = shortValue(wavefunction.reference_wavefunction ?? snapshot?.reference_type ?? context?.reference_type ?? metadata?.reference_type);
  const basisName = shortValue(metadata?.basis_set ?? snapshot?.basis_set ?? metadata?.reported_basis_set);
  const status: CoupledGateTone = protocolRows.some((row) => row.status === "warn")
    ? "warn"
    : protocolRows.some((row) => row.status === "muted") ? "muted" : "good";
  return {
    schema: "orca-workbench/coupled-cluster-report-protocol.v1",
    createdBy: "ORCA Workbench",
    scientificScope: {
      method,
      reference,
      basis: basisName,
      molecularState: {
        charge: firstNumber(snapshot?.charge, context?.charge, metadata?.charge),
        multiplicity: firstNumber(snapshot?.multiplicity, context?.multiplicity, metadata?.multiplicity)
      },
      source: shortValue(metadata?.source_relpath ?? context?.source_relpath)
    },
    reportGate: {
      verdict: gate.verdict,
      status,
      caveatCount: protocolRows.filter((row) => row.status !== "good").length,
      evidence: protocolRows
    },
    groundState: {
      correlationTreatment: method,
      referenceWavefunction: reference,
      basisFunctions: firstNumber(metadata?.n_basis_functions, basis?.n_basis_functions),
      totalEnergyEh: firstNumber(summary.total_energy_after_f12_Eh, summary.total_energy_Eh, finalEnergy.total_energy_Eh),
      correlationEnergyEh: firstNumber(summary.correlation_energy_Eh, finalEnergy.correlation_energy_Eh),
      converged: summary.cc_converged === true,
      iterationCount: firstNumber(summary.cc_iterations, points.length),
      finalResidual: finalPoint?.residual ?? null,
      maxResidual: residuals.length ? Math.max(...residuals) : null,
      t1Diagnostic: firstNumber(summary.t1_diagnostic, finalEnergy.t1_diagnostic),
      singlesNorm: firstNumber(summary.singles_norm, finalEnergy.singles_norm),
      sDiagnostic: firstNumber(summary.s_diagnostic, summary.sdiagnostic, finalEnergy.s_diagnostic),
      largestAmplitude,
      largestAmplitudeRows: amplitudes
    },
    corrections: {
      hasPerturbativeTriples: summary.has_perturbative_triples === true || Object.keys(triples).length > 0,
      triplesCorrectionEh: firstNumber(summary.triples_correction_Eh, triples.triples_correction_Eh),
      scaledTriplesCorrectionEh: firstNumber(triples.scaled_triples_correction_Eh),
      hasF12Correction: summary.has_f12_correction === true || Object.keys(f12).length > 0,
      f12SumCorrectionEh: firstNumber(f12.sum_correction_Eh),
      f12TotalEnergyEh: firstNumber(summary.total_energy_after_f12_Eh, triples.f12_ccsdt_energy_Eh),
      frozenCore: shortValue(inputSettings.frozencore ?? inputSettings.frozen_core ?? summary.frozen_core)
    },
    locality: {
      dlpnoSettings: dlpno,
      tCutPno: firstNumber(dlpno.tcutpno, inputSettings.tcutpno, eomInputSettings.tcutpno),
      tCutPnoSingles: firstNumber(dlpno.tcutpnosingles, inputSettings.tcutpnosingles, eomInputSettings.tcutpnosingles),
      retainedTracePercent: firstNumber(dlpno.av_of_trace_dij_retained, dlpno.av_of_trace_di_retained),
      btPnoEom: /pno|dlpno/i.test(`${method} ${shortValue(eomSummary.method)} ${shortValue(eomInputSettings.method)}`)
    },
    excitedStates: {
      method: shortValue(eomSummary.method ?? eomInputSettings.method),
      rootCount: roots.length,
      blockCount: calculationBlocks.length,
      rootHomingBlocks,
      maxFinalRootResidual: rootHistoryFinalResiduals.length ? Math.max(...rootHistoryFinalResiduals) : null,
      minSinglesCharacterPercent: singlesRows.length ? Math.min(...singlesRows) : null,
      minActiveCharacterPercent: activeRows.length ? Math.min(...activeRows) : null,
      rootWarnings,
      brightRoots,
      activeSpaceSelection: activeSpace,
      spectrumTableCount: spectraTables.length,
      ntoStateCount: ntoStates.length,
      roots: roots.map((root) => ({
        root: root.root,
        label: root.label,
        energyEv: root.energyEv,
        wavelengthNm: root.wavelengthNm,
        oscillator: root.oscillator,
        dominantAmplitude: root.dominantAmplitude,
        dominantExcitation: root.dominantExcitation,
        singlesCharacterPercent: root.singlesCharacterPercent,
        activeCharacterPercent: root.activeCharacterPercent,
        ntoOccupation: root.ntoOccupation,
        ntoFile: root.ntoFile,
        warnings: root.warnings
      }))
    },
    reproducibility: {
      caveats: [
        "Single-reference CC requires a chemically meaningful reference determinant; diagnostics are screening tools, not proofs.",
        "CCSD(T) benchmark claims require basis/core and extrapolation context; double-zeta calculations should not be presented as definitive benchmark data.",
        "EOM/STEOM roots need solver/root-homing, singles or active-character, transition-moment, and NTO provenance before assignment language.",
        "PNO/DLPNO thresholds and local-orbital transformations are part of the method, not implementation noise."
      ],
      exports: [
        "orca-coupled-cluster-report-protocol.json",
        "orca-workbench-selected-properties.json",
        "orca-workbench-selected-tables.csv"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/mdci.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/eom.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/steom.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/dleom.html",
        "https://arxiv.org/abs/2301.11393"
      ]
    }
  };
}

function buildCoupledInterpretationGate(
  coupled: Record<string, unknown> | null,
  eomSteom: Record<string, unknown> | null,
  iterations: Record<string, unknown>[],
  amplitudes: Record<string, unknown>[],
  roots: EomSteomRootPoint[],
  ccTables: TableDataset[]
): CoupledInterpretationGate {
  const summary = getRecord(coupled?.summary);
  const wavefunction = getRecord(coupled?.wavefunction);
  const inputSettings = getRecord(getRecord(coupled?.input).settings);
  const dlpno = getRecord(coupled?.dlpno_settings);
  const triples = getRecord(coupled?.triples_correction);
  const f12 = getRecord(coupled?.f12_correction);
  const naturalOccupations = getArray(getRecord(coupled?.natural_orbital_occupations).orbitals).filter(isPlainObject);
  const points = buildCoupledIterationPoints(iterations);
  const finalPoint = points[points.length - 1] ?? null;
  const residuals = points.map((point) => point.residual).filter((value): value is number => value !== null);
  const largestAmplitude = amplitudes
    .map((row) => toNumber(row.amplitude))
    .filter((value): value is number => value !== null)
    .sort((left, right) => Math.abs(right) - Math.abs(left))[0] ?? null;

  const eomSummary = getRecord(eomSteom?.summary);
  const eomInputSettings = getRecord(getRecord(eomSteom?.input).settings);
  const calculationBlocks = getArray(eomSteom?.calculation_blocks).filter(isPlainObject);
  const activeSpace = getRecord(eomSteom?.active_space_selection);
  const spectra = getRecord(eomSteom?.spectra);
  const spectraTables = getArray(spectra.tables).filter(isPlainObject);
  const ntoStates = getArray(eomSteom?.nto_states).filter(isPlainObject);
  const rootHistoryFinalResiduals = calculationBlocks
    .flatMap((block) => getArray(block.root_histories).filter(isPlainObject))
    .map((history) => toNumber(getRecord(history.final).residual))
    .filter((value): value is number => value !== null);
  const rootWarnings = roots.reduce((sum, root) => sum + root.warnings.length, 0);
  const rootHomingBlocks = calculationBlocks.filter((block) => getRecord(block.settings).root_homing === true).length;
  const convergenceThresholds = calculationBlocks
    .map((block) => toNumber(getRecord(block.settings).convergence_threshold))
    .filter((value): value is number => value !== null);
  const singlesRows = roots.map((root) => root.singlesCharacterPercent).filter((value): value is number => value !== null);
  const activeRows = roots.map((root) => root.activeCharacterPercent).filter((value): value is number => value !== null);
  const lowSingles = singlesRows.filter((value) => value < 80).length;
  const brightRoots = roots.filter((root) => (root.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF).length;

  const treatment = shortValue(summary.correlation_treatment ?? wavefunction.correlation_treatment ?? eomSummary.method);
  const reference = shortValue(wavefunction.reference_wavefunction);
  const t1 = firstNumber(summary.t1_diagnostic, getRecord(coupled?.final_energy).t1_diagnostic);
  const singlesNorm = firstNumber(summary.singles_norm, getRecord(coupled?.final_energy).singles_norm);
  const ccConverged = summary.cc_converged;
  const hasTriples = summary.has_perturbative_triples === true || Object.keys(triples).length > 0 || firstNumber(summary.triples_correction_Eh) !== null;
  const hasF12 = summary.has_f12_correction === true || Object.keys(f12).length > 0;
  const hasDlpno = Object.keys(dlpno).length > 0 || /dlpno/i.test(`${shortValue(inputSettings.method)} ${shortValue(eomInputSettings.method)} ${shortValue(eomSummary.method)}`);
  const hasSteom = /steom/i.test(`${shortValue(eomInputSettings.method)} ${shortValue(eomSummary.method)} ${calculationBlocks.map((block) => `${shortValue(block.eom_type)} ${shortValue(block.calculation_kind)} ${shortValue(block.title)}`).join(" ")}`) || getArray(eomSteom?.steom_blocks).length > 0;
  const activeCharacterThreshold = activeRows.length && hasSteom ? (hasDlpno ? 96 : 98) : null;
  const activeCharacterThresholdLabel = activeCharacterThreshold !== null
    ? `${formatNullableNumber(activeCharacterThreshold, 0)}% ${hasDlpno ? "DLPNO-STEOM" : "standard STEOM"}`
    : "not applicable";
  const lowActive = activeCharacterThreshold !== null ? activeRows.filter((value) => value < activeCharacterThreshold).length : 0;
  const tCutPno = firstNumber(dlpno.tcutpno);
  const tCutPnoSingles = firstNumber(dlpno.tcutpnosingles, inputSettings.tcutpnosingles, eomInputSettings.tcutpnosingles);
  const traceRetained = firstNumber(dlpno.av_of_trace_dij_retained, dlpno.av_of_trace_di_retained);
  const finalRootResidual = rootHistoryFinalResiduals.length ? Math.max(...rootHistoryFinalResiduals) : null;
  const minSingles = singlesRows.length ? Math.min(...singlesRows) : null;
  const minActive = activeRows.length ? Math.min(...activeRows) : null;
  const hasGroundStateEvidence = Boolean(coupled) && Object.keys(summary).length > 0;
  const hasExcitedEvidence = Boolean(eomSteom) && (roots.length > 0 || spectraTables.length > 0);
  const reportReady = (hasGroundStateEvidence ? ccConverged !== false : true) && (hasExcitedEvidence ? roots.length > 0 : true);
  const warnReference = t1 !== null && t1 > 0.02;
  const warnEom = rootWarnings > 0 || lowSingles > 0 || lowActive > 0;
  const tone: CoupledGateTone = !hasGroundStateEvidence && !hasExcitedEvidence
    ? "muted"
    : reportReady && !warnReference && !warnEom
      ? "good"
      : "warn";
  const verdict = !hasGroundStateEvidence && !hasExcitedEvidence
    ? "No coupled-cluster evidence is report-ready"
    : warnReference || warnEom
      ? "Coupled-cluster evidence is present with qualification flags"
      : "Coupled-cluster evidence is reportable with reference caveats";
  const claim = hasExcitedEvidence
    ? "EOM/STEOM roots can be discussed only with CC reference diagnostics, root convergence, singles or active character, amplitudes, and transition-moment provenance."
    : hasGroundStateEvidence
      ? "Ground-state CC energy can be discussed with convergence, T1/singles, triples/F12/DLPNO, and basis-reference caveats attached."
      : "The coupled-cluster module needs CC or EOM/STEOM parser evidence before scientific claims are safe.";
  const recommendation = warnReference || warnEom
    ? "Inspect the HF/KS reference, amplitudes, active-space/root warnings, and tightening thresholds before using this as benchmark evidence."
    : "Report reference, basis, convergence, T1, corrections, root assignments, and spectra/NTO handoff alongside any CC or EOM/STEOM claim.";
  const caveat = "Single-reference CC is only meaningful when the reference determinant is chemically correct; EOM/STEOM roots are state models, not spectra by themselves.";

  const evidence: CoupledGateRow[] = [
    {
      key: "reference-model",
      label: "Reference and model",
      value: treatment !== "N/A" ? treatment : hasExcitedEvidence ? "EOM/STEOM" : "model missing",
      detail: `Reference ${reference}; CC results depend on the HF/KS determinant, frozen-core policy, basis, and molecular state.`,
      tone: treatment !== "N/A" || reference !== "N/A" ? "good" : "muted"
    },
    {
      key: "cc-convergence",
      label: "CC amplitude convergence",
      value: ccConverged === true ? "converged" : ccConverged === false ? "not converged" : points.length ? "iterations parsed" : "not parsed",
      detail: points.length
        ? `${points.length} iteration row(s); final residual ${formatNullableNumber(finalPoint?.residual, 8)}, max residual ${formatNullableNumber(residuals.length ? Math.max(...residuals) : null, 8)}.`
        : "A benchmark CC energy needs the CC iteration history or a printed convergence statement.",
      tone: ccConverged === false ? "warn" : points.length || ccConverged === true ? "good" : "muted"
    },
    {
      key: "single-reference-diagnostic",
      label: "Single-reference diagnostic",
      value: t1 !== null ? `T1 ${formatNullableNumber(t1, 5)}` : "T1 missing",
      detail: `Singles norm ${formatNullableNumber(singlesNorm, 5)}; T1 is a screening signal, not a formal proof of single-reference validity.`,
      tone: t1 === null ? "muted" : warnReference ? "warn" : "good"
    },
    {
      key: "correction-stack",
      label: "Triples / F12 correction stack",
      value: `${hasTriples ? "(T)" : "no triples"}; ${hasF12 ? "F12" : "no F12"}`,
      detail: `Triples ${formatNullableNumber(firstNumber(summary.triples_correction_Eh, triples.triples_correction_Eh), 8)} Eh; F12 sum ${formatNullableNumber(f12.sum_correction_Eh, 8)} Eh; basis convergence remains part of the claim.`,
      tone: hasTriples || hasF12 ? "good" : hasGroundStateEvidence ? "warn" : "muted"
    },
    {
      key: "dlpno-locality",
      label: "DLPNO locality and thresholds",
      value: hasDlpno ? `TCutPNO ${formatScientificNumber(tCutPno)}` : "canonical or not parsed",
      detail: hasDlpno
        ? `TCutPNOSingles ${formatScientificNumber(tCutPnoSingles)}; retained trace ${formatNullableNumber(traceRetained, 2)}%; auxiliary/local settings must travel with DLPNO energies and roots.`
        : "Canonical CC does not need PNO thresholds, but local approximations must expose cutoffs and auxiliary basis choices.",
      tone: hasDlpno ? "good" : "muted"
    },
    {
      key: "largest-amplitudes",
      label: "Largest amplitudes",
      value: largestAmplitude !== null ? formatNullableNumber(largestAmplitude, 5) : "not parsed",
      detail: largestAmplitude !== null
        ? `${amplitudes.length} amplitude row(s); unusually large amplitudes should trigger reference and multireference checks.`
        : "Largest T amplitudes help diagnose whether a compact single-reference expansion is credible.",
      tone: largestAmplitude === null ? "muted" : Math.abs(largestAmplitude) > 0.2 ? "warn" : "good"
    },
    {
      key: "eom-steom-solver",
      label: "EOM/STEOM solver",
      value: roots.length ? `${roots.length} root(s)` : hasExcitedEvidence ? "spectra only" : "not active",
      detail: roots.length
        ? `${calculationBlocks.length} block(s); root homing in ${rootHomingBlocks}; threshold ${formatScientificNumber(convergenceThresholds[0])}; final root residual max ${formatScientificNumber(finalRootResidual)}.`
        : "EOM/STEOM excited-state claims need root ladders, residuals, root-homing/solver settings, and state assignments.",
      tone: roots.length ? (rootHomingBlocks ? "good" : "warn") : hasExcitedEvidence ? "warn" : "muted"
    },
    {
      key: "root-character",
      label: "Root character and active space",
      value: roots.length ? `${brightRoots} bright; ${rootWarnings} warning(s)` : "not parsed",
      detail: roots.length
        ? `Min singles ${formatNullableNumber(minSingles, 2)}%; min active ${formatNullableNumber(minActive, 2)}%; active threshold ${activeCharacterThresholdLabel}; ${lowSingles} low-singles and ${lowActive} low-active root(s).`
        : "Report dominant amplitudes and singles/active character before assigning EOM/STEOM states.",
      tone: roots.length ? (warnEom ? "warn" : "good") : "muted"
    },
    {
      key: "spectra-nto-handoff",
      label: "Spectra / NTO handoff",
      value: `${spectraTables.length} spectra; ${ntoStates.length} NTO state(s)`,
      detail: `DoSimpleDens ${shortValue(eomInputSettings.dosimpledens ?? inputSettings.dosimpledens)}; transition moments, NTO occupations, and broadening assumptions must remain separate from root energies.`,
      tone: spectraTables.length || ntoStates.length ? "good" : hasExcitedEvidence ? "warn" : "muted"
    }
  ];

  const reportRows: CoupledGateRow[] = [
    {
      key: "ground-state-report",
      label: "Ground-state CC report",
      value: hasGroundStateEvidence ? "reference + convergence" : "not in file",
      detail: "Report reference determinant, basis/auxiliary basis, frozen core, CC iterations/residuals, T1/singles norm, total and correlation energies, and amplitude caveats.",
      tone: hasGroundStateEvidence ? "good" : "muted"
    },
    {
      key: "correction-report",
      label: "Corrections report",
      value: hasTriples || hasF12 || hasDlpno ? "approximation stack" : "minimal CCSD",
      detail: "Name perturbative triples, F12 corrections, DLPNO/PNO thresholds, TightPNO-like choices, basis-set strategy, and any extrapolation or auxiliary basis assumptions.",
      tone: hasTriples || hasF12 || hasDlpno ? "good" : "warn"
    },
    {
      key: "excited-root-report",
      label: "EOM/STEOM root report",
      value: roots.length ? "root ladder and amplitudes" : "not in file",
      detail: "For each assigned state, report method flavor, root index, energy, oscillator strength, dominant amplitudes, singles character, convergence threshold, and root-homing evidence.",
      tone: roots.length ? "good" : "muted"
    },
    {
      key: "steom-active-report",
      label: "STEOM active-space report",
      value: Object.keys(activeSpace).length ? `IP/EA active roots; ${activeCharacterThresholdLabel}` : hasExcitedEvidence ? "check active space" : "not active",
      detail: "For STEOM, report IP/EA active roots, OThresh/VThresh/TCutPNOSingles, method-specific active-character threshold, percentages, and any active-space warnings.",
      tone: Object.keys(activeSpace).length && !rootWarnings ? "good" : hasExcitedEvidence ? "warn" : "muted"
    },
    {
      key: "spectra-nto-report",
      label: "Spectra and NTO report",
      value: spectraTables.length || ntoStates.length ? "transition evidence" : "not linked",
      detail: "Report LHS/RHS or exact transition-moment context, DoSimpleDens, NTO files/occupations when present, and keep simulated band broadening outside the root-energy table.",
      tone: spectraTables.length || ntoStates.length ? "good" : hasExcitedEvidence ? "warn" : "muted"
    }
  ];

  return {
    tone,
    verdict,
    claim,
    recommendation,
    caveat,
    evidence,
    reportRows
  };
}

function CoupledDiagnosticsPanel({
  summary,
  iterations,
  amplitudes
}: {
  summary: Record<string, unknown>;
  iterations: Record<string, unknown>[];
  amplitudes: Record<string, unknown>[];
}) {
  const points = buildCoupledIterationPoints(iterations);
  const residuals = points.map((point) => point.residual).filter((value): value is number => value !== null);
  const largestAmplitude = amplitudes
    .map((row) => toNumber(row.amplitude))
    .filter((value): value is number => value !== null)
    .sort((a, b) => Math.abs(b) - Math.abs(a))[0] ?? null;
  const final = points[points.length - 1] ?? null;
  if (!points.length && largestAmplitude === null) {
    return null;
  }
  return (
    <section className="cc-diagnostics-panel">
      <article className="metric-card">
        <span>Convergence status</span>
        <strong>{summary.cc_converged === true ? "Converged" : summary.cc_converged === false ? "Not converged" : "Unknown"}</strong>
        <small>{points.length ? `${points.length} iteration rows` : "no iteration table"}</small>
      </article>
      <article className="metric-card">
        <span>Final residual</span>
        <strong>{formatNullableNumber(final?.residual, 8)}</strong>
        <small>{residuals.length ? `max ${formatNullableNumber(Math.max(...residuals), 8)}` : "residual column unavailable"}</small>
      </article>
      <article className="metric-card">
        <span>Energy settling</span>
        <strong>{points.length > 1 ? formatNumber((points[0].energy - (final?.energy ?? points[0].energy)) * 1000, 4, " mEh") : "N/A"}</strong>
        <small>initial to final CC total energy</small>
      </article>
      <article className="metric-card">
        <span>Largest amplitude</span>
        <strong>{formatNullableNumber(largestAmplitude, 6)}</strong>
        <small>{amplitudes.length} parsed amplitude row(s)</small>
      </article>
    </section>
  );
}

function EomSteomPanel({
  eomSteom,
  rootBlock,
  roots
}: {
  eomSteom: Record<string, unknown>;
  rootBlock: Record<string, unknown> | null;
  roots: EomSteomRootPoint[];
}) {
  const [selectedRoot, setSelectedRoot] = useState<number | null>(null);
  const summary = getRecord(eomSteom.summary);
  const active = getRecord(eomSteom.active_space_selection);
  const selected =
    roots.find((root) => root.root === selectedRoot) ??
    roots.find((root) => (root.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF) ??
    roots[0] ??
    null;

  useEffect(() => {
    if (!roots.length) {
      setSelectedRoot(null);
      return;
    }
    if (selectedRoot === null || !roots.some((root) => root.root === selectedRoot)) {
      const firstBright = roots.find((root) => (root.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF);
      setSelectedRoot((firstBright ?? roots[0]).root);
    }
  }, [roots, selectedRoot]);

  if (!rootBlock || !roots.length) {
    return (
      <section className="eom-steom-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">EOM / STEOM</p>
            <h3>Transition moments without parsed root ladder</h3>
          </div>
          <span className="density-badge">spectra only</span>
        </div>
        <div className="casscf-summary-grid compact">
          <article className="metric-card">
            <span>Spectrum tables</span>
            <strong>{shortValue(summary.spectrum_table_count)}</strong>
            <small>EOM/STEOM root blocks unavailable</small>
          </article>
        </div>
      </section>
    );
  }

  const blockLabel = String(rootBlock.eom_type ?? rootBlock.title ?? "EOM/STEOM");
  const warnings = roots.reduce((sum, root) => sum + root.warnings.length, 0);
  return (
    <section className="eom-steom-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">EOM / STEOM excited states</p>
          <h3>{blockLabel} root ladder, amplitudes, transition moments, and NTOs</h3>
        </div>
        <span className={warnings ? "density-badge warn" : "density-badge good"}>
          {warnings ? "active-space warning" : "root ladder parsed"}
        </span>
      </div>
      <div className="eom-active-grid">
        <article className="eom-active-card">
          <span>Display block</span>
          <strong>{blockLabel}</strong>
          <small>{shortValue(rootBlock.title)}</small>
        </article>
        <article className="eom-active-card">
          <span>Roots</span>
          <strong>{roots.length}</strong>
          <small>{summary.eom_block_count ? `${summary.eom_block_count} EOM block(s)` : "STEOM block"}</small>
        </article>
        <article className="eom-active-card">
          <span>Active IP / EA</span>
          <strong>{shortValue(active.ip_active_roots)} / {shortValue(active.ea_active_roots)}</strong>
          <small>STEOM active-space selector</small>
        </article>
        <article className="eom-active-card">
          <span>Spectrum tables</span>
          <strong>{shortValue(summary.spectrum_table_count)}</strong>
          <small>{shortValue(summary.nto_state_count ?? 0)} NTO state(s)</small>
        </article>
      </div>
      <div className="scientific-toolbar"><label>Root<select aria-label="EOM STEOM root" value={selected?.root ?? ""} onChange={(event) => setSelectedRoot(Number(event.target.value))}>
        {roots.map((root) => <option key={`${root.blockIndex}-${root.root}`} value={root.root}>{root.label} · {formatNumber(root.energyEv, 4, " eV")}</option>)}
      </select></label><span className="quiet-text">All {roots.length} roots available</span></div>
      <EomSteomRootLadder roots={roots} selected={selected} onSelectRoot={setSelectedRoot} />
      <EomSteomRootDetail selected={selected} />
      <EomSteomBlockDiagnostics eomSteom={eomSteom} />
    </section>
  );
}

function EomSteomRootLadder({
  roots,
  selected,
  onSelectRoot
}: {
  roots: EomSteomRootPoint[];
  selected: EomSteomRootPoint | null;
  onSelectRoot: (root: number) => void;
}) {
  const width = 1040;
  const height = 330;
  const pad = { left: 72, right: 32, top: 34, bottom: 74 };
  const minEnergy = Math.min(...roots.map((root) => root.energyEv), 0);
  const maxEnergy = Math.max(...roots.map((root) => root.energyEv), 1);
  const span = maxEnergy - minEnergy || 1;
  const maxOscillator = Math.max(...roots.map((root) => root.oscillator ?? 0), BRIGHT_OSCILLATOR_CUTOFF);
  const xStep = (width - pad.left - pad.right) / Math.max(roots.length, 1);
  const yScale = (value: number) => height - pad.bottom - ((value - minEnergy) / span) * (height - pad.top - pad.bottom);
  return (
    <div className="primary-chart eom-root-chart">
      <PlotExportMenu filename="orca-eom-steom-root-ladder" data={roots.map((root, index) => ({
        order: index + 1, block: root.blockIndex, method: root.eomType, calculation_kind: root.calculationKind,
        root: root.root, label: root.label, energy_eV: root.energyEv, oscillator_strength: root.oscillator
      }))} settings={{ energy_unit: "eV", selected_root: selected?.root ?? null, selected_block: selected?.blockIndex ?? null, width, height }} />
      <svg className="eom-root-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="EOM/STEOM root energy ladder">
        <rect className="chart-bg" width={width} height={height} />
        <line x1={pad.left} x2={width - pad.right} y1={height - pad.bottom} y2={height - pad.bottom} className="axis-line" />
        <line x1={pad.left} x2={pad.left} y1={pad.top} y2={height - pad.bottom} className="axis-line" />
        {roots.map((root, index) => {
          const x = pad.left + index * xStep + xStep / 2;
          const y = yScale(root.energyEv);
          const oscillator = root.oscillator ?? 0;
          const stickHeight = Math.max(2, (oscillator / maxOscillator) * 46);
          const selectedClass = selected?.root === root.root ? " selected" : "";
          const warnClass = root.warnings.length ? " warn" : "";
          return (
            <g className={`eom-root-point${selectedClass}${warnClass}`} key={`${root.blockIndex}-${root.root}`} onClick={() => onSelectRoot(root.root)}>
              <title>{`${root.label}: ${root.energyEv.toFixed(4)} eV, f=${root.oscillator !== null ? root.oscillator.toPrecision(5) : "N/A"}`}</title>
              <line x1={x - 17} x2={x + 17} y1={y} y2={y} className="state-level" />
              <circle cx={x} cy={y} r={root.oscillator ? 5 + (root.oscillator / maxOscillator) * 8 : 5} className="state-dot" />
              <line x1={x} x2={x} y1={height - pad.bottom} y2={height - pad.bottom - stickHeight} className="eom-oscillator-stick" />
              {(index % Math.max(1, Math.ceil(roots.length / 20)) === 0 || root.root === selected?.root || index === roots.length - 1) && <text x={x} y={height - 38} textAnchor="middle" className="axis-label">{root.root}</text>}
            </g>
          );
        })}
        <text x={width / 2} y={height - 14} textAnchor="middle" className="axis-title">root index</text>
        <text x={18} y={24} className="axis-title">eV</text>
      </svg>
      <div className="plot-readout">
        {selected
          ? `${selected.label}: ${formatNumber(selected.energyEv, 4, " eV")} / ${formatNumber(selected.wavelengthNm, 1, " nm")}; ${selected.dominantExcitation ?? "no dominant amplitude"}`
          : `Showing ${roots.length} EOM/STEOM root(s). Stick height follows oscillator strength when transition moments are available.`}
      </div>
    </div>
  );
}

function EomSteomRootDetail({ selected }: { selected: EomSteomRootPoint | null }) {
  const [showAll, setShowAll] = useState(false);
  if (!selected) {
    return null;
  }
  const amplitudeRows = selected.amplitudes.slice(0, showAll ? undefined : 8);
  const maxAmplitude = Math.max(...amplitudeRows.map((row) => Math.abs(toNumber(row.amplitude) ?? 0)), 1e-6);
  const ntoRows = selected.ntoPairs.slice(0, showAll ? undefined : 6);
  const maxOccupation = Math.max(...ntoRows.map((row) => toNumber(row.occupation) ?? 0), 1e-6);
  return (
    <div className="eom-root-detail">
      <div className="scientific-toolbar">
        <span className="quiet-text">Showing {amplitudeRows.length}/{selected.amplitudes.length} amplitudes and {ntoRows.length}/{selected.ntoPairs.length} NTO pairs</span>
        {(selected.amplitudes.length > 8 || selected.ntoPairs.length > 6) && <button type="button" onClick={() => setShowAll(!showAll)}>{showAll ? "Show leading terms" : "Show all terms"}</button>}
        <button type="button" onClick={() => downloadFile(`orca-eom-block-${selected.blockIndex}-root-${selected.root}.json`, "application/json", JSON.stringify(selected, null, 2))}>Export complete root JSON</button>
      </div>
      <div className="excited-state-readout">
        <article>
          <span>Selected root</span>
          <strong>{selected.label}</strong>
          <small>{selected.eomType} / {selected.calculationKind}</small>
        </article>
        <article>
          <span>Energy</span>
          <strong>{formatNumber(selected.energyEv, 4, " eV")}</strong>
          <small>{formatNumber(selected.wavelengthNm, 1, " nm")}</small>
        </article>
        <article>
          <span>Oscillator</span>
          <strong>{selected.oscillator !== null ? selected.oscillator.toPrecision(6) : "N/A"}</strong>
          <small>{stateBrightnessLabel(selected.oscillator)}</small>
        </article>
        <article>
          <span>Active character</span>
          <strong>{formatNullableNumber(selected.activeCharacterPercent, 2)}%</strong>
          <small>{selected.warnings.length ? `${selected.warnings.length} warning(s)` : "no active-space warning"}</small>
        </article>
      </div>
      <div className="eom-root-grids">
        <div className="eom-root-card">
          <div className="panel-headline compact">
            <div>
              <p className="eyebrow">Dominant amplitudes</p>
              <h3>{selected.dominantExcitation ?? "Amplitude rows"}</h3>
            </div>
          </div>
          {amplitudeRows.length ? amplitudeRows.map((row, index) => {
            const amplitude = toNumber(row.amplitude) ?? 0;
            return (
              <div className="eom-root-row" key={`${row.excitation}-${index}`}>
                <span>{shortValue(row.excitation)}</span>
                <i style={{ width: `${Math.max(4, (Math.abs(amplitude) / maxAmplitude) * 100)}%` }} />
                <strong>{formatNullableNumber(amplitude, 6)}</strong>
              </div>
            );
          }) : <div className="empty-state small">No amplitude rows were parsed for this root.</div>}
        </div>
        <div className="eom-root-card">
          <div className="panel-headline compact">
            <div>
              <p className="eyebrow">NTO linkage</p>
              <h3>{selected.ntoFile ?? "No NTO file linked"}</h3>
            </div>
          </div>
          {ntoRows.length ? ntoRows.map((row, index) => {
            const occupation = toNumber(row.occupation) ?? 0;
            return (
              <div className="eom-nto-row" key={`${row.from_orbital}-${row.to_orbital}-${index}`}>
                <span>{`${shortValue(row.from_orbital)} -> ${shortValue(row.to_orbital)}`}</span>
                <i style={{ width: `${Math.max(4, (occupation / maxOccupation) * 100)}%` }} />
                <strong>{formatNullableNumber(occupation, 6)}</strong>
              </div>
            );
          }) : <div className="empty-state small">No NTO pairs are linked to this root.</div>}
        </div>
      </div>
    </div>
  );
}

function EomSteomBlockDiagnostics({ eomSteom }: { eomSteom: Record<string, unknown> }) {
  const blocks = getArray(eomSteom.calculation_blocks).filter(isPlainObject);
  if (!blocks.length) {
    return null;
  }
  return (
    <div className="eom-block-grid">
      {blocks.map((block, index) => {
        const histories = getArray(block.root_histories).filter(isPlainObject);
        const finalResiduals = histories
          .map((history) => toNumber(getRecord(history.final).residual))
          .filter((value): value is number => value !== null);
        return (
          <article className="eom-block-card" key={`${block.title}-${index}`}>
            <span>{shortValue(block.eom_type ?? block.calculation_kind)}</span>
            <strong>{shortValue(block.n_roots ?? getArray(block.roots).length)} root(s)</strong>
            <small>{shortValue(block.title)}</small>
            <small>{finalResiduals.length ? `final residual max ${Math.max(...finalResiduals).toExponential(2)}` : "no root-history residuals"}</small>
          </article>
        );
      })}
    </div>
  );
}

function CoupledIterationChart({ iterations }: { iterations: Record<string, unknown>[] }) {
  const [hovered, setHovered] = useState<CoupledIterationPoint | null>(null);
  const points = buildCoupledIterationPoints(iterations);
  if (points.length < 2) {
    return null;
  }
  const finalEnergy = points[points.length - 1].energy;
  const rel = points.map((point) => ({ ...point, relMilliEh: (point.energy - finalEnergy) * 1000 }));
  const width = 1040;
  const height = 360;
  const pad = { left: 68, right: 42, top: 30, bottom: 54 };
  const xMin = Math.min(...rel.map((point) => point.iteration));
  const xMax = Math.max(...rel.map((point) => point.iteration));
  const yMin = Math.min(...rel.map((point) => point.relMilliEh));
  const yMax = Math.max(...rel.map((point) => point.relMilliEh), 1);
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const xScale = (value: number) => pad.left + ((value - xMin) / xSpan) * (width - pad.left - pad.right);
  const yScale = (value: number) => height - pad.bottom - ((value - yMin) / ySpan) * (height - pad.top - pad.bottom);
  const linePoints = rel.map((point) => `${xScale(point.iteration)},${yScale(point.relMilliEh)}`).join(" ");
  const maxResidual = Math.max(...rel.map((point) => point.residual ?? 0), 0);
  const barWidth = Math.max(7, Math.min(28, (width - pad.left - pad.right) / rel.length * 0.36));
  return (
    <section className="primary-chart cc-chart">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">CC convergence</p>
          <h3>Relative total energy by iteration</h3>
        </div>
      </div>
      <PlotExportMenu filename="orca-coupled-cluster-convergence" data={rel.map((point) => ({ ...point, relative_energy_mEh: point.relMilliEh }))}
        settings={{ energy_reference_Eh: finalEnergy, plotted_energy_unit: "mEh", residual_bar_scale_max: maxResidual, width, height }} />
      <svg viewBox={`0 0 ${width} ${height}`} className="cc-svg" role="img" aria-label="Coupled-cluster convergence profile">
        <rect className="chart-bg" width={width} height={height} />
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
          const y = pad.top + fraction * (height - pad.top - pad.bottom);
          return <line className="grid-line" key={fraction} x1={pad.left} x2={width - pad.right} y1={y} y2={y} />;
        })}
        {maxResidual > 0 && rel.map((point) => {
          const x = xScale(point.iteration);
          const heightValue = ((point.residual ?? 0) / maxResidual) * (height - pad.top - pad.bottom);
          return (
            <rect
              key={`residual-${point.iteration}`}
              className="cc-residual-bar"
              x={x - barWidth / 2}
              y={height - pad.bottom - heightValue}
              width={barWidth}
              height={heightValue}
              rx={4}
            />
          );
        })}
        <polyline className="cc-profile-line" points={linePoints} />
        {rel.map((point) => (
          <circle
            key={point.iteration}
            className="cc-point"
            cx={xScale(point.iteration)}
            cy={yScale(point.relMilliEh)}
            r={4}
            onMouseEnter={() => setHovered(point)}
            onMouseLeave={() => setHovered(null)}
          />
        ))}
        <text className="axis-title" x={width / 2} y={height - 16} textAnchor="middle">Iteration</text>
        <text className="axis-title" x={18} y={24}>Relative energy (mEh)</text>
      </svg>
      <div className="plot-readout">
        {hovered
          ? `Iter ${hovered.iteration}: E=${formatNumber(hovered.energy, 10, " Eh")}, residual=${formatNullableNumber(hovered.residual, 8)}`
          : `Final iteration ${shortValue(rel[rel.length - 1].iteration)}; final residual ${formatNullableNumber(rel[rel.length - 1].residual, 8)}. Residual bars are normalized to the largest parsed residual.`}
      </div>
    </section>
  );
}

function buildCoupledIterationPoints(iterations: Record<string, unknown>[]) {
  return iterations
    .map((row, index) => ({
      iteration: toNumber(row.iteration) ?? index,
      energy: toNumber(row.total_energy_Eh),
      residual: toNumber(row.residual)
    }))
    .filter((point): point is CoupledIterationPoint => point.energy !== null);
}

function chooseEomSteomDisplayBlock(eomSteom: Record<string, unknown>) {
  const steom = getRecord(eomSteom.steom);
  if (getArray(steom.roots).length) {
    return steom;
  }
  const blocks = getArray(eomSteom.eom_blocks).filter(isPlainObject);
  if (!blocks.length) {
    return null;
  }
  return (
    blocks.find((block) => String(getRecord(block.settings).eigenvectors ?? "").toUpperCase() === "LHS" && getArray(block.roots).length) ??
    blocks.find((block) => getArray(block.roots).length) ??
    blocks[0]
  );
}

function buildEomSteomRootPoints(eomSteom: Record<string, unknown>, block: Record<string, unknown> | null): EomSteomRootPoint[] {
  if (!block) {
    return [];
  }
  const spectra = collectEomSteomSpectrumTransitions(eomSteom);
  const ntoStates = getArray(eomSteom.nto_states).filter(isPlainObject);
  const eomType = String(block.eom_type ?? block.title ?? "EOM/STEOM");
  const calculationKind = String(block.calculation_kind ?? "");
  const blockIndex = toNumber(block.block_index) ?? 0;
  return getArray(block.roots)
    .filter(isPlainObject)
    .map((root) => {
      const rootIndex = toNumber(root.root);
      const energyEv = firstNumber(root.energy_eV, root.energy_ev);
      if (rootIndex === null || energyEv === null) {
        return null;
      }
      const spectrum = findEomSteomSpectrumTransition(spectra, rootIndex, energyEv);
      const nto = findAssignedNtoState(ntoStates, rootIndex, energyEv);
      const dominant = getRecord(root.dominant_amplitude);
      const amplitudeRows = getArray(root.amplitudes).filter(isPlainObject);
      const ntoPairs = getArray(nto?.pairs).length
        ? getArray(nto?.pairs).filter(isPlainObject)
        : getArray(nto?.significant_pairs).filter(isPlainObject);
      const leadNto = ntoPairs
        .slice()
        .sort((a, b) => (toNumber(b.occupation) ?? 0) - (toNumber(a.occupation) ?? 0))[0] ?? null;
      return {
        root: rootIndex,
        label: `${eomType} root ${rootIndex}`,
        energyEv,
        energyCm1: firstNumber(root["energy_cm-1"], root.energy_cm1, spectrum?.energy_cm1),
        wavelengthNm: firstNumber(root.wavelength_nm, spectrum?.wavelength_nm, energyEv > 0 ? EV_NM_PRODUCT / energyEv : null),
        eomType,
        calculationKind,
        blockIndex,
        dominantAmplitude: firstNumber(dominant.amplitude),
        dominantExcitation: typeof dominant.excitation === "string" ? dominant.excitation : null,
        activeCharacterPercent: firstNumber(root.active_character_percent),
        singlesCharacterPercent: firstNumber(root.singles_character_percent),
        oscillator: firstNumber(spectrum?.oscillator_strength, root.oscillator_strength),
        ntoOccupation: firstNumber(leadNto?.occupation),
        ntoFile: typeof nto?.output_file === "string" ? nto.output_file : null,
        warnings: getArray(root.warnings).map(String),
        amplitudes: amplitudeRows,
        ntoPairs
      };
    })
    .filter((point): point is EomSteomRootPoint => point !== null)
    .sort((a, b) => a.energyEv - b.energyEv || a.root - b.root);
}

function collectEomSteomSpectrumTransitions(eomSteom: Record<string, unknown>) {
  const spectra = getRecord(eomSteom.spectra);
  return getArray(spectra.tables)
    .filter(isPlainObject)
    .filter((table) => String(table.kind ?? "").includes("absorption_electric_dipole"))
    .sort((a, b) => eomSpectrumContextPriority(b) - eomSpectrumContextPriority(a))
    .flatMap((table) => getArray(table.transitions).filter(isPlainObject));
}

function eomSpectrumContextPriority(table: Record<string, unknown>) {
  const context = String(table.moment_context ?? "").toLowerCase();
  if (context.includes("left_right")) {
    return 3;
  }
  if (context.includes("right")) {
    return 2;
  }
  if (context.includes("left")) {
    return 1;
  }
  return 0;
}

function findEomSteomSpectrumTransition(rows: Record<string, unknown>[], rootIndex: number, energyEv: number) {
  // Repeated root numbers in different blocks must not borrow a transition from a different energy.
  const candidates = rows.filter((row) => toNumber(row.to_root) === rootIndex);
  const matched = candidates.find((row) => {
    const value = firstNumber(row.energy_eV, row.energy_ev);
    return value !== null && Math.abs(value - energyEv) < 0.02;
  });
  if (matched) return matched;
  if (candidates.length === 1 && firstNumber(candidates[0].energy_eV, candidates[0].energy_ev) === null) return candidates[0];
  return rows.find((row) => {
    const value = firstNumber(row.energy_eV, row.energy_ev);
    return toNumber(row.to_root) === null && value !== null && Math.abs(value - energyEv) < 0.02;
  }) ?? null;
}

function CoupledAmplitudePanel({ amplitudes }: { amplitudes: Record<string, unknown>[] }) {
  const [showAll, setShowAll] = useState(false);
  const rows = amplitudes
    .map((row, index) => ({
      label: getArray(row.tokens).map(String).join(" ") || `Amplitude ${index + 1}`,
      amplitude: toNumber(row.amplitude)
    }))
    .filter((row): row is { label: string; amplitude: number } => row.amplitude !== null);
  if (!rows.length) {
    return null;
  }
  const maxAbs = Math.max(...rows.map((row) => Math.abs(row.amplitude)), 1);
  return (
    <section className="epr-panel cc-amplitude-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Largest amplitudes</p>
          <h3>Excitation amplitudes</h3>
          <span className="quiet-text">Showing {showAll ? rows.length : Math.min(12, rows.length)} of {rows.length}</span>
          {rows.length > 12 && <button type="button" onClick={() => setShowAll(!showAll)}>{showAll ? "Show leading 12" : "Show all amplitudes"}</button>}
          <button type="button" onClick={() => downloadFile("orca-coupled-cluster-amplitudes.json", "application/json", JSON.stringify(amplitudes, null, 2))}>Export all amplitudes</button>
        </div>
      </div>
      <div className="epr-factor-list">
        {rows.slice(0, showAll ? undefined : 12).map((row) => (
          <div className="epr-factor-row cc-amplitude-row" key={row.label}>
            <span>{row.label}</span>
            <i style={{ width: `${Math.max(4, (Math.abs(row.amplitude) / maxAbs) * 100)}%` }} />
            <strong>{formatNullableNumber(row.amplitude, 6)}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}
