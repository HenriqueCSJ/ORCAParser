import { DomainEmpty } from "./ModulePanels";
import { WorkbenchPanel } from "./WorkbenchUi";
import { TablePreview } from "./ModulePanels";
import { ReactNode, useEffect, useMemo, useState } from "react";
import type { PropertiesResponse } from "../api";
import type { TableDataset } from "../workbenchModules/types";
import { downloadSvgElement } from "./workbenchSvgExport";
import { buildScfFileFinalRows, resolveScfBlockData } from "./scfBlockModel";
import type { ScfEvidenceScope } from "./scfBlockModel";

type ScfQualityTone = "good" | "warn" | "bad";

type ScfQualityEvidenceStatus = "pass" | "warn" | "missing";

type ScfQualityEvidenceRow = {
  key: string;
  label: string;
  status: ScfQualityEvidenceStatus;
  value: string;
  detail: string;
};

type ScfQualityResidualRow = {
  key: string;
  label: string;
  status: "pass" | "open";
  ratioLabel: string;
  widthPercent: number;
};

type ScfTraceRow = {
  iteration: number;
  energyEh: number | null;
  deltaEh: number | null;
  rmsDensity: number | null;
  maxDensity: number | null;
  diisError: number | null;
  maxGradient: number | null;
  damping: number | null;
  timeSeconds: number | null;
  algorithm: string;
  line: number | null;
  blockIndex: number | null;
};

type ScfIterationBlock = {
  blockIndex: number;
  rows: ScfTraceRow[];
  events: Record<string, unknown>[];
  algorithms: string[];
  convergenceSignal: string;
  cycles: number | null;
  lineStart: number | null;
  lineEnd: number | null;
  finalIteration: number | null;
};

type ScfQualityGate = {
  tone: ScfQualityTone;
  score: number;
  maxScore: number;
  verdict: string;
  recommendation: string;
  primaryCaveat: string;
  algorithmPath: string;
  algorithmNote: string;
  spinLabel: string;
  spinNote: string;
  stabilityLabel: string;
  stabilityNote: string;
  evidence: ScfQualityEvidenceRow[];
  residualRows: ScfQualityResidualRow[];
};

type ScfWavefunctionProtocolRow = {
  key: string;
  label: string;
  status: ScfQualityEvidenceStatus;
  value: string;
  detail: string;
};

type ScfDownstreamHandoffRow = {
  key: string;
  target: string;
  status: ScfQualityEvidenceStatus;
  claim: string;
  currentEvidence: string;
  requiredEvidence: string;
  handoff: string;
};

type ScfDownstreamHandoffManifest = {
  schema: string;
  scope: ScfEvidenceScope;
  generatedAt: string;
  rows: ScfDownstreamHandoffRow[];
  counts: {
    pass: number;
    warn: number;
    missing: number;
  };
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

type ScfWavefunctionProtocolManifest = {
  schema: string;
  scope: ScfEvidenceScope;
  publicationGate: {
    verdict: string;
    recommendation: string;
    score: number;
    maxScore: number;
    tone: ScfQualityTone;
    caveat: string;
  };
  convergence: {
    signal: string;
    thresholdStatus: "not-reported" | "open" | "within-reported-tolerances";
    cycles: number | null;
    blockCount: number | null;
    finalIteration: number | null;
    thresholdRows: Array<{
      key: string;
      label: string;
      value: number;
      tolerance: number;
      ratio: number;
      status: string;
    }>;
    openThresholds: string[];
    caveat: string;
  };
  algorithm: {
    path: string;
    events: Array<{
      event: string;
      iteration: number | null;
      blockIndex: number | null;
      line: number | null;
      detail: string;
    }>;
    usedDamping: boolean;
    usedSoscf: boolean;
    usedTrah: boolean;
    caveat: string;
  };
  spin: {
    sSquared: number | null;
    idealS2: number | null;
    spinContamination: number | null;
    nAlpha: number | null;
    nBeta: number | null;
    label: string;
    caveat: string;
  };
  energy: {
    lastIterationEnergyEh: number | null;
    finalEnergyEh: number | null;
    totalEnergyEh: number | null;
    electronicEnergyEh: number | null;
    nuclearRepulsionEh: number | null;
    closureEh: number | null;
    virialRatio: number | null;
    caveat: string;
  };
  stability: {
    label: string;
    evidenceText: string;
    caveat: string;
  };
  downstreamHandoff: ScfDownstreamHandoffManifest;
  trace: {
    rowCount: number;
    finalRows: ScfTraceRow[];
  };
  reproducibility: {
    protocolRows: ScfWavefunctionProtocolRow[];
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export function buildScfSelectedAnalysis(scf: Record<string, unknown>, selectedBlockIndex: number | null, blocks = buildScfIterationBlocks(scf)) {
  const activeBlock = blocks.find(block => block.blockIndex === selectedBlockIndex) ?? blocks[blocks.length - 1] ?? null;
  const selected = resolveScfBlockData(scf, activeBlock?.blockIndex ?? null);
  const selectedScf = selected.data;
  const rows = activeBlock?.rows ?? buildScfTraceRows(selectedScf);
  const convergence = getRecord(selectedScf.scf_convergence);
  const thresholdRows = buildScfThresholdRows(convergence);
  const events = getArray(selectedScf.scf_algorithm_events).filter(isPlainObject);
  const activeAlgorithmSummary = getRecord(selectedScf.scf_algorithm_summary);
  const dft = getRecord(selectedScf.dft_components);
  const qualityGate = buildScfQualityGate(selectedScf, rows, thresholdRows, events, activeAlgorithmSummary, dft);
  const wavefunctionProtocolRows = buildScfWavefunctionProtocolRows(selectedScf, rows, thresholdRows, events, activeAlgorithmSummary, dft, qualityGate);
  const downstreamHandoffRows = buildScfDownstreamHandoffRows(selectedScf, rows, thresholdRows, events, activeAlgorithmSummary, dft, qualityGate);
  const downstreamHandoffManifest = buildScfDownstreamHandoffManifest(downstreamHandoffRows, selected.scope);
  const wavefunctionProtocolManifest = buildScfWavefunctionProtocolManifest(selectedScf, rows, thresholdRows, events, activeAlgorithmSummary, dft, qualityGate, wavefunctionProtocolRows, downstreamHandoffManifest, selected.scope);
  return { activeBlock, selectedScf, scope: selected.scope, rows, convergence, thresholdRows, events, activeAlgorithmSummary, dft, qualityGate, wavefunctionProtocolRows, downstreamHandoffRows, downstreamHandoffManifest, wavefunctionProtocolManifest };
}


export function ScfWorkspace({
  properties,
  visibleKeys,
  tables
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
}) {
  const scf = getScfObject(properties);
  const scfBlocks = useMemo(() => scf ? buildScfIterationBlocks(scf) : [], [scf]);
  const finalBlockIndex = scfBlocks[scfBlocks.length - 1]?.blockIndex ?? null;
  const [selectedBlockIndex, setSelectedBlockIndex] = useState<number | null>(null);
  useEffect(() => {
    if (!scfBlocks.length) {
      if (selectedBlockIndex !== null) {
        setSelectedBlockIndex(null);
      }
      return;
    }
    if (selectedBlockIndex === null || !scfBlocks.some((block) => block.blockIndex === selectedBlockIndex)) {
      setSelectedBlockIndex(finalBlockIndex);
    }
  }, [finalBlockIndex, scfBlocks, selectedBlockIndex]);
  if (!scf) {
    return (
      <DomainEmpty
        title="No SCF payload was detected"
        body="The parser did not expose final SCF energy, convergence, DFT, or spin-quality data for this selection."
      />
    );
  }
  const { activeBlock, selectedScf, scope, rows, convergence, thresholdRows, events, activeAlgorithmSummary, dft, qualityGate, wavefunctionProtocolRows, downstreamHandoffRows, downstreamHandoffManifest, wavefunctionProtocolManifest } = buildScfSelectedAnalysis(scf, selectedBlockIndex, scfBlocks);
  const spinContamination = toNumber(selectedScf.spin_contamination);
  const hasSpinContamination = spinContamination !== null;
  const openCriteria = thresholdRows.filter((row) => row.status === "open").length;
  const blockScoped = scope.kind === "iteration-block";
  const displayEnergy = blockScoped ? toNumber(selectedScf.last_iteration_energy_Eh) : firstNumber(selectedScf.final_single_point_energy_Eh, selectedScf.total_energy_Eh);
  const fileFinalRows = buildScfFileFinalRows(scf);
  const traceExportRows = buildScfTraceExportRows(rows, thresholdRows, activeBlock);
  return (
    <div className="domain-visual-workspace scf-workspace" data-active-scf-block={scope.blockIndex ?? "file-summary"} data-scf-evidence-scope={scope.kind}>
      <WorkbenchPanel className="scf-hero-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">{blockScoped ? `SCF block ${scope.blockIndex}` : "SCF file summary"}</p>
            <h3>Convergence history, thresholds, and electronic-energy balance</h3>
          </div>
          <span className={!thresholdRows.length || openCriteria ? "density-badge warn" : "density-badge good"} aria-label="Selected SCF threshold status">
            {!thresholdRows.length ? "Thresholds not reported" : openCriteria ? `${openCriteria} criterion flag(s)` : "reported criteria within tolerance"}
          </span>
        </div>
        <div className="scf-metric-grid">
          <article className="metric-card scf-metric-card">
            <span>{blockScoped ? "Last iteration energy" : "File-level final energy"}</span>
            <strong>{displayEnergy === null ? "Not reported" : formatNumber(displayEnergy, 8, " Eh")}</strong>
            <small>{shortValue(activeAlgorithmSummary.convergence_signal ?? "SCF convergence signal unavailable")}</small>
          </article>
          <article className="metric-card scf-metric-card">
            <span>Selected SCF cycles</span>
            <strong>{shortValue(activeBlock?.cycles ?? selectedScf.scf_cycles ?? activeAlgorithmSummary.final_iteration ?? rows.length)}</strong>
            <small>{shortValue(getArray(activeAlgorithmSummary.algorithms).join(" -> ") || "algorithm not parsed")}</small>
          </article>
          <article className="metric-card scf-metric-card">
            <span>SCF blocks</span>
            <strong>{shortValue(activeBlock ? `${activeBlock.blockIndex}/${scfBlocks.length || 1}` : activeAlgorithmSummary.block_count ?? (getArray(scf.scf_iteration_blocks).length || 1))}</strong>
            <small>{rows.length ? `${rows.length} selected iteration row(s)` : "iteration trace unavailable"}</small>
          </article>
          <article className="metric-card scf-metric-card">
            <span>Spin quality</span>
            <strong>{hasSpinContamination ? formatScientificNumber(spinContamination, 2) : "Not reported"}</strong>
            <small>{hasSpinContamination ? "<S^2> minus ideal" : dft.N_alpha !== undefined ? `Nalpha ${shortValue(dft.N_alpha)} / Nbeta ${shortValue(dft.N_beta)}` : "spin expectation not printed"}</small>
          </article>
        </div>
      </WorkbenchPanel>
      <ScfBlockControls blocks={scfBlocks} activeBlock={activeBlock} onActiveBlockChange={setSelectedBlockIndex} />
      <ScfConvergenceStory rows={rows} blocks={scfBlocks} activeBlock={activeBlock} thresholdRows={thresholdRows} scf={selectedScf} />
      <ScfConvergenceChart rows={rows} allBlocks={scfBlocks} activeBlock={activeBlock} convergence={convergence} thresholdRows={thresholdRows} />
      <ScfThresholdAudit rows={thresholdRows} signal={shortValue(activeAlgorithmSummary.convergence_signal)} />
      <ScfAlgorithmEvents events={events} summary={activeAlgorithmSummary} />
      <ScfEnergyDecomposition scf={selectedScf} />
      <ScfDftSpinPanel scf={selectedScf} dft={dft} />
      {traceExportRows.length > 0 && <TablePreview table={{ id: `scf-block-${scope.blockIndex ?? "file"}-trace`, title: blockScoped ? `SCF block ${scope.blockIndex} iteration data` : "SCF file-summary iteration data", propertyKey: "scf", path: "selected-scf-trace", rows: traceExportRows, columns: Object.keys(traceExportRows[0]) }} maxRows={10} defaultColumns={["iteration", "energy_Eh", "delta_Eh", "rms_density_change", "max_density_change", "algorithm"]} />}
      {getArray(scf.scf_iteration_blocks).length > 0 && fileFinalRows.length > 0 && <details className="scf-file-final-data">
        <summary>File-level final data</summary>
        <p className="quiet-text">These last printed sections have no reported association to the selected iteration block.</p>
        <TablePreview table={{ id: "scf-file-final-data", title: "SCF file-level final data", propertyKey: "scf", path: "scf.file-summary", rows: fileFinalRows, columns: ["field", "value", "scope"] }} maxRows={10} defaultColumns={["field", "value"]} />
      </details>}
      <ModuleAuditDrawer
        title="SCF method notes and data exports"
        summary="Selected-block qualifications, supporting data, and export settings."
      >
        <ScfQualityGatePanel gate={qualityGate} />
        <ScfWavefunctionProtocolPanel rows={wavefunctionProtocolRows} manifest={wavefunctionProtocolManifest} />
        <ScfDownstreamHandoffPanel rows={downstreamHandoffRows} manifest={downstreamHandoffManifest} />
      </ModuleAuditDrawer>
    </div>
  );
}

function ScfBlockControls({
  blocks,
  activeBlock,
  onActiveBlockChange
}: {
  blocks: ScfIterationBlock[];
  activeBlock: ScfIterationBlock | null;
  onActiveBlockChange: (blockIndex: number) => void;
}) {
  if (blocks.length <= 1) {
    return null;
  }
  return (
    <section className="scf-block-control-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">SCF solve selector</p>
          <h3>Inspect every SCF block parsed from this job</h3>
        </div>
        <label className="scf-block-select">
          <span>Active block</span>
          <select
            aria-label="Active SCF block"
            value={activeBlock?.blockIndex ?? ""}
            onChange={(event) => onActiveBlockChange(Number(event.target.value))}
          >
            {blocks.map((block) => (
              <option key={block.blockIndex} value={block.blockIndex}>
                {scfBlockOptionLabel(block, block.blockIndex === blocks[blocks.length - 1]?.blockIndex)}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="scf-block-chip-row" aria-label="SCF block overview">
        {blocks.map((block) => (
          <button
            type="button"
            key={block.blockIndex}
            className={`scf-block-chip${activeBlock?.blockIndex === block.blockIndex ? " active" : ""}`}
            onClick={() => onActiveBlockChange(block.blockIndex)}
          >
            <strong>Block {block.blockIndex}</strong>
            <span>{block.cycles ?? block.rows.length} cycle(s)</span>
            <small>{block.convergenceSignal || block.algorithms.join(" -> ") || "SCF trace"}</small>
          </button>
        ))}
      </div>
    </section>
  );
}

function ScfConvergenceStory({
  rows,
  blocks,
  activeBlock,
  thresholdRows,
  scf
}: {
  rows: ScfTraceRow[];
  blocks: ScfIterationBlock[];
  activeBlock: ScfIterationBlock | null;
  thresholdRows: ReturnType<typeof buildScfThresholdRows>;
  scf: Record<string, unknown>;
}) {
  const segments = buildScfAlgorithmSegments(rows);
  const finalRow = rows[rows.length - 1] ?? null;
  const finalResidual = finalRow
    ? firstNumber(finalRow.maxGradient, finalRow.diisError, finalRow.rmsDensity, finalRow.deltaEh === null ? null : Math.abs(finalRow.deltaEh))
    : null;
  return (
    <section className="scf-story-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Convergence story</p>
          <h3>{activeBlock ? `Block ${activeBlock.blockIndex} of ${blocks.length || 1}` : "Final SCF block"}</h3>
        </div>
        <span className="quiet-text">
          {finalRow ? `Final iteration ${finalRow.iteration}; residual ${formatScientificNumber(finalResidual, 2)}` : "Trace unavailable"}
        </span>
      </div>
      <div className="scf-story-grid">
        <article className="scf-story-card scf-algorithm-ribbon-card">
          <span>Algorithm phases</span>
          <div className="scf-algorithm-ribbon" aria-label="SCF algorithm phases">
            {segments.length ? segments.map((segment) => (
              <i
                key={`${segment.algorithm}-${segment.start}-${segment.end}`}
                className={`scf-algorithm-segment ${scfCssToken(segment.algorithm)}`}
                style={{ width: `${segment.widthPercent}%` }}
                title={`${segment.algorithm}: iterations ${segment.start}-${segment.end}`}
              >
                {segment.algorithm}
              </i>
            )) : <em>No algorithm phase rows</em>}
          </div>
          <small>{segments.map((segment) => `${segment.algorithm} ${segment.start}-${segment.end}`).join(" / ") || "No DIIS/SOSCF/TRAH markers parsed"}</small>
        </article>
        <article className="scf-story-card">
          <span>Final threshold ratios</span>
          <div className="scf-ratio-spark-list">
            {thresholdRows.map((row) => (
              <div className={`scf-ratio-spark ${row.status}`} key={row.key}>
                <strong>{row.label}</strong>
                <i style={{ width: `${Math.min(100, Math.max(4, Math.log10(row.ratio + 1) * 48))}%` }} />
                <em>{formatNumber(row.ratio, 2, "x")}</em>
              </div>
            ))}
            {!thresholdRows.length && <small>Thresholds not reported for this scope.</small>}
          </div>
        </article>
        <article className="scf-story-card scf-energy-mini-card">
          <span>Energy bookkeeping</span>
          <ScfEnergyMiniPlot scf={scf} />
        </article>
      </div>
    </section>
  );
}

function ScfEnergyMiniPlot({ scf }: { scf: Record<string, unknown> }) {
  const terms = [
    { key: "electronic", label: "Electronic", value: toNumber(scf.electronic_energy_Eh), tone: "negative" },
    { key: "nuclear", label: "Nuclear", value: toNumber(scf.nuclear_repulsion_Eh), tone: "positive" },
    { key: "total", label: "Total", value: firstNumber(scf.total_energy_Eh, scf.final_single_point_energy_Eh), tone: "total" }
  ].filter((term): term is { key: string; label: string; value: number; tone: string } => term.value !== null);
  if (!terms.length) {
    return <small>No energy component balance was parsed.</small>;
  }
  const maxAbs = Math.max(...terms.map((term) => Math.abs(term.value)), 1);
  return (
    <div className="scf-energy-mini-plot" aria-label="SCF energy component balance">
      {terms.map((term) => (
        <div className={`scf-energy-mini-row ${term.tone}`} key={term.key}>
          <strong>{term.label}</strong>
          <i style={{ width: `${Math.max(8, Math.abs(term.value) / maxAbs * 100)}%` }} />
          <em>{formatNumber(term.value, 4, " Eh")}</em>
        </div>
      ))}
      <small>Signed terms share a common absolute scale.</small>
    </div>
  );
}

function ScfQualityGatePanel({ gate }: { gate: ScfQualityGate }) {
  return (
    <section className={`scf-quality-panel ${gate.tone}`}>
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">SCF publication gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className={gate.tone === "good" ? "density-badge good" : gate.tone === "bad" ? "density-badge warn" : "density-badge"}>
          {gate.score}/{gate.maxScore} evidence points
        </span>
      </div>

      <div className="scf-quality-grid">
        <article className="scf-quality-card primary">
          <strong>Recommendation</strong>
          <span>{gate.recommendation}</span>
          <small>{gate.primaryCaveat}</small>
        </article>
        <article className="scf-quality-card">
          <strong>Algorithm regime</strong>
          <span>{gate.algorithmPath}</span>
          <small>{gate.algorithmNote}</small>
        </article>
        <article className="scf-quality-card">
          <strong>Spin contamination</strong>
          <span>{gate.spinLabel}</span>
          <small>{gate.spinNote}</small>
        </article>
        <article className="scf-quality-card">
          <strong>Stability analysis</strong>
          <span>{gate.stabilityLabel}</span>
          <small>{gate.stabilityNote}</small>
        </article>
      </div>

      <div className="scf-quality-evidence-list">
        {gate.evidence.map((row) => (
          <div className={`scf-quality-evidence-row ${row.status}`} key={row.key}>
            <strong>{row.label}</strong>
            <span>{row.value}</span>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>

      <div className="scf-quality-residual-list">
        {gate.residualRows.map((row) => (
          <div className={`scf-quality-residual-row ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <i style={{ width: `${row.widthPercent}%` }} />
            <strong>{row.ratioLabel}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}

function ScfWavefunctionProtocolPanel({
  rows,
  manifest
}: {
  rows: ScfWavefunctionProtocolRow[];
  manifest: ScfWavefunctionProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="scf-protocol-panel wb-panel" aria-label="SCF wavefunction-quality protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">SCF wavefunction-quality protocol</p>
          <h3>Reusable evidence bundle for downstream properties</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-scf-wavefunction-protocol.json", "application/json", manifestText)}>
          Export SCF protocol
        </button>
      </div>
      <span className="quiet-text">
        This records the convergence signal, threshold ratios, algorithm regime, spin contamination, energy bookkeeping, stability/minimum check, downstream property gate, and export handoff.
      </span>
      <div className="scf-protocol-grid">
        {rows.map((row) => (
          <article className={`scf-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ScfDownstreamHandoffPanel({
  rows,
  manifest
}: {
  rows: ScfDownstreamHandoffRow[];
  manifest: ScfDownstreamHandoffManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="scf-handoff-panel wb-panel" aria-label="SCF downstream property handoff matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">SCF downstream handoff matrix</p>
          <h3>Which scientific claims can inherit this wavefunction?</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-scf-downstream-handoff.json", "application/json", manifestText)}>
          Export SCF handoff
        </button>
      </div>
      <span className="quiet-text">
        This matrix separates routine reuse from cases that need stability, spin, UCO/UNO, threshold, or density evidence before downstream interpretation.
      </span>
      <div className="scf-handoff-grid">
        {rows.map((row) => (
          <article className={`scf-handoff-row ${row.status}`} key={row.key}>
            <strong>{row.target}</strong>
            <span>{row.claim}</span>
            <small>{row.currentEvidence}</small>
            <em>{row.requiredEvidence}</em>
            <b>{row.handoff}</b>
          </article>
        ))}
      </div>
    </section>
  );
}

function ScfConvergenceChart({
  rows,
  allBlocks,
  activeBlock,
  convergence,
  thresholdRows
}: {
  rows: ScfTraceRow[];
  allBlocks: ScfIterationBlock[];
  activeBlock: ScfIterationBlock | null;
  convergence: Record<string, unknown>;
  thresholdRows: ReturnType<typeof buildScfThresholdRows>;
}) {
  const [hovered, setHovered] = useState<{ row: ScfTraceRow; seriesLabel: string; value: number; tolerance: number | null } | null>(null);
  if (!rows.length) {
    return (
      <section className="scf-convergence-panel wb-panel">
        <div className="empty-state small">No SCF iteration table was parsed for this output.</div>
      </section>
    );
  }
  const width = 1040;
  const height = 430;
  const pad = { left: 82, right: 42, top: 38, bottom: 72 };
  const series = [
    { key: "delta", label: "|Delta E|", values: rows.map((row) => Math.abs(row.deltaEh ?? 0)), className: "energy", tolerance: toNumber(convergence.energy_tolerance) },
    { key: "rms", label: "RMS density", values: rows.map((row) => row.rmsDensity ?? null), className: "rms", tolerance: toNumber(convergence.rms_density_tolerance) },
    { key: "max", label: "Max density", values: rows.map((row) => row.maxDensity ?? null), className: "max", tolerance: toNumber(convergence.max_density_tolerance) },
    { key: "error", label: "DIIS/gradient", values: rows.map((row) => firstNumber(row.diisError, row.maxGradient)), className: "error", tolerance: firstNumber(convergence.diis_error_tolerance, convergence.orbital_gradient_tolerance) }
  ];
  const allValues = series.flatMap((item) => item.values).filter((value): value is number => value !== null && value > 0);
  const thresholdLines = [
    { label: "TolE", value: toNumber(convergence.energy_tolerance), className: "energy" },
    { label: "TolRMSDens", value: toNumber(convergence.rms_density_tolerance), className: "rms" },
    { label: "TolMaxDens", value: toNumber(convergence.max_density_tolerance), className: "max" },
    { label: "TolDIIS", value: toNumber(convergence.diis_error_tolerance), className: "error" },
    { label: "TolGrad", value: toNumber(convergence.orbital_gradient_tolerance), className: "error" }
  ].filter((item): item is { label: string; value: number; className: string } => item.value !== null && item.value > 0);
  const thresholdValues = thresholdLines.map((line) => line.value);
  const minLog = Math.floor(Math.log10(Math.min(...allValues, ...thresholdValues, 1e-10)));
  const maxLog = Math.ceil(Math.log10(Math.max(...allValues, ...thresholdValues, 1)));
  const xMin = Math.min(...rows.map((row) => row.iteration));
  const xMax = Math.max(...rows.map((row) => row.iteration));
  const xSpan = xMax - xMin || 1;
  const ySpan = maxLog - minLog || 1;
  const xScale = (iteration: number) => pad.left + ((iteration - xMin) / xSpan) * (width - pad.left - pad.right);
  const yScale = (value: number) => height - pad.bottom - ((Math.log10(Math.max(value, 10 ** minLog)) - minLog) / ySpan) * (height - pad.top - pad.bottom);
  const yTicks = buildIntegerTicks(minLog, maxLog, 7);
  const xTicks = buildLinearTicks(xMin, xMax, Math.min(8, rows.length));
  const exportRows = buildScfTraceExportRows(rows, thresholdRows, activeBlock);
  const previousBlocks = allBlocks.filter((block) => block.blockIndex !== activeBlock?.blockIndex && block.rows.length > 1).slice(-5);
  const readout = hovered
    ? scfPointReadout(hovered.row, hovered.seriesLabel, hovered.value, hovered.tolerance)
    : activeBlock
      ? `Block ${activeBlock.blockIndex}: ${rows.length} plotted iteration row(s); hover or tab through points for residuals, algorithm phase, energy, damping, and timing.`
      : `Showing ${rows.length} plotted SCF iteration row(s); hover or tab through points for point-level details.`;
  return (
    <section className="scf-convergence-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">SCF convergence trace</p>
          <h3>Residuals by iteration and algorithm phase</h3>
        </div>
        <div className="scf-chart-actions">
          <button type="button" onClick={() => downloadSvgElement("scfConvergenceChart", "orca-scf-convergence.svg")}>
            Export SVG
          </button>
          <button type="button" onClick={() => downloadCsv("orca-scf-convergence-points.csv", exportRows, Object.keys(exportRows[0] ?? {}))}>
            Export points
          </button>
        </div>
      </div>
      <svg id="scfConvergenceChart" className="scf-convergence-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="SCF convergence residual trace">
        <rect className="chart-bg" width={width} height={height} />
        {yTicks.map((tick) => {
          const y = yScale(10 ** tick);
          return (
            <g key={`y-${tick}`} className="scf-axis-tick y">
              <line className="grid-line" x1={pad.left} x2={width - pad.right} y1={y} y2={y} />
              <text x={pad.left - 12} y={y + 4} textAnchor="end">{formatPowerOfTen(tick)}</text>
            </g>
          );
        })}
        {xTicks.map((tick) => {
          const x = xScale(tick);
          return (
            <g key={`x-${tick}`} className="scf-axis-tick x">
              <line className="grid-line vertical" x1={x} x2={x} y1={pad.top} y2={height - pad.bottom} />
              <text x={x} y={height - pad.bottom + 28} textAnchor="middle">{formatTickNumber(tick)}</text>
            </g>
          );
        })}
        <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
        {thresholdLines.map((line) => {
          const y = yScale(line.value);
          return (
            <g key={`${line.label}-${line.value}`} className={`scf-threshold-line ${line.className}`}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} />
              <text x={width - pad.right - 6} y={y - 5} textAnchor="end">{line.label} {formatScientificNumber(line.value, 1)}</text>
            </g>
          );
        })}
        {previousBlocks.map((block) => {
          const blockPoints = block.rows
            .map((row) => {
              const value = firstNumber(row.maxGradient, row.diisError, row.maxDensity, row.rmsDensity, Math.abs(row.deltaEh ?? 0));
              return value !== null && value > 0 ? `${xScale(row.iteration)},${yScale(value)}` : "";
            })
            .filter(Boolean)
            .join(" ");
          return blockPoints ? <polyline key={`context-${block.blockIndex}`} className="scf-context-line" points={blockPoints} /> : null;
        })}
        {series.map((item) => {
          const points = rows
            .map((row, index) => {
              const value = item.values[index];
              return value !== null && value > 0 ? `${xScale(row.iteration)},${yScale(value)}` : "";
            })
            .filter(Boolean)
            .join(" ");
          return points ? <polyline key={item.key} className={`scf-trace-line ${item.className}`} points={points} /> : null;
        })}
        {series.flatMap((item) => rows.map((row, index) => {
          const value = item.values[index];
          if (value === null || value <= 0) {
            return null;
          }
          return (
            <circle
              key={`${item.key}-${row.blockIndex ?? activeBlock?.blockIndex ?? "block"}-${row.iteration}`}
              className={`scf-trace-point ${item.className} ${scfCssToken(row.algorithm)}`}
              cx={xScale(row.iteration)}
              cy={yScale(value)}
              r={hovered?.row === row && hovered.seriesLabel === item.label ? 6.8 : 4.6}
              tabIndex={0}
              role="img"
              aria-label={scfPointReadout(row, item.label, value, item.tolerance)}
              onMouseEnter={() => setHovered({ row, seriesLabel: item.label, value, tolerance: item.tolerance })}
              onMouseLeave={() => setHovered(null)}
              onFocus={() => setHovered({ row, seriesLabel: item.label, value, tolerance: item.tolerance })}
              onBlur={() => setHovered(null)}
            />
          );
        }))}
        <text className="axis-title" x={width / 2} y={height - 18} textAnchor="middle">SCF iteration</text>
        <text className="axis-title vertical-title" x={22} y={height / 2} textAnchor="middle" transform={`rotate(-90 22 ${height / 2})`}>absolute residual / change</text>
      </svg>
      <div className="scf-legend-row">
        {series.map((item) => <span key={item.key} className={item.className}>{item.label}</span>)}
        {previousBlocks.length > 0 && <span className="context">previous block context</span>}
      </div>
      <div className="plot-readout scf-point-readout">{readout}</div>
    </section>
  );
}

function ScfThresholdAudit({
  rows,
  signal
}: {
  rows: ReturnType<typeof buildScfThresholdRows>;
  signal: string;
}) {
  if (!rows.length) {
    return null;
  }
  return (
    <section className="scf-threshold-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Threshold audit</p>
          <h3>Printed final criteria versus tolerances</h3>
        </div>
        <span className="quiet-text">{signal !== "N/A" ? signal : "SCF signal unavailable"}</span>
      </div>
      <div className="scf-threshold-grid">
        {rows.map((row) => (
          <article className={`scf-threshold-card ${row.status}`} key={row.key}>
            <strong>{row.label}</strong>
            <span>{formatScientificNumber(row.value, 3)}</span>
            <small>tol {formatScientificNumber(row.tolerance, 3)} | ratio {formatNumber(row.ratio, 2, "x")}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ScfAlgorithmEvents({
  events,
  summary
}: {
  events: Record<string, unknown>[];
  summary: Record<string, unknown>;
}) {
  return (
    <section className="scf-event-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Algorithm path</p>
          <h3>{shortValue(getArray(summary.algorithms).join(" -> ") || "SCF algorithm path")}</h3>
        </div>
      </div>
      <div className="scf-event-chip-row">
        {events.slice(0, 12).map((event, index) => (
          <span className="scf-event-chip" key={`${shortValue(event.event)}-${index}`}>
            {shortValue(event.event)}{event.after_iteration !== undefined ? ` @ ${shortValue(event.after_iteration)}` : ""}
          </span>
        ))}
        {!events.length && <span className="scf-event-chip muted">No algorithm transition markers parsed</span>}
      </div>
    </section>
  );
}

function ScfEnergyDecomposition({ scf }: { scf: Record<string, unknown> }) {
  const rows = [
    ["Total SCF", firstNumber(scf.total_energy_Eh, scf.final_single_point_energy_Eh)],
    ["Electronic", scf.electronic_energy_Eh],
    ["Nuclear repulsion", scf.nuclear_repulsion_Eh],
    ["One-electron", scf.one_electron_energy_Eh],
    ["Two-electron", scf.two_electron_energy_Eh],
    ["Kinetic", scf.kinetic_energy_Eh],
    ["Potential", scf.potential_energy_Eh]
  ].map(([label, value]) => ({ label: String(label), value: toNumber(value) })).filter((row) => row.value !== null);
  if (!rows.length) {
    return null;
  }
  const magnitudes = rows.map((row) => Math.abs(row.value ?? 0));
  const max = Math.max(...magnitudes, 1);
  return (
    <section className="scf-energy-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Energy decomposition</p>
          <h3>SCF energy components and virial balance</h3>
        </div>
        <span className={scfVirialTone(toNumber(scf.virial_ratio)) === "good" ? "density-badge good" : "density-badge warn"}>
          virial {formatNullableNumber(scf.virial_ratio, 5)}
        </span>
      </div>
      <div className="scf-energy-list">
        {rows.map((row) => (
          <div className={`scf-energy-row ${(row.value ?? 0) < 0 ? "negative" : "positive"}`} key={row.label}>
            <strong>{row.label}</strong>
            <i style={{ width: `${Math.max(3, (Math.abs(row.value ?? 0) / max) * 100)}%` }} />
            <span>{formatNumber(row.value, 8, " Eh")}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

function ScfDftSpinPanel({
  scf,
  dft
}: {
  scf: Record<string, unknown>;
  dft: Record<string, unknown>;
}) {
  const cards = [
    ["N alpha", dft.N_alpha, "alpha electrons"],
    ["N beta", dft.N_beta, "beta electrons"],
    ["N total", dft.N_total, "integrated density"],
    ["E(XC)", dft.E_xc_Eh, "exchange-correlation"],
    ["E(C,NL)", firstNumber(dft.E_nl_Eh, scf.nl_dispersion_energy_Eh), "nonlocal/dispersion"],
    ["<S^2>", scf.s_squared, `ideal ${shortValue(scf.s_squared_ideal)}`],
    ["Spin contamination", scf.spin_contamination, "<S^2> - ideal"]
  ].filter(([, value]) => value !== undefined && value !== null && value !== "");
  if (!cards.length) {
    return null;
  }
  return (
    <section className="scf-spin-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">DFT and spin diagnostics</p>
          <h3>Electron counts, exchange-correlation, and spin expectation</h3>
        </div>
      </div>
      <div className="scf-spin-grid">
        {cards.map(([label, value, detail]) => (
          <article className="scf-spin-card" key={String(label)}>
            <strong>{String(label)}</strong>
            <span>{typeof value === "number" ? formatScientificNumber(value, 5) : shortValue(value)}</span>
            <small>{String(detail)}</small>
          </article>
        ))}
      </div>
    </section>
  );
}


function buildScfIterationBlocks(scf: Record<string, unknown>): ScfIterationBlock[] {
  const rawBlocks = getArray(scf.scf_iteration_blocks).filter(isPlainObject);
  if (!rawBlocks.length) {
    // A legacy file summary can retain its trace without inventing a block 1.
    return [];
  }
  return rawBlocks
    .map((block, index): ScfIterationBlock | null => {
      const blockIndex = toNumber(block.block_index) ?? index + 1;
      const rows = buildScfTraceRowsFromRaw(getArray(block.rows).filter(isPlainObject), blockIndex);
      if (!rows.length) {
        return null;
      }
      const finalRow = getRecord(block.final_row);
      const algorithms = getArray(block.algorithms)
        .map(shortValue)
        .filter((value) => value !== "N/A");
      return {
        blockIndex,
        rows,
        events: getArray(block.events).filter(isPlainObject),
        algorithms: algorithms.length ? algorithms : Array.from(new Set(rows.map((row) => row.algorithm).filter(Boolean))),
        convergenceSignal: shortValue(block.convergence_signal),
        cycles: toNumber(block.cycles) ?? rows.length,
        lineStart: toNumber(block.line_start) ?? rows[0]?.line ?? null,
        lineEnd: toNumber(block.line_end) ?? rows[rows.length - 1]?.line ?? null,
        finalIteration: toNumber(finalRow.iteration) ?? rows[rows.length - 1]?.iteration ?? null
      };
    })
    .filter((block): block is ScfIterationBlock => block !== null);
}

function buildScfTraceRows(scf: Record<string, unknown>): ScfTraceRow[] {
  const summary = getRecord(scf.scf_algorithm_summary);
  return buildScfTraceRowsFromRaw(
    getArray(scf.scf_iterations).filter(isPlainObject),
    toNumber(summary.final_block_index)
  );
}

function buildScfTraceRowsFromRaw(rawRows: Record<string, unknown>[], blockIndex: number | null): ScfTraceRow[] {
  return rawRows
    .filter(isPlainObject)
    .map((row) => {
      const iteration = toNumber(row.iteration);
      if (iteration === null) {
        return null;
      }
      return {
        iteration,
        energyEh: toNumber(row.energy_Eh),
        deltaEh: toNumber(row.delta_Eh),
        rmsDensity: toNumber(row.rms_density_change),
        maxDensity: toNumber(row.max_density_change),
        diisError: toNumber(row.diis_error),
        maxGradient: toNumber(row.max_orbital_gradient),
        damping: toNumber(row.damping),
        timeSeconds: toNumber(row.time_seconds),
        algorithm: shortValue(row.algorithm),
        line: toNumber(row.line),
        blockIndex
      };
    })
    .filter((row): row is NonNullable<typeof row> => row !== null);
}

function buildScfThresholdRows(convergence: Record<string, unknown>) {
  const pairs = [
    ["energy", "Energy change", convergence.last_energy_change, convergence.energy_tolerance],
    ["max-density", "Max density", convergence.last_max_density_change, convergence.max_density_tolerance],
    ["rms-density", "RMS density", convergence.last_rms_density_change, convergence.rms_density_tolerance],
    ["diis", "DIIS error", convergence.last_diis_error, convergence.diis_error_tolerance],
    ["gradient", "Orbital gradient", convergence.last_orbital_gradient, convergence.orbital_gradient_tolerance],
    ["rotation", "Orbital rotation", convergence.last_orbital_rotation, convergence.orbital_rotation_tolerance]
  ];
  return pairs
    .map(([key, label, rawValue, rawTolerance]) => {
      const value = toNumber(rawValue);
      const tolerance = toNumber(rawTolerance);
      if (value === null || tolerance === null || tolerance === 0) {
        return null;
      }
      const ratio = Math.abs(value) / Math.abs(tolerance);
      return {
        key: String(key),
        label: String(label),
        value,
        tolerance,
        ratio,
        status: ratio <= 1 ? "pass" : "open"
      };
    })
    .filter((row): row is NonNullable<typeof row> => row !== null);
}

function buildScfAlgorithmSegments(rows: ScfTraceRow[]) {
  if (!rows.length) {
    return [];
  }
  const segments: Array<{ algorithm: string; start: number; end: number; count: number; widthPercent: number }> = [];
  let current = {
    algorithm: rows[0].algorithm || "SCF",
    start: rows[0].iteration,
    end: rows[0].iteration,
    count: 1,
    widthPercent: 0
  };
  for (const row of rows.slice(1)) {
    const algorithm = row.algorithm || "SCF";
    if (algorithm === current.algorithm) {
      current.end = row.iteration;
      current.count += 1;
    } else {
      segments.push(current);
      current = { algorithm, start: row.iteration, end: row.iteration, count: 1, widthPercent: 0 };
    }
  }
  segments.push(current);
  return segments.map((segment) => ({
    ...segment,
    widthPercent: Math.max(8, (segment.count / rows.length) * 100)
  }));
}

function buildScfTraceExportRows(
  rows: ScfTraceRow[],
  thresholdRows: ReturnType<typeof buildScfThresholdRows>,
  activeBlock: ScfIterationBlock | null
) {
  const thresholdByKey = new Map(thresholdRows.map((row) => [row.key, row]));
  const finalRow = rows[rows.length - 1] ?? null;
  return rows.map((row) => ({
    block_index: activeBlock?.blockIndex ?? row.blockIndex,
    iteration: row.iteration,
    algorithm: row.algorithm,
    line: row.line,
    energy_Eh: row.energyEh,
    delta_Eh: row.deltaEh,
    abs_delta_Eh: row.deltaEh !== null ? Math.abs(row.deltaEh) : null,
    rms_density_change: row.rmsDensity,
    max_density_change: row.maxDensity,
    diis_error: row.diisError,
    max_orbital_gradient: row.maxGradient,
    damping: row.damping,
    time_seconds: row.timeSeconds,
    is_final_row: finalRow === row,
    final_energy_ratio: thresholdByKey.get("energy")?.ratio ?? null,
    final_max_density_ratio: thresholdByKey.get("max-density")?.ratio ?? null,
    final_rms_density_ratio: thresholdByKey.get("rms-density")?.ratio ?? null,
    final_diis_ratio: thresholdByKey.get("diis")?.ratio ?? null,
    final_gradient_ratio: thresholdByKey.get("gradient")?.ratio ?? null,
    final_rotation_ratio: thresholdByKey.get("rotation")?.ratio ?? null
  }));
}

function scfPointReadout(row: ScfTraceRow, seriesLabel: string, value: number, tolerance: number | null) {
  const ratio = tolerance !== null && tolerance > 0 ? Math.abs(value) / Math.abs(tolerance) : null;
  return [
    `Iter ${row.iteration}`,
    `series ${seriesLabel} ${formatScientificNumber(value, 3)}`,
    ratio !== null ? `ratio ${formatNumber(ratio, 2, "x tolerance")}` : "",
    `algorithm ${row.algorithm}`,
    `E ${formatNumber(row.energyEh, 10, " Eh")}`,
    `DeltaE ${formatScientificNumber(row.deltaEh, 3)} Eh`,
    `RMS density ${formatScientificNumber(row.rmsDensity, 3)}`,
    `Max density ${formatScientificNumber(row.maxDensity, 3)}`,
    row.diisError !== null ? `DIIS ${formatScientificNumber(row.diisError, 3)}` : "",
    row.maxGradient !== null ? `orbital gradient ${formatScientificNumber(row.maxGradient, 3)}` : "",
    row.damping !== null ? `damping ${formatNumber(row.damping, 3, "")}` : "",
    row.timeSeconds !== null ? `time ${formatNumber(row.timeSeconds, 2, " s")}` : ""
  ].filter(Boolean).join("; ");
}

function buildIntegerTicks(minValue: number, maxValue: number, maxTicks: number) {
  if (maxValue < minValue) {
    return [];
  }
  const span = maxValue - minValue;
  const step = Math.max(1, Math.ceil(span / Math.max(1, maxTicks - 1)));
  const ticks: number[] = [];
  for (let value = minValue; value <= maxValue; value += step) {
    ticks.push(value);
  }
  if (ticks[ticks.length - 1] !== maxValue) {
    ticks.push(maxValue);
  }
  return ticks;
}

function buildLinearTicks(minValue: number, maxValue: number, maxTicks: number) {
  if (!Number.isFinite(minValue) || !Number.isFinite(maxValue)) {
    return [];
  }
  if (minValue === maxValue) {
    return [minValue];
  }
  const span = maxValue - minValue;
  const step = Math.max(1, Math.ceil(span / Math.max(1, maxTicks - 1)));
  const ticks: number[] = [];
  for (let value = Math.ceil(minValue); value <= maxValue; value += step) {
    ticks.push(value);
  }
  if (!ticks.includes(maxValue)) {
    ticks.push(maxValue);
  }
  return ticks;
}

function formatPowerOfTen(power: number) {
  return power === 0 ? "1" : `1e${power}`;
}

function formatTickNumber(value: number) {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

function scfCssToken(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "-") || "scf";
}

function scfBlockOptionLabel(block: ScfIterationBlock, isFinal: boolean) {
  const algorithm = block.algorithms.join(" -> ") || "SCF";
  return `Block ${block.blockIndex}${isFinal ? " (final)" : ""} - ${block.cycles ?? block.rows.length} cycle(s), ${algorithm}`;
}

function buildScfQualityGate(
  scf: Record<string, unknown>,
  rows: ReturnType<typeof buildScfTraceRows>,
  thresholdRows: ReturnType<typeof buildScfThresholdRows>,
  events: Record<string, unknown>[],
  algorithmSummary: Record<string, unknown>,
  dft: Record<string, unknown>
): ScfQualityGate {
  const algorithms = getArray(algorithmSummary.algorithms)
    .map(shortValue)
    .filter((value) => value !== "N/A");
  const algorithmPath = algorithms.length ? algorithms.join(" -> ") : "algorithm path not parsed";
  const finalRow = rows[rows.length - 1] ?? null;
  const openThresholds = thresholdRows.filter((row) => row.status === "open");
  const scfCycles = toNumber(scf.scf_cycles);
  const convergenceSignal = shortValue(algorithmSummary.convergence_signal);
  const hasConvergenceFlag = scfCycles !== null || convergenceSignal !== "N/A";
  const spinContamination = toNumber(scf.spin_contamination);
  const sSquared = toNumber(scf.s_squared);
  const idealS2 = toNumber(scf.s_squared_ideal);
  const nAlpha = toNumber(dft.N_alpha);
  const nBeta = toNumber(dft.N_beta);
  const electronSpinImbalance = nAlpha !== null && nBeta !== null ? Math.abs(nAlpha - nBeta) : null;
  const totalEnergy = firstNumber(scf.total_energy_Eh, scf.final_single_point_energy_Eh);
  const electronicEnergy = toNumber(scf.electronic_energy_Eh);
  const nuclearRepulsion = toNumber(scf.nuclear_repulsion_Eh);
  const energyClosure = totalEnergy !== null && electronicEnergy !== null && nuclearRepulsion !== null
    ? Math.abs(totalEnergy - (electronicEnergy + nuclearRepulsion))
    : null;
  const virialRatio = toNumber(scf.virial_ratio);
  const stabilityText = Object.entries(scf)
    .filter(([key]) => /stabil/i.test(key))
    .map(([key, value]) => `${key}: ${shortValue(value)}`)
    .join("; ");
  const hasStabilityEvidence = Boolean(stabilityText);
  const stableEvidence = hasStabilityEvidence && /stable|minimum|positive/i.test(stabilityText) && !/unstable|negative/i.test(stabilityText);
  const eventText = events.map((event) => shortValue(event.event)).join("; ");
  const usedSoscf = algorithms.some((algorithm) => /soscf/i.test(algorithm)) || /soscf/i.test(eventText);
  const usedTrah = algorithms.some((algorithm) => /trah/i.test(algorithm)) || /trah/i.test(eventText);

  const spinStatus: ScfQualityEvidenceStatus =
    spinContamination !== null
      ? Math.abs(spinContamination) <= 0.1 ? "pass" : "warn"
      : electronSpinImbalance !== null
        ? electronSpinImbalance < 1e-5 ? "pass" : "warn"
        : "missing";
  const spinLabel = spinContamination !== null
    ? `${formatScientificNumber(spinContamination, 2)} <S^2>-ideal`
    : electronSpinImbalance !== null
      ? `${formatNumber(electronSpinImbalance, 3, "")} alpha-beta`
      : "not parsed";
  const spinNote = spinContamination !== null
    ? `parsed <S^2> ${formatNullableNumber(sSquared, 5)} against ideal ${formatNullableNumber(idealS2, 5)}`
    : electronSpinImbalance !== null && electronSpinImbalance < 1e-5
      ? "closed-shell electron count; explicit <S^2> not printed"
      : "open-shell or broken-symmetry claims need <S^2>, UCO/UNO, and spin populations";

  const energyStatus: ScfQualityEvidenceStatus =
    energyClosure !== null
      ? energyClosure <= 1e-6 ? "pass" : "warn"
      : totalEnergy !== null ? "warn" : "missing";
  const stabilityStatus: ScfQualityEvidenceStatus = stableEvidence ? "pass" : hasStabilityEvidence ? "warn" : "missing";

  const evidence: ScfQualityEvidenceRow[] = [
    {
      key: "trace",
      label: "Iteration trace",
      status: rows.length >= 3 ? "pass" : rows.length ? "warn" : "missing",
      value: rows.length ? `${rows.length} rows` : "absent",
      detail: finalRow ? `final ${finalRow.algorithm} iteration ${formatNullableNumber(finalRow.iteration, 0)}` : "SCF history not available"
    },
    {
      key: "thresholds",
      label: "Threshold audit",
      status: thresholdRows.length >= 4 && !openThresholds.length ? "pass" : thresholdRows.length ? "warn" : "missing",
      value: thresholdRows.length ? `${thresholdRows.length - openThresholds.length}/${thresholdRows.length} pass` : "absent",
      detail: !thresholdRows.length ? "Thresholds not reported for this scope" : openThresholds.length ? `${openThresholds.map((row) => row.label).join(", ")} above tolerance` : "reported criteria within parsed tolerances"
    },
    {
      key: "convergence",
      label: "Convergence signal",
      status: hasConvergenceFlag ? "pass" : "missing",
      value: scfCycles !== null ? `${scfCycles} cycles` : convergenceSignal,
      detail: convergenceSignal !== "N/A" ? convergenceSignal : "SCF CONVERGED marker not parsed"
    },
    {
      key: "algorithm",
      label: "Algorithm regime",
      status: algorithms.length ? "pass" : "missing",
      value: algorithmPath,
      detail: usedTrah ? "TRAH/AutoTRAH marker present" : usedSoscf ? "DIIS to SOSCF trailing-convergence path" : "DIIS-style residual minimization"
    },
    {
      key: "energy",
      label: "Energy bookkeeping",
      status: energyStatus,
      value: energyClosure !== null ? formatScientificNumber(energyClosure, 2) : formatNumber(totalEnergy, 8, " Eh"),
      detail: energyClosure !== null ? "|Etotal - (Eelec + Enuc)| Eh" : "component closure needs electronic and nuclear terms"
    },
    {
      key: "spin",
      label: "Spin expectation",
      status: spinStatus,
      value: spinLabel,
      detail: spinNote
    },
    {
      key: "stability",
      label: "Minimum-character evidence",
      status: stabilityStatus,
      value: hasStabilityEvidence ? (stableEvidence ? "stable" : "check") : "not parsed",
      detail: hasStabilityEvidence ? stabilityText : "convergence gives a stationary point; stability analysis is separate evidence"
    }
  ];

  const score = evidence.reduce((total, row) => total + (row.status === "pass" ? 1 : row.status === "warn" ? 0.5 : 0), 0);
  const maxScore = evidence.length;
  const tone: ScfQualityTone = openThresholds.length || spinStatus === "warn" ? "bad" : thresholdRows.length > 0 && score >= maxScore - 1.5 ? "good" : "warn";
  const verdict = tone === "good"
    ? "SCF evidence supports downstream interpretation, with stability caveat"
    : tone === "bad"
      ? "SCF evidence is not publication-ready"
      : "SCF evidence is partially ready";
  const recommendation = openThresholds.length
    ? `Tighten/restart before using properties: ${openThresholds.map((row) => row.label).join(", ")} remain open.`
    : spinStatus === "warn"
      ? "Resolve spin-state evidence before assigning chemical state or local spins."
      : hasStabilityEvidence
        ? "Use this as the wavefunction-quality record and keep the stability result with exports."
        : "Use for routine inspection; add stability analysis for open-shell, diradical, transition-metal, or benchmark claims.";
  const primaryCaveat = virialRatio !== null
    ? `Virial ratio ${formatNullableNumber(virialRatio, 5)}; convergence does not prove global electronic state.`
    : "Convergence does not prove global electronic state or minimum character.";
  const algorithmNote = usedTrah
    ? "Robust trust-region machinery appears in the SCF path; keep event markers with the result."
    : usedSoscf
      ? "SOSCF is useful for final trailing convergence after DIIS residuals are already small."
      : algorithms.length ? "DIIS residual behavior should be read together with the threshold ratios." : "No algorithm markers were parsed.";
  const stabilityLabel = hasStabilityEvidence ? (stableEvidence ? "stability parsed" : "stability flagged") : "not demonstrated";
  const stabilityNote = hasStabilityEvidence
    ? stabilityText
    : "A converged SCF is a stationary solution; stability analysis checks whether it is a true minimum.";
  const residualRows: ScfQualityResidualRow[] = thresholdRows.map((row) => ({
    key: row.key,
    label: row.label,
    status: row.status as "pass" | "open",
    ratioLabel: `${formatNumber(row.ratio, 2, "x")}`,
    widthPercent: clamp(Math.sqrt(Math.max(row.ratio, 1e-6)) * 45, 5, 100)
  }));

  return {
    tone,
    score: Math.round(score * 10) / 10,
    maxScore,
    verdict,
    recommendation,
    primaryCaveat,
    algorithmPath,
    algorithmNote,
    spinLabel,
    spinNote,
    stabilityLabel,
    stabilityNote,
    evidence,
    residualRows
  };
}

function buildScfWavefunctionProtocolRows(
  scf: Record<string, unknown>,
  rows: ReturnType<typeof buildScfTraceRows>,
  thresholdRows: ReturnType<typeof buildScfThresholdRows>,
  events: Record<string, unknown>[],
  algorithmSummary: Record<string, unknown>,
  dft: Record<string, unknown>,
  gate: ScfQualityGate
): ScfWavefunctionProtocolRow[] {
  const convergence = getRecord(scf.scf_convergence);
  const algorithms = getArray(algorithmSummary.algorithms)
    .map(shortValue)
    .filter((value) => value !== "N/A");
  const algorithmPath = algorithms.length ? algorithms.join(" -> ") : "algorithm path not parsed";
  const eventText = events.map((event) => shortValue(event.event)).join("; ");
  const usedDamping = rows.some((row) => row.damping !== null && row.damping > 0) || /damp/i.test(eventText);
  const usedSoscf = algorithms.some((algorithm) => /soscf/i.test(algorithm)) || /soscf/i.test(eventText);
  const usedTrah = algorithms.some((algorithm) => /trah/i.test(algorithm)) || /trah/i.test(eventText);
  const openThresholds = thresholdRows.filter((row) => row.status === "open");
  const worstThreshold = thresholdRows.slice().sort((left, right) => right.ratio - left.ratio)[0] ?? null;
  const convergenceSignal = shortValue(algorithmSummary.convergence_signal);
  const scfCycles = toNumber(scf.scf_cycles);
  const finalIteration = toNumber(algorithmSummary.final_iteration);
  const blockCount = toNumber(algorithmSummary.block_count);
  const convCheckMode = shortValue(convergence.conv_check_mode ?? convergence.ConvCheckMode ?? scf.conv_check_mode ?? scf.ConvCheckMode);
  const convForced = shortValue(convergence.conv_forced ?? convergence.ConvForced ?? scf.conv_forced ?? scf.ConvForced);
  const spinEvidence = gate.evidence.find((row) => row.key === "spin");
  const energyEvidence = gate.evidence.find((row) => row.key === "energy");
  const stabilityEvidence = gate.evidence.find((row) => row.key === "stability");
  const thresholdEvidence = gate.evidence.find((row) => row.key === "thresholds");
  const hasConvergenceFlag = scfCycles !== null || convergenceSignal !== "N/A";
  const spinContamination = toNumber(scf.spin_contamination);
  const sSquared = toNumber(scf.s_squared);
  const idealS2 = toNumber(scf.s_squared_ideal);
  const nAlpha = toNumber(dft.N_alpha);
  const nBeta = toNumber(dft.N_beta);
  const totalEnergy = firstNumber(scf.total_energy_Eh, scf.final_single_point_energy_Eh);
  const electronicEnergy = toNumber(scf.electronic_energy_Eh);
  const nuclearRepulsion = toNumber(scf.nuclear_repulsion_Eh);
  const energyClosure = scfEnergyClosureEh(scf);
  const stabilityText = scfStabilityEvidenceText(scf);
  const downstreamReady = hasConvergenceFlag && thresholdRows.length > 0 && !openThresholds.length && totalEnergy !== null && gate.tone !== "bad";

  return [
    {
      key: "convergence-signal",
      label: "Convergence signal",
      status: hasConvergenceFlag ? "pass" : "missing",
      value: scfCycles !== null ? `${formatNullableNumber(scfCycles, 0)} cycle(s)` : convergenceSignal,
      detail: `${convergenceSignal !== "N/A" ? convergenceSignal : "SCF convergence marker not parsed"}${convCheckMode !== "N/A" ? `; ConvCheckMode ${convCheckMode}` : ""}${convForced !== "N/A" ? `; ConvForced ${convForced}` : ""}.`
    },
    {
      key: "threshold-ratios",
      label: "Threshold ratios",
      status: thresholdEvidence?.status ?? (thresholdRows.length ? "warn" : "missing"),
      value: thresholdRows.length ? `${thresholdRows.length - openThresholds.length}/${thresholdRows.length} pass` : "not parsed",
      detail: worstThreshold
        ? `Worst ratio ${worstThreshold.label} ${formatNumber(worstThreshold.ratio, 2, "x")}; ORCA prints separate energy, density, DIIS, gradient, and rotation criteria.`
        : "Without printed residual tolerances, a scalar energy alone is not a complete SCF audit."
    },
    {
      key: "algorithm-regime",
      label: "Algorithm regime",
      status: algorithms.length ? "pass" : "missing",
      value: algorithmPath,
      detail: usedTrah
        ? "TRAH/AutoTRAH evidence present; keep event markers with the final wavefunction."
        : usedSoscf
          ? "DIIS/SOSCF path: read SOSCF as a trailing-convergence phase, not an independent chemical result."
          : usedDamping
            ? "Damping appears in the trace; interpret it as early-stage convergence aid before DIIS/SOSCF."
            : "DIIS-style residual minimization should be judged with threshold ratios and trace shape."
    },
    {
      key: "spin-contamination",
      label: "Spin contamination",
      status: spinEvidence?.status ?? "missing",
      value: gate.spinLabel,
      detail: spinContamination !== null
        ? `<S^2> ${formatNullableNumber(sSquared, 5)} vs ideal ${formatNullableNumber(idealS2, 5)}; for open-shell systems keep UCO/UNO and spin populations nearby.`
        : nAlpha !== null || nBeta !== null
          ? `Electron count Nalpha ${formatNullableNumber(nAlpha, 3)} / Nbeta ${formatNullableNumber(nBeta, 3)}; explicit <S^2> was not parsed.`
          : "Spin-state assignments need <S^2>, UCO/UNO, and atom-resolved spin evidence."
    },
    {
      key: "energy-bookkeeping",
      label: "Energy bookkeeping",
      status: energyEvidence?.status ?? (totalEnergy !== null ? "warn" : "missing"),
      value: energyClosure !== null ? `closure ${formatScientificNumber(energyClosure, 2)} Eh` : formatNumber(totalEnergy, 8, " Eh"),
      detail: electronicEnergy !== null && nuclearRepulsion !== null
        ? `Eelec ${formatNumber(electronicEnergy, 8, " Eh")} + Enuc ${formatNumber(nuclearRepulsion, 8, " Eh")}; virial ${formatNullableNumber(scf.virial_ratio, 5)}.`
        : "Keep total energy, electronic energy, nuclear repulsion, and virial together when available."
    },
    {
      key: "stability-minimum",
      label: "Stability/minimum check",
      status: stabilityEvidence?.status ?? "missing",
      value: gate.stabilityLabel,
      detail: stabilityText || "Convergence is stationary-point evidence; SCF stability analysis is the local-minimum check."
    },
    {
      key: "downstream-property-gate",
      label: "Downstream property gate",
      status: downstreamReady ? "pass" : hasConvergenceFlag ? "warn" : "missing",
      value: downstreamReady ? "properties usable with caveats" : "hold or review properties",
      detail: openThresholds.length
        ? `Do not use downstream properties as final while ${openThresholds.map((row) => row.label).join(", ")} remain above tolerance.`
        : "ORCA treats non-converged wavefunctions as unsafe for properties and numerical follow-up; keep this gate with every property view."
    },
    {
      key: "export-handoff",
      label: "Export handoff",
      status: rows.length || thresholdRows.length ? "pass" : "warn",
      value: "protocol JSON + trace/table",
      detail: `Export this protocol with the SCF trace, threshold audit, energy rows, spin panel, and original ORCA Parser payload; ${formatNullableNumber(blockCount, 0)} block(s), final iteration ${formatNullableNumber(finalIteration, 0)}.`
    }
  ];
}

function buildScfDownstreamHandoffRows(
  scf: Record<string, unknown>,
  rows: ReturnType<typeof buildScfTraceRows>,
  thresholdRows: ReturnType<typeof buildScfThresholdRows>,
  events: Record<string, unknown>[],
  algorithmSummary: Record<string, unknown>,
  dft: Record<string, unknown>,
  gate: ScfQualityGate
): ScfDownstreamHandoffRow[] {
  const openThresholds = thresholdRows.filter((row) => row.status === "open");
  const convergenceSignal = shortValue(algorithmSummary.convergence_signal);
  const hasConvergenceFlag = toNumber(scf.scf_cycles) !== null || convergenceSignal !== "N/A";
  const thresholdReady = hasConvergenceFlag && thresholdRows.length > 0 && !openThresholds.length;
  const stabilityRow = gate.evidence.find((row) => row.key === "stability");
  const spinRow = gate.evidence.find((row) => row.key === "spin");
  const traceRow = gate.evidence.find((row) => row.key === "trace");
  const energyRow = gate.evidence.find((row) => row.key === "energy");
  const algorithms = getArray(algorithmSummary.algorithms)
    .map(shortValue)
    .filter((value) => value !== "N/A");
  const eventText = events.map((event) => shortValue(event.event)).join("; ");
  const algorithmEvidence = algorithms.length ? algorithms.join(" -> ") : eventText || "algorithm path not parsed";
  const spinContamination = toNumber(scf.spin_contamination);
  const nAlpha = toNumber(dft.N_alpha);
  const nBeta = toNumber(dft.N_beta);
  const spinEvidence = spinContamination !== null
    ? `${gate.spinLabel}; ${gate.spinNote}`
    : nAlpha !== null || nBeta !== null
      ? `Nalpha ${formatNullableNumber(nAlpha, 3)} / Nbeta ${formatNullableNumber(nBeta, 3)}; explicit <S^2> not parsed`
      : "spin expectation evidence not parsed";
  const thresholdEvidence = thresholdRows.length
    ? `${thresholdRows.length - openThresholds.length}/${thresholdRows.length} criteria pass`
    : "threshold ratios not parsed";
  const stabilityEvidence = stabilityRow?.status === "pass"
    ? gate.stabilityNote
    : stabilityRow?.status === "warn"
      ? `review stability output: ${gate.stabilityNote}`
      : "stability analysis not demonstrated";
  const baseStatus: ScfQualityEvidenceStatus = !hasConvergenceFlag || !thresholdRows.length || firstNumber(scf.final_single_point_energy_Eh, scf.total_energy_Eh) === null
    ? "missing"
    : openThresholds.length
      ? "warn"
      : "pass";
  const stabilitySensitiveStatus: ScfQualityEvidenceStatus = baseStatus === "missing"
    ? "missing"
    : stabilityRow?.status === "pass"
      ? baseStatus
      : "warn";
  const spinSensitiveStatus: ScfQualityEvidenceStatus = baseStatus === "missing"
    ? "missing"
    : spinRow?.status === "pass"
      ? baseStatus
      : "warn";
  const strictStatus: ScfQualityEvidenceStatus = baseStatus === "missing"
    ? "missing"
    : stabilityRow?.status === "pass" && spinRow?.status === "pass" && energyRow?.status === "pass"
      ? "pass"
      : "warn";

  return [
    {
      key: "energy-reference",
      target: "Single-point energy and reference state",
      status: baseStatus,
      claim: baseStatus === "pass" ? "Final SCF energy can be reused with method/provenance." : "Final energy needs convergence review before reuse.",
      currentEvidence: `${convergenceSignal !== "N/A" ? convergenceSignal : "convergence marker absent"}; ${thresholdEvidence}; ${algorithmEvidence}.`,
      requiredEvidence: "SCF convergence signal, threshold ratios, final energy, algorithm path, charge/multiplicity, and parser source.",
      handoff: "Setup, provenance, energy, and export modules inherit this row as their wavefunction-quality preface."
    },
    {
      key: "geometry-frequency",
      target: "Geometry optimization and frequency follow-up",
      status: baseStatus,
      claim: baseStatus === "pass" ? "Optimization/frequency modules may use the final density with SCF caveats." : "Stationary-point language should wait for SCF threshold closure.",
      currentEvidence: `${thresholdEvidence}; trace ${traceRow?.value ?? `${rows.length} row(s)`}.`,
      requiredEvidence: "Closed residual criteria, optimizer convergence, and Hessian/frequency evidence for minimum or transition-state claims.",
      handoff: "Optimization and Vibrations must keep SCF quality attached to stationary-point and thermochemistry language."
    },
    {
      key: "population-localization",
      target: "Charges, spin, NBO, and local bonding",
      status: spinSensitiveStatus,
      claim: spinSensitiveStatus === "pass" ? "Population/localization analyses can inherit the SCF density." : "Local charge/spin/bonding claims need spin-state and stability caveats.",
      currentEvidence: `${spinEvidence}; ${stabilityEvidence}.`,
      requiredEvidence: "SCF density source, <S^2> for open shell, UCO/UNO or QRO context when needed, spin populations, NBO density block, and scheme caveats.",
      handoff: "Charges & spin, Populations, Bond orders, and NBO should quote this row before atom-local interpretation."
    },
    {
      key: "density-surfaces",
      target: "Density, spin-density, and orbital surfaces",
      status: spinSensitiveStatus,
      claim: spinSensitiveStatus === "pass" ? "SCF density is suitable for cube/grid handoff with plot settings." : "Surface figures need wavefunction/spin evidence before publication use.",
      currentEvidence: `${algorithmEvidence}; ${spinEvidence}.`,
      requiredEvidence: "Plot-capable gbw/Molden/cube sidecar, density kind, ORCA plot operator, grid, isovalue, phase colors, and spin-density separation for open-shell cases.",
      handoff: "Densities, Geometry, Orbitals, and Electrostatics should treat SCF as the source-density provenance, not as a rendered surface."
    },
    {
      key: "spectra-response",
      target: "TDDFT/CIS spectra and response properties",
      status: stabilitySensitiveStatus,
      claim: stabilitySensitiveStatus === "pass" ? "Response calculations can cite a stability-checked SCF reference." : "Spectra/response claims should carry the stationary-vs-minimum caveat.",
      currentEvidence: `${stabilityEvidence}; ${thresholdEvidence}.`,
      requiredEvidence: "Converged reference, stability/minimum evidence for benchmark or open-shell response, transition moments, root assignments, and response-specific thresholds.",
      handoff: "Spectra, Excited states, Transition orbitals, Electrostatics, NMR, and EPR should inherit this as reference-state quality."
    },
    {
      key: "correlation-followup",
      target: "MP2, coupled-cluster, and multireference follow-up",
      status: strictStatus,
      claim: strictStatus === "pass" ? "Post-SCF follow-up can reuse the reference with explicit SCF provenance." : "Correlated/multireference claims need extra reference-state checks.",
      currentEvidence: `${energyRow?.value ?? "energy bookkeeping incomplete"}; ${stabilityEvidence}; ${spinEvidence}.`,
      requiredEvidence: "Stable or justified reference, spin purity/broken-symmetry rationale, frozen-core and correlation settings, and active-space/diagnostic evidence when multireference risk is present.",
      handoff: "Densities, coupled-cluster, CASSCF/NEVPT2, and provenance modules should keep this row beside their method-specific protocols."
    }
  ];
}

function buildScfDownstreamHandoffManifest(rows: ScfDownstreamHandoffRow[], scope: ScfEvidenceScope): ScfDownstreamHandoffManifest {
  return {
    schema: "orca-workbench/scf-downstream-handoff.v1",
    scope,
    generatedAt: new Date().toISOString(),
    rows,
    counts: {
      pass: rows.filter((row) => row.status === "pass").length,
      warn: rows.filter((row) => row.status === "warn").length,
      missing: rows.filter((row) => row.status === "missing").length
    },
    caveats: [
      "A converged SCF result is a stationary solution; stability analysis is the local-minimum check in orbital-rotation space.",
      "For open-shell, broken-symmetry, diradical, and transition-metal cases, <S^2>, UCO/UNO or QRO evidence, and spin populations should travel with downstream claims.",
      "Convergence algorithms such as DIIS, SOSCF, damping, and TRAH qualify the route to the solution; they do not by themselves identify the chemically intended state."
    ],
    researchAnchors: [
      "ORCA 6.1 SCF manual: convergence criteria, difficult open-shell cases, TRAH/minimum caveat, <S^2>, UCO/UNO, and spin-population checks",
      "ORCA 6.1 stability analysis: electronic Hessian, negative eigenvalues as saddle-point evidence, STABPerform/STABRestart options",
      "Q-Chem 6.3 stability analysis: converged SCF is stationary but not guaranteed to be an energy minimum; missing stability checks can compromise benchmark results"
    ],
    exports: [
      "orca-scf-downstream-handoff.json",
      "orca-scf-wavefunction-protocol.json"
    ]
  };
}

function buildScfWavefunctionProtocolManifest(
  scf: Record<string, unknown>,
  rows: ReturnType<typeof buildScfTraceRows>,
  thresholdRows: ReturnType<typeof buildScfThresholdRows>,
  events: Record<string, unknown>[],
  algorithmSummary: Record<string, unknown>,
  dft: Record<string, unknown>,
  gate: ScfQualityGate,
  protocolRows: ScfWavefunctionProtocolRow[],
  downstreamHandoff: ScfDownstreamHandoffManifest,
  scope: ScfEvidenceScope
): ScfWavefunctionProtocolManifest {
  const algorithms = getArray(algorithmSummary.algorithms)
    .map(shortValue)
    .filter((value) => value !== "N/A");
  const eventText = events.map((event) => shortValue(event.event)).join("; ");
  const convergenceSignal = shortValue(algorithmSummary.convergence_signal);
  const openThresholds = thresholdRows.filter((row) => row.status === "open");
  const totalEnergy = firstNumber(scf.total_energy_Eh, scf.final_single_point_energy_Eh);
  const electronicEnergy = toNumber(scf.electronic_energy_Eh);
  const nuclearRepulsion = toNumber(scf.nuclear_repulsion_Eh);
  const spinContamination = toNumber(scf.spin_contamination);
  const stabilityText = scfStabilityEvidenceText(scf);

  return {
    schema: "orca-workbench/scf-wavefunction-protocol.v1",
    scope,
    publicationGate: {
      verdict: gate.verdict,
      recommendation: gate.recommendation,
      score: gate.score,
      maxScore: gate.maxScore,
      tone: gate.tone,
      caveat: gate.primaryCaveat
    },
    convergence: {
      signal: convergenceSignal,
      thresholdStatus: !thresholdRows.length ? "not-reported" : openThresholds.length ? "open" : "within-reported-tolerances",
      cycles: toNumber(scf.scf_cycles),
      blockCount: toNumber(algorithmSummary.block_count),
      finalIteration: toNumber(algorithmSummary.final_iteration),
      thresholdRows: thresholdRows.map((row) => ({
        key: row.key,
        label: row.label,
        value: row.value,
        tolerance: row.tolerance,
        ratio: row.ratio,
        status: row.status
      })),
      openThresholds: openThresholds.map((row) => row.label),
      caveat: "SCF convergence should be judged from the printed residual criteria, convergence signal, and iteration history; energy convergence alone is not enough for difficult open-shell cases."
    },
    algorithm: {
      path: algorithms.length ? algorithms.join(" -> ") : "algorithm path not parsed",
      events: events.map((event) => ({
        event: shortValue(event.event),
        iteration: firstNumber(event.after_iteration, event.iteration, event.cycle),
        blockIndex: firstNumber(event.block_index, event.block),
        line: toNumber(event.line),
        detail: shortValue(event.detail ?? event.reason ?? event.algorithm ?? event.event)
      })),
      usedDamping: rows.some((row) => row.damping !== null && row.damping > 0) || /damp/i.test(eventText),
      usedSoscf: algorithms.some((algorithm) => /soscf/i.test(algorithm)) || /soscf/i.test(eventText),
      usedTrah: algorithms.some((algorithm) => /trah/i.test(algorithm)) || /trah/i.test(eventText),
      caveat: "Damping, DIIS, SOSCF, and TRAH are convergence machinery; they qualify the reliability of the final stationary solution rather than replacing chemical-state evidence."
    },
    spin: {
      sSquared: toNumber(scf.s_squared),
      idealS2: toNumber(scf.s_squared_ideal),
      spinContamination,
      nAlpha: toNumber(dft.N_alpha),
      nBeta: toNumber(dft.N_beta),
      label: gate.spinLabel,
      caveat: "Open-shell, broken-symmetry, diradical, and transition-metal assignments need <S^2>, UCO/UNO, and spin-population evidence next to the SCF result."
    },
    energy: {
      lastIterationEnergyEh: toNumber(scf.last_iteration_energy_Eh),
      finalEnergyEh: firstNumber(scf.final_single_point_energy_Eh, scf.total_energy_Eh),
      totalEnergyEh: totalEnergy,
      electronicEnergyEh: electronicEnergy,
      nuclearRepulsionEh: nuclearRepulsion,
      closureEh: scfEnergyClosureEh(scf),
      virialRatio: toNumber(scf.virial_ratio),
      caveat: "The last iteration energy is identified separately from a printed final energy and energy decomposition. Only data associated with this export scope are included."
    },
    stability: {
      label: gate.stabilityLabel,
      evidenceText: stabilityText,
      caveat: "A converged SCF solution is stationary; SCF stability analysis checks whether the solution is a local minimum in the orbital-rotation space considered."
    },
    downstreamHandoff,
    trace: {
      rowCount: rows.length,
      finalRows: rows.slice(-12)
    },
    reproducibility: {
      protocolRows,
      caveats: [
        gate.primaryCaveat,
        "Do not publish downstream properties from a non-converged or threshold-open wavefunction without an explicit restart/quality explanation.",
        "For open-shell transition-metal and broken-symmetry cases, inspect <S^2>, UCO/UNO, spin populations, and stability-analysis evidence.",
        "Keep SCF algorithm events and threshold ratios with any spectra, charge, spin, bond-order, NBO, or excited-state interpretation."
      ],
      exports: [
        "orca-scf-wavefunction-protocol.json",
        "orca-scf-downstream-handoff.json",
        "SCF convergence trace SVG",
        "SCF threshold audit rows",
        "SCF energy decomposition rows",
        "SCF spin-quality panel",
        "original ORCA Parser payload"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/stabilityanalysis.html",
        "https://manual.q-chem.com/6.3/sub_stability_analysis.html"
      ]
    }
  };
}

function scfEnergyClosureEh(scf: Record<string, unknown>) {
  const totalEnergy = firstNumber(scf.total_energy_Eh, scf.final_single_point_energy_Eh);
  const electronicEnergy = toNumber(scf.electronic_energy_Eh);
  const nuclearRepulsion = toNumber(scf.nuclear_repulsion_Eh);
  return totalEnergy !== null && electronicEnergy !== null && nuclearRepulsion !== null
    ? Math.abs(totalEnergy - (electronicEnergy + nuclearRepulsion))
    : null;
}

function scfStabilityEvidenceText(scf: Record<string, unknown>) {
  return Object.entries(scf)
    .filter(([key]) => /stabil/i.test(key))
    .map(([key, value]) => `${key}: ${shortValue(value)}`)
    .join("; ");
}

function scfVirialTone(value: number | null) {
  return value !== null && Math.abs(value - 2) < 0.01 ? "good" : "warn";
}


function keyMatchesView(key: string, view: "scf") {
  return view === "scf" && key.toLowerCase().includes("scf");
}

function getScfObject(properties: PropertiesResponse | null) {
  const scf = properties?.properties.scf;
  return isPlainObject(scf) ? scf : null;
}

function getRecord(value: unknown): Record<string, unknown> {
  return isPlainObject(value) ? value : {};
}

function getArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function firstNumber(...values: unknown[]): number | null {
  for (const value of values) {
    const numeric = toNumber(value);
    if (numeric !== null) {
      return numeric;
    }
  }
  return null;
}

function ModuleAuditDrawer({
  title,
  summary,
  children
}: {
  title: string;
  summary: string;
  children: ReactNode;
}) {
  return (
    <details className="module-audit-details">
      <summary className="module-audit-summary" title={summary}>
        <span>
          <strong>{title}</strong>
        </span>
        <em>open</em>
      </summary>
      <div className="module-audit-stack">
        {children}
      </div>
    </details>
  );
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function toNumber(value: unknown) {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function downloadCsv(filename: string, rows: Record<string, unknown>[], columns: string[]) {
  downloadFile(filename, "text/csv", rowsToCsv(rows, columns));
}

function rowsToCsv(rows: Record<string, unknown>[], columns: string[]) {
  const header = columns.map(csvEscape).join(",");
  const body = rows.map((row) => columns.map((column) => csvEscape(row[column])).join(","));
  return [header, ...body].join("\n");
}

function csvEscape(value: unknown) {
  const text = csvCellText(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function csvCellText(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "N/A";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (Array.isArray(value) || isPlainObject(value)) {
    return JSON.stringify(value);
  }
  return String(value);
}

function downloadFile(filename: string, mimeType: string, content: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function safeFileName(name: string) {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80) || "orca-workbench-table";
}

function shortValue(value: unknown) {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toPrecision(7);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "string") {
    return value.length > 110 ? `${value.slice(0, 107)}...` : value;
  }
  if (Array.isArray(value)) {
    return `${value.length} row${value.length === 1 ? "" : "s"}`;
  }
  if (isPlainObject(value)) {
    const keys = Object.keys(value);
    return `${keys.length} field${keys.length === 1 ? "" : "s"}`;
  }
  return String(value);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function formatNumber(value: unknown, digits: number, suffix: string) {
  if (typeof value === "number") {
    return `${value.toFixed(digits)}${suffix}`;
  }
  if (value === null || value === undefined || value === "") {
    return "";
  }
  return `${value}${suffix}`;
}

function formatNullableNumber(value: unknown, digits: number) {
  const numeric = toNumber(value);
  return numeric === null ? "N/A" : numeric.toFixed(digits);
}

function formatScientificNumber(value: unknown, digits = 2) {
  const numeric = toNumber(value);
  if (numeric === null) {
    return "N/A";
  }
  if (numeric === 0) {
    return "0";
  }
  return numeric.toExponential(digits);
}
