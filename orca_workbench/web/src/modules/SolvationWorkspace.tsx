import type { PropertiesResponse } from "../api";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import {
  downloadCsv,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  getArray,
  getRecord,
  isPlainObject,
  shortValue,
  summarizeStringList,
  toNumber
} from "./workbenchShared";
import { ANGSTROM, ANGSTROM_CUBED, ANGSTROM_SQUARED, formatAngstrom } from "./workbenchUnits";
import { HARTREE_TO_KCAL_MOL } from "../workbenchDomain";
import { getSolvationObject, keyMatchesView } from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
import { solvationInputOutputConsistent, solvationAlignmentStatus, solvationAlignmentTone } from "./solvationAlignmentModel";
import type { SolvationAlignmentStatus } from "./solvationAlignmentModel";

export function SolvationWorkspace({
  properties,
  visibleKeys,
  tables
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
}) {
  const solvation = getSolvationObject(properties);
  const solvationTables = tables.filter((table) => keyMatchesView(table.propertyKey, "solvation")).slice(0, 3);

  if (!solvation) {
    return (
      <DomainEmpty
        title="No implicit-solvation payload was detected"
        body="The parser did not expose CPCM, SMD, ALPB, COSMO-RS, or simple-input solvation directives for this selection."
        fallback={properties ? <DomainWorkspace view="solvation" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  const summary = getRecord(solvation.summary);
  const active = getSolvationActiveBlock(solvation);
  const modelCards = buildSolvationModelCards(solvation);
  const cavityRows = buildSolvationCavityRows(solvation);
  const energyRows = buildSolvationEnergyRows(solvation);
  const historyRows = buildSolvationHistoryRows(solvation);
  const decisionGate = buildSolvationDecisionGate(solvation, summary, active, energyRows, historyRows);
  const claimMatrix = buildSolvationClaimMatrix(solvation, summary, active, energyRows, historyRows, decisionGate);
  const comparabilityRows = buildSolvationComparabilityRows(solvation, summary, active, energyRows, historyRows, claimMatrix, decisionGate);
  const comparabilityLedger = buildSolvationComparabilityLedgerManifest(solvation, summary, active, comparabilityRows);
  const protocolManifest = buildSolvationProtocolManifest(solvation, summary, active, energyRows, historyRows, decisionGate, claimMatrix, comparabilityLedger);
  const isConsistent = solvationInputOutputConsistent(summary);
  const primaryModel = summary.primary_model ?? solvation.primary_model ?? active.model ?? "solvation";
  const solvent = summary.solvent ?? solvation.solvent ?? active.solvent ?? "solvent not parsed";
  const blockCount = ["cpcm_block_count", "alpb_block_count", "cosmors_block_count"]
    .map((key) => toNumber(summary[key]) ?? 0)
    .reduce((sum, value) => sum + value, 0);

  return (
    <div className="solvation-workspace">
      <section className="solvation-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Implicit-solvation model</p>
            <h3>{shortValue(primaryModel)} in {shortValue(solvent)}</h3>
          </div>
          <span className={`density-badge ${solvationAlignmentTone(isConsistent)}`}>
            {summary.is_solvated === false ? "not solvated" : `input/output ${solvationAlignmentStatus(isConsistent)}`}
          </span>
        </div>
        <div className="solvation-metric-grid">
          <article className="metric-card solvation-metric-card">
            <span>Model family</span>
            <strong>{shortValue(primaryModel)}</strong>
            <small>{summarizeStringList(getArray(summary.models), getArray(solvation.models).map(String)) || "model list unavailable"}</small>
          </article>
          <article className="metric-card solvation-metric-card">
            <span>Solvent</span>
            <strong>{shortValue(solvent)}</strong>
            <small>input {shortValue(summary.input_solvent ?? "N/A")} / output {shortValue(summary.output_solvent ?? "N/A")}</small>
          </article>
          <article className="metric-card solvation-metric-card">
            <span>Dielectric</span>
            <strong>{formatNullableNumber(summary.epsilon ?? active.epsilon, 4)}</strong>
            <small>{shortValue(summary.surface_type ?? active.surface_type ?? "surface not printed")}</small>
          </article>
          <article className="metric-card solvation-metric-card">
            <span>Printed blocks</span>
            <strong>{blockCount || "N/A"}</strong>
            <small>CPCM {shortValue(summary.cpcm_block_count ?? 0)} / ALPB {shortValue(summary.alpb_block_count ?? 0)} / COSMO-RS {shortValue(summary.cosmors_block_count ?? 0)}</small>
          </article>
          <article className="metric-card solvation-metric-card">
            <span>Cavity points</span>
            <strong>{shortValue(active.cavity_surface_points ?? active.grid_points_per_atom ?? "N/A")}</strong>
            <small>{active.cavity_surface_area ? `${formatNullableNumber(active.cavity_surface_area, 2)} ${ANGSTROM_SQUARED} area` : "surface grid/area not printed"}</small>
          </article>
          <article className="metric-card solvation-metric-card">
            <span>Energy terms</span>
            <strong>{energyRows.length || "none"}</strong>
            <small>{energyRows[0] ? `${energyRows[0].label} ${formatNullableNumber(energyRows[0].valueEh, 6)} Eh` : "no correction energy parsed"}</small>
          </article>
        </div>
      </section>

      <SolvationModelPanel cards={modelCards} solvation={solvation} summary={summary} />
      <SolvationCavityPanel rows={cavityRows} active={active} />
      <SolvationEnergyPanel rows={energyRows} />
      <SolvationWorkflowPanel solvation={solvation} />
      <SolvationHistoryPanel rows={historyRows} />
      {solvationTables.map((table) => <TablePreview key={table.id} table={table} maxRows={8} />)}
      <ModuleAuditDrawer
        title="Solvation method notes and exports"
        summary="Claim matrix, comparability ledger, protocol export, and model caveats."
      >
        <SolvationDecisionPanel gate={decisionGate} />
        <SolvationClaimMatrixPanel rows={claimMatrix} manifest={protocolManifest} />
        <SolvationComparabilityPanel rows={comparabilityRows} manifest={comparabilityLedger} />
        <SolvationProtocolPanel gate={decisionGate} manifest={protocolManifest} />
      </ModuleAuditDrawer>
    </div>
  );
}

type SolvationGateTone = "good" | "warn" | "muted";

type SolvationDecisionRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: SolvationGateTone;
};

type SolvationDecisionGate = {
  tone: SolvationGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: SolvationDecisionRow[];
  termRows: SolvationDecisionRow[];
};

type SolvationClaimMatrixRow = {
  key: string;
  label: string;
  status: string;
  claim: string;
  support: string;
  requiredEvidence: string;
  caveat: string;
  tone: SolvationGateTone;
};

type SolvationComparabilityRow = {
  key: string;
  label: string;
  tone: SolvationGateTone;
  status: string;
  currentEvidence: string;
  requiredEvidence: string;
  safeComparison: string;
  blockedComparison: string;
  handoff: string;
};

type SolvationComparabilityLedgerManifest = {
  schema: string;
  model: {
    family: string;
    primaryModel: string;
    solvent: string;
    inputOutputConsistent: boolean | null;
    inputOutputAlignment: SolvationAlignmentStatus;
  };
  rowCount: number;
  readyRows: number;
  warningRows: number;
  mutedRows: number;
  rows: SolvationComparabilityRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

type SolvationProtocolManifest = {
  schema: string;
  model: {
    family: string;
    claim: string;
    primaryModel: string;
    solvent: string;
    inputModel: string;
    outputModel: string;
    inputSolvent: string;
    outputSolvent: string;
    inputOutputConsistent: boolean | null;
    inputOutputAlignment: SolvationAlignmentStatus;
    isSolvated: boolean | null;
    flags: {
      draco: boolean;
      smd18: boolean;
    };
  };
  dielectricAndCavity: {
    epsilon: number | null;
    refractiveIndex: number | null;
    surfaceType: string;
    epsilonFunctionType: string;
    solventRadiusAng: number | null;
    cavitySurfacePoints: number | null;
    cavitySurfaceArea: number | null;
    cavityVolume: number | null;
  };
  energyTerms: Array<{
    key: string;
    label: string;
    valueEh: number;
    valueKcalMol: number;
    detail: string;
  }>;
  history: Array<{
    source: string;
    lineIndex: number | null;
    model: string;
    solvent: string;
    detail: string;
  }>;
  gate: {
    verdict: string;
    recommendation: string;
    caveat: string;
    evidence: SolvationDecisionRow[];
    termRows: SolvationDecisionRow[];
  };
  claimMatrix: SolvationClaimMatrixRow[];
  comparabilityLedger: SolvationComparabilityLedgerManifest;
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

function SolvationDecisionPanel({ gate }: { gate: SolvationDecisionGate }) {
  return (
    <section className={`solvation-decision-panel ${gate.tone}`}>
      <div className="solvation-decision-summary">
        <div>
          <p className="eyebrow">Solvation claim gate</p>
          <h3>{gate.verdict}</h3>
          <span>{gate.claim}</span>
        </div>
        <article>
          <strong>{gate.recommendation}</strong>
          <small>{gate.caveat}</small>
        </article>
      </div>

      <div className="solvation-decision-grid">
        {gate.evidence.map((row) => (
          <article className={`solvation-decision-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>

      <div className="solvation-term-audit">
        {gate.termRows.map((row) => (
          <div className={`solvation-term-row ${row.tone}`} key={row.key}>
            <strong>{row.label}</strong>
            <span>{row.value}</span>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function SolvationClaimMatrixPanel({
  rows,
  manifest
}: {
  rows: SolvationClaimMatrixRow[];
  manifest: SolvationProtocolManifest;
}) {
  const matrixManifest = {
    schema: "orca-workbench/solvation-claim-matrix.v1",
    sourceProtocol: manifest.schema,
    model: manifest.model,
    dielectricAndCavity: manifest.dielectricAndCavity,
    claimMatrix: rows
  };
  const manifestText = JSON.stringify(matrixManifest, null, 2);
  return (
    <section className="solvation-claim-matrix-panel wb-panel" aria-label="Solvation claim matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Solvation claim matrix</p>
          <h3>Claim type versus parsed evidence</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-solvation-claim-matrix.json", "application/json", manifestText)}>
          Export claim matrix
        </button>
      </div>
      <span className="quiet-text">
        CPCM electrostatic polarization, SMD ENP + CDS, ALPB/xTB shifts, COSMO-RS thermodynamic dGsolv, and optical/response solvent shifts are not interchangeable claims.
      </span>
      <div className="solvation-claim-matrix-grid">
        {rows.map((row) => (
          <article className={`solvation-claim-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.status}</strong>
            <em>{row.claim}</em>
            <small>{row.support}</small>
            <i>{row.requiredEvidence}</i>
            <b>{row.caveat}</b>
          </article>
        ))}
      </div>
    </section>
  );
}

function SolvationComparabilityPanel({
  rows,
  manifest
}: {
  rows: SolvationComparabilityRow[];
  manifest: SolvationComparabilityLedgerManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="solvation-comparability-panel" aria-label="Solvation comparability ledger">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Solvation comparability ledger</p>
          <h3>Which solvent-effect comparisons are scientifically allowed</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-solvation-comparability-ledger.json", "application/json", manifestText)}>
          Export comparability ledger
        </button>
      </div>
      <span className="quiet-text">
        Solvent effects become comparable only when the thermodynamic object, model family, cavity/surface,
        response context, standard state, and parser provenance are aligned; CPCM, SMD, ALPB/xTB, and COSMO-RS terms are not interchangeable.
      </span>
      <div className="solvation-comparability-grid">
        {rows.map((row) => (
          <article className={`solvation-comparability-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.status}</strong>
            <small><b>Current:</b> {row.currentEvidence}</small>
            <small><b>Required:</b> {row.requiredEvidence}</small>
            <em>{row.safeComparison}</em>
            <i>{row.blockedComparison}</i>
            <code>{row.handoff}</code>
          </article>
        ))}
      </div>
    </section>
  );
}

function SolvationProtocolPanel({
  gate,
  manifest
}: {
  gate: SolvationDecisionGate;
  manifest: SolvationProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const rows = [...gate.evidence, ...gate.termRows];
  return (
    <section className={`solvation-protocol-panel ${gate.tone}`} aria-label="Solvation claim protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Solvation claim protocol</p>
          <h3>Model, cavity, term, and thermodynamic-state evidence</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-solvation-claim-protocol.json", "application/json", manifestText)}>
          Export solvation protocol
        </button>
      </div>
      <span className="quiet-text">
        This records CPCM electrostatic reaction field, SMD CDS/non-electrostatic terms, ALPB/xTB shifts, COSMO-RS dGsolv workflow, dielectric/optical context, cavity/surface construction, input/output alignment, and parser history.
      </span>
      <div className="solvation-protocol-grid">
        {rows.map((row) => (
          <article className={`solvation-protocol-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function SolvationModelPanel({
  cards,
  solvation,
  summary
}: {
  cards: Array<{ label: string; value: unknown; detail: string; tone: "good" | "warn" | "muted" }>;
  solvation: Record<string, unknown>;
  summary: Record<string, unknown>;
}) {
  const flags = getRecord(solvation.input_flags);
  return (
    <section className="solvation-model-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Model provenance</p>
          <h3>Requested environment versus printed output</h3>
        </div>
        <span className={`density-badge ${solvationAlignmentTone(solvationInputOutputConsistent(summary))}`}>
          {solvationAlignmentStatus(solvationInputOutputConsistent(summary))}
        </span>
      </div>
      <div className="solvation-card-grid">
        {cards.map((card) => (
          <article className={`solvation-card ${card.tone}`} key={card.label}>
            <span>{card.label}</span>
            <strong>{shortValue(card.value ?? "N/A")}</strong>
            <small>{card.detail}</small>
          </article>
        ))}
      </div>
      <div className="solvation-chip-row">
        <span className={flags.draco ? "solvation-chip active" : "solvation-chip"}>DRACO {flags.draco ? "on" : "off"}</span>
        <span className={flags.smd18 ? "solvation-chip active" : "solvation-chip"}>SMD18 {flags.smd18 ? "on" : "off"}</span>
        <span className="solvation-chip">directives {shortValue(summary.input_directive_count ?? 0)}</span>
      </div>
    </section>
  );
}

function SolvationCavityPanel({
  rows,
  active
}: {
  rows: Array<{ label: string; value: unknown; detail: string; className: string }>;
  active: Record<string, unknown>;
}) {
  const area = toNumber(active.cavity_surface_area);
  const volume = toNumber(active.cavity_volume);
  const compactness = area !== null && volume !== null && volume > 0 ? area / Math.pow(volume, 2 / 3) : null;
  return (
    <section className="solvation-cavity-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Cavity and surface construction</p>
          <h3>Surface charges, radii, area, and volume</h3>
        </div>
        <span className="quiet-text">Surface construction controls whether the reaction-field energy is smooth and interpretable.</span>
      </div>
      <div className="solvation-card-grid">
        {rows.map((row) => (
          <article className={`solvation-card ${row.className}`} key={row.label}>
            <span>{row.label}</span>
            <strong>{typeof row.value === "number" ? formatNullableNumber(row.value, Math.abs(row.value) < 1 ? 6 : 3) : shortValue(row.value)}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
        <article className="solvation-card derived">
          <span>Area/volume shape index</span>
          <strong>{formatNullableNumber(compactness, 3)}</strong>
          <small>area divided by volume^(2/3), diagnostic only</small>
        </article>
      </div>
    </section>
  );
}

function SolvationEnergyPanel({ rows }: { rows: ReturnType<typeof buildSolvationEnergyRows> }) {
  const maxAbs = Math.max(...rows.map((row) => Math.abs(row.valueEh)), 1e-8);
  return (
    <section className="solvation-energy-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Solvation energy terms</p>
          <h3>{rows.length ? "Printed correction terms" : "No correction energies parsed"}</h3>
        </div>
        <span className="quiet-text">ORCA prints electrostatic and non-electrostatic terms separately; inclusion in final energy depends on the model and term.</span>
      </div>
      {rows.length ? (
        <div className="solvation-energy-list">
          {rows.map((row) => (
            <div className={`solvation-energy-row ${row.valueEh < 0 ? "negative" : "positive"}`} key={row.key}>
              <strong>{row.label}</strong>
              <span>{formatNullableNumber(row.valueEh, 8)} Eh</span>
              <em>{formatNullableNumber(row.valueKcalMol, 3)} kcal/mol</em>
              <i style={{ width: `${Math.max(4, Math.abs(row.valueEh) / maxAbs * 100)}%` }} />
              <small>{row.detail}</small>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">The solvation parser found model metadata but no numeric correction-energy terms in this output.</div>
      )}
    </section>
  );
}

function SolvationWorkflowPanel({ solvation }: { solvation: Record<string, unknown> }) {
  const model = String(getRecord(solvation.summary).primary_model ?? solvation.primary_model ?? "").toUpperCase();
  const cards = solvationWorkflowCards(model);
  return (
    <section className="solvation-workflow-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Model-specific interpretation</p>
          <h3>{model.includes("COSMO") ? "COSMO-RS thermodynamic workflow" : "Continuum-solvent interpretation guardrails"}</h3>
        </div>
      </div>
      <div className="solvation-workflow-grid">
        {cards.map((card) => (
          <article className={`solvation-workflow-card ${card.tone}`} key={card.label}>
            <strong>{card.label}</strong>
            <span>{card.value}</span>
            <small>{card.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function SolvationHistoryPanel({ rows }: { rows: ReturnType<typeof buildSolvationHistoryRows> }) {
  return (
    <section className="solvation-history-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Parser history</p>
          <h3>{rows.length ? `${rows.length} input/output event(s)` : "No model history rows"}</h3>
        </div>
        {rows.length > 0 && (
          <button
            type="button"
            onClick={() => downloadCsv("orca-solvation-history.csv", rows, ["source", "line_index", "model", "solvent", "detail"])}
          >
            Export history
          </button>
        )}
      </div>
      {rows.length ? (
        <div className="solvation-history-list">
          {rows.map((row, index) => (
            <div className="solvation-history-row" key={`${row.source}-${row.line_index}-${index}`}>
              <strong>{String(row.source ?? "source")}</strong>
              <span>{String(row.model || "model N/A")}</span>
              <em>{String(row.solvent || "solvent N/A")}</em>
              <small>{String(row.detail ?? "")}</small>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">No input directive, CPCM, ALPB, or COSMO-RS output block was exposed.</div>
      )}
    </section>
  );
}

function getSolvationActiveBlock(solvation: Record<string, unknown> | null) {
  if (!solvation) {
    return {};
  }
  const candidates = ["cpcm", "alpb", "cosmors"]
    .map((key) => getRecord(solvation[key]))
    .filter((block) => Object.keys(block).length > 0);
  return candidates
    .sort((left, right) => (toNumber(left.line_index) ?? -1) - (toNumber(right.line_index) ?? -1))
    .slice(-1)[0] ?? {};
}

function buildSolvationDecisionGate(
  solvation: Record<string, unknown>,
  summary: Record<string, unknown>,
  active: Record<string, unknown>,
  energyRows: ReturnType<typeof buildSolvationEnergyRows>,
  historyRows: ReturnType<typeof buildSolvationHistoryRows>
): SolvationDecisionGate {
  const flags = getRecord(solvation.input_flags);
  const modelText = String(summary.primary_model ?? solvation.primary_model ?? active.model ?? summary.output_model ?? summary.input_model ?? "").toUpperCase();
  const modelFamily = solvationModelFamily(modelText, flags);
  const consistent = solvationInputOutputConsistent(summary);
  const solvent = shortValue(summary.solvent ?? solvation.solvent ?? active.solvent ?? summary.output_solvent ?? summary.input_solvent ?? "not parsed");
  const epsilon = toNumber(summary.epsilon ?? active.epsilon);
  const cavityPoints = firstNumber(active.cavity_surface_points, active.grid_points_per_atom);
  const cavityArea = toNumber(active.cavity_surface_area);
  const hasElectrostatic = solvationHasTerm(energyRows, /dielectric|reaction|enp|cpcm/i);
  const hasCds = solvationHasTerm(energyRows, /cds|cavity \+ dispersion|cav.*disp/i);
  const hasAlpb = solvationHasTerm(energyRows, /alpb/i);
  const hasCosmors = solvationHasTerm(energyRows, /cosmo-rs|dgsolv/i);
  const hasCavityEvidence = cavityPoints !== null || cavityArea !== null || active.surface_type !== undefined;
  const isSmd = modelFamily === "SMD";
  const isCosmors = modelFamily === "COSMO-RS";
  const isAlpb = modelFamily === "ALPB";
  const isCpcm = modelFamily === "CPCM";
  const solventTone: SolvationGateTone = solvent !== "not parsed" && solvent !== "N/A" ? "good" : "warn";
  const epsilonTone: SolvationGateTone = epsilon !== null || isCosmors ? "good" : "warn";
  const cavityTone: SolvationGateTone = hasCavityEvidence || isAlpb ? "good" : "warn";
  const termTone: SolvationGateTone =
    isSmd ? (hasElectrostatic && hasCds ? "good" : "warn") :
    isCosmors ? (hasCosmors ? "good" : "warn") :
    isAlpb ? (hasAlpb ? "good" : "warn") :
    isCpcm ? (hasElectrostatic ? "good" : "warn") :
    energyRows.length ? "good" : "warn";
  const claim = isSmd
    ? "SMD electrostatic plus CDS solvation free-energy claim"
    : isCosmors
      ? "COSMO-RS thermodynamic solvation workflow claim"
      : isAlpb
        ? "ALPB/xTB free-energy-shift claim"
        : isCpcm
          ? "CPCM electrostatic reaction-field claim"
          : "implicit-solvation provenance claim";
  const cautionCount = [consistent ? "good" : "warn", solventTone, epsilonTone, cavityTone, termTone].filter((tone) => tone === "warn").length;
  const tone: SolvationGateTone = cautionCount ? "warn" : "good";
  const verdict = tone === "good"
    ? "Solvation evidence supports the selected model claim"
    : "Solvation result needs qualified interpretation";
  const recommendation = isSmd
    ? "Report CPCM electrostatics and SMD CDS/non-electrostatic contribution separately."
    : isCosmors
      ? "Keep the conductor calculations, solvent species, and dGsolv assembly together."
      : isAlpb
        ? "Report ALPB as a model-bound free-energy shift, not as a CPCM/SMD energy term."
        : isCpcm
          ? "Report this as continuum electrostatic polarization unless non-electrostatic terms are printed."
          : "Report only the parsed solvent/model provenance until the energy-term contract is clear.";
  const caveat = "Solvent-model numbers are not interchangeable across CPCM, SMD, ALPB, and COSMO-RS; compare only like-with-like model chemistry and thermodynamic state.";
  const evidence: SolvationDecisionRow[] = [
    {
      key: "model",
      label: "Model family",
      value: modelFamily,
      detail: solvationModelDetail(modelFamily),
      tone: modelFamily === "unknown" ? "warn" : "good"
    },
    {
      key: "alignment",
      label: "Input/output alignment",
      value: solvationAlignmentStatus(consistent),
      detail: `${shortValue(summary.input_model ?? "input unavailable")} -> ${shortValue(summary.output_model ?? "output unavailable")}. Both reported models are required to assess alignment.`,
      tone: solvationAlignmentTone(consistent)
    },
    {
      key: "solvent",
      label: "Solvent identity",
      value: solvent,
      detail: `input ${shortValue(summary.input_solvent ?? "N/A")} / output ${shortValue(summary.output_solvent ?? "N/A")}`,
      tone: solventTone
    },
    {
      key: "dielectric",
      label: "Dielectric/optical context",
      value: epsilon !== null ? `eps ${formatNullableNumber(epsilon, 4)}` : "not parsed",
      detail: active.refractive_index !== undefined ? `n ${shortValue(active.refractive_index)} available for optical response` : "finite dielectric or COSMO-RS conductor context should be explicit",
      tone: epsilonTone
    },
    {
      key: "cavity",
      label: "Cavity evidence",
      value: hasCavityEvidence ? `${shortValue(active.surface_type ?? "surface")} / ${shortValue(cavityPoints ?? "grid N/A")}` : "not parsed",
      detail: cavityArea !== null ? `${formatNullableNumber(cavityArea, 2)} ${ANGSTROM_SQUARED} area` : "surface construction affects reaction field and gradients",
      tone: cavityTone
    },
    {
      key: "history",
      label: "Parser history",
      value: `${historyRows.length} event(s)`,
      detail: "input directives and printed output blocks remain exportable",
      tone: historyRows.length ? "good" : "muted"
    }
  ];
  const termRows: SolvationDecisionRow[] = [
    {
      key: "electrostatic",
      label: "Electrostatic reaction field",
      value: hasElectrostatic ? solvationTermValue(energyRows, /dielectric|reaction|enp|cpcm/i) : "not printed",
      detail: "CPCM-style self-consistent polarization / ENP contribution",
      tone: hasElectrostatic || isAlpb || isCosmors ? "good" : "warn"
    },
    {
      key: "cds",
      label: "CDS / non-electrostatic",
      value: hasCds ? solvationTermValue(energyRows, /cds|cavity \+ dispersion|cav.*disp/i) : "not printed",
      detail: "SMD short-range cavity/dispersion/solvent-structure term; ordinary CPCM may not include it",
      tone: isSmd ? (hasCds ? "good" : "warn") : hasCds ? "good" : "muted"
    },
    {
      key: "alpb",
      label: "ALPB shift",
      value: hasAlpb ? solvationTermValue(energyRows, /alpb/i) : "not active",
      detail: "xTB/ALPB free-energy shift; keep separate from CPCM/SMD terms",
      tone: isAlpb ? (hasAlpb ? "good" : "warn") : "muted"
    },
    {
      key: "cosmors",
      label: "COSMO-RS dGsolv",
      value: hasCosmors ? solvationTermValue(energyRows, /cosmo-rs|dgsolv/i) : "not active",
      detail: "thermodynamic correction from openCOSMO-RS workflow",
      tone: isCosmors ? (hasCosmors ? "good" : "warn") : "muted"
    }
  ];
  return { tone, verdict, claim, recommendation, caveat, evidence, termRows };
}

function buildSolvationClaimMatrix(
  solvation: Record<string, unknown>,
  summary: Record<string, unknown>,
  active: Record<string, unknown>,
  energyRows: ReturnType<typeof buildSolvationEnergyRows>,
  historyRows: ReturnType<typeof buildSolvationHistoryRows>,
  gate: SolvationDecisionGate
): SolvationClaimMatrixRow[] {
  const flags = getRecord(solvation.input_flags);
  const modelText = String(summary.primary_model ?? solvation.primary_model ?? active.model ?? summary.output_model ?? summary.input_model ?? "").toUpperCase();
  const modelFamily = solvationModelFamily(modelText, flags);
  const epsilon = firstNumber(summary.epsilon, active.epsilon);
  const refractiveIndex = firstNumber(active.refractive_index, summary.refractive_index);
  const cavityPoints = firstNumber(active.cavity_surface_points, active.grid_points_per_atom);
  const cavityArea = firstNumber(active.cavity_surface_area);
  const solvent = shortValue(summary.solvent ?? solvation.solvent ?? active.solvent ?? summary.output_solvent ?? summary.input_solvent ?? "not parsed");
  const hasCavityEvidence = cavityPoints !== null || cavityArea !== null || active.surface_type !== undefined;
  const hasElectrostatic = solvationHasTerm(energyRows, /dielectric|reaction|enp|cpcm/i);
  const hasCds = solvationHasTerm(energyRows, /cds|cavity \+ dispersion|cav.*disp/i);
  const hasAlpb = solvationHasTerm(energyRows, /alpb/i);
  const hasCosmors = solvationHasTerm(energyRows, /cosmo-rs|dgsolv/i);
  const isCpcmLike = modelFamily === "CPCM" || modelFamily === "SMD";
  const cpcmComplete = isCpcmLike && epsilon !== null && hasCavityEvidence && (hasElectrostatic || energyRows.length > 0);
  const smdActive = modelFamily === "SMD" || flags.smd18 === true || hasCds;
  const cosmorsActive = modelFamily === "COSMO-RS" || hasCosmors;
  const alpbActive = modelFamily === "ALPB" || hasAlpb;
  const formatTerm = (pattern: RegExp) => solvationTermValue(energyRows, pattern);
  const cavitySummary = hasCavityEvidence
    ? `${shortValue(active.surface_type ?? "surface")} / points ${shortValue(cavityPoints ?? "N/A")} / area ${formatNullableNumber(cavityArea, 2)} ${ANGSTROM_SQUARED}`
    : "cavity surface evidence not parsed";

  return [
    {
      key: "cpcm-polarization",
      label: "CPCM electrostatic polarization",
      status: cpcmComplete ? "supported" : isCpcmLike ? "model present; term audit needed" : "not the active claim",
      claim: "Continuum reaction-field claim tied to dielectric, cavity surface, and apparent surface-charge electrostatics.",
      support: `model ${modelFamily}; solvent ${solvent}; eps ${formatNullableNumber(epsilon, 4)}; ${cavitySummary}; term ${formatTerm(/dielectric|reaction|enp|cpcm/i)}`,
      requiredEvidence: "Requires printed model identity, solvent/dielectric, cavity/surface construction, and electrostatic reaction-field or ENP term when available.",
      caveat: "Do not report this as an SMD non-electrostatic or COSMO-RS free-energy claim.",
      tone: cpcmComplete ? "good" : isCpcmLike ? "warn" : "muted"
    },
    {
      key: "smd-enp-cds",
      label: "SMD ENP + CDS",
      status: smdActive ? (hasElectrostatic && hasCds ? "complete split" : "split incomplete") : "not active",
      claim: "SMD interpretation needs the electrostatic ENP/CPCM component and the CDS non-electrostatic free-energy term separated.",
      support: `ENP/electrostatic ${formatTerm(/dielectric|reaction|enp|cpcm/i)}; CDS ${formatTerm(/cds|cavity \+ dispersion|cav.*disp/i)}; SMD18 ${flags.smd18 === true ? "on" : "off"}`,
      requiredEvidence: "Requires SMD model provenance plus both electrostatic and CDS/non-electrostatic terms before total-solvation language.",
      caveat: "If CDS is missing, preserve CPCM-style wording and avoid overclaiming full SMD free energy.",
      tone: smdActive ? (hasElectrostatic && hasCds ? "good" : "warn") : "muted"
    },
    {
      key: "cosmors-dgsolv",
      label: "COSMO-RS thermodynamic dGsolv",
      status: cosmorsActive ? (hasCosmors ? "workflow value parsed" : "workflow value missing") : "not active",
      claim: "COSMO-RS is a multi-step thermodynamic workflow, not a single CPCM dielectric correction.",
      support: `dGsolv ${formatTerm(/cosmo-rs|dgsolv/i)}; history ${historyRows.length} event(s); active model ${modelFamily}`,
      requiredEvidence: "Requires solute/solvent conductor workflow provenance and a printed dGsolv/free-energy result.",
      caveat: "Keep conductor steps, solvent species, and thermodynamic state with the value.",
      tone: cosmorsActive ? (hasCosmors ? "good" : "warn") : "muted"
    },
    {
      key: "alpb-xtb",
      label: "ALPB/xTB free-energy shift",
      status: alpbActive ? (hasAlpb ? "shift parsed" : "shift missing") : "not active",
      claim: "ALPB/xTB solvent terms are model-bound free-energy shifts, not CPCM or SMD term rows.",
      support: `ALPB term ${formatTerm(/alpb/i)}; model ${modelFamily}; flags DRACO ${flags.draco === true ? "on" : "off"}`,
      requiredEvidence: "Requires xTB/ALPB model provenance and the ALPB correction term.",
      caveat: "Compare only with other ALPB/xTB calculations at the same model chemistry.",
      tone: alpbActive ? (hasAlpb ? "good" : "warn") : "muted"
    },
    {
      key: "optical-response",
      label: "Optical/response solvent shift",
      status: refractiveIndex !== null ? "response-ready" : isCpcmLike ? "needs refractive index" : "not assessed",
      claim: "TDDFT/CIS solvent-shift or response-property claims need optical context in addition to static dielectric evidence.",
      support: `eps ${formatNullableNumber(epsilon, 4)}; refractive index ${formatNullableNumber(refractiveIndex, 5)}; model ${modelFamily}`,
      requiredEvidence: "Requires dielectric constant plus refractive index for optical transition-energy solvent-shift context.",
      caveat: "A ground-state solvent block alone is not enough evidence for optical/response solvent-shift interpretation.",
      tone: refractiveIndex !== null ? "good" : isCpcmLike ? "warn" : "muted"
    },
    {
      key: "cross-model-boundary",
      label: "Cross-model comparison boundary",
      status: modelFamily === "unknown" ? "model unknown" : "qualify comparisons",
      claim: "CPCM, SMD, ALPB/xTB, and COSMO-RS are not interchangeable solvent claims.",
      support: `${gate.claim}; ${gate.recommendation}`,
      requiredEvidence: "Requires like-with-like model chemistry, solvent identity, thermodynamic state, and parsed term completeness before comparing solvent effects.",
      caveat: gate.caveat,
      tone: modelFamily === "unknown" ? "warn" : "good"
    }
  ];
}

function buildSolvationComparabilityRows(
  solvation: Record<string, unknown>,
  summary: Record<string, unknown>,
  active: Record<string, unknown>,
  energyRows: ReturnType<typeof buildSolvationEnergyRows>,
  historyRows: ReturnType<typeof buildSolvationHistoryRows>,
  claimMatrix: SolvationClaimMatrixRow[],
  gate: SolvationDecisionGate
): SolvationComparabilityRow[] {
  const flags = getRecord(solvation.input_flags);
  const modelText = String(summary.primary_model ?? solvation.primary_model ?? active.model ?? summary.output_model ?? summary.input_model ?? "").toUpperCase();
  const modelFamily = solvationModelFamily(modelText, flags);
  const consistent = solvationInputOutputConsistent(summary);
  const primaryModel = shortValue(summary.primary_model ?? solvation.primary_model ?? active.model ?? summary.output_model ?? summary.input_model ?? "not parsed");
  const solvent = shortValue(summary.solvent ?? solvation.solvent ?? active.solvent ?? summary.output_solvent ?? summary.input_solvent ?? "not parsed");
  const epsilon = firstNumber(summary.epsilon, active.epsilon);
  const refractiveIndex = firstNumber(active.refractive_index, summary.refractive_index);
  const cavityPoints = firstNumber(active.cavity_surface_points, active.grid_points_per_atom);
  const cavityArea = firstNumber(active.cavity_surface_area);
  const rsolv = firstNumber(active.rsolv_ang, active.rsolv);
  const temperature = firstNumber(summary.temperature, summary.temperature_K, active.temperature, solvation.temperature);
  const pressure = firstNumber(summary.pressure, active.pressure, solvation.pressure);
  const concentration = firstNumber(summary.concentration, active.concentration, solvation.concentration);
  const hasElectrostatic = solvationHasTerm(energyRows, /dielectric|reaction|enp|cpcm/i);
  const hasCds = solvationHasTerm(energyRows, /cds|cavity \+ dispersion|cav.*disp/i);
  const hasAlpb = solvationHasTerm(energyRows, /alpb/i);
  const hasCosmors = solvationHasTerm(energyRows, /cosmo-rs|dgsolv/i);
  const hasCavityEvidence = cavityPoints !== null || cavityArea !== null || active.surface_type !== undefined;
  const completeClaimRows = claimMatrix.filter((row) => row.tone === "good").length;
  const routeTone = (ready: boolean, partial: boolean): SolvationGateTone => ready ? "good" : partial ? "warn" : "muted";
  const thermodynamicObject = modelFamily === "SMD"
    ? hasCds ? "SMD ENP + CDS solvation free-energy split" : "SMD-like model with incomplete CDS split"
    : modelFamily === "COSMO-RS"
      ? hasCosmors ? "COSMO-RS thermodynamic dGsolv" : "COSMO-RS workflow without parsed dGsolv"
      : modelFamily === "ALPB"
        ? hasAlpb ? "ALPB/xTB free-energy shift" : "ALPB/xTB model without parsed shift"
        : modelFamily === "CPCM"
          ? hasElectrostatic ? "CPCM electrostatic reaction-field term" : "CPCM continuum model without parsed correction term"
          : "implicit-solvation provenance";
  return [
    {
      key: "like-with-like-model-route",
      label: "Like-with-like model route",
      tone: routeTone(modelFamily !== "unknown" && consistent === true, modelFamily !== "unknown"),
      status: modelFamily !== "unknown" && consistent ? "comparable within family" : modelFamily !== "unknown" ? "qualify provenance first" : "model unknown",
      currentEvidence: `${primaryModel} / ${solvent}; family ${modelFamily}; input-output ${solvationAlignmentStatus(consistent)}.`,
      requiredEvidence: "Same model family, solvent identity, model chemistry, geometry state, dielectric/cavity settings, and parser-selected output block.",
      safeComparison: "Safe: CPCM-to-CPCM, SMD-to-SMD, ALPB-to-ALPB, or COSMO-RS-to-COSMO-RS comparisons under the same computational contract.",
      blockedComparison: "Blocked: ranking CPCM electrostatic terms against SMD total solvation free energy, ALPB shifts, or COSMO-RS dGsolv as one quantity.",
      handoff: "Use the claim matrix first, then cite this comparability row in manuscript tables and figure captions."
    },
    {
      key: "thermodynamic-object-route",
      label: "Thermodynamic-object route",
      tone: routeTone(completeClaimRows > 0 && energyRows.length > 0, energyRows.length > 0 || completeClaimRows > 0),
      status: thermodynamicObject,
      currentEvidence: `${energyRows.length} parsed energy term(s); complete claim rows ${completeClaimRows}/${claimMatrix.length}; active claim: ${gate.claim}.`,
      requiredEvidence: "Named thermodynamic object, term decomposition, units, sign convention, and whether the value is reaction-field polarization, CDS/non-electrostatic, ALPB shift, or COSMO-RS dGsolv.",
      safeComparison: "Safe: compare the same thermodynamic object with consistent units and sign convention.",
      blockedComparison: "Blocked: calling every solvent-number deltaGsolv when the printed quantity is only a dielectric reaction-field term or model-specific shift.",
      handoff: "Export energy-term rows beside any solvent-effect table; keep term labels and units visible."
    },
    {
      key: "standard-state-route",
      label: "Standard-state and concentration route",
      tone: routeTone(temperature !== null && pressure !== null && concentration !== null, temperature !== null || pressure !== null || concentration !== null),
      status: temperature !== null && pressure !== null && concentration !== null ? "state declared" : "state incomplete",
      currentEvidence: `T ${temperature ?? "not parsed"}; P ${pressure ?? "not parsed"}; concentration ${concentration ?? "not parsed"}.`,
      requiredEvidence: "Temperature, pressure, concentration or standard state, and whether concentration contributions are neglected or included by the model workflow.",
      safeComparison: "Safe: compare solvation free energies only when thermodynamic state and standard-state conventions are declared.",
      blockedComparison: "Blocked: manuscript free-energy ranking without the standard state, concentration policy, or thermodynamic workflow.",
      handoff: "If state data are absent, phrase solvent effects as model-bound corrections rather than experimental standard-state free energies."
    },
    {
      key: "cavity-surface-route",
      label: "Cavity/surface reproducibility route",
      tone: routeTone(hasCavityEvidence && epsilon !== null, hasCavityEvidence || epsilon !== null),
      status: hasCavityEvidence && epsilon !== null ? "cavity reproducible" : "cavity partially reported",
      currentEvidence: `epsilon ${formatNullableNumber(epsilon, 4)}; surface ${shortValue(active.surface_type ?? "not printed")}; points ${shortValue(cavityPoints ?? "N/A")}; area ${formatNullableNumber(cavityArea, 2)} ${ANGSTROM_SQUARED}; rsolv ${rsolv !== null ? formatAngstrom(rsolv, 3) : "N/A"}.`,
      requiredEvidence: "Dielectric constant, surface type, radii/probe radius, grid or cavity point count, area/volume when printed, and Gaussian-charge/GEPOL/SES/SAS context.",
      safeComparison: "Safe: compare continuum electrostatic effects only when cavity construction is part of the protocol.",
      blockedComparison: "Blocked: interpreting solvent differences as chemistry when they may come from cavity radii, surface discretization, or dielectric setup.",
      handoff: "Keep cavity/surface diagnostics in the exported solvation protocol and figure/table notes."
    },
    {
      key: "optical-response-route",
      label: "Optical/response route",
      tone: routeTone(epsilon !== null && refractiveIndex !== null, epsilon !== null || refractiveIndex !== null),
      status: epsilon !== null && refractiveIndex !== null ? "TD/response solvent-shift ready" : "static dielectric only",
      currentEvidence: `epsilon ${formatNullableNumber(epsilon, 4)}; refractive index ${formatNullableNumber(refractiveIndex, 5)}.`,
      requiredEvidence: "Static dielectric plus refractive index for TDDFT/CIS transition-energy solvent shifts or response-property claims.",
      safeComparison: "Safe: discuss optical solvent shifts when both dielectric and refractive-index context are declared.",
      blockedComparison: "Blocked: claiming optical/response solvent shifts from a ground-state CPCM/SMD block that lacks refractive-index evidence.",
      handoff: "Route optical interpretation through Spectra/Excited states with this solvent-response row attached."
    },
    {
      key: "parser-provenance-route",
      label: "Parser provenance route",
      tone: routeTone(historyRows.length >= 2 && consistent === true, historyRows.length > 0),
      status: historyRows.length >= 2 && consistent ? "history auditable" : historyRows.length ? "history partial" : "history missing",
      currentEvidence: `${historyRows.length} history event(s); selected active output block ${shortValue(active.model ?? summary.output_model ?? "not parsed")}; input-output ${solvationAlignmentStatus(consistent)}.`,
      requiredEvidence: "Input directive, printed output block, parser-selected active block, line provenance, model/solvent alignment, and exportable history CSV.",
      safeComparison: "Safe: reuse the active solvation value when parser history proves which block and directive produced it.",
      blockedComparison: "Blocked: using an earlier solvent directive or stale printed block when the parser selected a later active block.",
      handoff: "Export solvation history CSV and protocol JSON with reports; ORCA Parser remains the authority for active-block selection."
    }
  ];
}

function buildSolvationComparabilityLedgerManifest(
  solvation: Record<string, unknown>,
  summary: Record<string, unknown>,
  active: Record<string, unknown>,
  rows: SolvationComparabilityRow[]
): SolvationComparabilityLedgerManifest {
  const flags = getRecord(solvation.input_flags);
  const modelText = String(summary.primary_model ?? solvation.primary_model ?? active.model ?? summary.output_model ?? summary.input_model ?? "").toUpperCase();
  return {
    schema: "orca-workbench/solvation-comparability-ledger.v1",
    model: {
      family: solvationModelFamily(modelText, flags),
      primaryModel: shortValue(summary.primary_model ?? solvation.primary_model ?? active.model),
      solvent: shortValue(summary.solvent ?? solvation.solvent ?? active.solvent),
      inputOutputConsistent: solvationInputOutputConsistent(summary),
      inputOutputAlignment: solvationAlignmentStatus(solvationInputOutputConsistent(summary))
    },
    rowCount: rows.length,
    readyRows: rows.filter((row) => row.tone === "good").length,
    warningRows: rows.filter((row) => row.tone === "warn").length,
    mutedRows: rows.filter((row) => row.tone === "muted").length,
    rows,
    caveats: [
      "Continuum electrostatic reaction-field terms, SMD total/free-energy components, ALPB shifts, and COSMO-RS dGsolv are different thermodynamic objects.",
      "Solvent-effect comparisons require like-with-like model family, solvent identity, model chemistry, geometry state, cavity settings, and thermodynamic state.",
      "TDDFT/CIS optical solvent shifts require refractive-index context in addition to static dielectric evidence.",
      "Parser history decides which input directive and output block are active; earlier solvent blocks should not be reused silently."
    ],
    researchAnchors: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/solvationmodels.html",
      "https://www.faccts.de/docs/orca/6.1/tutorials/prop/cpcm.html",
      "https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/solvationmodels.html"
    ],
    exports: [
      "orca-solvation-comparability-ledger.json",
      "orca-solvation-claim-protocol.json",
      "orca-solvation-claim-matrix.json",
      "orca-solvation-history.csv"
    ]
  };
}

function buildSolvationProtocolManifest(
  solvation: Record<string, unknown>,
  summary: Record<string, unknown>,
  active: Record<string, unknown>,
  energyRows: ReturnType<typeof buildSolvationEnergyRows>,
  historyRows: ReturnType<typeof buildSolvationHistoryRows>,
  gate: SolvationDecisionGate,
  claimMatrix: SolvationClaimMatrixRow[],
  comparabilityLedger: SolvationComparabilityLedgerManifest
): SolvationProtocolManifest {
  const flags = getRecord(solvation.input_flags);
  const modelText = String(summary.primary_model ?? solvation.primary_model ?? active.model ?? summary.output_model ?? summary.input_model ?? "").toUpperCase();
  const modelFamily = solvationModelFamily(modelText, flags);

  return {
    schema: "orca-workbench/solvation-claim-protocol.v1",
    model: {
      family: modelFamily,
      claim: gate.claim,
      primaryModel: shortValue(summary.primary_model ?? solvation.primary_model ?? active.model),
      solvent: shortValue(summary.solvent ?? solvation.solvent ?? active.solvent),
      inputModel: shortValue(summary.input_model),
      outputModel: shortValue(summary.output_model),
      inputSolvent: shortValue(summary.input_solvent),
      outputSolvent: shortValue(summary.output_solvent ?? active.solvent),
      inputOutputConsistent: solvationInputOutputConsistent(summary),
      inputOutputAlignment: solvationAlignmentStatus(solvationInputOutputConsistent(summary)),
      isSolvated: typeof summary.is_solvated === "boolean" ? summary.is_solvated : typeof solvation.is_solvated === "boolean" ? solvation.is_solvated : null,
      flags: {
        draco: flags.draco === true,
        smd18: flags.smd18 === true
      }
    },
    dielectricAndCavity: {
      epsilon: firstNumber(summary.epsilon, active.epsilon),
      refractiveIndex: firstNumber(active.refractive_index),
      surfaceType: shortValue(summary.surface_type ?? active.surface_type),
      epsilonFunctionType: shortValue(active.epsilon_function_type),
      solventRadiusAng: firstNumber(active.rsolv_ang),
      cavitySurfacePoints: firstNumber(active.cavity_surface_points, active.grid_points_per_atom),
      cavitySurfaceArea: firstNumber(active.cavity_surface_area),
      cavityVolume: firstNumber(active.cavity_volume)
    },
    energyTerms: energyRows.map((row) => ({
      key: row.key,
      label: row.label,
      valueEh: row.valueEh,
      valueKcalMol: row.valueKcalMol,
      detail: row.detail
    })),
    history: historyRows.map((row) => ({
      source: shortValue(row.source),
      lineIndex: toNumber(row.line_index),
      model: shortValue(row.model),
      solvent: shortValue(row.solvent),
      detail: shortValue(row.detail)
    })),
    gate: {
      verdict: gate.verdict,
      recommendation: gate.recommendation,
      caveat: gate.caveat,
      evidence: gate.evidence,
      termRows: gate.termRows
    },
    claimMatrix,
    comparabilityLedger,
    reproducibility: {
      caveats: [
        gate.caveat,
        "CPCM is an electrostatic reaction-field model; ordinary CPCM correction terms should not be reported as SMD or COSMO-RS free energies.",
        "SMD combines a C-PCM electrostatic component with a CDS non-electrostatic contribution; both terms should be reported separately when printed.",
        "ALPB/xTB shifts and COSMO-RS dGsolv values are model-specific thermodynamic quantities, not interchangeable with CPCM dielectric terms.",
        "Solvent identity, dielectric constant, refractive index for optical response, cavity surface construction, and input/output alignment must travel with solvent-effect claims."
      ],
      exports: [
        "orca-solvation-claim-protocol.json",
        "orca-solvation-comparability-ledger.json",
        "orca-solvation-history.csv",
        "solvation energy-term table",
        "cavity/surface diagnostics",
        "original ORCA Parser payload"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/solvationmodels.html",
        "https://www.faccts.de/docs/orca/6.1/tutorials/prop/cpcm.html"
      ]
    }
  };
}

function solvationModelFamily(modelText: string, flags: Record<string, unknown>) {
  if (/COSMO.?RS|OPEN.?COSMO/.test(modelText)) {
    return "COSMO-RS";
  }
  if (/ALPB|GBSA|XTB/.test(modelText)) {
    return "ALPB";
  }
  if (/SMD/.test(modelText) || flags.smd18 === true) {
    return "SMD";
  }
  if (/CPCM|C-PCM|COSMO/.test(modelText)) {
    return "CPCM";
  }
  return "unknown";
}

function solvationModelDetail(modelFamily: string) {
  if (modelFamily === "SMD") {
    return "CPCM electrostatics plus density-based CDS term and solvent parameters";
  }
  if (modelFamily === "COSMO-RS") {
    return "conductor sigma profiles plus thermodynamic solvation workflow";
  }
  if (modelFamily === "ALPB") {
    return "xTB-family analytical linearized Poisson-Boltzmann correction";
  }
  if (modelFamily === "CPCM") {
    return "continuum electrostatic reaction field on a molecular cavity";
  }
  return "model family not classified";
}

function solvationHasTerm(rows: ReturnType<typeof buildSolvationEnergyRows>, pattern: RegExp) {
  return rows.some((row) => pattern.test(row.label) || pattern.test(row.detail) || pattern.test(row.key));
}

function solvationTermValue(rows: ReturnType<typeof buildSolvationEnergyRows>, pattern: RegExp) {
  const row = rows.find((candidate) => pattern.test(candidate.label) || pattern.test(candidate.detail) || pattern.test(candidate.key));
  return row ? `${formatNullableNumber(row.valueEh, 8)} Eh / ${formatNullableNumber(row.valueKcalMol, 3)} kcal/mol` : "not printed";
}

function buildSolvationModelCards(solvation: Record<string, unknown>) {
  const summary = getRecord(solvation.summary);
  const active = getSolvationActiveBlock(solvation);
  const consistent = solvationInputOutputConsistent(summary);
  const cards = [
    {
      label: "Input model",
      value: summary.input_model ?? getArray(solvation.input_directives).filter(isPlainObject).slice(-1)[0]?.model,
      detail: "last active simple input or %cpcm/%cosmors directive",
      tone: "muted" as const
    },
    {
      label: "Output model",
      value: summary.output_model ?? active.model,
      detail: "latest printed solvation block selected by parser",
      tone: solvationAlignmentTone(consistent)
    },
    {
      label: "Input solvent",
      value: summary.input_solvent,
      detail: "requested solvent identity before output canonicalization",
      tone: "muted" as const
    },
    {
      label: "Output solvent",
      value: summary.output_solvent ?? active.solvent,
      detail: "printed solvent identity and parameter lookup",
      tone: "good" as const
    },
    {
      label: "Model blocks",
      value: `${shortValue(summary.cpcm_block_count ?? 0)} CPCM / ${shortValue(summary.alpb_block_count ?? 0)} ALPB / ${shortValue(summary.cosmors_block_count ?? 0)} COSMO-RS`,
      detail: "parser-separated output block families",
      tone: "muted" as const
    },
    {
      label: "Dielectric response",
      value: summary.epsilon ?? active.epsilon,
      detail: "finite dielectric constant when the model reports one",
      tone: "good" as const
    }
  ];
  return cards.filter((card) => card.value !== undefined && card.value !== null && card.value !== "");
}

function buildSolvationCavityRows(solvation: Record<string, unknown>) {
  const summary = getRecord(solvation.summary);
  const active = getSolvationActiveBlock(solvation);
  const rows = [
    ["Surface type", summary.surface_type ?? active.surface_type, "vdW/SES/SAS or Gaussian surface family", "surface"],
    ["Discretization", active.discretization_scheme, "surface charge discretization scheme", "surface"],
    ["Epsilon function", active.epsilon_function_type, "CPCM/COSMO-like epsilon scaling", "surface"],
    ["Radii scheme", active.radii_scheme, "cavity sphere/radius source", "surface"],
    ["Solvent radius", active.rsolv_ang, `Rsolv in ${ANGSTROM}`, "geometry"],
    ["Refractive index", active.refractive_index, "needed for optical/TD response solvent shifts", "optical"],
    ["Cavity points", active.cavity_surface_points ?? active.grid_points_per_atom, "surface grid size or per-atom grid", "grid"],
    ["Cavity area", active.cavity_surface_area, `printed area in ${ANGSTROM_SQUARED}`, "geometry"],
    ["Cavity volume", active.cavity_volume, `printed volume in ${ANGSTROM_CUBED}`, "geometry"],
    ["Surface charge", active.surface_charge, "apparent reaction-field surface charge", "charge"],
    ["Corrected charge", active.corrected_charge, "printed charge after correction", "charge"],
    ["Outlying correction", active.outlying_charge_correction_Eh, "outlying charge correction energy in Eh", "energy"]
  ];
  return rows
    .filter(([, value]) => value !== undefined && value !== null && value !== "")
    .map(([label, value, detail, className]) => ({
      label: String(label),
      value,
      detail: String(detail),
      className: String(className)
    }));
}

function buildSolvationEnergyRows(solvation: Record<string, unknown>) {
  const rows: Array<{ key: string; label: string; valueEh: number; valueKcalMol: number; detail: string }> = [];
  const pushEh = (key: string, label: string, value: unknown, detail: string) => {
    const valueEh = toNumber(value);
    if (valueEh === null) {
      return;
    }
    rows.push({
      key,
      label,
      valueEh,
      valueKcalMol: valueEh * HARTREE_TO_KCAL_MOL,
      detail
    });
  };
  const pushKcal = (key: string, label: string, value: unknown, detail: string) => {
    const valueKcalMol = toNumber(value);
    if (valueKcalMol === null) {
      return;
    }
    rows.push({
      key,
      label,
      valueEh: valueKcalMol / HARTREE_TO_KCAL_MOL,
      valueKcalMol,
      detail
    });
  };
  for (const [blockKey, block] of [
    ["cpcm", getRecord(solvation.cpcm)],
    ["alpb", getRecord(solvation.alpb)],
    ["cosmors", getRecord(solvation.cosmors)]
  ] as const) {
    pushEh(`${blockKey}-dielectric`, "CPCM dielectric", block.cpcm_dielectric_Eh, "electrostatic polarization term, Delta G_ENP-style");
    pushEh(`${blockKey}-cav-disp`, "Cavity + dispersion", block.free_energy_cav_disp_Eh, "non-electrostatic cavitation/dispersion term when printed");
    pushEh(`${blockKey}-smd-cds`, "SMD CDS", block.smd_cds_Eh, "SMD cavity-dispersion-solvent-structure term");
    pushKcal(`${blockKey}-smd-cds-kcal`, "SMD CDS", block.smd_cds_kcal_mol, "SMD CDS term reported in kcal/mol");
    pushEh(`${blockKey}-outlying`, "Outlying charge correction", block.outlying_charge_correction_Eh, "diagnostic correction printed separately from ordinary SCF terms");
    pushEh(`${blockKey}-alpb-shift`, "ALPB free-energy shift", block.free_energy_shift_Eh, "xTB/ALPB solvation free-energy shift");
    pushKcal(`${blockKey}-alpb-shift-kcal`, "ALPB free-energy shift", block.free_energy_shift_kcal_mol, "xTB/ALPB shift reported in kcal/mol");
    pushEh(`${blockKey}-dgsolv`, "COSMO-RS dGsolv", block.dGsolv_Eh, "free energy of solvation from OpenCOSMO-RS workflow");
    pushKcal(`${blockKey}-dgsolv-kcal`, "COSMO-RS dGsolv", block.dGsolv_kcal_mol, "free energy of solvation reported in kcal/mol");
  }
  const seen = new Set<string>();
  return rows.filter((row) => {
    const signature = `${row.label}:${row.valueEh.toPrecision(10)}`;
    if (seen.has(signature)) {
      return false;
    }
    seen.add(signature);
    return true;
  });
}

function buildSolvationHistoryRows(solvation: Record<string, unknown>) {
  const rows: Record<string, unknown>[] = [];
  for (const directive of getArray(solvation.input_directives).filter(isPlainObject)) {
    rows.push({
      source: directive.source ?? "input",
      line_index: directive.line_index ?? "",
      model: directive.model ?? "",
      solvent: directive.solvent ?? "",
      detail: directive.raw ?? directive.block ?? "input directive"
    });
  }
  for (const [source, blocks] of [
    ["output_cpcm", getArray(solvation.cpcm_blocks)],
    ["output_alpb", getArray(solvation.alpb_blocks)],
    ["output_cosmors", getArray(solvation.cosmors_blocks)]
  ] as const) {
    for (const block of blocks.filter(isPlainObject)) {
      rows.push({
        source,
        line_index: block.line_index ?? "",
        model: block.model ?? "",
        solvent: block.solvent ?? block.solvent_from_program_call ?? "",
        detail: solvationHistoryDetail(block)
      });
    }
  }
  return rows.sort((left, right) => (toNumber(left.line_index) ?? -1) - (toNumber(right.line_index) ?? -1));
}

function solvationHistoryDetail(block: Record<string, unknown>) {
  const parts = [
    block.epsilon !== undefined ? `eps ${shortValue(block.epsilon)}` : "",
    block.surface_type ? String(block.surface_type) : "",
    block.cavity_surface_points !== undefined ? `${shortValue(block.cavity_surface_points)} points` : "",
    block.dGsolv_kcal_mol !== undefined ? `dG ${shortValue(block.dGsolv_kcal_mol)} kcal/mol` : ""
  ].filter(Boolean);
  return parts.join(" / ") || "printed solvation block";
}

function solvationWorkflowCards(model: string) {
  if (model.includes("COSMO")) {
    return [
      { label: "Solute gas-phase", value: "required", detail: "gas-phase solute Gibbs energy remains part of final dG assembly", tone: "good" },
      { label: "Solute conductor", value: "sigma source", detail: "surface screening charge density comes from conductor calculation", tone: "good" },
      { label: "Solvent conductor", value: "separate species", detail: "solvent geometry/database entry participates in the COSMO-RS call", tone: "good" },
      { label: "dGsolv usage", value: "add to gas Gibbs", detail: "ORCA manual frames printed dGsolv as a thermodynamic correction", tone: "warn" }
    ];
  }
  if (model.includes("SMD")) {
    return [
      { label: "Electrostatic part", value: "CPCM engine", detail: "polarizable continuum plus solute reaction field", tone: "good" },
      { label: "CDS term", value: "density-based", detail: "non-electrostatic cavity/dispersion/solvent-structure contribution", tone: "good" },
      { label: "Solvent parameters", value: "limited library", detail: "SMD needs solvent parameters; unknown solvents need care", tone: "warn" },
      { label: "Optical response", value: "needs refractive index", detail: "TD/CIS solvent shifts require optical dielectric context", tone: "muted" }
    ];
  }
  if (model.includes("ALPB")) {
    return [
      { label: "Model context", value: "xTB/ALPB", detail: "ALPB is parsed separately from native C-PCM/SMD blocks", tone: "good" },
      { label: "Free-energy shift", value: "primary term", detail: "use the printed shift rather than a CPCM-style cavity term", tone: "good" },
      { label: "Temperature", value: "check block", detail: "ALPB output may expose temperature/reference-state fields", tone: "muted" },
      { label: "Compatibility", value: "method-bound", detail: "do not compare ALPB numbers as if they were SMD/CPCM terms", tone: "warn" }
    ];
  }
  return [
    { label: "Reaction field", value: "surface charges", detail: "C-PCM describes solvent by apparent polarization charges on the cavity", tone: "good" },
    { label: "Dielectric", value: "finite epsilon", detail: "bulk solvent response is represented by the printed dielectric constant", tone: "good" },
    { label: "Cavity", value: "surface model", detail: "Gaussian/SES/SAS surface details affect smoothness and gradients", tone: "muted" },
    { label: "Non-electrostatic term", value: "not default CPCM", detail: "regular CPCM does not add a cav+disp term unless the model prints one", tone: "warn" }
  ];
}
