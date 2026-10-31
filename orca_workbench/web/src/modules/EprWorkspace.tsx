import { Fragment, useState } from "react";
import { selectEprTensorSource } from "./eprTensorSelection";
import type { PropertiesResponse } from "../api";
import type { TableDataset } from "../workbenchModules/types";
import { DomainWorkspace } from "./DataWorkspaces";
import { PlotExportMenu } from "./PlotExportMenu";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { getCasscfObject, getEprObject, keyMatchesView } from "../workbenchModules/moduleSelectors";
import { inferMolecularCharge, inferMolecularMultiplicity } from "./moleculeReadouts";
import {
  downloadFile,
  downloadCsv,
  firstNumber,
  formatEasySpinNumber,
  formatNumber,
  formatNullableNumber,
  formatSignedNumber,
  getArray,
  getRecord,
  isPlainObject,
  previewValue,
  shortValue,
  toNumber
} from "./workbenchShared";
import {
  CM1_TO_MHZ,
  EPR_DEFAULT_MW_FREQ_GHZ,
  EPR_FIELD_MT_PER_GHZ_OVER_G,
  EPR_MAX_RHOMBICITY,
  FREE_ELECTRON_G,
  getBasisSetObject,
  getContextObject,
  getJobSnapshotObject,
  getMetadataObject
} from "../workbenchDomain";
import type {
  EprClaimRouteRow,
  EprFieldWindowPreview,
  EprGateRow,
  EprGateTone,
  EprHyperfineSummaryRow,
  EprInterpretationGate,
  EprSimulationProtocolManifest,
  EprTermChip
} from "../workbenchDomain";
export function EprWorkspace({
  properties,
  visibleKeys,
  tables
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
}) {
  const eprPayload = getEprObject(properties);
  const casscf = getCasscfObject(properties);
  const relativistic = getRecord(casscf?.relativistic);
  const allQdptBlocks = getArray(relativistic.qdpt_blocks).filter(isPlainObject);
  const [sourceKey, setSourceKey] = useState("");
  const [gIndex, setGIndex] = useState(0);
  const [dIndex, setDIndex] = useState(0);
  const selectedSource = selectEprTensorSource(eprPayload, allQdptBlocks, sourceKey, gIndex, dIndex);
  const { epr, qdptBlocks, gMatrices, dTensors } = selectedSource;
  const eprTables = selectedSource.key === "epr" ? tables.filter((table) => keyMatchesView(table.propertyKey, "epr")) : [];
  const metadata = getMetadataObject(properties);
  const context = getContextObject(properties);
  const basis = getBasisSetObject(properties);
  const snapshot = getJobSnapshotObject(properties);

  if (!eprPayload && !allQdptBlocks.length) {
    return (
      <DomainEmpty
        title="No EPR tensor payload was detected"
        body="The Workbench could not find g-tensors, ZFS tensors, hyperfine, EFG, or QDPT EPR data in the selected properties."
        fallback={properties ? <DomainWorkspace view="epr" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  const zfs = getRecord(epr?.zero_field_splitting);
  const gTensor = getRecord(epr?.g_tensor);
  const firstG = selectedSource.selectedG;
  const firstGFactors = getRecord(firstG.g_factors);
  const firstD = selectedSource.selectedD;
  const fallbackGValues = eprPrincipalGValues(gTensor);
  const gx = firstNumber(firstGFactors.x, fallbackGValues[0]);
  const gy = firstNumber(firstGFactors.y, fallbackGValues[1]);
  const gz = firstNumber(firstGFactors.z, fallbackGValues[2]);
  const reportedGTotal = getRecord(getRecord(gTensor.breakdown)["g(tot)"] ?? getRecord(gTensor.breakdown).Total ?? getRecord(gTensor.breakdown)["Total-1c"] ?? getRecord(gTensor.breakdown)["Total-2c"]);
  const gIso = firstNumber(firstGFactors.iso, reportedGTotal.iso, gIsoFromValues([gx, gy, gz]));
  const gSpread = gSpreadFromValues([gx, gy, gz]);
  const dValue = firstNumber(firstD["D_cm-1"], firstD.D_cm_1, zfs["D_cm-1"], zfs.D_cm_1);
  const eOverD = firstNumber(firstD.E_over_D, zfs.E_over_D);
  const hyperfine = getRecord(epr?.hyperfine);
  const hyperfineNuclei = getArray(hyperfine.nuclei).filter(isPlainObject);
  const charge = inferMolecularCharge(properties);
  const multiplicity = selectedSource.block ? firstNumber(selectedSource.block.multiplicity) : inferMolecularMultiplicity(properties);
  const spinS = multiplicity !== null && multiplicity >= 1 ? (multiplicity - 1) / 2 : null;
  const interpretationGate = buildEprInterpretationGate({
    gx,
    gy,
    gz,
    gIso,
    gSpread,
    gTensor,
    zfs,
    dValue,
    eOverD,
    hyperfineNuclei,
    qdptBlocks,
    gMatrices,
    dTensors
  });
  const simulationProtocolRows = buildEprSimulationProtocolRows({
    spinS,
    multiplicity,
    gx,
    gy,
    gz,
    gIso,
    gSpread,
    gTensor,
    dValue,
    eOverD,
    zfs,
    hyperfineNuclei,
    qdptBlocks,
    gMatrices,
    dTensors
  });
  const claimRouteRows = buildEprClaimRouteRows({
    spinS,
    multiplicity,
    gx,
    gy,
    gz,
    gIso,
    gSpread,
    gTensor,
    dValue,
    eOverD,
    zfs,
    hyperfineNuclei,
    qdptBlocks,
    gMatrices,
    dTensors,
    simulationProtocolRows,
    interpretationGate
  });
  const simulationProtocolManifest = { ...buildEprSimulationProtocolManifest({
    metadata,
    context,
    basis,
    snapshot,
    charge,
    spinS,
    multiplicity,
    gx,
    gy,
    gz,
    gIso,
    gSpread,
    gTensor,
    dValue,
    eOverD,
    zfs,
    hyperfineNuclei,
    qdptBlocks,
    gMatrices,
    dTensors,
    interpretationGate,
    simulationProtocolRows,
    claimRouteRows
  }), source_selection: { source: selectedSource.key, label: selectedSource.label, qdpt_block_index: selectedSource.blockIndex, g_matrix_index: selectedSource.selectedGIndex, d_tensor_index: selectedSource.selectedDIndex } };

  return (
    <div className="domain-visual-workspace epr-workspace">
      <div className="scientific-toolbar" aria-label="EPR tensor source">
        <label>Tensor source<select aria-label="EPR tensor source" value={selectedSource.key} onChange={event => { setSourceKey(event.target.value); setGIndex(0); setDIndex(0); }}>
          {eprPayload && <option value="epr">EPR section</option>}
          {allQdptBlocks.map((block,index) => <option key={index} value={`qdpt:${index}`}>{String(block.label ?? `QDPT block ${index+1}`)} · block {index+1}</option>)}
        </select></label>
        {gMatrices.length > 1 && <label>g matrix<select aria-label="Selected EPR g matrix" value={selectedSource.selectedGIndex} onChange={event => setGIndex(Number(event.target.value))}>{gMatrices.map((matrix,index)=><option key={index} value={index}>{String(matrix.label ?? matrix.state ?? `Matrix ${index+1}`)}</option>)}</select></label>}
        {dTensors.length > 1 && <label>D tensor<select aria-label="Selected EPR D tensor" value={selectedSource.selectedDIndex} onChange={event => setDIndex(Number(event.target.value))}>{dTensors.map((tensor,index)=><option key={index} value={index}>{String(tensor.label ?? tensor.state ?? `Tensor ${index+1}`)}</option>)}</select></label>}
        <button type="button" onClick={() => downloadFile("orca-epr-selected-source.json", "application/json", JSON.stringify({source:simulationProtocolManifest.source_selection, data:selectedSource.block ?? epr},null,2))}>Export selected tensor source</button>
      </div>
      <section className="epr-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">EPR tensor workspace</p>
            <h3>g matrix, zero-field splitting, orientation, and QDPT context</h3>
          </div>
          <span className="density-badge">{qdptBlocks.length ? `${qdptBlocks.length} QDPT block(s)` : "EPR section"}</span>
        </div>
        <div className="epr-metric-grid">
          <article className="metric-card">
            <span>g iso</span>
            <strong>{formatNullableNumber(gIso, 7)}</strong>
            <small>{gx !== null ? `gx ${formatNullableNumber(gx, 7)}` : "principal values not reported"}</small>
          </article>
          <article className="metric-card">
            <span>g anisotropy</span>
            <strong>{formatNullableNumber(gSpread, 7)}</strong>
            <small>max(g) - min(g)</small>
          </article>
          <article className="metric-card">
            <span>D</span>
            <strong>{dValue !== null ? formatNumber(dValue, 6, " cm-1") : "N/A"}</strong>
            <small>zero-field splitting</small>
          </article>
          <article className="metric-card">
            <span>E/D</span>
            <strong>{formatNullableNumber(eOverD, 6)}</strong>
            <small>rhombicity ratio</small>
          </article>
          <article className="metric-card">
            <span>Hyperfine nuclei</span>
            <strong>{hyperfineNuclei.length || shortValue(hyperfine.nucleus_count)}</strong>
            <small>{hyperfineNuclei.length ? "nucleus tensors parsed" : "not detected"}</small>
          </article>
        </div>
      </section>
      <EprSpinHamiltonianPanel
        spinS={spinS}
        gx={gx}
        gy={gy}
        gz={gz}
        gIso={gIso}
        gTensor={gTensor}
        dValue={dValue}
        eOverD={eOverD}
        zfs={zfs}
        hyperfineNuclei={hyperfineNuclei}
        qdptBlocks={qdptBlocks}
        gMatrices={gMatrices}
        dTensors={dTensors}
      />
      <EprTensorPanel title="Principal g factors" entries={[
        ["gx", gx],
        ["gy", gy],
        ["gz", gz],
        ["giso", gIso]
      ]} />
      <EprOrientationPanel orientation={getRecord(gTensor.orientation)} />
      <EprGMatrixPanel gMatrices={gMatrices} />
      <EprZfsPanel dTensors={dTensors.length ? dTensors : [zfs]} />
      <EprHyperfinePanel nuclei={hyperfineNuclei} />
      {eprTables.map(table => <TablePreview key={table.id} table={table} maxRows={10} />)}
      <ModuleAuditDrawer
        title="EPR method notes and exports"
        summary="Interpretation gate, claim routes, simulation protocol, and EasySpin-style handoff."
      >
        <EprInterpretationGatePanel gate={interpretationGate} />
        <EprClaimRoutePanel rows={claimRouteRows} manifest={simulationProtocolManifest} />
        <EprSimulationProtocolPanel rows={simulationProtocolRows} manifest={simulationProtocolManifest} />
      </ModuleAuditDrawer>
    </div>
  );
}

function EprSimulationProtocolPanel({
  rows,
  manifest
}: {
  rows: EprGateRow[];
  manifest: EprSimulationProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="epr-protocol-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">EPR simulation protocol</p>
          <h3>What ORCA provides, and what a spectrum still needs</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-epr-simulation-protocol.json", "application/json", manifestText)}
        >
          Export EPR protocol
        </button>
      </div>
      <p className="quiet-text">Spin-system parameters are not a cw EPR spectrum until the experiment, broadening, and sample model are declared.</p>
      <div className="epr-protocol-grid" aria-label="EPR simulation protocol checklist">
        {rows.map((row) => (
          <article className={`epr-protocol-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function EprInterpretationGatePanel({ gate }: { gate: EprInterpretationGate }) {
  return (
    <section className={`epr-gate-panel ${gate.tone}`}>
      <div className="panel-headline">
        <div>
          <p className="eyebrow">EPR interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Spin-Hamiltonian tensors, frames, units, nuclei, and simulation handoff stay together.</span>
      </div>
      <div className="epr-gate-summary-grid">
        <article className={`epr-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="epr-gate-card">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="epr-gate-card caution">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="epr-evidence-grid" aria-label="EPR interpretation evidence">
        {gate.evidence.map((row) => (
          <div className={`epr-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
      <div className="epr-report-grid" aria-label="EPR reporting checklist">
        {gate.reportRows.map((row) => (
          <div className={`epr-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function EprClaimRoutePanel({
  rows,
  manifest
}: {
  rows: EprClaimRouteRow[];
  manifest: EprSimulationProtocolManifest;
}) {
  if (!rows.length) {
    return null;
  }
  const manifestText = JSON.stringify({
    schema: "orca-workbench/epr-claim-route-matrix.v1",
    claimRouteMatrix: rows,
    parserAuthority: "ORCA Parser remains the authority for parsed spin-Hamiltonian tensors, units, frames, nuclei, QDPT blocks, and source provenance.",
    linkedProtocol: manifest.schema,
    sourceExports: manifest.reproducibility.exports
  }, null, 2);
  return (
    <section className="epr-route-panel wb-panel" aria-label="EPR claim-route matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">EPR claim-route matrix</p>
          <h3>Route tensor, hyperfine, field-window, and spectrum language</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-epr-claim-routes.json", "application/json", manifestText)}>
          Export EPR claim routes
        </button>
      </div>
      <p className="quiet-text">
        g shifts, ZFS, hyperfine, EFG/Q, resonance-field previews, and simulated spectra are separate claims; ORCA Parser remains the authority for parsed evidence.
      </p>
      <div className="epr-route-grid">
        {rows.map((row) => (
          <article className={`epr-route-row ${row.tone}`} key={row.key}>
            <span>{row.route}</span>
            <strong>{row.currentEvidence}</strong>
            <em>{row.requiredEvidence}</em>
            <small>{row.allowedLanguage}</small>
            <i>{row.forbiddenLanguage}</i>
            <b>{row.handoff}</b>
          </article>
        ))}
      </div>
    </section>
  );
}

function EprSpinHamiltonianPanel({
  spinS,
  gx,
  gy,
  gz,
  gIso,
  gTensor,
  dValue,
  eOverD,
  zfs,
  hyperfineNuclei,
  qdptBlocks,
  gMatrices,
  dTensors
}: {
  spinS: number | null;
  gx: number | null;
  gy: number | null;
  gz: number | null;
  gIso: number | null;
  gTensor: Record<string, unknown>;
  dValue: number | null;
  eOverD: number | null;
  zfs: Record<string, unknown>;
  hyperfineNuclei: Record<string, unknown>[];
  qdptBlocks: Record<string, unknown>[];
  gMatrices: Record<string, unknown>[];
  dTensors: Record<string, unknown>[];
}) {
  const gRows = [
    { label: "gx", value: gx },
    { label: "gy", value: gy },
    { label: "gz", value: gz },
    { label: "giso", value: gIso }
  ]
    .filter((row): row is { label: string; value: number } => row.value !== null)
    .map((row) => ({ ...row, shift: row.value - FREE_ELECTRON_G }));
  const maxAbsShift = Math.max(...gRows.map((row) => Math.abs(row.shift)), 0.000001);
  const rhombicity = classifyEprRhombicity(eOverD);
  const eValue = dValue !== null && eOverD !== null ? dValue * eOverD : null;
  const resonancePreview = buildEprResonanceFieldPreview([
    { label: "gx", g: gx },
    { label: "gy", g: gy },
    { label: "gz", g: gz },
    { label: "giso", g: gIso }
  ]);
  const terms = buildEprTermChips({
    gx,
    gy,
    gz,
    dValue,
    eOverD,
    gTensor,
    zfs,
    hyperfineNuclei,
    qdptBlocks,
    gMatrices,
    dTensors
  });
  const hyperfineRows = buildEprHyperfineSummaryRows(hyperfineNuclei);
  const easySpinSnippet = buildEprEasySpinSnippet({
    spinS,
    gx,
    gy,
    gz,
    gIso,
    dValue,
    eOverD,
    hyperfineRows,
    qdptBlocks,
    gMatrices,
    dTensors
  });

  return (
    <section className="epr-panel epr-spin-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Spin Hamiltonian</p>
          <h3>Field-position, hyperfine, and ZFS terms</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-epr-easyspin-params.txt", "text/plain", easySpinSnippet)}
        >
          Export EasySpin text
        </button>
      </div>

      <div className="epr-term-strip">
        {terms.map((term) => (
          <span className={`epr-term-chip ${term.tone}`} key={term.label}>
            <strong>{term.label}</strong>
            <small>{term.detail}</small>
          </span>
        ))}
      </div>

      <EprFieldWindowPanel
        preview={resonancePreview}
        hyperfineRows={hyperfineRows}
        dValue={dValue}
        eOverD={eOverD}
        gSpread={gSpreadFromValues([gx, gy, gz])}
      />

      <div className="epr-spin-grid">
        <article className="epr-spin-card">
          <div>
            <strong>g shifts from free electron</strong>
            <small>ge {FREE_ELECTRON_G.toFixed(7)}</small>
          </div>
          <div className="epr-g-shift-list">
            {gRows.length ? gRows.map((row) => (
              <div className={row.shift < 0 ? "epr-g-shift-row negative" : "epr-g-shift-row"} key={row.label}>
                <span>{row.label}</span>
                <i style={{ width: `${Math.max(3, (Math.abs(row.shift) / maxAbsShift) * 100)}%` }} />
                <strong>{formatSignedNumber(row.shift, 7)}</strong>
              </div>
            )) : <em>principal g values unavailable</em>}
          </div>
        </article>

        <article className="epr-spin-card">
          <div>
            <strong>ZFS rhombicity</strong>
            <small>{rhombicity.detail}</small>
          </div>
          <dl className="epr-spin-definition">
            <div>
              <dt>D</dt>
              <dd>{dValue !== null ? formatNumber(dValue, 6, " cm-1") : "N/A"}</dd>
            </div>
            <div>
              <dt>E</dt>
              <dd>{eValue !== null ? formatNumber(eValue, 6, " cm-1") : "N/A"}</dd>
            </div>
            <div>
              <dt>E/D</dt>
              <dd>{formatNullableNumber(eOverD, 6)} <span className={`epr-rhombicity ${rhombicity.tone}`}>{rhombicity.label}</span></dd>
            </div>
          </dl>
        </article>

        <article className="epr-spin-card">
          <div>
            <strong>Hyperfine / EFG nuclei</strong>
            <small>{hyperfineRows.length ? "sorted by largest A magnitude" : "no nucleus tensors parsed"}</small>
          </div>
          <div className="epr-hyperfine-rank">
            {hyperfineRows.slice(0, 4).map((row) => (
              <div className="epr-hyperfine-row" key={row.label}>
                <span>{row.label}</span>
                <strong>{formatNullableNumber(row.isoMHz, 3)} MHz</strong>
                <small>
                  A [{row.principalMHz.map((value) => formatNullableNumber(value, 2)).join(", ")}]
                  {row.hasEfg ? " | EFG/Q" : ""}
                </small>
              </div>
            ))}
            {!hyperfineRows.length && <em>A/Q tensors unavailable</em>}
          </div>
        </article>

        <article className="epr-spin-card">
          <div>
            <strong>X-band field preview</strong>
            <small>{formatNullableNumber(resonancePreview.frequencyGHz, 1)} GHz first-pass field positions</small>
          </div>
          <dl className="epr-spin-definition">
            <div>
              <dt>Range</dt>
              <dd>
                {resonancePreview.minMt !== null && resonancePreview.maxMt !== null
                  ? `${formatNullableNumber(resonancePreview.minMt, 1)}-${formatNullableNumber(resonancePreview.maxMt, 1)} mT`
                  : "N/A"}
              </dd>
            </div>
            <div>
              <dt>CenterSweep</dt>
              <dd>
                {resonancePreview.centerMt !== null && resonancePreview.sweepMt !== null
                  ? `[${formatNullableNumber(resonancePreview.centerMt, 1)} ${formatNullableNumber(resonancePreview.sweepMt, 1)}] mT`
                  : "N/A"}
              </dd>
            </div>
            <div>
              <dt>Status</dt>
              <dd>g-only sanity check</dd>
            </div>
          </dl>
        </article>
      </div>

      <pre className="epr-easyspin-box"><code>{easySpinSnippet}</code></pre>
    </section>
  );
}

function EprFieldWindowPanel({
  preview,
  hyperfineRows,
  dValue,
  eOverD,
  gSpread
}: {
  preview: EprFieldWindowPreview;
  hyperfineRows: EprHyperfineSummaryRow[];
  dValue: number | null;
  eOverD: number | null;
  gSpread: number | null;
}) {
  const width = 880;
  const height = 214;
  const pad = { left: 54, right: 24, top: 34, bottom: 44 };
  const rows = preview.rows;
  const hasMarkers = rows.length > 0 && preview.minMt !== null && preview.maxMt !== null;
  const rawSpan = hasMarkers ? Math.max((preview.maxMt ?? 0) - (preview.minMt ?? 0), 18) : 80;
  const rangeMin = hasMarkers ? Math.max(0, Math.floor(((preview.minMt ?? 0) - rawSpan * 0.32) / 5) * 5) : 260;
  const rangeMax = hasMarkers ? Math.ceil(((preview.maxMt ?? 0) + rawSpan * 0.32) / 5) * 5 : 420;
  const rangeSpan = Math.max(rangeMax - rangeMin, 1);
  const axisY = height - pad.bottom;
  const markerTop = pad.top + 10;
  const markerStep = rows.length > 1 ? Math.min(28, (axisY - markerTop - 12) / (rows.length - 1)) : 0;
  const xScale = (fieldMt: number) => pad.left + ((fieldMt - rangeMin) / rangeSpan) * (width - pad.left - pad.right);
  const ticks = Array.from({ length: 5 }, (_, index) => rangeMin + (rangeSpan * index) / 4);
  const dMHz = dValue !== null ? dValue * CM1_TO_MHZ : null;
  const eMHz = dValue !== null && eOverD !== null ? dValue * eOverD * CM1_TO_MHZ : null;
  const strongestHyperfine = hyperfineRows[0] ?? null;
  const manifest = {
    schema: "orca-workbench/epr-field-window-preview/v1",
    frequency_GHz: preview.frequencyGHz,
    field_axis_mT: {
      range: hasMarkers ? [rangeMin, rangeMax] : null,
      marker_min: preview.minMt,
      marker_max: preview.maxMt,
      center_sweep: preview.centerMt !== null && preview.sweepMt !== null ? [preview.centerMt, preview.sweepMt] : null,
      easyspin_exp_range: preview.minMt !== null && preview.maxMt !== null ? [preview.minMt, preview.maxMt] : null
    },
    g_markers: rows.map((row) => ({
      label: row.label,
      g: row.g,
      delta_g: row.deltaG,
      field_mT: row.fieldMt
    })),
    broadening_inputs_not_modeled: {
      hyperfine_top: strongestHyperfine
        ? {
            label: strongestHyperfine.label,
            principal_MHz: strongestHyperfine.principalMHz,
            iso_MHz: strongestHyperfine.isoMHz
          }
        : null,
      zfs_D_MHz: dMHz,
      zfs_E_MHz: eMHz
    },
    caveats: [
      "This is a g-only resonance-field preview for choosing an EasySpin/resfields/pepper field window.",
      "Hyperfine, ZFS, strain, line width, orientation selection, temperature, isotope abundance, and sample model are not simulated here.",
      "Keep ORCA tensor frame, gauge/origin caveat, units, spin S, and SOC/relativistic treatment with EPR claims."
    ]
  };
  const cards: EprGateRow[] = [
    {
      key: "range",
      label: "Exp.Range seed",
      value: preview.minMt !== null && preview.maxMt !== null
        ? `[${formatNullableNumber(preview.minMt, 1)} ${formatNullableNumber(preview.maxMt, 1)}] mT`
        : "set Sys.g first",
      detail: "Use as a first-pass magnetic-field window for EasySpin resfields or pepper, then widen for splitting and broadening.",
      tone: hasMarkers ? "good" : "muted"
    },
    {
      key: "centersweep",
      label: "CenterSweep seed",
      value: preview.centerMt !== null && preview.sweepMt !== null
        ? `[${formatNullableNumber(preview.centerMt, 1)} ${formatNullableNumber(preview.sweepMt, 1)}] mT`
        : "not ready",
      detail: `${formatNullableNumber(preview.frequencyGHz, 3)} GHz X-band starting point; replace with the experimental microwave frequency.`,
      tone: hasMarkers ? "good" : "muted"
    },
    {
      key: "g-spread",
      label: "g anisotropy",
      value: gSpread !== null ? formatNullableNumber(gSpread, 7) : "N/A",
      detail: rows.length ? `${rows.length} g marker(s) plotted; field order is inverse to g value.` : "No g principal markers reached the preview.",
      tone: rows.length >= 3 ? "good" : rows.length ? "warn" : "muted"
    },
    {
      key: "broadening",
      label: "Broadening inputs",
      value: strongestHyperfine
        ? `${strongestHyperfine.label} Amax ${formatNullableNumber(strongestHyperfine.magnitude, 2)} MHz`
        : dMHz !== null ? `D ${formatNullableNumber(dMHz, 2)} MHz` : "not simulated",
      detail: "Hyperfine and ZFS are listed as simulation inputs, not drawn as line splitting in this g-only preview.",
      tone: strongestHyperfine || dMHz !== null ? "warn" : "muted"
    }
  ];

  return (
    <section className="epr-panel epr-field-window-panel wb-panel" aria-label="EPR resonance-field window preview">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Resonance-field window</p>
          <h3>g-only field-axis preview for EasySpin handoff</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-epr-field-window.json", "application/json", JSON.stringify(manifest, null, 2))}
        >
          Export field window
        </button>
      </div>
      <p className="quiet-text">Principal g values are converted to first-pass X-band field positions; hyperfine, ZFS, broadening, and sample/orientation models still belong in the simulation.</p>
      <div className="epr-field-window-layout">
        <div className="primary-chart epr-field-window-svg-shell">
          <PlotExportMenu filename="orca-epr-field-window" data={rows.map((row) => ({ label: row.label, g: row.g, delta_g: row.deltaG, field_mT: row.fieldMt }))}
            settings={{ microwave_frequency_GHz: preview.frequencyGHz, field_min_mT: preview.minMt, field_max_mT: preview.maxMt, model: "g-only resonance markers", width, height }} />
          <svg className="epr-field-window-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="EPR g-only resonance field preview">
            <rect x="0" y="0" width={width} height={height} className="epr-field-bg" />
            {ticks.map((tick) => {
              const x = xScale(tick);
              return (
                <g key={`field-tick-${tick.toFixed(3)}`} className="epr-field-tick">
                  <line x1={x} y1={pad.top} x2={x} y2={axisY + 7} />
                  <text x={x} y={axisY + 26} textAnchor="middle">{formatNullableNumber(tick, 0)}</text>
                </g>
              );
            })}
            <line x1={pad.left} y1={axisY} x2={width - pad.right} y2={axisY} className="epr-field-axis" />
            <text x={(pad.left + width - pad.right) / 2} y={height - 8} textAnchor="middle" className="epr-field-axis-label">
              Magnetic field / mT at {formatNullableNumber(preview.frequencyGHz, 3)} GHz
            </text>
            {rows.map((row, index) => {
              const x = xScale(row.fieldMt);
              const y = markerTop + markerStep * index;
              const markerClass = row.label === "giso" ? "iso" : "principal";
              return (
                <g key={`field-marker-${row.label}`} className={`epr-field-marker ${markerClass}`}>
                  <line x1={x} y1={y + 10} x2={x} y2={axisY} />
                  <circle cx={x} cy={y} r={6} />
                  <text x={Math.min(x + 10, width - 118)} y={y + 4}>
                    {row.label} {formatNullableNumber(row.fieldMt, 1)} mT
                  </text>
                </g>
              );
            })}
            {!rows.length && (
              <text x={width / 2} y={height / 2} textAnchor="middle" className="epr-field-empty">
                Principal g values are needed for a field-axis preview.
              </text>
            )}
          </svg>
        </div>
        <div className="epr-field-window-cards">
          {cards.map((card) => (
            <article className={`epr-field-window-card ${card.tone}`} key={card.key}>
              <span>{card.label}</span>
              <strong>{card.value}</strong>
              <small>{card.detail}</small>
            </article>
          ))}
        </div>
      </div>
      <div className="epr-field-window-list" aria-label="EPR field marker table">
        {rows.map((row) => (
          <div className="epr-field-window-row" key={`field-row-${row.label}`}>
            <span>{row.label}</span>
            <strong>{formatNullableNumber(row.g, 7)}</strong>
            <em>{formatSignedNumber(row.deltaG, 7)} Delta-g</em>
            <small>{formatNullableNumber(row.fieldMt, 2)} mT</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function EprTensorPanel({ title, entries }: { title: string; entries: Array<[string, number | null]> }) {
  const usable = entries.filter(([, value]) => value !== null);
  if (!usable.length) {
    return null;
  }
  const maxAbs = Math.max(...usable.map(([, value]) => Math.abs(value ?? 0)), 1);
  return (
    <section className="epr-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Tensor summary</p>
          <h3>{title}</h3>
        </div>
      </div>
      <div className="epr-factor-list">
        {usable.map(([label, value]) => (
          <div className="epr-factor-row" key={label}>
            <span>{label}</span>
            <i style={{ width: `${Math.max(4, (Math.abs(value ?? 0) / maxAbs) * 100)}%` }} />
            <strong>{formatNullableNumber(value, 7)}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}

function EprOrientationPanel({ orientation }: { orientation: Record<string, unknown> }) {
  const rows = ["X", "Y", "Z"]
    .map((axis) => ({ axis, values: getArray(orientation[axis]).map(toNumber) }))
    .filter((row) => row.values.some((value) => value !== null));
  if (!rows.length) {
    return null;
  }
  return (
    <section className="epr-panel epr-orientation-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Orientation</p>
          <h3>Principal-axis direction cosines</h3>
        </div>
      </div>
      <div className="epr-matrix">
        <span />
        <strong>x</strong>
        <strong>y</strong>
        <strong>z</strong>
        {rows.map((row) => (
          <Fragment key={row.axis}>
            <strong>{row.axis}</strong>
            {[0, 1, 2].map((index) => <span key={`${row.axis}-${index}`}>{formatNullableNumber(row.values[index], 7)}</span>)}
          </Fragment>
        ))}
      </div>
    </section>
  );
}

function EprGMatrixPanel({ gMatrices }: { gMatrices: Record<string, unknown>[] }) {
  const [showAll, setShowAll] = useState(false);
  if (!gMatrices.length) {
    return null;
  }
  return (
    <section className="epr-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">QDPT g matrices</p>
          <h3>{gMatrices.length} parsed g-matrix contributions</h3>
            <span className="quiet-text">Showing {showAll ? gMatrices.length : Math.min(6, gMatrices.length)} of {gMatrices.length}</span>
            {gMatrices.length > 6 && <button type="button" onClick={() => setShowAll(!showAll)}>{showAll ? "Show first 6" : "Show all contributions"}</button>}
        </div>
      </div>
      <div className="epr-card-grid">
        {gMatrices.slice(0, showAll ? undefined : 6).map((matrix, index) => {
          const factors = getRecord(matrix.g_factors);
          const shifts = getRecord(matrix.g_shifts);
          return (
            <article className="epr-card" key={`${index}-${shortValue(matrix.title)}`}>
              <strong>{shortValue(matrix.title)}</strong>
              <span>iso {formatNullableNumber(toNumber(factors.iso), 7)}</span>
              <small>
                x {formatNullableNumber(toNumber(factors.x), 7)} | y {formatNullableNumber(toNumber(factors.y), 7)} | z {formatNullableNumber(toNumber(factors.z), 7)}
              </small>
              {toNumber(shifts.iso) !== null && <em>shift iso {formatNullableNumber(toNumber(shifts.iso), 7)}</em>}
            </article>
          );
        })}
      </div>
    </section>
  );
}

function EprZfsPanel({ dTensors }: { dTensors: Record<string, unknown>[] }) {
  const rows = dTensors.filter((tensor) => Object.keys(tensor).length);
  if (!rows.length) {
    return null;
  }
  return (
    <section className="epr-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Zero-field splitting</p>
          <h3>All {rows.length} D tensor contributions</h3>
        </div>
      </div>
      <div className="epr-card-grid">
        {rows.map((tensor, index) => (
          <article className="epr-card" key={`${index}-${shortValue(tensor.title)}`}>
            <strong>{shortValue(tensor.title ?? `ZFS contribution ${index + 1}`)}</strong>
            <span>D {formatNullableNumber(firstNumber(tensor["D_cm-1"], tensor.D_cm_1), 6)} cm-1</span>
            <small>E/D {formatNullableNumber(toNumber(tensor.E_over_D), 6)}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function EprHyperfinePanel({ nuclei }: { nuclei: Record<string, unknown>[] }) {
  const [rowLimit, setRowLimit] = useState(10);
  const ranked = nuclei.map((nucleus, index) => {
    const principal = eprHyperfinePrincipalValues(nucleus);
    const components = getRecord(nucleus.principal_components);
    const total = getRecord(components["A(Tot)"] ?? components["A(total)"] ?? components["A(TOTAL)"] ?? components.total);
    const componentSource = getArray(total.values_MHz).some((value) => toNumber(value) !== null) ? "reported principal values" : "principal values not reported; inspect tensor details";
    const known = principal.filter((value): value is number => value !== null);
    return { nucleus, index, principal, componentSource, magnitude: known.length ? Math.max(...known.map(Math.abs)) : null };
  }).sort((a, b) => (b.magnitude ?? -1) - (a.magnitude ?? -1) || a.index - b.index);
  if (!ranked.length) return null;
  const visible = ranked.slice(0, rowLimit || undefined);
  const exportRows = ranked.map(({ nucleus, index, principal, componentSource, magnitude }) => ({
    parser_order: index + 1, atom_index: nucleus.atom_index, element: nucleus.element, isotope: nucleus.isotope ?? nucleus.nucleus,
    A_1_MHz: principal[0], A_2_MHz: principal[1], A_3_MHz: principal[2], max_abs_A_MHz: magnitude, component_source: componentSource,
    has_efg: eprNucleusHasEfg(nucleus)
  }));
  return <section className="epr-panel wb-panel">
    <div className="panel-headline compact"><div><p className="eyebrow">Hyperfine / EFG</p><h3>Nuclei by largest reported |A| component</h3></div></div>
    <div className="scientific-toolbar">
      <label>Nuclei shown<select aria-label="Hyperfine nuclei shown" value={rowLimit} onChange={(event) => setRowLimit(Number(event.target.value))}>
        <option value={10}>10</option><option value={25}>25</option><option value={0}>All {ranked.length}</option>
      </select></label>
      <span className="quiet-text">Showing {visible.length} of {ranked.length}; missing A values last.</span>
      <button type="button" onClick={() => downloadCsv("orca-epr-all-nuclei.csv", exportRows, Object.keys(exportRows[0] ?? {}))}>Export all nuclei CSV</button>
      <button type="button" onClick={() => downloadFile("orca-epr-all-nuclei.json", "application/json", JSON.stringify(nuclei, null, 2))}>Export all tensors JSON</button>
    </div>
    <div className="epr-card-grid">{visible.map(({ nucleus, index, principal, componentSource }) => <article className="epr-card" key={`${index}-${shortValue(nucleus.atom_index)}`}>
      <strong>{shortValue(nucleus.element)} {shortValue(nucleus.atom_index)}</strong>
      <span>{shortValue(nucleus.isotope ? `isotope ${nucleus.isotope}` : nucleus.nucleus)}</span>
      <small>{componentSource}: A [{principal.map((value) => formatNullableNumber(value, 3)).join(", ")}] MHz</small>
      <details><summary>Tensor details</summary><pre>{JSON.stringify(nucleus, null, 2)}</pre></details>
    </article>)}</div>
  </section>;
}

export function eprPrincipalGValues(gTensor: Record<string, unknown>): Array<number | null> {
  const breakdown = getRecord(gTensor.breakdown);
  const total = getRecord(breakdown["g(tot)"] ?? breakdown.Total ?? breakdown["Total"] ?? breakdown["Total-1c"] ?? breakdown["Total-2c"]);
  const values = getArray(total.values).map(toNumber);
  if (values.some((value) => value !== null)) {
    return [values[0] ?? null, values[1] ?? null, values[2] ?? null];
  }
  return [null, null, null];
}

function gIsoFromValues(values: Array<number | null>) {
  const numeric = values.filter((value): value is number => value !== null);
  return numeric.length === 3 ? numeric.reduce((sum, value) => sum + value, 0) / 3 : null;
}

function gSpreadFromValues(values: Array<number | null>) {
  const numeric = values.filter((value): value is number => value !== null);
  return numeric.length === 3 ? Math.max(...numeric) - Math.min(...numeric) : null;
}

function buildEprResonanceFieldPreview(
  values: Array<{ label: string; g: number | null }>,
  frequencyGHz = EPR_DEFAULT_MW_FREQ_GHZ
): EprFieldWindowPreview {
  const rows = values
    .filter((row): row is { label: string; g: number } => row.g !== null && row.g > 0)
    .map((row) => ({
      ...row,
      fieldMt: (EPR_FIELD_MT_PER_GHZ_OVER_G * frequencyGHz) / row.g,
      deltaG: row.g - FREE_ELECTRON_G
    }))
    .sort((a, b) => a.fieldMt - b.fieldMt)
    .map((row, index) => ({ ...row, rank: index + 1 }));
  const principalRows = rows.filter((row) => row.label !== "giso");
  const fieldRows = principalRows.length >= 2 ? principalRows : rows;
  const fields = fieldRows.map((row) => row.fieldMt);
  const minMt = fields.length ? Math.min(...fields) : null;
  const maxMt = fields.length ? Math.max(...fields) : null;
  const centerMt = minMt !== null && maxMt !== null ? (minMt + maxMt) / 2 : null;
  const sweepMt = minMt !== null && maxMt !== null ? Math.max(maxMt - minMt, 20) : null;
  return {
    frequencyGHz,
    rows,
    minMt,
    maxMt,
    centerMt,
    sweepMt
  };
}

function classifyEprRhombicity(value: unknown): { label: string; detail: string; tone: "good" | "warn" | "muted" } {
  const numeric = toNumber(value);
  if (numeric === null) {
    return { label: "not reported", detail: "E/D unavailable", tone: "muted" };
  }
  const absValue = Math.abs(numeric);
  if (absValue > EPR_MAX_RHOMBICITY + 1e-6) {
    return { label: "check convention", detail: "|E/D| exceeds 1/3", tone: "warn" };
  }
  if (absValue < 0.02) {
    return { label: "near axial", detail: "0 <= |E/D| <= 1/3", tone: "good" };
  }
  if (absValue < 0.12) {
    return { label: "weak rhombic", detail: "0 <= |E/D| <= 1/3", tone: "good" };
  }
  return { label: "rhombic", detail: "0 <= |E/D| <= 1/3", tone: "good" };
}

function buildEprSimulationProtocolRows({
  spinS,
  multiplicity,
  gx,
  gy,
  gz,
  gIso,
  gSpread,
  gTensor,
  dValue,
  eOverD,
  zfs,
  hyperfineNuclei,
  qdptBlocks,
  gMatrices,
  dTensors
}: {
  spinS: number | null;
  multiplicity: number | null;
  gx: number | null;
  gy: number | null;
  gz: number | null;
  gIso: number | null;
  gSpread: number | null;
  gTensor: Record<string, unknown>;
  dValue: number | null;
  eOverD: number | null;
  zfs: Record<string, unknown>;
  hyperfineNuclei: Record<string, unknown>[];
  qdptBlocks: Record<string, unknown>[];
  gMatrices: Record<string, unknown>[];
  dTensors: Record<string, unknown>[];
}): EprGateRow[] {
  const hasPrincipalG = [gx, gy, gz].every((value) => value !== null);
  const hasAnyG = hasPrincipalG || gIso !== null || Object.keys(gTensor).length > 0 || gMatrices.length > 0;
  const dMHz = dValue !== null ? dValue * CM1_TO_MHZ : null;
  const eMHz = dValue !== null && eOverD !== null ? dValue * eOverD * CM1_TO_MHZ : null;
  const hyperfineRows = buildEprHyperfineSummaryRows(hyperfineNuclei);
  const topHyperfine = hyperfineRows[0] ?? null;
  const gOrientation = getRecord(gTensor.orientation);
  const hasGFrame = ["X", "Y", "Z"].some((axis) => getArray(gOrientation[axis]).some((value) => toNumber(value) !== null));
  const hasZfsFrame = zfs.right_handed !== undefined || dTensors.length > 0;
  const hasA = hyperfineRows.some((row) => row.principalMHz.some((value) => value !== null));
  const sysReadyCount = [spinS !== null, hasAnyG, dValue !== null || dTensors.length > 0, hasA].filter(Boolean).length;
  const principalG = hasPrincipalG
    ? [gx, gy, gz].map((value) => formatNullableNumber(value, 7)).join(", ")
    : gIso !== null ? `giso ${formatNullableNumber(gIso, 7)}` : "g unavailable";
  const resonancePreview = buildEprResonanceFieldPreview([
    { label: "gx", g: gx },
    { label: "gy", g: gy },
    { label: "gz", g: gz },
    { label: "giso", g: gIso }
  ]);

  return [
    {
      key: "spin-quantum-number",
      label: "Spin quantum number",
      value: spinS !== null ? `S = ${formatNumber(spinS, 1, "")}` : "set Sys.S",
      detail: multiplicity !== null
        ? `Multiplicity ${formatNullableNumber(multiplicity, 0)} implies S=(M-1)/2; verify against the EPR-active electronic state before simulation.`
        : "Multiplicity was not parsed into the active payload; EasySpin Sys.S must be user-supplied.",
      tone: spinS !== null ? "good" : "warn"
    },
    {
      key: "field-position-model",
      label: "Field-position model",
      value: principalG,
      detail: `Use principal g values for resonance fields; Delta-g relative to ge is ${formatNullableNumber(gSpread, 7)} spread, not an independent observable.`,
      tone: hasAnyG ? "good" : "muted"
    },
    {
      key: "zfs-unit-bridge",
      label: "ZFS unit bridge",
      value: dMHz !== null ? `cm-1 -> MHz: D ${formatNullableNumber(dMHz, 2)}` : "D not ready",
      detail: eMHz !== null
        ? `EasySpin Sys.D uses MHz here: [D E] = [${formatNullableNumber(dMHz, 2)}, ${formatNullableNumber(eMHz, 2)}]; E/D ${formatNullableNumber(eOverD, 6)}.`
        : "ORCA D/E values must be converted explicitly before simulation; ZFS applies only when the spin model supports it.",
      tone: dMHz !== null ? "good" : "muted"
    },
    {
      key: "hyperfine-nucleus-set",
      label: "Hyperfine nucleus set",
      value: hyperfineRows.length ? `${hyperfineRows.length} Sys.Nucs/Sys.A row(s)` : "A tensor absent",
      detail: topHyperfine
        ? `Largest A set ${topHyperfine.label}: ${topHyperfine.principalMHz.map((value) => formatNullableNumber(value, 2)).join(", ")} MHz; isotope labels must stay explicit.`
        : "Hyperfine patterns cannot be simulated from g/D alone; nucleus list and A tensors are needed.",
      tone: hyperfineRows.length ? "good" : "muted"
    },
    {
      key: "tensor-frame-bridge",
      label: "Frame/orientation bridge",
      value: hasGFrame || hasZfsFrame ? `${hasGFrame ? "g frame" : "g frame missing"}; ${hasZfsFrame ? "ZFS frame" : "ZFS frame missing"}` : "MolFrame unresolved",
      detail: "Tensor axes, handedness, and any EasySpin MolFrame/SampleFrame rotation must be reported before oriented-crystal or partially ordered simulations.",
      tone: hasGFrame || hasZfsFrame ? "good" : "warn"
    },
    {
      key: "experiment-required",
      label: "Experiment required",
      value: "mwFreq + field range",
      detail: "Microwave frequency, magnetic field range, temperature, line broadening, and sample/orientation model are experimental inputs, not ORCA tensor output.",
      tone: "warn"
    },
    {
      key: "x-band-field-window",
      label: "X-band field window",
      value: resonancePreview.minMt !== null && resonancePreview.maxMt !== null
        ? `${formatNullableNumber(resonancePreview.minMt, 1)}-${formatNullableNumber(resonancePreview.maxMt, 1)} mT`
        : "set g first",
      detail: resonancePreview.centerMt !== null && resonancePreview.sweepMt !== null
        ? `At ${formatNullableNumber(resonancePreview.frequencyGHz, 1)} GHz, g-only CenterSweep is [${formatNullableNumber(resonancePreview.centerMt, 1)} ${formatNullableNumber(resonancePreview.sweepMt, 1)}] mT; broaden with hyperfine/ZFS/strain before fitting.`
        : "Use a declared microwave frequency and principal g values to choose a field window before running EasySpin/resfields/pepper.",
      tone: resonancePreview.rows.length ? "warn" : "muted"
    },
    {
      key: "spectrum-status",
      label: "Spectrum status",
      value: `${sysReadyCount}/4 spin-system blocks ready`,
      detail: `The exported text is a parameter draft for EasySpin-style pepper simulations; fit/declare linewidth, transitions, grid, isotope abundance, and sample model before spectrum claims. QDPT blocks: ${qdptBlocks.length}.`,
      tone: sysReadyCount >= 2 ? "warn" : "muted"
    }
  ];
}

function buildEprClaimRouteRows({
  spinS,
  multiplicity,
  gx,
  gy,
  gz,
  gIso,
  gSpread,
  gTensor,
  dValue,
  eOverD,
  zfs,
  hyperfineNuclei,
  qdptBlocks,
  gMatrices,
  dTensors,
  simulationProtocolRows,
  interpretationGate
}: {
  spinS: number | null;
  multiplicity: number | null;
  gx: number | null;
  gy: number | null;
  gz: number | null;
  gIso: number | null;
  gSpread: number | null;
  gTensor: Record<string, unknown>;
  dValue: number | null;
  eOverD: number | null;
  zfs: Record<string, unknown>;
  hyperfineNuclei: Record<string, unknown>[];
  qdptBlocks: Record<string, unknown>[];
  gMatrices: Record<string, unknown>[];
  dTensors: Record<string, unknown>[];
  simulationProtocolRows: EprGateRow[];
  interpretationGate: EprInterpretationGate;
}): EprClaimRouteRow[] {
  const hasPrincipalG = [gx, gy, gz].every((value) => value !== null);
  const hasAnyG = hasPrincipalG || gIso !== null || Object.keys(gTensor).length > 0 || gMatrices.length > 0;
  const gOrientation = getRecord(gTensor.orientation);
  const hasGFrame = ["X", "Y", "Z"].some((axis) => getArray(gOrientation[axis]).some((value) => toNumber(value) !== null));
  const hasGaugeSignal = Object.entries(gTensor).some(([key, value]) => /gauge|giao|origin/i.test(`${key} ${shortValue(value)}`));
  const hasZfs = dValue !== null || eOverD !== null || Object.keys(zfs).length > 0 || dTensors.length > 0;
  const zfsFrameReady = zfs.right_handed !== undefined || dTensors.length > 0;
  const dMHz = dValue !== null ? dValue * CM1_TO_MHZ : null;
  const eMHz = dValue !== null && eOverD !== null ? dValue * eOverD * CM1_TO_MHZ : null;
  const rhombicity = classifyEprRhombicity(eOverD);
  const hyperfineRows = buildEprHyperfineSummaryRows(hyperfineNuclei);
  const hasA = hyperfineRows.some((row) => row.principalMHz.some((value) => value !== null));
  const topHyperfine = hyperfineRows[0] ?? null;
  const efgNucleusCount = hyperfineNuclei.filter(eprNucleusHasEfg).length;
  const resonancePreview = buildEprResonanceFieldPreview([
    { label: "gx", g: gx },
    { label: "gy", g: gy },
    { label: "gz", g: gz },
    { label: "giso", g: gIso }
  ]);
  const protocolReadyRows = simulationProtocolRows.filter((row) => row.tone === "good").length;
  const spinState = spinS !== null
    ? `S=${formatNumber(spinS, 1, "")}${multiplicity !== null ? ` from multiplicity ${formatNullableNumber(multiplicity, 0)}` : ""}`
    : "spin state not fully declared";
  const principalG = hasPrincipalG
    ? `[${[gx, gy, gz].map((value) => formatNullableNumber(value, 7)).join(", ")}]`
    : gIso !== null ? `giso ${formatNullableNumber(gIso, 7)}` : "g values incomplete";
  const hasFrameEvidence = hasGFrame || zfsFrameReady;
  const hasSimulationSeed = spinS !== null && hasAnyG && resonancePreview.centerMt !== null;

  return [
    {
      key: "spin-hamiltonian-parameter-route",
      route: "Spin-Hamiltonian parameter route",
      currentEvidence: `${spinState}; ${hasAnyG ? "magnetic tensor evidence parsed" : "core magnetic tensor missing"}`,
      requiredEvidence: "Spin S, charge/multiplicity, method/basis, property request, g/ZFS/A/Q tensor blocks, units, frames, and ORCA Parser source path.",
      allowedLanguage: hasAnyG ? "Allowed: parsed spin-Hamiltonian parameter set for the stated electronic state." : "Allowed: EPR module present with incomplete spin-Hamiltonian evidence.",
      forbiddenLanguage: "Forbidden: complete cw EPR spectrum, fitted Hamiltonian, or experimental assignment from raw tensor values alone.",
      handoff: "Attach this route before EasySpin, SINGLE_ANISO, magnetic-anisotropy, or manuscript parameter tables.",
      tone: hasAnyG && spinS !== null ? "good" : "warn"
    },
    {
      key: "g-shift-gauge-route",
      route: "g-shift and gauge route",
      currentEvidence: `${principalG}; Delta-g spread ${formatNullableNumber(gSpread, 7)}; ${hasGaugeSignal ? "gauge evidence present" : "gauge caveat required"}`,
      requiredEvidence: "Principal g values or full g matrix, Delta-g relative to free-electron g, RMC/DSO/PSO or equivalent contribution context, and gauge/GIAO or common-origin treatment.",
      allowedLanguage: hasAnyG ? "Allowed: g principal values and Delta-g with gauge/origin caveat." : "Allowed: no g-shift claim yet.",
      forbiddenLanguage: "Forbidden: compare small g shifts or assign SOC origin without gauge/origin and contribution context.",
      handoff: "Use the g values for field-window estimates only after the microwave frequency is declared.",
      tone: hasAnyG ? (hasGaugeSignal ? "good" : "warn") : "muted"
    },
    {
      key: "zfs-anisotropy-route",
      route: "ZFS anisotropy route",
      currentEvidence: hasZfs
        ? `D ${dMHz !== null ? `${formatNullableNumber(dMHz, 2)} MHz` : "parsed"}; E ${eMHz !== null ? `${formatNullableNumber(eMHz, 2)} MHz` : "N/A"}; E/D ${formatNullableNumber(eOverD, 6)} (${rhombicity.label})`
        : "ZFS evidence absent",
      requiredEvidence: "Spin S > 1/2, D and E with explicit unit/sign convention, E/D range, right-handed tensor axes, SOC/SSC/QDPT treatment, and frame provenance.",
      allowedLanguage: hasZfs ? "Allowed: ZFS parameter discussion with unit, sign, spin, and frame caveats." : "Allowed: no ZFS anisotropy claim.",
      forbiddenLanguage: "Forbidden: magnetic anisotropy or barrier language from D alone without spin, sign convention, tensor frame, and method context.",
      handoff: "Send D/E in MHz for EasySpin and keep cm-1 values for ORCA/provenance reporting.",
      tone: hasZfs ? (spinS !== null && spinS > 0.5 ? "good" : "warn") : "muted"
    },
    {
      key: "hyperfine-isotope-route",
      route: "Hyperfine isotope route",
      currentEvidence: hyperfineRows.length
        ? `${hyperfineRows.length} nucleus row(s); top ${topHyperfine?.label ?? "N/A"} ${topHyperfine?.principalMHz.map((value) => formatNullableNumber(value, 2)).join(", ") ?? ""} MHz`
        : "hyperfine tensor evidence absent",
      requiredEvidence: "Explicit nuclei/isotopes, AISO/ADIP/AORB or total A in MHz, tensor orientation, isotope abundance policy, and atom index mapping.",
      allowedLanguage: hyperfineRows.length ? "Allowed: isotope-specific hyperfine parameter discussion." : "Allowed: g/ZFS-only simulation seed with missing hyperfine caveat.",
      forbiddenLanguage: "Forbidden: hyperfine splitting assignment from g/D values or unlabeled atom indices.",
      handoff: "Export Sys.Nucs/Sys.A rows with isotope labels and atom indices; treat abundance and omitted nuclei as simulation assumptions.",
      tone: hyperfineRows.length ? (hasA ? "good" : "warn") : "muted"
    },
    {
      key: "efg-quadrupole-route",
      route: "EFG/Q quadrupole route",
      currentEvidence: efgNucleusCount ? `${efgNucleusCount} EFG/Q-ready nucleus/nuclei` : "EFG/Q tensor evidence absent",
      requiredEvidence: "Nucleus with I >= 1, EFG/Q tensor, isotope quadrupole moment, tensor frame, and explicit separation from magnetic hyperfine A.",
      allowedLanguage: efgNucleusCount ? "Allowed: quadrupole parameter route for appropriate isotopes." : "Allowed: no quadrupole claim.",
      forbiddenLanguage: "Forbidden: Q/EFG claim from hyperfine A values or isotope labels alone.",
      handoff: "Keep EFG/Q rows separate from Sys.A; EasySpin quadrupole routes need Sys.Q/Sys.QFrame-style evidence.",
      tone: efgNucleusCount ? "good" : "muted"
    },
    {
      key: "tensor-frame-route",
      route: "Tensor-frame route",
      currentEvidence: `${hasGFrame ? "g frame parsed" : "g frame missing"}; ${zfsFrameReady ? "ZFS frame/handedness parsed" : "ZFS frame partial"}`,
      requiredEvidence: "Principal-axis ordering, molecular-frame orientation, handedness, Euler-angle or matrix convention, and sample/crystal frame when orientation is simulated.",
      allowedLanguage: hasFrameEvidence ? "Allowed: frame-qualified tensor discussion." : "Allowed: isotropic/powder-style parameter draft only.",
      forbiddenLanguage: "Forbidden: oriented-crystal, angular-dependence, or sign-sensitive tensor comparison without frame conventions.",
      handoff: "Map ORCA tensor axes to EasySpin gFrame/AFrame/DFrame/MolFrame before oriented or partially ordered simulations.",
      tone: hasFrameEvidence ? "good" : "warn"
    },
    {
      key: "resonance-field-window-route",
      route: "Resonance-field window route",
      currentEvidence: resonancePreview.centerMt !== null && resonancePreview.sweepMt !== null
        ? `X-band g-only CenterSweep [${formatNullableNumber(resonancePreview.centerMt, 1)} ${formatNullableNumber(resonancePreview.sweepMt, 1)}] mT`
        : "field-window seed unavailable",
      requiredEvidence: "Microwave frequency, principal g values, field/frequency range, broadening allowance for hyperfine/ZFS/strain, and explicit g-only preview caveat.",
      allowedLanguage: resonancePreview.centerMt !== null ? "Allowed: first-pass field-window seed for resfields/pepper." : "Allowed: no resonance-field preview yet.",
      forbiddenLanguage: "Forbidden: line positions, splitting pattern, or fit quality from the g-only preview.",
      handoff: "Use the preview to seed Exp.CenterSweep or Exp.Range, then widen/fit with hyperfine, ZFS, linewidth, strain, and sample model.",
      tone: resonancePreview.centerMt !== null ? "warn" : "muted"
    },
    {
      key: "cw-spectrum-simulation-route",
      route: "cw spectrum simulation route",
      currentEvidence: `${protocolReadyRows}/${simulationProtocolRows.length} simulation protocol rows ready; ${interpretationGate.tone === "good" ? "parameter report ready" : "parameter caveats remain"}`,
      requiredEvidence: "Sys.S, Sys.g/A/D/Q, tensor frames, microwave frequency, field/frequency grid, linewidth/broadening model, temperature, transition selection, and sample/orientation model.",
      allowedLanguage: hasSimulationSeed ? "Allowed: EasySpin-style parameter draft and simulation seed." : "Allowed: parameter table only; no simulated spectrum claim.",
      forbiddenLanguage: "Forbidden: computed tensor payload equals experimental cw EPR spectrum or fitted simulation.",
      handoff: "Export the EasySpin text and simulation protocol; document all user-supplied experimental/fitting assumptions separately.",
      tone: hasSimulationSeed ? "warn" : "muted"
    },
    {
      key: "parser-provenance-route",
      route: "Parser provenance route",
      currentEvidence: `${qdptBlocks.length} QDPT block(s), ${gMatrices.length} g matrix block(s), ${dTensors.length} D tensor block(s), ${hyperfineNuclei.length} hyperfine nucleus/nuclei`,
      requiredEvidence: "ORCA Parser section path, source file, selected tensor blocks, units, parser warnings, and any state/root/QDPT provenance.",
      allowedLanguage: "Allowed: Workbench interpretation of parser-normalized EPR evidence.",
      forbiddenLanguage: "Forbidden: manual tensor reinterpretation that bypasses ORCA Parser provenance.",
      handoff: "ORCA Parser remains the authority for parsed tensors; Workbench owns claim routing, caveats, exports, and visualization.",
      tone: hasAnyG || hasZfs || hyperfineNuclei.length ? "good" : "muted"
    }
  ];
}

function buildEprSimulationProtocolManifest({
  metadata,
  context,
  basis,
  snapshot,
  charge,
  spinS,
  multiplicity,
  gx,
  gy,
  gz,
  gIso,
  gSpread,
  gTensor,
  dValue,
  eOverD,
  zfs,
  hyperfineNuclei,
  qdptBlocks,
  gMatrices,
  dTensors,
  interpretationGate,
  simulationProtocolRows,
  claimRouteRows
}: {
  metadata: Record<string, unknown> | null;
  context: Record<string, unknown> | null;
  basis: Record<string, unknown> | null;
  snapshot: Record<string, unknown> | null;
  charge: number | null;
  spinS: number | null;
  multiplicity: number | null;
  gx: number | null;
  gy: number | null;
  gz: number | null;
  gIso: number | null;
  gSpread: number | null;
  gTensor: Record<string, unknown>;
  dValue: number | null;
  eOverD: number | null;
  zfs: Record<string, unknown>;
  hyperfineNuclei: Record<string, unknown>[];
  qdptBlocks: Record<string, unknown>[];
  gMatrices: Record<string, unknown>[];
  dTensors: Record<string, unknown>[];
  interpretationGate: EprInterpretationGate;
  simulationProtocolRows: EprGateRow[];
  claimRouteRows: EprClaimRouteRow[];
}): EprSimulationProtocolManifest {
  const metadataRecord = getRecord(metadata);
  const contextRecord = getRecord(context);
  const basisRecord = getRecord(basis);
  const snapshotRecord = getRecord(snapshot);
  const principalG = [gx, gy, gz];
  const hasPrincipalG = principalG.every((value) => value !== null);
  const hasAnyG = hasPrincipalG || gIso !== null || Object.keys(gTensor).length > 0 || gMatrices.length > 0;
  const dMHz = dValue !== null ? dValue * CM1_TO_MHZ : null;
  const eCm = dValue !== null && eOverD !== null ? dValue * eOverD : null;
  const eMHz = eCm !== null ? eCm * CM1_TO_MHZ : null;
  const rhombicity = classifyEprRhombicity(eOverD);
  const hyperfineRows = buildEprHyperfineSummaryRows(hyperfineNuclei);
  const hasA = hyperfineRows.some((row) => row.principalMHz.some((value) => value !== null));
  const hasZfs = dValue !== null || eOverD !== null || Object.keys(zfs).length > 0 || dTensors.length > 0;
  const readinessBlocks = [
    { label: "Spin quantum number", ready: spinS !== null },
    { label: "g tensor or principal values", ready: hasAnyG },
    { label: "ZFS D/E or tensor block", ready: hasZfs },
    { label: "Hyperfine nucleus/A tensor set", ready: hasA }
  ];
  const resonancePreview = buildEprResonanceFieldPreview([
    { label: "gx", g: gx },
    { label: "gy", g: gy },
    { label: "gz", g: gz },
    { label: "giso", g: gIso }
  ]);
  const easySpinText = buildEprEasySpinSnippet({
    spinS,
    gx,
    gy,
    gz,
    gIso,
    dValue,
    eOverD,
    hyperfineRows,
    qdptBlocks,
    gMatrices,
    dTensors
  });
  const gOrientation = getRecord(gTensor.orientation);
  const hasGaugeEvidence = Object.entries(gTensor).some(([key, value]) => /gauge|giao|origin/i.test(`${key} ${shortValue(value)}`));
  const method = shortValue(
    snapshotRecord.method_header_label ??
    metadataRecord.level_of_theory ??
    snapshotRecord.level_of_theory ??
    metadataRecord.method ??
    snapshotRecord.method ??
    contextRecord.method ??
    "model chemistry not parsed"
  );
  const reference = shortValue(
    metadataRecord.reference ??
    snapshotRecord.reference ??
    contextRecord.reference ??
    metadataRecord.functional ??
    "reference not parsed"
  );
  const basisLabel = shortValue(
    metadataRecord.basis_set ??
    snapshotRecord.basis_set ??
    metadataRecord.reported_basis_set ??
    basisRecord.name ??
    basisRecord.orbital_basis ??
    "basis not parsed"
  );
  const source = shortValue(
    metadataRecord.source_file ??
    metadataRecord.filename ??
    metadataRecord.path ??
    snapshotRecord.source_file ??
    contextRecord.source_file ??
    "selected ORCA output"
  );

  return {
    schema: "orca-workbench/epr-simulation-protocol/v1",
    createdBy: "ORCA Workbench EPR plugin",
    scientificScope: {
      model: method,
      reference,
      basis: basisLabel,
      charge,
      multiplicity,
      spinS,
      source
    },
    interpretationGate,
    simulationProtocol: {
      rows: simulationProtocolRows,
      readiness: {
        spinSystemBlocksReady: readinessBlocks.filter((block) => block.ready).length,
        requiredBlocks: readinessBlocks.map((block) => block.label),
        missingBlocks: readinessBlocks.filter((block) => !block.ready).map((block) => block.label)
      }
    },
    claimRouteMatrix: claimRouteRows,
    spinHamiltonian: {
      g: {
        principal: principalG,
        iso: gIso,
        anisotropy: gSpread,
        freeElectronG: FREE_ELECTRON_G,
        deltaG: principalG.map((value) => value !== null ? value - FREE_ELECTRON_G : null),
        gaugeEvidence: hasGaugeEvidence,
        orientation: gOrientation,
        parsedMatrixCount: gMatrices.length
      },
      zfs: {
        D_cm_1: dValue,
        E_cm_1: eCm,
        D_MHz: dMHz,
        E_MHz: eMHz,
        E_over_D: eOverD,
        rhombicity: rhombicity.label,
        rhombicityDetail: rhombicity.detail,
        parsedTensorCount: dTensors.length,
        rightHanded: zfs.right_handed ?? null
      },
      hyperfine: {
        nucleusCount: hyperfineNuclei.length,
        rows: hyperfineRows.map((row) => ({
          label: row.label,
          easySpinNucleus: row.easySpinNucleus,
          isoMHz: row.isoMHz,
          principalMHz: row.principalMHz,
          magnitudeMHz: row.magnitude,
          hasEfg: row.hasEfg
        }))
      },
      qdpt: {
        blockCount: qdptBlocks.length,
        gMatrixCount: gMatrices.length,
        dTensorCount: dTensors.length
      }
    },
    easySpin: {
      filename: "orca-epr-easyspin-params.txt",
      text: easySpinText,
      assumptions: [
        "Frequency-like spin-Hamiltonian quantities are exported in MHz for EasySpin-style workflows.",
        "The X-band preview assumes 9.5 GHz and g-only resonance positions; it is a starting window, not a fitted spectrum.",
        "Line broadening, temperature, transition selection, sample model, orientation/ordering, strain, and isotope abundance remain experimental or fitting inputs."
      ],
      xBandPreview: resonancePreview
    },
    reproducibility: {
      caveats: [
        "g shifts can be gauge/origin sensitive; keep the ORCA g-tensor contribution and gauge caveat with reported values.",
        "Tensor frames, handedness, units, spin state, SOC/relativistic treatment, and basis must accompany EPR parameter claims.",
        "Parsed spin-Hamiltonian parameters are not a cw EPR spectrum until microwave frequency, field/frequency window, linewidth, temperature, and sample/orientation model are declared."
      ],
      exports: [
        "orca-epr-simulation-protocol.json",
        "orca-epr-claim-routes.json",
        "orca-epr-easyspin-params.txt"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/epr.html",
        "https://easyspin.org/documentation/spinsystem.html",
        "https://easyspin.org/documentation/pepper.html",
        "https://easyspin.org/documentation/resfields.html",
        "https://easyspin.org/documentation/frames.html"
      ]
    }
  };
}

function buildEprInterpretationGate({
  gx,
  gy,
  gz,
  gIso,
  gSpread,
  gTensor,
  zfs,
  dValue,
  eOverD,
  hyperfineNuclei,
  qdptBlocks,
  gMatrices,
  dTensors
}: {
  gx: number | null;
  gy: number | null;
  gz: number | null;
  gIso: number | null;
  gSpread: number | null;
  gTensor: Record<string, unknown>;
  zfs: Record<string, unknown>;
  dValue: number | null;
  eOverD: number | null;
  hyperfineNuclei: Record<string, unknown>[];
  qdptBlocks: Record<string, unknown>[];
  gMatrices: Record<string, unknown>[];
  dTensors: Record<string, unknown>[];
}): EprInterpretationGate {
  const gValues = [gx, gy, gz].filter((value): value is number => value !== null);
  const hasPrincipalG = gValues.length === 3;
  const hasAnyG = hasPrincipalG || Object.keys(gTensor).length > 0 || gMatrices.length > 0;
  const breakdown = getRecord(gTensor.breakdown);
  const breakdownKeys = Object.keys(breakdown);
  const gContributionKeys = breakdownKeys
    .filter((key) => /rmc|dso|pso|delta|tot/i.test(key))
    .slice(0, 5);
  const deltaGValues = getArray(breakdown["Delta-g"] ?? breakdown["Delta g"] ?? breakdown.delta_g)
    .map(toNumber)
    .filter((value): value is number => value !== null);
  const gOrientation = getRecord(gTensor.orientation);
  const hasGFrame = ["X", "Y", "Z"].some((axis) => getArray(gOrientation[axis]).some((value) => toNumber(value) !== null));
  const hasGaugeSignal = Object.entries(gTensor).some(([key, value]) => /gauge|giao|origin/i.test(`${key} ${shortValue(value)}`));

  const hasZfs = dValue !== null || eOverD !== null || Object.keys(zfs).length > 0 || dTensors.length > 0;
  const zfsContributionKeys = Object.keys(getRecord(zfs.individual_contributions)).slice(0, 4);
  const zfsTransitionKeys = Object.keys(getRecord(zfs.transition_part_matrices)).slice(0, 4);
  const rightHanded =
    zfs.right_handed === true
      ? "right-handed"
      : zfs.right_handed === false
        ? "check handedness"
        : "handedness not parsed";
  const dMHz = dValue !== null ? dValue * CM1_TO_MHZ : null;
  const eValue = dValue !== null && eOverD !== null ? dValue * eOverD : null;
  const rhombicity = classifyEprRhombicity(eOverD);

  const hyperfineRows = buildEprHyperfineSummaryRows(hyperfineNuclei);
  const topHyperfine = hyperfineRows[0] ?? null;
  const efgNucleusCount = hyperfineNuclei.filter(eprNucleusHasEfg).length;
  const hfcFlagNames = Array.from(new Set(
    hyperfineNuclei.flatMap((nucleus) =>
      Object.entries(getRecord(nucleus.HFC_flags))
        .filter(([, value]) => value === true)
        .map(([key]) => key.replace(/_/g, " "))
    )
  )).slice(0, 4);

  const hasFrameEvidence = hasGFrame || zfs.right_handed !== undefined || dTensors.length > 0;
  const reportReady = hasAnyG && (hasZfs || hyperfineRows.length > 0) && hasFrameEvidence;
  const tone: EprGateTone = !hasAnyG ? "muted" : reportReady && hasGaugeSignal ? "good" : "warn";
  const verdict = !hasAnyG
    ? "No publishable EPR tensor claim yet"
    : reportReady
      ? "Reportable spin-Hamiltonian parameters with caveats"
      : "Partial EPR tensor evidence";
  const claim = hasAnyG
    ? "Parsed g, ZFS, hyperfine, or Q tensors support parameter-level discussion, not a complete simulated spectrum."
    : "The EPR domain is present, but core g-tensor evidence is incomplete.";
  const recommendation = reportReady
    ? "Export the EasySpin draft, set Sys.S, line broadening, microwave frequency, and sample model before spectrum claims."
    : "Request GTENSOR, ZFS, AISO/ADIP/AORB, and EFG blocks matching the spin system you intend to interpret.";
  const caveat = "g shifts are gauge/origin sensitive; tensor frames, units, relativistic/SOC treatment, and spin S must travel with values.";

  const evidence: EprGateRow[] = [
    {
      key: "g-tensor",
      label: "g tensor",
      value: hasPrincipalG
        ? `g [${gValues.map((value) => formatNullableNumber(value, 7)).join(", ")}]`
        : hasAnyG ? "matrix parsed" : "missing",
      detail: hasAnyG
        ? `giso ${formatNullableNumber(gIso, 7)}; anisotropy ${formatNullableNumber(gSpread, 7)}${deltaGValues.length ? `; Delta-g ${deltaGValues.map((value) => formatSignedNumber(value, 7)).join(", ")}` : ""}.`
        : "A publishable EPR summary needs g principal values or the full tensor.",
      tone: hasAnyG ? "good" : "muted"
    },
    {
      key: "g-gauge",
      label: "g contributions and gauge",
      value: gContributionKeys.length ? gContributionKeys.join(", ") : hasAnyG ? "contributions not split" : "not available",
      detail: hasGaugeSignal
        ? "Gauge/origin evidence is present in the parsed g-tensor payload."
        : "Keep an origin/GIAO caveat for small g shifts; RMC, DSO, and PSO terms alone do not remove gauge sensitivity.",
      tone: hasGaugeSignal ? "good" : hasAnyG ? "warn" : "muted"
    },
    {
      key: "zfs",
      label: "ZFS D/E",
      value: dValue !== null
        ? `D ${formatNumber(dValue, 6, " cm-1")}${dMHz !== null ? ` (${formatNullableNumber(dMHz, 2)} MHz)` : ""}`
        : hasZfs ? "tensor parsed" : "missing",
      detail: hasZfs
        ? `E ${eValue !== null ? formatNumber(eValue, 6, " cm-1") : "N/A"}; E/D ${formatNullableNumber(eOverD, 6)} (${rhombicity.label}); ZFS is meaningful for S > 1/2.`
        : "Do not discuss magnetic anisotropy from this file without D/E or a ZFS tensor.",
      tone: hasZfs ? "good" : "muted"
    },
    {
      key: "frames",
      label: "Tensor frames",
      value: hasFrameEvidence ? `${hasGFrame ? "g axes" : "g axes missing"}; ${rightHanded}` : "frame missing",
      detail: "ORCA tensors are defined in molecular/tensor frames; principal-axis order and handedness must accompany signs and anisotropies.",
      tone: hasFrameEvidence ? "good" : hasAnyG ? "warn" : "muted"
    },
    {
      key: "hyperfine",
      label: "Hyperfine A",
      value: hyperfineRows.length
        ? `${hyperfineNuclei.length} nuclei; top ${topHyperfine?.label ?? "N/A"}`
        : hyperfineNuclei.length ? `${hyperfineNuclei.length} nuclei` : "missing",
      detail: topHyperfine
        ? `A principal values in MHz: ${topHyperfine.principalMHz.map((value) => formatNullableNumber(value, 2)).join(", ")}; flags ${hfcFlagNames.join(", ") || "not parsed"}.`
        : "Use isotope-specific AISO/ADIP/AORB evidence before assigning hyperfine patterns.",
      tone: hyperfineNuclei.length ? "good" : "muted"
    },
    {
      key: "efg-q",
      label: "EFG / Q",
      value: efgNucleusCount ? `${efgNucleusCount} quadrupole-ready nuclei` : "not parsed",
      detail: efgNucleusCount
        ? "EFG/Q evidence supports nuclear quadrupole reporting for appropriate isotopes; keep isotope and tensor frame explicit."
        : "Quadrupole claims need EFG/Q tensors, not hyperfine A values alone.",
      tone: efgNucleusCount ? "good" : "muted"
    },
    {
      key: "soc-q dpt",
      label: "SOC / QDPT context",
      value: qdptBlocks.length
        ? `${qdptBlocks.length} QDPT block(s)`
        : zfsContributionKeys.length ? zfsContributionKeys.join(", ") : "not explicit",
      detail: zfsTransitionKeys.length
        ? `ZFS transition parts include ${zfsTransitionKeys.join(", ")}; SOC contributions should be named when anisotropy is interpreted.`
        : "For transition-metal or heavy-atom EPR, report the relativistic/SOC treatment and basis used for properties.",
      tone: qdptBlocks.length || zfsContributionKeys.length || zfsTransitionKeys.length ? "good" : "warn"
    },
    {
      key: "easyspin",
      label: "EasySpin handoff",
      value: reportReady ? "Sys.g/A/D draft" : hasAnyG ? "draft incomplete" : "not ready",
      detail: "EasySpin-style simulation uses MHz and radians; Sys.S, line broadening, microwave frequency, and experimental/sample model remain user-supplied.",
      tone: reportReady ? "warn" : "muted"
    }
  ];

  const reportRows: EprGateRow[] = [
    {
      key: "minimum-report",
      label: "Minimum EPR report",
      value: "method, basis, charge, spin S",
      detail: "Include ORCA version/model chemistry, property basis/ECP/relativistic choices, spin state, and whether tensors are from SCF, CASSCF, MP2, or QDPT.",
      tone: "warn"
    },
    {
      key: "g-report",
      label: "g-tensor report",
      value: hasPrincipalG ? "principal g and Delta-g" : hasAnyG ? "matrix only" : "missing",
      detail: "Report principal values, giso/anisotropy, Delta-g relative to ge, gauge/origin handling, and axis orientation.",
      tone: hasAnyG ? "good" : "muted"
    },
    {
      key: "zfs-report",
      label: "ZFS report",
      value: hasZfs ? "D, E/D, axes" : "missing",
      detail: "Report D and E in explicit units, sign convention, E/D range, right-handed axes, and the S > 1/2 assumption.",
      tone: hasZfs ? "good" : "muted"
    },
    {
      key: "hyperfine-report",
      label: "A/Q report",
      value: hyperfineNuclei.length ? "isotope-specific nuclei" : "missing",
      detail: "Report nucleus labels, isotopes, AISO/ADIP/AORB components, principal A values in MHz, and Q/EFG when used.",
      tone: hyperfineNuclei.length ? "good" : "muted"
    },
    {
      key: "simulation-report",
      label: "Simulation handoff",
      value: reportReady ? "EasySpin-ready draft" : "needs spin model",
      detail: "A simulated spectrum needs Sys.S, line width model, microwave frequency, field/frequency range, orientation/sample assumptions, and fitted broadening.",
      tone: reportReady ? "warn" : "muted"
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

function buildEprTermChips({
  gx,
  gy,
  gz,
  dValue,
  eOverD,
  gTensor,
  zfs,
  hyperfineNuclei,
  qdptBlocks,
  gMatrices,
  dTensors
}: {
  gx: number | null;
  gy: number | null;
  gz: number | null;
  dValue: number | null;
  eOverD: number | null;
  gTensor: Record<string, unknown>;
  zfs: Record<string, unknown>;
  hyperfineNuclei: Record<string, unknown>[];
  qdptBlocks: Record<string, unknown>[];
  gMatrices: Record<string, unknown>[];
  dTensors: Record<string, unknown>[];
}): EprTermChip[] {
  const hasPrincipalG = [gx, gy, gz].every((value) => value !== null);
  const hasAnyG = hasPrincipalG || Object.keys(gTensor).length > 0 || gMatrices.length > 0;
  const hasZfs = dValue !== null || eOverD !== null || Object.keys(zfs).length > 0 || dTensors.length > 0;
  const hasEfg = hyperfineNuclei.some(eprNucleusHasEfg);
  return [
    {
      label: "g tensor",
      detail: hasPrincipalG ? "principal values" : hasAnyG ? "matrix parsed" : "missing",
      tone: hasAnyG ? "good" : "muted"
    },
    {
      label: "ZFS D",
      detail: dValue !== null ? `${formatNullableNumber(dValue, 4)} cm-1` : hasZfs ? "tensor parsed" : "missing",
      tone: hasZfs ? "good" : "muted"
    },
    {
      label: "Hyperfine A",
      detail: hyperfineNuclei.length ? `${hyperfineNuclei.length} nuclei` : "missing",
      tone: hyperfineNuclei.length ? "good" : "muted"
    },
    {
      label: "EFG / Q",
      detail: hasEfg ? "quadrupole-ready" : "not parsed",
      tone: hasEfg ? "good" : "muted"
    },
    {
      label: "QDPT",
      detail: qdptBlocks.length ? `${qdptBlocks.length} block(s)` : "not detected",
      tone: qdptBlocks.length ? "good" : "muted"
    }
  ];
}

export function buildEprHyperfineSummaryRows(nuclei: Record<string, unknown>[]): EprHyperfineSummaryRow[] {
  return nuclei
    .map((nucleus) => {
      const principalMHz = eprHyperfinePrincipalValues(nucleus);
      const principalComponents = getRecord(nucleus.principal_components);
      const totalComponent = getRecord(
        principalComponents["A(Tot)"] ??
        principalComponents["A(total)"] ??
        principalComponents["A(TOTAL)"] ??
        principalComponents.total
      );
      const isoMHz = firstNumber(totalComponent.A_iso_MHz, gIsoFromValues(principalMHz));
      const hasEfg = eprNucleusHasEfg(nucleus);
      const magnitude = Math.max(
        ...principalMHz.filter((value): value is number => value !== null).map((value) => Math.abs(value)),
        isoMHz !== null ? Math.abs(isoMHz) : 0,
        hasEfg ? 0.000001 : 0
      );
      return {
        label: eprNucleusLabel(nucleus),
        easySpinNucleus: eprEasySpinNucleus(nucleus),
        principalMHz,
        isoMHz,
        magnitude,
        hasEfg
      };
    })
    .sort((a, b) => b.magnitude - a.magnitude);
}

function eprHyperfinePrincipalValues(nucleus: Record<string, unknown>): Array<number | null> {
  const principalComponents = getRecord(nucleus.principal_components);
  const totalComponent = getRecord(
    principalComponents["A(Tot)"] ??
    principalComponents["A(total)"] ??
    principalComponents["A(TOTAL)"] ??
    principalComponents.total
  );
  const values = getArray(totalComponent.values_MHz).map(toNumber);
  if (values.some((value) => value !== null)) {
    return [values[0] ?? null, values[1] ?? null, values[2] ?? null];
  }
  // Cartesian diagonal entries are not principal tensor values.
  return [null, null, null];
}

function eprMatrixDiagonal(value: unknown): Array<number | null> {
  const rows = getArray(value);
  return [0, 1, 2].map((index) => toNumber(getArray(rows[index])[index]));
}

function eprNucleusLabel(nucleus: Record<string, unknown>) {
  const base = eprEasySpinNucleus(nucleus);
  const index = shortValue(nucleus.nucleus_index ?? nucleus.atom_index ?? nucleus.index);
  const label = shortValue(nucleus.label);
  if (index !== "N/A") {
    return `${base} #${index}`;
  }
  return label !== "N/A" ? `${base} ${label}` : base;
}

function eprEasySpinNucleus(nucleus: Record<string, unknown>) {
  const element = String(nucleus.element ?? nucleus.symbol ?? nucleus.nucleus ?? "").trim();
  const isotope = toNumber(nucleus.isotope);
  const explicitIsotope = String(nucleus.isotope ?? "").trim();
  if (/^\d+[A-Z][a-z]?$/.test(explicitIsotope)) return explicitIsotope;
  if (element && isotope !== null) {
    return `${Math.round(isotope)}${element}`;
  }
  return element || "Nuc";
}

function eprNucleusHasEfg(nucleus: Record<string, unknown>) {
  const flags = getRecord(nucleus.EFG_flags);
  if (Object.values(flags).some((value) => value === true)) {
    return true;
  }
  if (Object.keys(getRecord(nucleus.quadrupole_coupling)).length) {
    return true;
  }
  if (getArray(nucleus["V_tot_eigenvalues_au-3"]).some((value) => toNumber(value) !== null)) {
    return true;
  }
  if (getArray(nucleus["raw_EFG_matrix_au-3"]).length) {
    return true;
  }
  return Object.keys(getRecord(nucleus.EFG_contributions)).length > 0;
}

export function buildEprEasySpinSnippet({
  spinS,
  gx,
  gy,
  gz,
  gIso,
  dValue,
  eOverD,
  hyperfineRows,
  qdptBlocks,
  gMatrices,
  dTensors
}: {
  spinS: number | null;
  gx: number | null;
  gy: number | null;
  gz: number | null;
  gIso: number | null;
  dValue: number | null;
  eOverD: number | null;
  hyperfineRows: EprHyperfineSummaryRow[];
  qdptBlocks: Record<string, unknown>[];
  gMatrices: Record<string, unknown>[];
  dTensors: Record<string, unknown>[];
}) {
  const resonancePreview = buildEprResonanceFieldPreview([
    { label: "gx", g: gx },
    { label: "gy", g: gy },
    { label: "gz", g: gz },
    { label: "giso", g: gIso }
  ]);
  const lines = [
    "% ORCA Workbench parser-backed EPR parameter draft",
    "% Frequency-like terms are exported in MHz for EasySpin-style workflows.",
    spinS !== null
      ? `Sys.S = ${formatEasySpinNumber(spinS, 3)}; % inferred from parsed multiplicity; verify the EPR-active state`
      : "Sys.S = []; % set the spin quantum number for the simulated system"
  ];
  if ([gx, gy, gz].every((value) => value !== null)) {
    lines.push(`Sys.g = [${[gx, gy, gz].map((value) => formatEasySpinNumber(value, 8)).join(" ")}];`);
  } else if (gIso !== null) {
    lines.push(`Sys.g = ${formatEasySpinNumber(gIso, 8)};`);
  } else {
    lines.push("% Sys.g unavailable in parsed payload");
  }

  if (dValue !== null) {
    const dMHz = dValue * CM1_TO_MHZ;
    const eMHz = eOverD !== null ? dValue * eOverD * CM1_TO_MHZ : null;
    lines.push(
      eMHz !== null
        ? `Sys.D = [${formatEasySpinNumber(dMHz, 3)} ${formatEasySpinNumber(eMHz, 3)}]; % [D E], from ORCA cm-1`
        : `Sys.D = ${formatEasySpinNumber(dMHz, 3)}; % D, from ORCA cm-1`
    );
  } else {
    lines.push("% Sys.D unavailable in parsed payload");
  }

  const hyperfine = hyperfineRows.filter(row => /^\d+[A-Z][a-z]?$/.test(row.easySpinNucleus));
  const unresolvedNuclei = hyperfineRows.filter(row => !/^\d+[A-Z][a-z]?$/.test(row.easySpinNucleus));
  for (const row of unresolvedNuclei) lines.push(`% ${row.label}: isotope not reported; add this nucleus explicitly before simulation. A principal values (MHz): ${row.principalMHz.map(value => value === null ? "not reported" : formatEasySpinNumber(value,3)).join(" ")}`);
  if (hyperfine.length) {
    lines.push(`Sys.Nucs = '${hyperfine.map((row) => row.easySpinNucleus).join(",")}';`);
    lines.push("Sys.A = [");
    for (const row of hyperfine) {
      const values = row.principalMHz.map((value) => value === null ? "NaN" : formatEasySpinNumber(value, 3));
      lines.push(`  ${values.join(" ")}; % ${row.label}${row.principalMHz.some(value => value === null) ? "; incomplete principal tensor: replace NaN before simulation" : ""}`);
    }
    lines.push("]; % MHz");
  } else {
    lines.push("% Sys.Nucs / Sys.A unavailable in parsed payload");
  }

  if (qdptBlocks.length || gMatrices.length || dTensors.length) {
    lines.push(`% Parsed QDPT blocks: ${qdptBlocks.length}; g matrices: ${gMatrices.length}; D tensors: ${dTensors.length}`);
  }
  lines.push(
    "",
    "% Experimental/simulation assumptions still required before a spectrum claim",
    "Sys.lwpp = []; % line broadening, typically mT for field-swept cw EPR",
    `Exp.mwFreq = ${formatEasySpinNumber(resonancePreview.frequencyGHz, 3)}; % GHz, X-band starting point; replace with the experiment`,
    resonancePreview.centerMt !== null && resonancePreview.sweepMt !== null
      ? `% Exp.CenterSweep = [${formatEasySpinNumber(resonancePreview.centerMt, 1)} ${formatEasySpinNumber(resonancePreview.sweepMt, 1)}]; % mT, g-only first-pass window`
      : "% Exp.CenterSweep = []; % mT, choose from microwave frequency and expected g range",
    resonancePreview.minMt !== null && resonancePreview.maxMt !== null
      ? `% Exp.Range = [${formatEasySpinNumber(resonancePreview.minMt, 1)} ${formatEasySpinNumber(resonancePreview.maxMt, 1)}]; % mT, broaden before fitting`
      : "% Exp.Range = []; % mT magnetic field range",
    "Exp.Temperature = []; % K, when populations or high-spin manifolds matter",
    "% Choose sample/orientation model: powder/frozen solution, crystal SampleFrame/MolFrame, or ordering."
  );
  return lines.join("\n");
}
