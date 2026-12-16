import type { PropertiesResponse, WorkbenchJob } from "../api";
import type { TableDataset } from "../workbenchModules/types";
import {
  getBasisSetObject,
  getContextObject,
  getJobSnapshotObject,
  getMetadataObject
} from "../workbenchDomain";
import type {
  GeometryAtom,
  ProvenanceAuditStatus,
  SetupProtocolManifest,
  SetupProtocolRow
} from "../workbenchDomain";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { extractGeometryAtoms, isGeometryTable } from "./geometryTables";
import {
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  getArray,
  getRecord,
  isPlainObject,
  shortValue,
  toNumber
} from "./workbenchShared";

type CompleteSetupProtocolManifest = SetupProtocolManifest & {
  molecularState: SetupProtocolManifest["molecularState"] & { symmetryEvidence: ReturnType<typeof buildSetupSymmetryEvidence> };
  inputContract: SetupProtocolManifest["inputContract"] & {
    echoedInput: Record<string, unknown>;
    metadataInputKeywords: unknown[];
    metadataInputBlocks: unknown[];
  };
};

// The Setup module owns calculation provenance and model-chemistry presentation.
// It consumes parser-normalized metadata/context/basis records without changing
// the global Workbench layout or the ORCA Parser extraction contract.
export function CalculationSetupWorkspace({
  job,
  properties,
  visibleKeys,
  tables
}: {
  job: WorkbenchJob | null;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
}) {
  const metadata = getMetadataObject(properties);
  const context = getContextObject(properties);
  const basis = getBasisSetObject(properties);
  const snapshot = getJobSnapshotObject(properties);
  const geometryTable = tables.find(isGeometryTable) ?? null;
  const setupAtoms = geometryTable ? extractGeometryAtoms(geometryTable) : [];
  if (!metadata && !context && !basis && !snapshot) {
    return (
      <DomainEmpty
        title="No calculation setup payload was detected"
        body="The parser did not expose metadata, input context, basis-set, or job snapshot records for this selection."
        fallback={properties ? <DomainWorkspace view="setup" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }
  const tokens = buildSetupTokenRows(metadata, context, snapshot, job?.summary?.method);
  const blocks = buildSetupBlockRows(metadata, context);
  const basisRows = buildSetupBasisRows(metadata, basis);
  const elementRows = buildSetupElementRows(context, basis, setupAtoms);
  const protocolRows = buildSetupProtocolRows(job, metadata, context, basis, snapshot, setupAtoms, tokens, blocks, basisRows, elementRows);
  const protocolStatus: ProvenanceAuditStatus = protocolRows.some((row) => row.status === "missing")
    ? "missing"
    : protocolRows.some((row) => row.status === "warn") ? "warn" : "ok";
  const protocolManifest = buildSetupProtocolManifest(job, metadata, context, basis, snapshot, setupAtoms, tokens, blocks, basisRows, elementRows, protocolRows, protocolStatus);
  const nAtoms = firstNumber(context?.n_atoms, setupAtoms.length, elementRows.reduce((sum, row) => sum + row.count, 0));
  const nBasis = firstNumber(metadata?.n_basis_functions, basis?.n_basis_functions);
  const symmetryEvidence = buildSetupSymmetryEvidence(metadata, snapshot);
  const tokenPreview = tokens.slice(0, 48);
  const blockPreview = blocks.slice(0, 12);
  const referenceLabel = shortValue(snapshot?.reference_type ?? context?.reference_type ?? metadata?.reference_type);
  const inputName = shortValue(metadata?.input_name ?? getRecord(context?.input_echo).input_name);
  return (
    <div className="domain-visual-workspace setup-workspace">
      <section className="setup-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Calculation setup</p>
            <h3>{shortValue(snapshot?.method_header_label ?? metadata?.level_of_theory ?? job?.summary?.method ?? "Model chemistry")}</h3>
          </div>
          <span className={context?.is_unrestricted ? "density-badge warn" : "density-badge good"}>
            {context?.is_unrestricted ? "unrestricted reference" : `${referenceLabel} reference`}
          </span>
        </div>
        <div className="setup-metric-grid">
          <article className="setup-metric-card">
            <span>Calculation</span>
            <strong>{shortValue(snapshot?.calculation_type ?? metadata?.calculation_type ?? job?.summary?.calculation_type)}</strong>
            <small>{shortValue(snapshot?.calculation_family ?? metadata?.job_name ?? job?.name)}</small>
          </article>
          <article className="setup-metric-card">
            <span>Charge / mult</span>
            <strong>{shortValue(snapshot?.charge ?? context?.charge ?? metadata?.charge)} / {shortValue(snapshot?.multiplicity ?? context?.multiplicity ?? metadata?.multiplicity)}</strong>
            <small>{shortValue(metadata?.n_electrons)} electron(s)</small>
          </article>
          <article className="setup-metric-card">
            <span>Atoms</span>
            <strong>{shortValue(nAtoms)}</strong>
            <small>{elementRows.map((row) => `${row.symbol}${row.count}`).join(" ") || "composition unavailable"}</small>
          </article>
          <article className="setup-metric-card">
            <span>Basis size</span>
            <strong>{shortValue(nBasis)}</strong>
            <small>{formatNumber(nBasis && nAtoms ? nBasis / nAtoms : null, 1, " functions/atom")}</small>
          </article>
          <article className="setup-metric-card">
            <span>Angular ceiling</span>
            <strong>{formatAngularMomentumLabel(toNumber(basis?.max_angular_momentum))}</strong>
            <small>{shortValue(basis?.n_shells)} shell(s)</small>
          </article>
          <article className="setup-metric-card">
            <span>ORCA</span>
            <strong>{shortValue(metadata?.orca_version ?? "N/A")}</strong>
            <small>{inputName}</small>
          </article>
        </div>
      </section>

      <section className="setup-input-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Input contract</p>
            <h3>{tokens.filter(token => token.source.endsWith("bang_tokens") || token.source.endsWith("input_keywords")).length} simple-input token(s), {blocks.length} named block(s)</h3>
          </div>
          <span className="density-badge">{shortValue(getRecord(context?.input_echo).structure_input ? "structure source parsed" : metadata?.input_structure_type)}</span>
        </div>
        <div className="setup-token-grid">
          {tokenPreview.map((token) => (
            <span key={`${token.source}-${token.source_index}`} className={`setup-token-chip ${token.kind}`}>
              <strong>{token.token}</strong>
              <small>{token.label}</small>
            </span>
          ))}
        </div>
        <div className="setup-block-grid">
          {blockPreview.map((block, index) => (
            <article className="setup-block-card" key={`${block.name}-${index}`}>
              <span>%{block.name}</span>
              <strong>{block.primary}</strong>
              <small>{block.detail}</small>
            </article>
          ))}
          {!blocks.length && <div className="empty-state small">No named ORCA input blocks were echoed in the parsed context.</div>}
        </div>
        {(tokenPreview.length < tokens.length || blockPreview.length < blocks.length) && <p className="quiet-text">Showing {tokenPreview.length} of {tokens.length} keyword/block tokens and {blockPreview.length} of {blocks.length} block summaries. Full input is available below.</p>}
        <details className="setup-complete-input">
          <summary>Full parsed input</summary>
          {tokens.length > 0 && <TablePreview table={{ id: "setup-input-tokens", title: "Setup input tokens", propertyKey: "context", path: "setup.input.tokens", rows: tokens, columns: ["token", "label", "source", "source_index", "kind"] }} maxRows={10} defaultColumns={["token", "label", "source", "source_index"]} />}
          {blocks.length > 0 && <TablePreview table={{ id: "setup-input-blocks", title: "Setup input blocks", propertyKey: "context", path: "setup.input.blocks", rows: blocks, columns: ["name", "primary", "settings", "raw_lines", "source", "source_index", "parsed_block"] }} maxRows={10} defaultColumns={["name", "primary", "settings", "raw_lines"]} renderCell={(value, column) => ["settings", "raw_lines", "parsed_block"].includes(column) && value !== null ? <details><summary>View full {column.replace(/_/g, " ")}</summary><pre>{JSON.stringify(value, null, 2)}</pre></details> : shortValue(value)} />}
          <details><summary>Complete echoed input JSON</summary><pre style={{ maxWidth: "100%", overflowX: "auto" }}>{JSON.stringify(protocolManifest.inputContract, null, 2)}</pre></details>
        </details>
      </section>

      <section className="setup-basis-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Basis and element coverage</p>
            <h3>{shortValue(metadata?.basis_set ?? snapshot?.basis_set ?? metadata?.reported_basis_set ?? "Basis set")}</h3>
          </div>
          <span className={basisRows.some((row) => /ecp/i.test(row.slot) && row.value !== "N/A") ? "density-badge warn" : "density-badge good"}>
            {basisRows.some((row) => /ecp/i.test(row.slot) && row.value !== "N/A") ? "ECP slot present" : "all-electron/no ECP parsed"}
          </span>
        </div>
        <div className="setup-basis-grid">
          {basisRows.map((row) => (
            <article className="setup-basis-card" key={row.slot}>
              <span>{row.slot}</span>
              <strong>{row.value}</strong>
              <small>{row.detail}</small>
            </article>
          ))}
        </div>
        <div className="setup-element-list">
          {elementRows.map((row) => (
            <div className="setup-element-row" key={row.symbol}>
              <span>{row.symbol}</span>
              <i style={{ width: `${row.percent}%` }} />
              <strong>{row.count}</strong>
              <small>{row.groups.length ? `basis group ${row.groups.join(", ")}` : "group not printed"}</small>
            </div>
          ))}
        </div>
      </section>

      <section className="setup-record-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Reproducibility record</p>
            <h3>Model, molecule, keywords, and provenance</h3>
          </div>
          <span className={`density-badge${symmetryEvidence.status === "not-reported" || symmetryEvidence.status === "conflicting" ? " warn" : symmetryEvidence.status === "off" ? "" : " good"}`} aria-label="Setup symmetry status">
            {symmetryEvidence.label}
          </span>
        </div>
        <div className="setup-record-grid">
          <article className="setup-record-card">
            <span>Model</span>
            <strong>{shortValue(metadata?.method ?? snapshot?.method)}</strong>
            <small>{shortValue(metadata?.basis_set ?? snapshot?.basis_set)} | {shortValue(metadata?.aux_basis_set ?? snapshot?.aux_basis_set)}</small>
          </article>
          <article className="setup-record-card">
            <span>Molecule</span>
            <strong>{shortValue(nAtoms)} atoms, q={shortValue(context?.charge ?? metadata?.charge)}</strong>
            <small>multiplicity {shortValue(context?.multiplicity ?? metadata?.multiplicity)} / {referenceLabel}</small>
          </article>
          <article className="setup-record-card">
            <span>Structure</span>
            <strong>{shortValue(metadata?.input_structure_type ?? getRecord(getRecord(context?.input_echo).structure_input).kind)}</strong>
            <small>{shortValue(metadata?.input_structure_source ?? getRecord(getRecord(context?.input_echo).structure_input).source)}</small>
          </article>
          <article className="setup-record-card">
            <span>Keywords</span>
            <strong>{tokens.length}</strong>
            <small>{tokens.filter((token) => token.kind === "property").length} property/output token(s)</small>
          </article>
          <article className="setup-record-card wide">
            <span>Source</span>
            <strong>{shortValue(metadata?.source_relpath ?? context?.source_relpath ?? job?.path)}</strong>
            <small>{shortValue(metadata?.start_time ?? metadata?.host ?? "timestamp unavailable")}</small>
          </article>
        </div>
      </section>
      <ModuleAuditDrawer
        title="Setup protocol export"
        summary="Reusable calculation setup manifest and input-contract checks."
      >
        <SetupProtocolPanel rows={protocolRows} status={protocolStatus} manifest={protocolManifest} />
      </ModuleAuditDrawer>
    </div>
  );
}

function SetupProtocolPanel({
  rows,
  status,
  manifest
}: {
  rows: SetupProtocolRow[];
  status: ProvenanceAuditStatus;
  manifest: SetupProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const caveatCount = rows.filter((row) => row.status !== "ok").length;
  return (
    <section className={`setup-protocol-panel ${status}`} aria-label="Calculation setup protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Calculation setup protocol</p>
          <h3>Model chemistry, molecular state, input blocks, and basis slots</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-calculation-setup-protocol.json", "application/json", manifestText)}>
          Export setup protocol
        </button>
      </div>
      <span className="quiet-text">
        This records method/basis/reference, charge and multiplicity, coordinate source, ORCA simple-input tokens, named input blocks, orbital/auxiliary/ECP slots, element coverage, and reproducibility provenance.
      </span>
      <span className={status === "ok" ? "density-badge good" : "density-badge warn"}>
        {caveatCount ? `${caveatCount} setup caveat(s)` : "setup contract ready"}
      </span>
      <div className="setup-protocol-grid">
        {rows.map((row) => (
          <article className={`setup-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

export function buildSetupSymmetryEvidence(metadata: Record<string, unknown> | null, snapshot: Record<string, unknown> | null) {
  const snapshotSymmetry = getRecord(snapshot?.symmetry);
  const metadataSymmetry = getRecord(metadata?.symmetry);
  const flags = [snapshotSymmetry.use_sym, snapshotSymmetry.input_use_sym, metadataSymmetry.use_sym, metadataSymmetry.input_use_sym, metadata?.input_use_sym].filter((value): value is boolean => typeof value === "boolean");
  const symmetryRecords = [snapshotSymmetry, metadataSymmetry];
  const reported = symmetryRecords.some(record => record.has_symmetry === true || ["symmetry_label", "point_group", "reduced_point_group", "orbital_irrep_group", "auto_detected_point_group", "geometry_point_group"].some(key => typeof record[key] === "string" && String(record[key]).trim().length > 0));
  const status = flags.includes(true) && flags.includes(false) ? "conflicting" : flags.includes(false) ? "off" : flags.includes(true) ? "on" : reported ? "reported" : "not-reported";
  return {
    status,
    label: status === "not-reported" ? "symmetry not reported" : status === "conflicting" ? "symmetry records differ" : status === "reported" ? "symmetry reported" : `symmetry ${status}`,
    sources: { snapshotSymmetry, metadataSymmetry, metadataInputUseSym: typeof metadata?.input_use_sym === "boolean" ? metadata.input_use_sym : null }
  };
}

export function buildSetupTokenRows(
  metadata: Record<string, unknown> | null,
  context: Record<string, unknown> | null,
  snapshot: Record<string, unknown> | null,
  summaryMethod?: string | null
) {
  const inputEcho = getRecord(context?.input_echo);
  const tokenSource = getArray(inputEcho.bang_tokens).length ? "context.input_echo.bang_tokens" : "metadata.input_keywords";
  const blockSource = Object.keys(getRecord(inputEcho.blocks)).length ? "context.input_echo.blocks" : "metadata.input_blocks";
  const rawTokens = (
    getArray(inputEcho.bang_tokens).length ? getArray(inputEcho.bang_tokens) :
    getArray(metadata?.input_keywords)
  ).map((token, index) => ({ token: String(token), source_index: index + 1 })).filter(row => row.token.length > 0);
  const blockNames = Object.keys(getRecord(inputEcho.blocks)).length
    ? Object.keys(getRecord(inputEcho.blocks))
    : getArray(metadata?.input_blocks).map((name) => String(name));
  const method = String(metadata?.method ?? snapshot?.method ?? metadata?.functional ?? summaryMethod ?? "").toLowerCase();
  const basis = String(metadata?.basis_set ?? snapshot?.basis_set ?? metadata?.reported_basis_set ?? "").toLowerCase();
  const auxBasis = String(metadata?.aux_basis_set ?? snapshot?.aux_basis_set ?? "").toLowerCase();
  const tokenRows = rawTokens.map(({ token, source_index }) => {
    const kind = classifySetupToken(token, method, basis, auxBasis);
    return {
      token,
      source: tokenSource,
      source_index,
      kind,
      label: setupTokenKindLabel(kind)
    };
  });
  const seenTokens = new Set(tokenRows.map((row) => row.token.toLowerCase()));
  const blockRows = blockNames
    .map((name, index) => ({ name: name.replace(/^%/, "").trim(), source_index: index + 1 }))
    .filter(({ name }) => Boolean(name))
    .filter(({ name }) => !seenTokens.has(`%${name.toLowerCase()}`) && !seenTokens.has(name.toLowerCase()))
    .map(({ name, source_index }) => {
      const kind = classifySetupBlockToken(name, method);
      return {
        token: `%${name}`,
        source: blockSource,
        source_index,
        kind,
        label: kind === "method" ? "model block" : setupTokenKindLabel(kind)
      };
    });
  return [...tokenRows, ...blockRows];
}

function classifySetupToken(token: string, method: string, basis: string, auxBasis: string) {
  const lower = token.toLowerCase();
  if (auxBasis && (lower === auxBasis || lower.includes(auxBasis))) {
    return "aux";
  }
  if (basis && (lower === basis || lower.includes(basis))) {
    return "basis";
  }
  const methodTerms = method.split(/[\/,\s+]+/).filter(Boolean);
  if (method && (lower === method || methodTerms.includes(lower) || (lower.length > 3 && method.includes(lower)))) {
    return "method";
  }
  if (/\/(c|j|jk|cabs|mp2fit|rifit|aux)$/i.test(token) || /cabs|autoaux|def2\/j|def2\/jk/i.test(token)) {
    return "aux";
  }
  if (/cpcm|smd|alpb|cosmo|solv/i.test(token)) {
    return "solvent";
  }
  if (/opt|freq|numfreq|tddft|cis|eom|steom|casscf|nevpt2|goat|scan|irc|neb/i.test(token)) {
    return "task";
  }
  if (/pop|mulliken|loewdin|chelpg|hirshfeld|mbis|nbo|npa|mayer|aim|print|keepdens|molden|fmo/i.test(token)) {
    return "property";
  }
  if (/pal|nprocs|maxcore|rij|cosx|grid|tightscf|slowconv/i.test(token)) {
    return "resource";
  }
  if (/def2|tzvp|tzvpp|qzvp|svp|sto-|cc-p|ano|sarc|zora|dkh/i.test(token)) {
    return "basis";
  }
  return "keyword";
}

function classifySetupBlockToken(blockName: string, method: string) {
  const lower = blockName.toLowerCase();
  if (/^(casscf|mrci|mdci|ci|mp2|cc|coupledcluster|rocis|tddft|cis|eom|steom)$/.test(lower)) {
    return "method";
  }
  if (/^(basis|ecp|auxbasis|cabs)$/.test(lower)) {
    return "basis";
  }
  if (/^(cpcm|smd|cosmo|alpb|solvation)$/.test(lower)) {
    return "solvent";
  }
  if (/^(eprnmr|elprop|nbo|loc|plots|output|pop|population|freq|geom|goat|scan)$/.test(lower)) {
    return "property";
  }
  if (/^(scf|pal|maxcore|method|rel|relativistic)$/.test(lower)) {
    return "resource";
  }
  if (method && method.split(/[\/,\s+]+/).filter(Boolean).some((term) => lower.includes(term))) {
    return "method";
  }
  return "keyword";
}

function setupTokenKindLabel(kind: string) {
  const labels: Record<string, string> = {
    method: "model",
    basis: "orbital basis",
    aux: "auxiliary",
    solvent: "environment",
    task: "task",
    property: "property/output",
    resource: "runtime",
    keyword: "keyword"
  };
  return labels[kind] ?? "keyword";
}

export function buildSetupBlockRows(metadata: Record<string, unknown> | null, context: Record<string, unknown> | null) {
  const blocks = getRecord(getRecord(context?.input_echo).blocks);
  const echoedBlocks = Object.entries(blocks)
    .map(([name, value], index) => ({ name, value, source_index: index + 1 }))
    .filter(({ value }) => isPlainObject(value))
    .map(({ name, value, source_index }) => {
      const block = value as Record<string, unknown>;
      const settings = getRecord(block.settings);
      const settingText = Object.entries(settings)
        .slice(0, 4)
        .map(([key, setting]) => setting === true ? key : `${key}=${shortValue(setting)}`)
        .join(" | ");
      const rawLines = getArray(block.raw_lines).map((line) => String(line));
      return {
        name,
        source: "context.input_echo.blocks",
        source_index,
        settings,
        raw_lines: rawLines,
        parsed_block: block,
        primary: settingText || rawLines[0] || "block parsed",
        detail: rawLines.length ? rawLines.slice(0, 3).join(" | ") : `${Object.keys(settings).length} setting(s)`
      };
    });
  if (echoedBlocks.length) {
    return echoedBlocks;
  }
  return getArray(metadata?.input_blocks)
    .map((name, index) => ({ name: String(name), source_index: index + 1 }))
    .filter(({ name }) => Boolean(name))
    .map(({ name, source_index }) => ({
      name,
      source: "metadata.input_blocks",
      source_index,
      settings: null,
      raw_lines: [] as string[],
      parsed_block: null,
      primary: "block echoed",
      detail: "settings not exposed in the public properties payload"
    }));
}

function buildSetupProtocolRows(
  job: WorkbenchJob | null,
  metadata: Record<string, unknown> | null,
  context: Record<string, unknown> | null,
  basis: Record<string, unknown> | null,
  snapshot: Record<string, unknown> | null,
  atoms: GeometryAtom[],
  tokens: ReturnType<typeof buildSetupTokenRows>,
  blocks: ReturnType<typeof buildSetupBlockRows>,
  basisRows: ReturnType<typeof buildSetupBasisRows>,
  elementRows: ReturnType<typeof buildSetupElementRows>
): SetupProtocolRow[] {
  const method = shortValue(metadata?.method ?? snapshot?.method ?? metadata?.functional ?? job?.summary?.method);
  const level = shortValue(snapshot?.method_header_label ?? metadata?.level_of_theory ?? job?.summary?.method);
  const basisName = shortValue(metadata?.basis_set ?? snapshot?.basis_set ?? metadata?.reported_basis_set ?? job?.summary?.basis_set);
  const auxBasis = shortValue(metadata?.aux_basis_set ?? snapshot?.aux_basis_set);
  const basisless = setupIsBasislessModel(method, tokens);
  const charge = firstNumber(snapshot?.charge, context?.charge, metadata?.charge, job?.summary?.charge);
  const multiplicity = firstNumber(snapshot?.multiplicity, context?.multiplicity, metadata?.multiplicity, job?.summary?.multiplicity);
  const nAtoms = firstNumber(context?.n_atoms, atoms.length, elementRows.reduce((sum, row) => sum + row.count, 0));
  const coordinateKind = shortValue(metadata?.input_structure_type ?? getRecord(getRecord(context?.input_echo).structure_input).kind);
  const coordinateSource = shortValue(metadata?.input_structure_source ?? getRecord(getRecord(context?.input_echo).structure_input).source);
  const ecpValue = basisRows.find((row) => row.slot === "ECP")?.value ?? "N/A";
  const nBasis = firstNumber(metadata?.n_basis_functions, basis?.n_basis_functions);
  const source = shortValue(metadata?.source_relpath ?? context?.source_relpath ?? job?.path);

  return [
    {
      key: "model-chemistry",
      label: "Model chemistry",
      value: level !== "N/A" ? level : method,
      detail: `method ${method}; reference ${shortValue(snapshot?.reference_type ?? context?.reference_type ?? metadata?.reference_type)}; calculation ${shortValue(snapshot?.calculation_type ?? metadata?.calculation_type ?? job?.summary?.calculation_type)}.`,
      status: method !== "N/A" || level !== "N/A" ? "ok" : "missing"
    },
    {
      key: "molecular-state",
      label: "Molecular state",
      value: `q ${formatNullableNumber(charge, 0)} / mult ${formatNullableNumber(multiplicity, 0)}`,
      detail: `${formatNullableNumber(nAtoms, 0)} atom(s); ${formatNullableNumber(firstNumber(metadata?.n_electrons, snapshot?.n_electrons), 0)} electron(s); unrestricted ${context?.is_unrestricted === true ? "yes" : "no/unknown"}.`,
      status: charge !== null && multiplicity !== null ? "ok" : "warn"
    },
    {
      key: "coordinate-source",
      label: "Coordinate source",
      value: coordinateKind !== "N/A" ? coordinateKind : "structure source missing",
      detail: `${coordinateSource}; ORCA coordinate records bind charge/multiplicity to the structure input.`,
      status: coordinateKind !== "N/A" || atoms.length ? "ok" : "missing"
    },
    {
      key: "simple-input",
      label: "Simple-input tokens",
      value: `${tokens.length} token(s)`,
      detail: `${tokens.filter((token) => token.kind === "method").length} method, ${tokens.filter((token) => token.kind === "basis" || token.kind === "aux").length} basis/auxiliary, ${tokens.filter((token) => token.kind === "task").length} task token(s).`,
      status: tokens.length ? "ok" : "warn"
    },
    {
      key: "input-blocks",
      label: "Named input blocks",
      value: `${blocks.length} block(s)`,
      detail: blocks.length ? blocks.map((block) => `%${block.name}`).slice(0, 6).join(", ") : "No %block settings reached the setup payload.",
      status: blocks.length ? "ok" : "warn"
    },
    {
      key: "basis-slots",
      label: "Basis slots",
      value: basisless ? "basisless/semiempirical" : basisName,
      detail: basisless
        ? "xTB/GFN-style models are parameterized methods; absence of an AO basis is expected."
        : `orbital ${basisName}; auxiliary ${auxBasis}; ${formatNullableNumber(nBasis, 0)} basis function(s).`,
      status: basisless || basisName !== "N/A" ? "ok" : "missing"
    },
    {
      key: "aux-ecp",
      label: "Auxiliary/ECP status",
      value: `aux ${auxBasis}; ECP ${ecpValue}`,
      detail: "ORCA distinguishes orbital basis, Coulomb/exchange/correlation auxiliary slots, CABS, and ECP choices; keep them separate in reports.",
      status: auxBasis !== "N/A" || ecpValue !== "N/A" || basisless ? "ok" : "warn"
    },
    {
      key: "element-coverage",
      label: "Element coverage",
      value: `${elementRows.length} element group(s)`,
      detail: elementRows.length ? elementRows.map((row) => `${row.symbol}${row.count}`).join(" ") : "Element coverage could not be reconstructed from context or geometry.",
      status: elementRows.length ? "ok" : "warn"
    },
    {
      key: "source-provenance",
      label: "Source provenance",
      value: source,
      detail: `ORCA ${shortValue(metadata?.orca_version)}; input ${shortValue(metadata?.input_name ?? getRecord(context?.input_echo).input_name)}; warnings ${job?.warnings?.length ?? 0}.`,
      status: source !== "N/A" ? "ok" : "missing"
    }
  ];
}

export function buildSetupProtocolManifest(
  job: WorkbenchJob | null,
  metadata: Record<string, unknown> | null,
  context: Record<string, unknown> | null,
  basis: Record<string, unknown> | null,
  snapshot: Record<string, unknown> | null,
  atoms: GeometryAtom[],
  tokens: ReturnType<typeof buildSetupTokenRows>,
  blocks: ReturnType<typeof buildSetupBlockRows>,
  basisRows: ReturnType<typeof buildSetupBasisRows>,
  elementRows: ReturnType<typeof buildSetupElementRows>,
  rows: SetupProtocolRow[],
  status: ProvenanceAuditStatus
): CompleteSetupProtocolManifest {
  const method = shortValue(metadata?.method ?? snapshot?.method ?? metadata?.functional ?? job?.summary?.method);
  const level = shortValue(snapshot?.method_header_label ?? metadata?.level_of_theory ?? job?.summary?.method);
  const basisName = shortValue(metadata?.basis_set ?? snapshot?.basis_set ?? metadata?.reported_basis_set ?? job?.summary?.basis_set);
  const ecpValue = basisRows.find((row) => row.slot === "ECP")?.value ?? "N/A";
  const inputEcho = getRecord(context?.input_echo);
  const structureInput = getRecord(inputEcho.structure_input);
  const symmetry = getRecord(snapshot?.symmetry ?? metadata?.symmetry);
  return {
    schema: "orca-workbench/calculation-setup-protocol.v1",
    reportGate: {
      status,
      caveatCount: rows.filter((row) => row.status !== "ok").length,
      rows
    },
    modelContract: {
      method,
      levelOfTheory: level,
      calculationType: shortValue(snapshot?.calculation_type ?? metadata?.calculation_type ?? job?.summary?.calculation_type),
      calculationFamily: shortValue(snapshot?.calculation_family ?? metadata?.calculation_family),
      referenceType: shortValue(snapshot?.reference_type ?? context?.reference_type ?? metadata?.reference_type),
      isUnrestricted: context?.is_unrestricted === true
    },
    molecularState: {
      charge: firstNumber(snapshot?.charge, context?.charge, metadata?.charge, job?.summary?.charge),
      multiplicity: firstNumber(snapshot?.multiplicity, context?.multiplicity, metadata?.multiplicity, job?.summary?.multiplicity),
      nElectrons: firstNumber(metadata?.n_electrons, snapshot?.n_electrons),
      atomCount: firstNumber(context?.n_atoms, atoms.length, elementRows.reduce((sum, row) => sum + row.count, 0)),
      composition: elementRows.map((row) => ({ symbol: row.symbol, count: row.count, basisGroups: row.groups })),
      symmetry,
      symmetryEvidence: buildSetupSymmetryEvidence(metadata, snapshot)
    },
    inputContract: {
      inputName: shortValue(metadata?.input_name ?? inputEcho.input_name),
      structureType: shortValue(metadata?.input_structure_type ?? structureInput.kind),
      structureSource: shortValue(metadata?.input_structure_source ?? structureInput.source),
      tokens,
      blocks,
      echoedInput: inputEcho,
      metadataInputKeywords: getArray(metadata?.input_keywords),
      metadataInputBlocks: getArray(metadata?.input_blocks)
    },
    basisContract: {
      basislessModel: setupIsBasislessModel(method, tokens),
      slots: basisRows,
      nBasisFunctions: firstNumber(metadata?.n_basis_functions, basis?.n_basis_functions),
      nShells: toNumber(basis?.n_shells),
      maxAngularMomentum: formatAngularMomentumLabel(toNumber(basis?.max_angular_momentum)),
      ecpPresent: ecpValue !== "N/A"
    },
    provenance: {
      sourcePath: shortValue(job?.path),
      sourceRelpath: shortValue(metadata?.source_relpath ?? context?.source_relpath),
      orcaVersion: shortValue(metadata?.orca_version),
      host: shortValue(metadata?.host),
      startTime: shortValue(metadata?.start_time),
      parserWarnings: job?.warnings ?? []
    },
    reproducibility: {
      caveats: [
        "Downstream properties are interpretable only with the exact model chemistry, molecular charge/multiplicity, coordinate source, and basis slots attached.",
        "ORCA simple-input keywords and named %blocks are separate parts of the calculation contract; preserve both.",
        setupIsBasislessModel(method, tokens)
          ? "For xTB/GFN-style calculations, missing AO basis is expected but the parameterized method label must be explicit."
          : `Report orbital basis ${basisName}, auxiliary basis ${shortValue(metadata?.aux_basis_set ?? snapshot?.aux_basis_set)}, and ECP/CABS/RI slots when present.`
      ],
      exports: [
        "orca-calculation-setup-protocol.json",
        "orca-workbench-selected-properties.json",
        "orca-workbench-provenance.txt"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/input.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/coordinates.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/basisset.html"
      ]
    }
  };
}

function setupIsBasislessModel(method: string, tokens: ReturnType<typeof buildSetupTokenRows>) {
  const text = [method, ...tokens.map((token) => token.token)].join(" ").toLowerCase();
  return /\b(xtb|gfn|am1|pm3|mndo|semiempirical|semi-empirical)\b/.test(text);
}

function buildSetupBasisRows(metadata: Record<string, unknown> | null, basis: Record<string, unknown> | null) {
  const orbital = shortValue(metadata?.basis_set ?? metadata?.reported_basis_set);
  const aux = shortValue(metadata?.aux_basis_set);
  const reported = shortValue(metadata?.reported_basis_set ?? metadata?.basis_set);
  return [
    { slot: "Orbital basis", value: orbital, detail: "primary AO expansion basis" },
    { slot: "Reported basis", value: reported, detail: "basis name printed by ORCA metadata" },
    { slot: "Auxiliary basis", value: aux, detail: aux === "N/A" ? "no auxiliary slot parsed" : "RI/correlation fitting slot" },
    { slot: "ECP", value: shortValue(basis?.ecp ?? metadata?.ecp), detail: "explicit ECP slot from parsed basis data" },
    { slot: "Basis functions", value: shortValue(metadata?.n_basis_functions ?? basis?.n_basis_functions), detail: `${shortValue(basis?.n_shells)} shell(s)` },
    { slot: "Max angular momentum", value: formatAngularMomentumLabel(toNumber(basis?.max_angular_momentum)), detail: "highest parsed shell angular momentum" }
  ];
}

function buildSetupElementRows(context: Record<string, unknown> | null, basis: Record<string, unknown> | null, atoms: GeometryAtom[]) {
  const symbols = getArray(context?.atom_symbols).map((symbol) => String(symbol)).filter(Boolean);
  const atomSymbols = symbols.length ? symbols : atoms.map((atom) => atom.symbol).filter(Boolean);
  const counts = new Map<string, number>();
  for (const symbol of atomSymbols) {
    counts.set(symbol, (counts.get(symbol) ?? 0) + 1);
  }
  const groupMap = getRecord(basis?.atom_group_mapping);
  const groupsBySymbol = new Map<string, Set<string>>();
  for (const [atomLabel, group] of Object.entries(groupMap)) {
    const symbol = parseAtomGroupSymbol(atomLabel);
    if (!symbol) {
      continue;
    }
    if (!groupsBySymbol.has(symbol)) {
      groupsBySymbol.set(symbol, new Set());
    }
    groupsBySymbol.get(symbol)?.add(String(group));
  }
  const maxCount = Math.max(...Array.from(counts.values()), 1);
  return Array.from(counts.entries())
    .map(([symbol, count]) => ({
      symbol,
      count,
      groups: Array.from(groupsBySymbol.get(symbol) ?? []).sort((left, right) => Number(left) - Number(right)),
      percent: Math.max(4, (count / maxCount) * 100)
    }))
    .sort((left, right) => right.count - left.count || left.symbol.localeCompare(right.symbol));
}

function parseAtomGroupSymbol(label: string) {
  const match = /^(\d+)?([A-Z][a-z]?)/.exec(label);
  return match?.[2] ?? null;
}

function formatAngularMomentumLabel(value: number | null) {
  if (value === null) {
    return "N/A";
  }
  const labels = ["s", "p", "d", "f", "g", "h", "i", "k"];
  return `${labels[value] ?? `l${value}`} (l=${value})`;
}
