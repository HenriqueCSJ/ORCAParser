import { useEffect, useMemo, useState } from "react";
import { DomainEmpty, TablePreview } from "./ModulePanels";
import { PlotExportMenu } from "./PlotExportMenu";
import { downloadFile, formatNumber, getArray, getRecord, isPlainObject, toNumber } from "./workbenchShared";
import {
  buildCasscfScientificStates, casscfAveragingRows, casscfPopulationSchemes,
  casscfScalarRows, casscfStateExportRow, casscfStateLabel, casscfTable
} from "./casscfWorkflowModel";
import type { CasscfScientificState } from "./casscfWorkflowModel";

export function CasscfAveragingPanel({ casscf }: { casscf: Record<string, unknown> }) {
  const rows = useMemo(() => casscfAveragingRows(casscf), [casscf]);
  return <details className="scientific-context casscf-averaging-model">
    <summary>State-averaging model · {rows.length ? `${rows.length} printed root/block weight records` : "weights not available"}</summary>
    <p>Optimization weights combine electronic states in the orbital optimization. Configuration weights describe contributions within one state.</p>
    {rows.length ? <TablePreview table={casscfTable("averaging", "Printed state-averaging weights", rows)} maxRows={10} />
      : <p className="quiet-text">No block/root averaging weights were retained in this output. Equal weighting is not assumed.</p>}
  </details>;
}

export function CasscfStatesInspector({ casscf }: { casscf: Record<string, unknown> }) {
  const states = useMemo(() => buildCasscfScientificStates(casscf), [casscf]);
  const methods = Array.from(new Set(states.map((state) => state.method)));
  const [method, setMethod] = useState<string>("CASSCF");
  const [block, setBlock] = useState("all");
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [energyPreference, setEnergyMode] = useState<"relative" | "absolute" | null>(null);
  const activeMethod = methods.includes(method as typeof methods[number]) ? method : methods[0] ?? "CASSCF";
  const methodRows = states.filter((state) => state.method === activeMethod);
  const blocks = Array.from(new Set(methodRows.map((state) => `${state.block ?? "unknown"}|${state.multiplicity ?? "unknown"}`)));
  const activeBlock = blocks.includes(block) ? block : "all";
  const filtered = methodRows.filter((state) => (activeBlock === "all" || `${state.block ?? "unknown"}|${state.multiplicity ?? "unknown"}` === activeBlock)
    && `${casscfStateLabel(state)} ${state.printedState ?? ""} ${state.configurations.map((configuration) => configuration.occupation_string).join(" ")}`.toLowerCase().includes(query.toLowerCase().trim()));
  const selected = filtered.find((state) => state.id === selectedId) ?? filtered[0] ?? null;
  useEffect(() => { if (selected && selected.id !== selectedId) setSelectedId(selected.id); }, [selected, selectedId]);
  if (!states.length) return <DomainEmpty title="No electronic roots were retained" body="Active-space, convergence, population, and spin-orbit evidence remain available in their task views." />;
  const exportRows = filtered.map(casscfStateExportRow);
  const references = Array.from(new Set(filtered.filter((state) => state.relativeEnergyEv !== null).map((state) => state.reference)));
  const energyMode = energyPreference ?? (references.length === 1 ? "relative" : "absolute");
  const configurations = selected?.configurations.map((configuration, index) => ({
    method: selected.method, block: selected.block, multiplicity: selected.multiplicity, root: selected.root,
    printed_configuration: configuration.configuration_index ?? index,
    occupation: configuration.occupation_string ?? null, configuration_weight: configuration.weight ?? null,
    coefficient: configuration.coefficient ?? null
  })) ?? [];
  const printedWeight = selected?.configurations.reduce((sum, row) => sum + (toNumber(row.weight) ?? 0), 0) ?? 0;
  return <section className="casscf-states-workspace">
    <div className="scientific-toolbar">
      <label>Method stage<select aria-label="CASSCF method stage" value={activeMethod} onChange={(event) => { setMethod(event.target.value); setBlock("all"); }}>
        {methods.map((value) => <option key={value} value={value}>{value}</option>)}
      </select></label>
      <label>Block / multiplicity<select aria-label="CASSCF block and multiplicity" value={activeBlock} onChange={(event) => setBlock(event.target.value)}>
        <option value="all">All blocks</option>{blocks.map((value) => <option key={value} value={value}>Block {value.split("|")[0]} · M={value.split("|")[1]}</option>)}
      </select></label>
      <label>Find a state<input aria-label="Search CASSCF states" type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Root, multiplicity, configuration…" /></label>
      <label>Energy<select aria-label="CASSCF energy reference" value={energyMode} onChange={(event) => setEnergyMode(event.target.value as "relative" | "absolute")}>
        <option value="relative">Printed relative energy / eV</option><option value="absolute">Absolute energy / Eh</option>
      </select></label>
    </div>
    <p className="scientific-context">{filtered.length} of {methodRows.length} {activeMethod} roots shown · {states.length} records across all method stages. {energyMode === "relative" ? (references.length === 1 ? references[0] : `${references.length} distinct printed relative-energy contexts; each reference is retained in the roster`) : "Absolute electronic energies in hartree"}.</p>
    {energyPreference === null && references.length !== 1 && <p className="quiet-text">Absolute energies are shown because a common relative-energy reference is not established for this selection.</p>}
    {activeMethod === "QD-NEVPT2" && <p className="scientific-context">QD eigenstates can mix CASSCF roots. Equal root labels alone do not establish conserved electronic character.</p>}
    {filtered.length ? <>
      <CasscfStateRosterChart states={filtered} selectedId={selected?.id ?? ""} energyMode={energyMode} onSelect={setSelectedId} />
      <div className="scientific-toolbar"><label>Inspect electronic state<select aria-label="Inspect CASSCF electronic state" value={selected?.id ?? ""} onChange={(event) => setSelectedId(event.target.value)}>
        {filtered.map((state) => <option key={state.id} value={state.id}>{casscfStateLabel(state)}{state.printedState !== null ? ` · state ${state.printedState}` : ""}</option>)}
      </select></label></div>
      {selected && <div className="scientific-context casscf-state-inspector">
        <h3>{casscfStateLabel(selected)}</h3>
        <p>Absolute energy: {selected.absoluteEnergyEh !== null ? formatNumber(selected.absoluteEnergyEh, 9, " Eh") : "Not reported"} · Relative energy: {selected.relativeEnergyEv !== null ? formatNumber(selected.relativeEnergyEv, 5, " eV") : "Not reported"}. {selected.correspondence}.</p>
        <p>{selected.configurationSource}. {configurations.length} configuration(s) retained{configurations.length ? `; sum of printed weights ${printedWeight.toFixed(6)}` : ""}. Printed weights are not renormalized.</p>
        {configurations.length > 0 && <TablePreview table={casscfTable(`configurations-${selected.id}`, "Selected state: all printed configurations", configurations)} maxRows={10} defaultColumns={["occupation", "configuration_weight", "coefficient"]} />}
      </div>}
      <TablePreview table={casscfTable(`states-${activeMethod}`, "Electronic state roster", exportRows,
        ["root", "multiplicity", "block", "method", "absolute_energy_Eh", "relative_energy_eV", "printed_state", "symmetry", "relative_energy_reference", "state_id", "block_occurrence", "calculation_occurrence", "method_occurrence", "source_line", "correspondence", "configuration_source", "identity_context_source", "parser_mapped_identity_fields", "source_record_kind", "source_block_index", "source_block_occurrence", "source_calculation_occurrence", "source_symmetry"])} maxRows={10} defaultColumns={["root", "multiplicity", "block", "absolute_energy_Eh", "relative_energy_eV", "printed_state"]} />
    </> : <p className="empty-state">No states match these filters. Clear the search or select another block.</p>}
    <CasscfAveragingPanel casscf={casscf} />
  </section>;
}

function CasscfStateRosterChart({ states, selectedId, energyMode, onSelect }: {
  states: CasscfScientificState[]; selectedId: string; energyMode: "relative" | "absolute"; onSelect: (id: string) => void;
}) {
  const plot = states.map((state) => ({ state, energy: energyMode === "relative" ? state.relativeEnergyEv : state.absoluteEnergyEh }))
    .filter((row): row is { state: CasscfScientificState; energy: number } => row.energy !== null);
  const references = Array.from(new Set(plot.map((row) => row.state.reference)));
  if (energyMode === "relative" && references.length > 1) return <p className="scientific-context">These roots have different relative-energy reference contexts. Select a single block or choose absolute energies to display a common ladder. Every printed relative value remains in the roster.</p>;
  if (!plot.length) return <p className="empty-state">No {energyMode} energies are available for these states. Choose the other energy representation to inspect retained values.</p>;
  const width = Math.max(960, plot.length * 24);
  const height = 330;
  const min = Math.min(...plot.map((row) => row.energy));
  const max = Math.max(...plot.map((row) => row.energy));
  const margin = Math.max((max - min) * .08, energyMode === "relative" ? .05 : .00001);
  const low = min - margin, high = max + margin;
  const y = (value: number) => 260 - (value - low) / (high - low) * 205;
  const x = (index: number) => 96 + (index + .5) * (width - 128) / plot.length;
  return <div className="primary-chart casscf-state-roster-chart">
    <PlotExportMenu filename="casscf-electronic-states" data={plot.map(({ state, energy }) => ({ ...casscfStateExportRow(state), plotted_energy: energy }))}
      settings={{ method: states[0]?.method, energy_mode: energyMode, unit: energyMode === "relative" ? "eV" : "Eh", reference: energyMode === "relative" ? states[0]?.reference : "absolute", plotted_states: plot.length, filtered_states: states.length }} />
    <div style={{ overflowX: "auto" }}><svg className="state-svg" style={{ minWidth: width }} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${states[0]?.method} electronic state energy ladder`}>
      <rect width={width} height={height} className="chart-bg" />
      <text x={20} y={24} className="axis-title">{states[0]?.method}: {energyMode === "relative" ? "relative energy / eV" : "absolute energy / Eh"}</text>
      <text x={20} y={43} className="axis-label">{energyMode === "relative" ? references[0] : "Reference: absolute electronic energy"}</text>
      {[0, .25, .5, .75, 1].map((fraction) => { const value = low + fraction * (high - low); return <g key={fraction}>
        <line x1={90} x2={width - 26} y1={y(value)} y2={y(value)} className="grid-line" />
        <text x={82} y={y(value) + 4} textAnchor="end" className="axis-label">{value.toFixed(energyMode === "relative" ? 3 : 5)}</text>
      </g>; })}
      {plot.map(({ state, energy }, index) => <g key={state.id} role="button" tabIndex={0} aria-label={`Inspect ${casscfStateLabel(state)}`} aria-pressed={state.id === selectedId}
        onClick={() => onSelect(state.id)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelect(state.id); } }} style={{ cursor: "pointer" }}>
        <title>{casscfStateLabel(state)}: {energy} {energyMode === "relative" ? "eV" : "Eh"}</title>
        <line x1={x(index) - 8} x2={x(index) + 8} y1={y(energy)} y2={y(energy)} className="casscf-level-line" />
        <circle cx={x(index)} cy={y(energy)} r={state.id === selectedId ? 7 : 4} className="casscf-energy-dot" />
        <text x={x(index)} y={286} textAnchor="middle" className="axis-label" transform={`rotate(-55 ${x(index)} 286)`}>M{state.multiplicity ?? "?"} R{state.root ?? "?"}</text>
      </g>)}
      <text x={width / 2} y={height - 7} textAnchor="middle" className="axis-title">Printed multiplicity / root; select a level to inspect its character</text>
    </svg></div>
    <p className="quiet-text">{plot.length} of {states.length} filtered roots have the selected energy. Missing energies are omitted from the ladder and retained in the roster.</p>
  </div>;
}

export function CasscfPopulationInspector({ casscf }: { casscf: Record<string, unknown> }) {
  const passes = getArray(casscf.population_analyses).filter(isPlainObject);
  const [passIndex, setPassIndex] = useState(0);
  const [scheme, setScheme] = useState("");
  const [quantity, setQuantity] = useState("");
  const selectedIndex = Math.min(passIndex, Math.max(0, passes.length - 1));
  const pass = passes[selectedIndex] ?? {};
  const schemes = casscfPopulationSchemes(pass);
  const selectedScheme = schemes.includes(scheme) ? scheme : schemes[0] ?? "";
  const payload = getRecord(getRecord(pass.sections)[selectedScheme]);
  const quantities = Object.keys(payload);
  const activeQuantity = quantities.includes(quantity) ? quantity : quantities.includes("atomic_charges") ? "atomic_charges" : quantities[0] ?? "";
  const raw = payload[activeQuantity];
  const rows = Array.isArray(raw) && raw.every(isPlainObject) ? raw : casscfScalarRows(raw);
  const identity = { pass_index: selectedIndex, pass_label: pass.label, state_block: pass.state_block,
    multiplicity: pass.multiplicity, root: pass.root, start_line: pass.start_line, end_line: pass.end_line,
    ownership: pass.ownership ?? pass.context_confidence ?? "inferred by parser", scheme: selectedScheme, quantity: activeQuantity };
  if (!passes.length) return <DomainEmpty title="No population-analysis passes were retained" body="Choose the population sections when parsing an output containing population analysis." />;
  return <section className="casscf-population-pass-panel">
    <div className="scientific-toolbar">
      <label>Density pass<select aria-label="CASSCF density pass" value={selectedIndex} onChange={(event) => { setPassIndex(Number(event.target.value)); setScheme(""); setQuantity(""); }}>
        {passes.map((item, index) => <option key={index} value={index}>{index + 1}. {String(item.label ?? "Population analysis")} · block {String(item.state_block ?? "?")} · M={String(item.multiplicity ?? "?")} · root {String(item.root ?? "?")}</option>)}
      </select></label>
      <label>Population scheme<select aria-label="CASSCF population scheme" value={selectedScheme} onChange={(event) => { setScheme(event.target.value); setQuantity(""); }}>
        {schemes.map((name) => <option key={name} value={name}>{name}</option>)}
      </select></label>
      <label>Quantity<select aria-label="CASSCF population quantity" value={activeQuantity} onChange={(event) => setQuantity(event.target.value)}>
        {quantities.map((name) => <option key={name} value={name}>{name.replace(/_/g, " ")}</option>)}
      </select></label>
      <button type="button" onClick={() => downloadFile(`casscf-population-pass-${selectedIndex + 1}-${selectedScheme}.json`, "application/json", JSON.stringify({ context: identity, data: payload }, null, 2))}>Export selected pass / scheme</button>
    </div>
    <p className="scientific-context">Pass {selectedIndex + 1} of {passes.length} · {schemes.length} scheme(s) · source lines {String(pass.start_line ?? "?")}–{String(pass.end_line ?? "?")}. Density ownership: {String(identity.ownership)}; retain this context when comparing atomic charges or spin populations.</p>
    {schemes.length > 0 ? <>
      <CasscfPopulationBars rows={rows} context={identity} />
      <TablePreview table={casscfTable(`population-${selectedIndex}-${selectedScheme}-${activeQuantity}`, `${selectedScheme}: ${activeQuantity.replace(/_/g, " ")} · ${rows.length} records`, rows.map((row) => ({ ...row, density_pass: selectedIndex + 1, scheme: selectedScheme })))} maxRows={15} />
      <details className="scientific-context"><summary>All retained fields for this scheme</summary>
        <TablePreview table={casscfTable(`population-fields-${selectedIndex}-${selectedScheme}`, "Complete selected population payload", casscfScalarRows(payload))} maxRows={15} />
      </details>
    </> : <p className="empty-state">This pass has no retained population-scheme payload.</p>}
  </section>;
}

function CasscfPopulationBars({ rows, context }: { rows: Record<string, unknown>[]; context: Record<string, unknown> }) {
  const columns = ["charge", "spin_population", "spin_density", "atomic_charge"].filter((column) => rows.some((row) => toNumber(row[column]) !== null));
  const [field, setField] = useState("charge");
  const selected = columns.includes(field) ? field : columns[0];
  const plot = rows.filter((row) => toNumber(row[selected]) !== null);
  if (!selected || !plot.length) return null;
  const width = Math.max(900, plot.length * 24), height = 300;
  const max = Math.max(...plot.map((row) => Math.abs(toNumber(row[selected])!)), .0001);
  const x = (index: number) => 75 + (index + .5) * (width - 100) / plot.length;
  const y = (value: number) => 142 - value / max * 95;
  return <div className="primary-chart casscf-population-chart">
    <div className="scientific-toolbar"><label>Atomic value<select aria-label="CASSCF atomic population field" value={selected} onChange={(event) => setField(event.target.value)}>{columns.map((column) => <option key={column} value={column}>{column.replace(/_/g, " ")}</option>)}</select></label></div>
    <PlotExportMenu filename={`casscf-population-pass-${Number(context.pass_index) + 1}`} data={plot.map((row) => ({ ...context, ...row, plotted_field: selected, plotted_value: row[selected] }))} settings={{ ...context, field: selected, unit: "electron", plotted_atoms: plot.length }} />
    <div style={{ overflowX: "auto" }}><svg style={{ minWidth: width }} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${context.scheme} ${selected} for selected density pass`}>
      <rect width={width} height={height} className="chart-bg" /><text x={20} y={24} className="axis-title">{String(context.scheme)} · {selected.replace(/_/g, " ")} / e</text>
      {[-max, 0, max].map((value) => <g key={value}><line x1={65} x2={width - 20} y1={y(value)} y2={y(value)} className="grid-line" /><text x={58} y={y(value) + 4} textAnchor="end" className="axis-label">{value.toFixed(3)}</text></g>)}
      {plot.map((row, index) => { const value = toNumber(row[selected])!; const atom = row.atom_index ?? row.index ?? index; return <g key={index}><title>Atom {String(atom)} {String(row.element ?? "")}: {value}</title>
        <rect x={x(index) - 5} y={Math.min(y(value), y(0))} width={10} height={Math.max(1, Math.abs(y(value) - y(0)))} className="casscf-gradient-bar" />
        <text x={x(index)} y={263} textAnchor="middle" className="axis-label">{String(atom)}</text></g>; })}
      <text x={width / 2} y={290} textAnchor="middle" className="axis-title">Atom index · density pass {Number(context.pass_index) + 1} · {String(context.pass_label ?? "")}</text>
    </svg></div>
  </div>;
}
