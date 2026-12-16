import { fieldGuide } from "./fieldSourceGuidance";
import { useMemo, useState } from "react";

import type { PropertiesResponse } from "../api";
import {
  DIPOLE_AU_TO_DEBYE
} from "../workbenchDomain";
import type {
  ElectrostaticsClaimRouteManifest,
  ElectrostaticsClaimRouteRow,
  ElectrostaticsProtocolManifest,
  ElectrostaticsProtocolRow,
  GeometryAtom,
  GeometryBond,
  MoleculeProjectedAtom,
  MoleculeProjection,
  ProvenanceAuditStatus
} from "../workbenchDomain";
import { buildChargeSpinSchemes } from "./ChargeSpinWorkspace";
import { DomainWorkspace } from "./DataWorkspaces";
import { densityHasAnySidecarRole } from "./DensitySidecars";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { extractGeometryAtoms, isGeometryTable } from "./geometryTables";
import { elementColor, elementStroke, normalizeElementSymbol } from "./moleculeElementPalettes";
import {
  MoleculeDipoleArrowDefs,
  MoleculeDipoleArrowOverlay,
  dipoleVectorDebye,
  formatVectorComponents,
  hasDrawableVectorMagnitude,
  projectMoleculeDipoleArrow,
  vectorMagnitudeNullable,
  vectorObject
} from "./MoleculeDipoleVector";
import { projectMoleculeAtoms } from "./moleculeSceneProjection";
import { moleculeBondWidth } from "./moleculeViewerModel";
import {
  clamp,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  formatSignedNumber,
  getArray,
  getRecord,
  isPlainObject,
  parseFiniteNumberInput,
  shortValue,
  toNumber
} from "./workbenchShared";
import { ANGSTROM_CUBED, ANGSTROM_SQUARED } from "./workbenchUnits";
import { downloadSvgElement } from "./workbenchSvgExport";
import {
  getDipoleObject,
  getSolvationObject,
  keyMatchesView
} from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";

import { MoleculeViewer } from "./MoleculeViewer";
import { GeometrySourceSelector, useGeometrySource } from "./GeometrySourceSelection";

export type ElectrostaticsBondBuilder = (atoms: GeometryAtom[], properties: PropertiesResponse | null) => GeometryBond[];
export function ElectrostaticsWorkspace({
  properties,
  visibleKeys,
  tables,
  buildMoleculeBonds
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  buildMoleculeBonds: ElectrostaticsBondBuilder;
}) {
  const dipole = getDipoleObject(properties);
  const solvation = getSolvationObject(properties);
  const geometrySource = useGeometrySource(tables);
  const { atoms } = geometrySource;
  const bonds = useMemo(() => buildMoleculeBonds(atoms, properties), [atoms, properties, buildMoleculeBonds]);
  const electroTables = tables.filter((table) => keyMatchesView(table.propertyKey, "electrostatics"));
  const dipoleBlocks = buildDipoleBlockRows(dipole);
  const summary = getRecord(solvation?.summary);
  const dipoleMagnitude = firstNumber(dipole?.magnitude_Debye, vectorMagnitudeNullable(dipoleVectorDebye(dipole)));
  const vector = dipoleVectorDebye(dipole);
  const claimRouteRows = buildElectrostaticsClaimRouteRows(dipole, solvation, properties, tables, atoms, dipoleBlocks);
  const claimRouteManifest = buildElectrostaticsClaimRouteManifest(claimRouteRows);

  if (!dipole && !solvation) {
    return (
      <DomainEmpty
        title="No electrostatic payload was detected"
        body="The parser did not expose a dipole block, solvation block, or electric-property data for this selection."
        fallback={properties ? <DomainWorkspace view="electrostatics" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  return (
    <div className="domain-visual-workspace electrostatics-workspace">
      <section className="electrostatics-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Molecular electrostatics</p>
            <h3>Dipole vector, density context, and solvent environment</h3>
          </div>
          <span className={dipole ? "density-badge good" : "density-badge warn"}>
            {dipole ? "dipole parsed" : "dipole unavailable"}
          </span>
        </div>
        <div className="electrostatics-metric-grid">
          <article className="metric-card electrostatics-metric-card">
            <span>Dipole magnitude</span>
            <strong>{formatNumber(dipoleMagnitude, 4, " D") || "N/A"}</strong>
            <small>{shortValue(dipole?.method ?? "method not parsed")} / {shortValue(dipole?.density_type ?? "density type not parsed")}</small>
          </article>
          <article className="metric-card electrostatics-metric-card">
            <span>Total vector</span>
            <strong>{formatVectorComponents(vector, 3, "D")}</strong>
            <small>{shortValue(dipole?.level ?? "final parsed dipole block")}</small>
          </article>
          <article className="metric-card electrostatics-metric-card">
            <span>Solvation</span>
            <strong>{shortValue(summary.primary_model ?? solvation?.primary_model ?? "gas-phase / none")}</strong>
            <small>{shortValue(summary.solvent ?? solvation?.solvent ?? "solvent not parsed")}</small>
          </article>
          <article className="metric-card electrostatics-metric-card">
            <span>Dielectric</span>
            <strong>{formatNullableNumber(summary.epsilon, 3)}</strong>
            <small>{shortValue(summary.surface_type ?? "surface type not parsed")}</small>
          </article>
        </div>
      </section>
      <GeometrySourceSelector source={geometrySource} label="Electrostatics coordinates" />
      <ElectrostaticsVectorPanel key={geometrySource.table?.id ?? "none"} geometryTable={geometrySource.table} dipole={dipole} atoms={atoms} bonds={bonds} />
      <ElectrostaticsComponentPanel dipole={dipole} />
      <ElectrostaticsRotationalPanel dipole={dipole} />
      <ElectrostaticsSolvationPanel solvation={solvation} />
      <ElectrostaticsPropertyReadinessPanel dipole={dipole} />
      {dipoleBlocks.length > 1 && <ElectrostaticsDipoleBlockPanel rows={dipoleBlocks} />}
      {electroTables[0] && <TablePreview table={electroTables[0]} maxRows={10} />}
      <ModuleAuditDrawer
        title="Electrostatics method notes and exports"
        summary="Interpretation protocol, claim routes, and export actions."
      >
        <ElectrostaticsProtocolPanel geometryTable={geometrySource.table} dipole={dipole} solvation={solvation} properties={properties} atoms={atoms} bonds={bonds} dipoleBlocks={dipoleBlocks} claimRouteRows={claimRouteRows} />
        <ElectrostaticsClaimRoutePanel rows={claimRouteRows} manifest={claimRouteManifest} />
      </ModuleAuditDrawer>
    </div>
  );
}

function ElectrostaticsVectorPanel({
  geometryTable,
  dipole,
  atoms,
  bonds
}: {
  geometryTable: TableDataset | null;
  dipole: Record<string, unknown> | null;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
}) {
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showLabels, setShowLabels] = useState(false);
  const vector = dipoleVectorDebye(dipole);
  return <section className="electrostatics-vector-panel wb-panel">
    {atoms.length ? <MoleculeViewer job={null} atoms={atoms} bonds={bonds} dipole={dipole}
      geometrySource={geometryTable ? { table_id: geometryTable.id, path: geometryTable.path, association: "unverified" } : null}
      projection={projection} showLabels={showLabels}
      onProjectionChange={setProjection} onShowLabelsChange={setShowLabels}
    /> : <div className="empty-state small">Select coordinates to inspect the molecular frame. Dipole components remain available below.</div>}
    <p className="quiet-text">Total dipole: {formatVectorComponents(vector, 4, "D")}. The chemistry arrow has a crossed positive tail and a negative arrowhead; a zero vector has no direction.</p>
  </section>;
}

function ElectrostaticsProtocolPanel({
  geometryTable,
  dipole,
  solvation,
  properties,
  atoms,
  bonds,
  dipoleBlocks,
  claimRouteRows
}: {
  geometryTable: TableDataset | null;
  dipole: Record<string, unknown> | null;
  solvation: Record<string, unknown> | null;
  properties: PropertiesResponse | null;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  dipoleBlocks: Record<string, unknown>[];
  claimRouteRows: ElectrostaticsClaimRouteRow[];
}) {
  const rows = buildElectrostaticsProtocolRows(dipole, solvation, properties, atoms, dipoleBlocks);
  const warningCount = rows.filter((row) => row.status !== "ok").length;
  const status: ProvenanceAuditStatus = rows.some((row) => row.status === "missing") ? "missing" : warningCount ? "warn" : "ok";
  const vector = dipoleVectorDebye(dipole);
  const magnitude = firstNumber(dipole?.magnitude_Debye, vectorMagnitudeNullable(vector));
  const manifest = buildElectrostaticsProtocolManifest(dipole, solvation, properties, atoms, bonds, dipoleBlocks, rows, claimRouteRows, status, warningCount);
  const manifestText = JSON.stringify({ ...manifest, geometry_source: geometryTable ? { table_id: geometryTable.id, path: geometryTable.path, association: "unverified" } : null }, null, 2);
  return (
    <section className={`electrostatics-protocol-panel ${status}`} aria-label="Electrostatic interpretation protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Electrostatic interpretation protocol</p>
          <h3>{magnitude !== null ? `Reportable dipole ${formatNullableNumber(magnitude, 4)} D with caveats` : "Electric-property claim needs parsed vector evidence"}</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-electrostatics-report-protocol.json", "application/json", manifestText)}>
          Export electrostatics protocol
        </button>
      </div>
      <span className={status === "ok" ? "density-badge good" : "density-badge warn"}>
        {warningCount ? `${warningCount} caveat(s)` : "protocol ready"}
      </span>
      <div className="electrostatics-protocol-summary">
        <article className={`electrostatics-protocol-card ${status}`}>
          <span>Minimum report</span>
          <strong>{magnitude !== null ? `${formatVectorComponents(vector, 4, "D")} / |μ| ${formatNullableNumber(magnitude, 4)} D` : "dipole vector unavailable"}</strong>
          <small>Report vector components, magnitude, coordinate frame, method/density, and environment together.</small>
        </article>
        <article className="electrostatics-protocol-card warn">
          <span>Scientific caution</span>
          <strong>ESP surface is not a dipole arrow</strong>
          <small>Use density and electrostatic-potential cubes when the claim depends on local positive/negative molecular surface regions.</small>
        </article>
      </div>
      <div className="electrostatics-protocol-grid">
        {rows.map((row) => (
          <article className={`electrostatics-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ElectrostaticsClaimRoutePanel({
  rows,
  manifest
}: {
  rows: ElectrostaticsClaimRouteRow[];
  manifest: ElectrostaticsClaimRouteManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="electrostatics-claim-panel wb-panel" aria-label="Electrostatic claim route matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Electrostatic claim route matrix</p>
          <h3>{manifest.readyRoutes}/{manifest.routeCount} route(s) ready for qualified reporting</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-electrostatics-claim-routes.json", "application/json", manifestText)}>
          Export claim routes
        </button>
      </div>
      <span className="quiet-text">
        Dipole vectors, MEP surfaces, ESP-fit charges, solvent response, and rotational-axis dipoles answer different electrostatic questions and require different parser evidence.
      </span>
      <div className="electrostatics-claim-list">
        {rows.map((row) => (
          <div className={`electrostatics-claim-row ${row.status}`} key={row.key}>
            <strong>{row.label}</strong>
            <span>{row.status}</span>
            <em>{row.claim}</em>
            <small>{row.evidence}</small>
            <i>{row.requiredEvidence}</i>
            <b>{row.handoff}</b>
          </div>
        ))}
      </div>
    </section>
  );
}

function ElectrostaticsComponentPanel({ dipole }: { dipole: Record<string, unknown> | null }) {
  const rows = buildElectrostaticsComponentRows(dipole);
  if (!rows.length) {
    return null;
  }
  const max = Math.max(...rows.flatMap((row) => [row.vector.x, row.vector.y, row.vector.z].map((value) => Math.abs(value ?? 0))), 1);
  return (
    <section className="electrostatics-component-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Dipole decomposition</p>
          <h3>Electronic, nuclear, and total components</h3>
        </div>
        <span className="quiet-text">Components are shown in Debye.</span>
      </div>
      <div className="electrostatics-component-grid">
        {rows.map((row) => (
          <article className={`electrostatics-component-card ${row.kind}`} key={row.kind}>
            <strong>{row.label}</strong>
            <span>{formatVectorComponents(row.vector, 4, "D")}</span>
            <small>{formatNumber(vectorMagnitudeNullable(row.vector), 4, " D")} magnitude</small>
            <div className="electrostatics-component-bars">
              {(["x", "y", "z"] as const).map((axis) => {
                const value = row.vector[axis] ?? 0;
                return (
                  <div className={value < 0 ? "electrostatics-component-axis negative" : "electrostatics-component-axis"} key={`${row.kind}-${axis}`}>
                    <em>{axis.toUpperCase()}</em>
                    <i style={{ width: `${Math.max(4, Math.abs(value) / max * 100)}%` }} />
                    <b>{formatSignedNumber(value, 3)}</b>
                  </div>
                );
              })}
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}

function ElectrostaticsRotationalPanel({ dipole }: { dipole: Record<string, unknown> | null }) {
  const constantsCm = numberArray(dipole?.rotational_constants_cm1);
  const constantsMHz = numberArray(dipole?.rotational_constants_MHz);
  const axes = vectorObject(dipole?.dipole_rot_axes_Debye ?? dipole?.dipole_rot_axes_au);
  if (!constantsCm.length && !constantsMHz.length && vectorMagnitudeNullable(axes) === null) {
    return null;
  }
  const asymmetry = rotationalAsymmetryLabel(constantsCm.length ? constantsCm : constantsMHz);
  return (
    <section className="electrostatics-rot-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Rotational spectroscopy context</p>
          <h3>Principal-axis dipole components and rotational constants</h3>
        </div>
        <span className="density-badge">{asymmetry}</span>
      </div>
      <div className="electrostatics-rot-grid">
        <article className="electrostatics-rot-card">
          <span>Rotational constants</span>
          <strong>{constantsCm.length ? constantsCm.map((value) => value.toFixed(6)).join(" / ") : "N/A"}</strong>
          <small>cm-1, A / B / C</small>
        </article>
        <article className="electrostatics-rot-card">
          <span>Microwave scale</span>
          <strong>{constantsMHz.length ? constantsMHz.map((value) => value.toFixed(3)).join(" / ") : "N/A"}</strong>
          <small>MHz, A / B / C</small>
        </article>
        <article className="electrostatics-rot-card">
          <span>Dipole on rot. axes</span>
          <strong>{formatVectorComponents(axes, 4, dipole?.dipole_rot_axes_Debye ? "D" : "a.u.")}</strong>
          <small>axis components from the rotational spectrum block</small>
        </article>
      </div>
    </section>
  );
}

function ElectrostaticsSolvationPanel({ solvation }: { solvation: Record<string, unknown> | null }) {
  if (!solvation) {
    return (
      <section className="electrostatics-solvation-panel wb-panel">
        <div className="empty-state small">No implicit-solvation block was parsed; treat the electrostatic vector as gas-phase or unspecified-environment data.</div>
      </section>
    );
  }
  const summary = getRecord(solvation.summary);
  const cpcm = getRecord(solvation.cpcm);
  const alpb = getRecord(solvation.alpb);
  const cosmors = getRecord(solvation.cosmors);
  const active = Object.keys(cpcm).length ? cpcm : Object.keys(alpb).length ? alpb : cosmors;
  const cards = [
    ["Model", summary.primary_model ?? solvation.primary_model ?? active.model, "primary implicit-solvent model"],
    ["Solvent", summary.solvent ?? solvation.solvent ?? active.solvent, "input/output solvent identity"],
    ["Epsilon", summary.epsilon ?? active.epsilon, "dielectric constant"],
    ["Surface", summary.surface_type ?? active.surface_type, "cavity/surface model"],
    ["Cavity area", active.cavity_surface_area, `${ANGSTROM_SQUARED} when printed`],
    ["Cavity volume", active.cavity_volume, `${ANGSTROM_CUBED} when printed`],
    ["Surface charge", active.surface_charge, "reaction-field surface charge"],
    ["Energy correction", active.cpcm_dielectric_Eh ?? active.free_energy_shift_Eh ?? active.dGsolv_Eh, "Eh"]
  ].filter(([, value]) => value !== undefined && value !== null && value !== "");
  return (
    <section className="electrostatics-solvation-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Solvent environment</p>
          <h3>CPCM/SMD/ALPB/COSMO-RS context for electrostatic interpretation</h3>
        </div>
        <span className={summary.is_solvated === false ? "density-badge warn" : "density-badge good"}>
          {summary.is_solvated === false ? "not solvated" : "solvation parsed"}
        </span>
      </div>
      <div className="electrostatics-solvation-grid">
        {cards.map(([label, value, detail]) => (
          <article className="electrostatics-solvation-card" key={String(label)}>
            <span>{String(label)}</span>
            <strong>{typeof value === "number" ? formatNullableNumber(value, Math.abs(value) < 1 ? 6 : 3) : shortValue(value)}</strong>
            <small>{String(detail)}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ElectrostaticsPropertyReadinessPanel({ dipole }: { dipole: Record<string, unknown> | null }) {
  const rows = [
    {
      label: "Dipole",
      status: dipole ? "ready" : "missing",
      detail: dipole ? "parsed from DIPOLE MOMENT" : "request %elprop Dipole true"
    },
    {
      label: "Quadrupole",
      status: "not-parsed",
      detail: "ORCA can request %elprop Quadrupole true; parser payload is not exposed here yet"
    },
    {
      label: "Polarizability",
      status: "not-parsed",
      detail: "ORCA can request %elprop Polar true through CP-SCF/CP-CASSCF"
    },
    {
      label: "ESP surface",
      status: "artifact",
      detail: "Use density/ESP cube or mapped surface artifacts for color-by-electrostatic-potential views"
    }
  ];
  return (
    <section className="electrostatics-readiness-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Electric-property readiness</p>
          <h3>What is parsed now, and what artifact would unlock the next view</h3>
        </div>
      </div>
      <div className="electrostatics-readiness-grid">
        {rows.map((row) => (
          <article className={`electrostatics-readiness-card ${row.status}`} key={row.label}>
            <strong>{row.label}</strong>
            <span>{row.status}</span>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ElectrostaticsDipoleBlockPanel({ rows }: { rows: Record<string, unknown>[] }) {
  return (
    <section className="electrostatics-block-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Dipole blocks</p>
          <h3>Method and density-specific dipole comparison</h3>
        </div>
        <span className="quiet-text">{rows.length} parsed block(s)</span>
      </div>
      <div className="electrostatics-block-list">
        {rows.map((row, index) => {
          const vector = dipoleVectorDebye(row);
          return (
            <div className="electrostatics-block-row" key={`${shortValue(row.method)}-${index}`}>
              <strong>{shortValue(row.method)}{row.level ? ` / ${shortValue(row.level)}` : ""}</strong>
              <span>{formatNumber(row.magnitude_Debye ?? vectorMagnitudeNullable(vector), 4, " D")}</span>
              <em>{formatVectorComponents(vector, 3, "D")}</em>
              <small>{shortValue(row.density_type)}</small>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function buildElectrostaticsProtocolRows(
  dipole: Record<string, unknown> | null,
  solvation: Record<string, unknown> | null,
  properties: PropertiesResponse | null,
  atoms: GeometryAtom[],
  dipoleBlocks: Record<string, unknown>[]
): ElectrostaticsProtocolRow[] {
  const vector = dipoleVectorDebye(dipole);
  const magnitude = firstNumber(dipole?.magnitude_Debye, vectorMagnitudeNullable(vector));
  const componentRows = buildElectrostaticsComponentRows(dipole);
  const summary = getRecord(solvation?.summary);
  const density = getRecord(properties?.properties.density_analysis);
  const densitySummary = getRecord(density.summary);
  const sidecars = getArray(density.sidecar_files).filter(isPlainObject);
  const hasDensityCube = densityHasAnySidecarRole(sidecars, ["electron_density_cube", "electron_density_plot", "volumetric_density_cube", "volumetric_density_plot"]);
  const hasEspCube = densityHasAnySidecarRole(sidecars, ["electrostatic_potential_cube", "electrostatic_potential_plot"]);
  const solvent = shortValue(summary.solvent ?? solvation?.solvent ?? "not parsed");
  const model = shortValue(summary.primary_model ?? solvation?.primary_model ?? "not parsed");
  return [
    {
      key: "vector",
      label: "Dipole vector",
      value: magnitude !== null ? `${formatNullableNumber(magnitude, 4)} D` : "not parsed",
      detail: magnitude !== null
        ? `${formatVectorComponents(vector, 4, "D")}; vector components belong to the ORCA coordinate frame`
        : "no total dipole vector components reached the Workbench",
      status: magnitude !== null ? "ok" : "missing"
    },
    {
      key: "frame-origin",
      label: "Origin/frame",
      value: atoms.length ? `${atoms.length} atom geometry` : "geometry missing",
      detail: atoms.length
        ? "property/geometry association is unverified; the arrow is anchored visually at the geometry centroid, while reported vector components retain the ORCA frame"
        : "without geometry, the vector cannot be visually related to molecular orientation",
      status: "warn"
    },
    {
      key: "decomposition",
      label: "Component decomposition",
      value: componentRows.length ? `${componentRows.length} component row(s)` : "not parsed",
      detail: componentRows.length
        ? "electronic, nuclear, and total rows are separated when ORCA exposes them"
        : "component separation is needed before interpreting cancellation or nuclear/electronic contributions",
      status: componentRows.length >= 3 ? "ok" : componentRows.length ? "warn" : "missing"
    },
    {
      key: "environment",
      label: "Environment",
      value: model !== "not parsed" ? `${model} / ${solvent}` : "gas-phase or unspecified",
      detail: model !== "not parsed"
        ? "solvent model, dielectric, cavity, and reaction-field terms qualify electrostatic interpretation"
        : "state whether the dipole is gas phase or whether solvent/environment was not parsed",
      status: model !== "not parsed" ? "ok" : "warn"
    },
    {
      key: "esp-surface",
      label: "ESP surface readiness",
      value: hasDensityCube && hasEspCube ? "density + ESP cube" : hasDensityCube ? "ESP cube missing" : hasEspCube ? "density cube missing" : "cube/grid needed",
      detail: hasDensityCube && hasEspCube
        ? "ESP can be mapped onto a density surface with explicit isovalue and color scale"
        : "ORCA/Avogadro-style MEP figures need both an electron-density surface and an electrostatic-potential cube/grid",
      status: hasDensityCube && hasEspCube ? "ok" : "warn"
    },
    {
      key: "block-provenance",
      label: "Method/density provenance",
      value: dipoleBlocks.length ? `${dipoleBlocks.length} dipole block(s)` : "not parsed",
      detail: dipoleBlocks.length > 1
        ? "compare method/density-specific dipoles before claiming solvent or density effects"
        : `${shortValue(dipole?.method ?? "method not parsed")} / ${shortValue(dipole?.density_type ?? densitySummary.density_kind ?? "density type not parsed")}`,
      status: dipoleBlocks.length ? "ok" : "missing"
    }
  ];
}

function buildElectrostaticsProtocolManifest(
  dipole: Record<string, unknown> | null,
  solvation: Record<string, unknown> | null,
  properties: PropertiesResponse | null,
  atoms: GeometryAtom[],
  bonds: GeometryBond[],
  dipoleBlocks: Record<string, unknown>[],
  rows: ElectrostaticsProtocolRow[],
  claimRouteRows: ElectrostaticsClaimRouteRow[],
  status: ProvenanceAuditStatus,
  warningCount: number
): ElectrostaticsProtocolManifest {
  const vector = dipoleVectorDebye(dipole);
  const magnitude = firstNumber(dipole?.magnitude_Debye, vectorMagnitudeNullable(vector));
  const summary = getRecord(solvation?.summary);
  const density = getRecord(properties?.properties.density_analysis);
  const sidecars = getArray(density.sidecar_files).filter(isPlainObject);
  const hasDensityCube = densityHasAnySidecarRole(sidecars, ["electron_density_cube", "electron_density_plot", "volumetric_density_cube", "volumetric_density_plot"]);
  const hasEspCube = densityHasAnySidecarRole(sidecars, ["electrostatic_potential_cube", "electrostatic_potential_plot"]);
  const rotationalAxes = vectorObject(dipole?.dipole_rot_axes_Debye ?? dipole?.dipole_rot_axes_au);

  return {
    schema: "orca-workbench/electrostatics-report-protocol.v1",
    reportGate: {
      status,
      caveatCount: warningCount,
      rows
    },
    dipole: {
      magnitudeDebye: magnitude,
      vectorDebye: vector,
      method: shortValue(dipole?.method ?? "method not parsed"),
      densityType: shortValue(dipole?.density_type ?? "density type not parsed"),
      level: shortValue(dipole?.level ?? "final parsed dipole block"),
      blockCount: dipoleBlocks.length,
      components: buildElectrostaticsComponentRows(dipole),
      rotationalAxesDebyeOrAu: rotationalAxes,
      rotationalConstantsCm1: numberArray(dipole?.rotational_constants_cm1),
      rotationalConstantsMHz: numberArray(dipole?.rotational_constants_MHz)
    },
    frameAndGeometry: {
      atomCount: atoms.length,
      bondCount: bonds.length,
      visualAnchor: "Workbench arrow is visually anchored at the projected geometry centroid.",
      caveat: "Report ORCA vector components and coordinate frame; do not treat the screen arrow anchor as a physical origin."
    },
    environment: {
      model: shortValue(summary.primary_model ?? solvation?.primary_model ?? "gas-phase or unspecified"),
      solvent: shortValue(summary.solvent ?? solvation?.solvent ?? "not parsed"),
      epsilon: toNumber(summary.epsilon),
      refractiveIndex: toNumber(summary.refractive_index),
      surfaceType: shortValue(summary.surface_type ?? "surface type not parsed")
    },
    espSurface: {
      densityCubeReady: hasDensityCube,
      espCubeReady: hasEspCube,
      recommendedCarrier: "electron-density cube generated from the same selected density",
      isovalueAu: 0.001,
      colorScale: "signed electrostatic potential on density surface",
      caveat: "A dipole vector is a global moment; local electrostatic-potential claims need compatible electron-density and ESP cube/grid provenance."
    },
    claimRoutes: {
      routeCount: claimRouteRows.length,
      readyRoutes: claimRouteRows.filter((row) => row.status === "ok").length,
      warningRoutes: claimRouteRows.filter((row) => row.status === "warn").length,
      missingRoutes: claimRouteRows.filter((row) => row.status === "missing").length,
      rows: claimRouteRows
    },
    reproducibility: {
      caveats: [
        "Dipole components are frame-dependent vector components; magnitude and molecular orientation must be reported together.",
        "ESP/MEP surfaces require a carrier electron-density cube and electrostatic-potential cube on compatible grids.",
        "ESP-fit charges, local MEP surfaces, global dipoles, rotational-axis dipoles, and solvent-response claims are separate evidence routes.",
        "Solvent model, density method, and dipole block provenance qualify electrostatic interpretation."
      ],
      exports: [
        "orca-electrostatics-report-protocol.json",
        "orca-electrostatics-claim-routes.json",
        "orca-electrostatics-dipole.svg",
        "electron-density cube plus ESP cube for MEP figures"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/electric.html",
        "https://www.faccts.de/docs/orca/6.1/tutorials/prop/esp.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html",
        "https://avogadro.cc/docs/tutorials/viewing-electrostatic-potential.html"
      ]
    }
  };
}

function buildElectrostaticsClaimRouteRows(
  dipole: Record<string, unknown> | null,
  solvation: Record<string, unknown> | null,
  properties: PropertiesResponse | null,
  tables: TableDataset[],
  atoms: GeometryAtom[],
  dipoleBlocks: Record<string, unknown>[]
): ElectrostaticsClaimRouteRow[] {
  const vector = dipoleVectorDebye(dipole);
  const magnitude = firstNumber(dipole?.magnitude_Debye, vectorMagnitudeNullable(vector));
  const componentRows = buildElectrostaticsComponentRows(dipole);
  const density = getRecord(properties?.properties.density_analysis);
  const sidecars = getArray(density.sidecar_files).filter(isPlainObject);
  const hasDensityCube = densityHasAnySidecarRole(sidecars, ["electron_density_cube", "electron_density_plot", "volumetric_density_cube", "volumetric_density_plot"]);
  const hasEspCube = densityHasAnySidecarRole(sidecars, ["electrostatic_potential_cube", "electrostatic_potential_plot"]);
  const schemes = buildChargeSpinSchemes(properties, tables, atoms);
  const espScheme = schemes.find((scheme) => /chelpg|resp|esp/i.test(`${scheme.label} ${scheme.provenance}`)) ?? null;
  const summary = getRecord(solvation?.summary);
  const solventModel = shortValue(summary.primary_model ?? solvation?.primary_model ?? "not parsed");
  const solvent = shortValue(summary.solvent ?? solvation?.solvent ?? "not parsed");
  const epsilon = firstNumber(summary.epsilon, solvation?.epsilon);
  const rotationalAxes = vectorObject(dipole?.dipole_rot_axes_Debye ?? dipole?.dipole_rot_axes_au);
  const rotationalConstants = [
    ...numberArray(dipole?.rotational_constants_cm1),
    ...numberArray(dipole?.rotational_constants_MHz)
  ];
  const hasRotationalAxes = vectorMagnitudeNullable(rotationalAxes) !== null;
  const hasRotationalConstants = rotationalConstants.length > 0;
  return [
    {
      key: "global-dipole",
      label: "Global dipole moment",
      status: magnitude !== null && atoms.length ? "ok" : magnitude !== null ? "warn" : "missing",
      claim: "Report molecular polarity as a vector property of the computed density.",
      evidence: magnitude !== null
        ? `${formatVectorComponents(vector, 4, "D")}; |μ| ${formatNullableNumber(magnitude, 4)} D; ${atoms.length || 0} geometry atom(s).`
        : "No parsed total dipole vector or magnitude.",
      requiredEvidence: "Needs total vector, magnitude, coordinate frame, method/density, molecular state, and geometry orientation.",
      handoff: "Use the vector panel and electrostatics protocol; do not replace with atom-color maps.",
      caveat: "The arrow is a global moment and its screen anchor is visual, not a physical origin."
    },
    {
      key: "component-cancellation",
      label: "Electronic/nuclear cancellation",
      status: componentRows.length >= 3 ? "ok" : componentRows.length ? "warn" : "missing",
      claim: "Discuss how electronic and nuclear contributions combine into the total dipole.",
      evidence: componentRows.length ? `${componentRows.map((row) => row.label).join(", ")} component row(s) parsed.` : "No component decomposition parsed.",
      requiredEvidence: "Needs electronic, nuclear, and total component vectors in a shared unit and frame.",
      handoff: "Use the decomposition cards before explaining cancellation, sign, or orientation.",
      caveat: "Component signs are frame-dependent; compare vectors, not isolated scalar bars."
    },
    {
      key: "mep-surface",
      label: "MEP/ESP surface",
      status: hasDensityCube && hasEspCube ? "ok" : hasDensityCube || hasEspCube ? "warn" : "missing",
      claim: "Identify local electrophilic/nucleophilic regions on a molecular surface.",
      evidence: hasDensityCube && hasEspCube
        ? "Electron-density carrier and electrostatic-potential cube/plot are both present."
        : hasDensityCube
          ? "Electron-density carrier present; ESP cube/plot missing."
          : hasEspCube
            ? "ESP cube/plot present; electron-density carrier missing."
            : "No density/ESP cube pair is linked to this parse.",
      requiredEvidence: "Needs compatible electron-density and electrostatic-potential cube grids, density choice, isovalue, and signed color scale.",
      handoff: `${fieldGuide.electron} ${fieldGuide.esp}`,
      caveat: "A dipole arrow, CHELPG charges, or atom colors are not a local electrostatic-potential surface."
    },
    {
      key: "esp-fit-charges",
      label: "ESP-fit charge model",
      status: espScheme ? "ok" : "missing",
      claim: "Use fitted atom charges for electrostatic-potential, dipole-facing, or force-field-like questions.",
      evidence: espScheme ? `${espScheme.label}: ${espScheme.rows.length} atom row(s); ${espScheme.provenance}.` : "No CHELPG/RESP/ESP-fit charge scheme parsed.",
      requiredEvidence: "Needs fitted charge scheme, atom mapping, net charge constraint, grid/radii/dipole constraint when available, and geometry.",
      handoff: "Use Charges & spin for the ESP-fit route, and keep it separate from NPA/Mulliken bonding language.",
      caveat: "ESP-fit charges are model parameters for potential reproduction, not formal oxidation states or NBO charges."
    },
    {
      key: "solvent-response",
      label: "Solvent electrostatic context",
      status: solventModel !== "not parsed" && epsilon !== null ? "ok" : solventModel !== "not parsed" ? "warn" : "missing",
      claim: "Qualify polarity/electrostatic interpretation by continuum or solvent-response model.",
      evidence: solventModel !== "not parsed"
        ? `${solventModel} / ${solvent}; epsilon ${formatNullableNumber(epsilon, 3)}.`
        : "No solvation model/dielectric block parsed.",
      requiredEvidence: "Needs solvent model, solvent identity, static dielectric, cavity/surface construction, and optical refractive index for response shifts.",
      handoff: "Use the Solvation module before turning dipole differences into solvent-effect claims.",
      caveat: "Ground-state dielectric evidence is not automatically optical-response or spectrum-shift evidence."
    },
    {
      key: "rotational-axis-dipole",
      label: "Rotational-axis dipole",
      status: hasRotationalAxes && hasRotationalConstants ? "ok" : hasRotationalAxes || hasRotationalConstants ? "warn" : "missing",
      claim: "Report principal-axis dipole components for rotational/microwave selection-rule context.",
      evidence: hasRotationalAxes || hasRotationalConstants
        ? `${hasRotationalAxes ? formatVectorComponents(rotationalAxes, 4, dipole?.dipole_rot_axes_Debye ? "D" : "a.u.") : "axis dipole missing"}; ${hasRotationalConstants ? `${rotationalConstants.length} rotational constant value(s)` : "constants missing"}.`
        : "No rotational-axis dipole or rotational constants parsed.",
      requiredEvidence: "Needs principal-axis dipole components, rotational constants, unit convention, and the same geometry/state.",
      handoff: "Use the rotational spectroscopy context panel for microwave-facing claims.",
      caveat: "Cartesian dipole components and principal-axis components answer different orientation questions."
    }
  ];
}

function buildElectrostaticsClaimRouteManifest(rows: ElectrostaticsClaimRouteRow[]): ElectrostaticsClaimRouteManifest {
  return {
    schema: "orca-workbench/electrostatics-claim-routes.v1",
    routeCount: rows.length,
    readyRoutes: rows.filter((row) => row.status === "ok").length,
    warningRoutes: rows.filter((row) => row.status === "warn").length,
    missingRoutes: rows.filter((row) => row.status === "missing").length,
    rows,
    caveats: [
      "Global dipoles, local ESP/MEP surfaces, fitted charges, solvent response, and rotational-axis dipoles are different scientific claims.",
      "MEP figures require compatible electron-density and electrostatic-potential grids, not only a dipole vector.",
      "ESP-fit charges must stay separate from population-analysis or formal-oxidation-state language.",
      "Response-property and solvent-shift claims require the appropriate `%elprop`, solvation, or optical-response evidence."
    ],
    researchAnchors: [
      "ORCA 6.1 electrical properties: `%elprop` separates dipole, quadrupole, polarizability, and higher response tensors.",
      "ORCA 6.1 ESP tutorial: publication-style MEP maps use electron-density and ESP cube files with an isovalue and signed color scale.",
      "ORCA 6.1 plots manual: electron density, spin density, and orbital/volume artifacts are generated as explicit plot files.",
      "Avogadro ESP maps: molecular surfaces and electrostatic coloring are created as surface workflows, not component cards."
    ],
    exports: [
      "orca-electrostatics-claim-routes.json",
      "orca-electrostatics-report-protocol.json",
      "orca-electrostatics-dipole.svg"
    ]
  };
}

function buildElectrostaticsComponentRows(dipole: Record<string, unknown> | null) {
  if (!dipole) {
    return [];
  }
  const rows = [
    { kind: "electronic", label: "Electronic", raw: dipole.electronic_contribution_Debye ?? dipole.electronic_contribution_au, convert: !dipole.electronic_contribution_Debye },
    { kind: "nuclear", label: "Nuclear", raw: dipole.nuclear_contribution_Debye ?? dipole.nuclear_contribution_au, convert: !dipole.nuclear_contribution_Debye },
    { kind: "total", label: "Total", raw: dipole.total_dipole_Debye ?? dipole.total_dipole_au, convert: !dipole.total_dipole_Debye }
  ];
  return rows
    .map((row) => {
      const vector = vectorObject(row.raw);
      const converted = row.convert
        ? {
            x: vector.x !== null ? vector.x * DIPOLE_AU_TO_DEBYE : null,
            y: vector.y !== null ? vector.y * DIPOLE_AU_TO_DEBYE : null,
            z: vector.z !== null ? vector.z * DIPOLE_AU_TO_DEBYE : null
          }
        : vector;
      return { kind: row.kind, label: row.label, vector: converted };
    })
    .filter((row) => vectorMagnitudeNullable(row.vector) !== null);
}

function buildDipoleBlockRows(dipole: Record<string, unknown> | null): Record<string, unknown>[] {
  if (!dipole) {
    return [];
  }
  const blocks = getArray(dipole.all_blocks).filter(isPlainObject);
  return blocks.length ? blocks : [dipole];
}

function shouldLabelElectrostaticsAtom(atom: GeometryAtom, atomCount: number) {
  const symbol = normalizeElementSymbol(atom.symbol);
  if (atomCount <= 24) {
    return true;
  }
  return symbol !== "C" && symbol !== "H";
}

function numberArray(value: unknown) {
  return getArray(value)
    .map((item) => toNumber(item))
    .filter((item): item is number => item !== null);
}

function rotationalAsymmetryLabel(values: number[]) {
  if (values.length < 3) {
    return "rotational constants partial";
  }
  const sorted = values.slice(0, 3).sort((left, right) => right - left);
  const [a, b, c] = sorted;
  if (Math.abs(a - c) < 1e-12) {
    return "spherical-top-like";
  }
  const kappa = (2 * b - a - c) / (a - c);
  if (kappa < -0.75) {
    return `near prolate (k ${kappa.toFixed(2)})`;
  }
  if (kappa > 0.75) {
    return `near oblate (k ${kappa.toFixed(2)})`;
  }
  return `asymmetric top (k ${kappa.toFixed(2)})`;
}
