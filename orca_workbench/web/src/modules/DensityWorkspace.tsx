import { useEffect, useMemo, useState } from "react";

import type { PropertiesResponse } from "../api";
import type {
  DensityClaimRouteMatrixManifest,
  DensityClaimRouteRow,
  DensityProtocolSurface,
  DensityVisualizationProtocolManifest,
  DensityVisualizationProtocolRow,
  GeometryAtom,
  GeometryBond,
  MoleculeProjectedAtom,
  MoleculeProjection,
  ProvenanceAuditStatus
} from "../workbenchDomain";
import { DomainWorkspace } from "./DataWorkspaces";
import { PlotExportMenu } from "./PlotExportMenu";
import { densityHasAnySidecarRole, densityHasSidecarRole, densitySidecarFile } from "./DensitySidecars";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { extractGeometryAtoms, isGeometryTable } from "./geometryTables";
import { elementColor, elementStroke } from "./moleculeElementPalettes";
import {
  isElectronDensitySurfaceArtifact,
  isEspSurfaceArtifact,
  isSpinDensitySurfaceArtifact
} from "./moleculeSurfaceArtifacts";
import { vectorObject } from "./MoleculeDipoleVector";
import { MoleculeViewer } from "./MoleculeViewer";
import { VolumeWorkspace } from "./VolumeWorkspace";
import { GeometrySourceSelector, useGeometrySource } from "./GeometrySourceSelection";
import { projectMoleculeAtoms } from "./moleculeSceneProjection";
import { projectMoleculePoint } from "./moleculeViewerMath";
import { moleculeBondWidth } from "./moleculeViewerModel";
import {
  clamp,
  collectColumns,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  formatPropertyTitle,
  getArray,
  getRecord,
  isPlainObject,
  shortValue,
  summarizeStringList,
  toNumber
} from "./workbenchShared";
import {
  getDensityObject,
  getScfObject,
  keyMatchesView
} from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";

export type DensityBondBuilder = (atoms: GeometryAtom[], properties: PropertiesResponse | null) => GeometryBond[];
const NO_SIDECARS: Record<string, unknown>[] = [];

export function DensityWorkspace({
  jobId,
  resultRevision,
  properties,
  visibleKeys,
  tables,
  buildMoleculeBonds
}: {
  jobId?: string | null;
  resultRevision?: number;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  buildMoleculeBonds: DensityBondBuilder;
}) {
  const density = getDensityObject(properties);
  const sidecars = useMemo(() => density ? getArray(density.sidecar_files).filter(isPlainObject) : NO_SIDECARS, [density]);
  const linkedPaths = useMemo(() => sidecars.map(item => String(item.file ?? "")).filter(path => /\.(cube|cub)$/i.test(path)), [sidecars]);
  return (
    <div className="domain-visual-workspace density-workspace">
      <VolumeWorkspace jobId={jobId} resultRevision={resultRevision ?? properties?.catalog?.revision} linkedPaths={linkedPaths}
        hasSavedDensity={densityHasSidecarRole(sidecars, "density_container") || getRecord(density?.summary).has_density_container === true
          || sidecars.some(item => /\.(gbw|densities)$/i.test(String(item.file ?? "")))} />
      {density && <DensityEvidence density={density} sidecars={sidecars} properties={properties} tables={tables} buildMoleculeBonds={buildMoleculeBonds} />}
    </div>
  );
}

function DensityEvidence({ density, sidecars, properties, tables, buildMoleculeBonds }: {
  density: Record<string, unknown>;
  sidecars: Record<string, unknown>[];
  properties: PropertiesResponse | null;
  tables: TableDataset[];
  buildMoleculeBonds: DensityBondBuilder;
}) {
  const geometrySource = useGeometrySource(tables);
  const { atoms } = geometrySource;
  const bonds = useMemo(() => buildMoleculeBonds(atoms, properties), [atoms, properties, buildMoleculeBonds]);
  const densityTables = tables.filter((table) => keyMatchesView(table.propertyKey, "density"));

  const summary = getRecord(density.summary);
  const dipoles = getArray(density.dipoles).filter(isPlainObject);
  const analyses = buildDensityAnalysisRows(density);
  const formations = getArray(density.mp2_density_formations).filter(isPlainObject);
  const stages = summarizeStringList(getArray(summary.stages), analyses.map((row) => row.stage));
  const densityKinds = summarizeStringList(getArray(summary.density_kinds), [
    ...analyses.map((row) => row.density_kind),
    ...dipoles.map((row) => row.density_kind)
  ]);
  const trustworthyTriples = summary.has_initial_and_final_triples === true;
  const densityProtocolRows = buildDensityVisualizationProtocolRows(summary, analyses, dipoles, sidecars, trustworthyTriples);
  const densityClaimRouteRows = buildDensityClaimRouteRows(summary, analyses, dipoles, sidecars, trustworthyTriples);
  const densityClaimRouteMatrix = buildDensityClaimRouteMatrixManifest(summary, analyses, dipoles, sidecars, trustworthyTriples, densityClaimRouteRows);
  const densityProtocolManifest = { ...buildDensityVisualizationProtocolManifest(summary, analyses, dipoles, sidecars, trustworthyTriples, densityProtocolRows, densityClaimRouteMatrix), geometry_source: geometrySource.table ? { table_id: geometrySource.table.id, path: geometrySource.table.path, association: "unverified" } : null };

  return (
      <details className="volume-source-notes"><summary>Parsed density analyses, dipoles and source files</summary>
      <section className="density-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Density provenance</p>
            <h3>SCF, MP2, relaxed/unrelaxed density products</h3>
          </div>
          <span className={trustworthyTriples ? "density-badge good" : "density-badge"}>
            {trustworthyTriples ? "initial/final triples present" : "provenance parsed"}
          </span>
        </div>
        <div className="density-metric-grid">
          <article className="metric-card density-analysis-card">
            <span>Population passes</span>
            <strong>{shortValue(summary.analysis_count ?? analyses.length)}</strong>
            <small>{stages || "stage not reported"}</small>
          </article>
          <article className="metric-card density-analysis-card">
            <span>Density kinds</span>
            <strong>{densityKinds || "N/A"}</strong>
            <small>SCF/MP2 provenance kept separate</small>
          </article>
          <article className="metric-card density-analysis-card">
            <span>Density dipoles</span>
            <strong>{shortValue(summary.density_dipole_count ?? dipoles.length)}</strong>
            <small>{dipoles.length ? "vector components available" : "no dipole block exposed"}</small>
          </article>
          <article className="metric-card density-analysis-card">
            <span>MP2 formations</span>
            <strong>{shortValue(summary.mp2_density_formation_count ?? formations.length)}</strong>
            <small>{formations.length ? "natural occupations parsed" : "not detected"}</small>
          </article>
          <article className="metric-card density-analysis-card">
            <span>Sidecar files</span>
            <strong>{shortValue(summary.sidecar_file_count ?? sidecars.length)}</strong>
            <small>{summary.surface_ready === true ? `${shortValue(summary.volumetric_artifact_count)} volume artifact(s)` : sidecars.length ? "container assets found" : "none reported"}</small>
          </article>
        </div>
      </section>
      <DensitySurfaceReadinessPanel summary={summary} analyses={analyses} sidecars={sidecars} />
      <GeometrySourceSelector source={geometrySource} label="Density coordinates" />
      <DensityDipolePanel key={geometrySource.table?.id ?? "none"} geometryTable={geometrySource.table} dipoles={dipoles} atoms={atoms} bonds={bonds} />
      <DensityAnalysisPassPanel analyses={analyses} />
      <DensitySidecarPanel sidecars={sidecars} />
      {densityTables[0] && <TablePreview table={densityTables[0]} maxRows={10} />}
      <ModuleAuditDrawer
        title="Density method notes and exports"
        summary="Visualization protocol, claim routes, and exportable surface-readiness metadata."
      >
        <DensityVisualizationProtocolPanel rows={densityProtocolRows} manifest={densityProtocolManifest} />
        <DensityClaimRouteMatrixPanel rows={densityClaimRouteRows} manifest={densityClaimRouteMatrix} />
      </ModuleAuditDrawer>
      </details>
  );
}

function DensityVisualizationProtocolPanel({
  rows,
  manifest
}: {
  rows: DensityVisualizationProtocolRow[];
  manifest: DensityVisualizationProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const panelStatus: ProvenanceAuditStatus = rows.some((row) => row.status === "missing")
    ? "missing"
    : rows.some((row) => row.status === "warn") ? "warn" : "ok";
  return (
    <section className={`density-protocol-panel ${panelStatus}`} aria-label="Density visualization protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Density visualization protocol</p>
          <h3>Surface-ready density provenance</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-density-visualization-protocol.json", "application/json", manifestText)}>
          Export density protocol
        </button>
      </div>
      <span className="quiet-text">
        This records density provenance, cube/grid readiness, electron-density surface, spin-density surface, ESP mapped surface, isovalue/grid/format handoff, dipole/vector linkage, population pass linkage, plot recipe, and sidecar export package.
      </span>
      <div className="density-protocol-grid">
        {rows.map((row) => (
          <article className={`density-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function DensityClaimRouteMatrixPanel({
  rows,
  manifest
}: {
  rows: DensityClaimRouteRow[];
  manifest: DensityClaimRouteMatrixManifest;
}) {
  const payload = JSON.stringify(manifest, null, 2);
  return (
    <section className="density-route-panel wb-panel" aria-label="Density claim-route matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Density claim-route matrix</p>
          <h3>Which volumetric evidence supports which density figure</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-density-claim-route-matrix.json", "application/json", payload)}>
          Export density route matrix
        </button>
      </div>
      <span className="quiet-text">
        Density figures are routed before they are drawn: electron density, spin density, ESP mapping,
        density differences, method-qualified densities, and population overlays require different evidence.
      </span>
      <div className="density-route-grid">
        {rows.map((row) => (
          <article className={`density-route-card ${row.status}`} key={row.key}>
            <span>{row.route}</span>
            <strong>{row.claimTarget}</strong>
            <small><b>Current:</b> {row.currentEvidence}</small>
            <small><b>Required:</b> {row.requiredEvidence}</small>
            <em>{row.allowedLanguage}</em>
            <i>{row.forbiddenLanguage}</i>
            <code>{row.handoff}</code>
          </article>
        ))}
      </div>
    </section>
  );
}

function DensitySurfaceReadinessPanel({
  summary,
  analyses,
  sidecars
}: {
  summary: Record<string, unknown>;
  analyses: Record<string, unknown>[];
  sidecars: Record<string, unknown>[];
}) {
  const [selectedFile, setSelectedFile] = useState("");
  const [copyStatus, setCopyStatus] = useState("");
  const artifacts = buildDensityArtifactCards(summary, analyses, sidecars);
  const files = sidecars.filter((sidecar) => typeof sidecar.file === "string" && sidecar.file.length > 0);
  const selected = files.find((sidecar) => sidecar.file === selectedFile) ?? files[0] ?? null;
  const linkedVolumes = artifacts.filter((artifact) => artifact.kind === "volume" && artifact.ready);
  async function copySourcePath() {
    if (!selected) return;
    try { await navigator.clipboard.writeText(String(selected.file)); setCopyStatus("Source path copied."); }
    catch { setCopyStatus("Copy unavailable. Select the displayed source path to copy it."); }
  }
  return <section className="density-surface-panel wb-panel">
    <div className="panel-headline compact"><div><p className="eyebrow">Density files</p><h3>Volumetric sources and availability</h3></div>
      <span className="density-badge">{linkedVolumes.length} linked volume types</span>
    </div>
    <p className="scientific-context">This panel lists parser-linked files. It does not render a density surface. Open a linked volume in a compatible molecular viewer. Spatial density rendering is not available in this panel.</p>
    <div className="density-artifact-grid">{artifacts.map((artifact) => <article className={`density-artifact-card ${artifact.ready ? "ready" : "warn"}`} key={artifact.key}>
      <strong>{artifact.label}</strong><span>{artifact.detail}</span><small>{artifact.ready ? "Linked by the parsed result" : "No linked file identified"}</small>
    </article>)}</div>
    {selected ? <div className="scientific-toolbar">
      <label>Source file<select aria-label="Density source file" value={String(selected.file)} onChange={(event) => { setSelectedFile(event.target.value); setCopyStatus(""); }}>
        {files.map((file, index) => <option key={`${index}-${String(file.file)}`} value={String(file.file)}>{String(file.role ?? "density file")} · {String(file.file)}</option>)}
      </select></label>
      <button type="button" onClick={() => void copySourcePath()}>Copy source path</button>
      <code>{String(selected.file)}</code><span role="status">{copyStatus}</span>
    </div> : <p className="quiet-text">No source files were linked in this result. Load the calculation's density or volume sidecars before surface inspection.</p>}
    <button type="button" disabled={!files.length} onClick={() => downloadFile("orca-density-linked-files.json", "application/json", JSON.stringify(files, null, 2))}>Export linked files JSON</button>
  </section>;
}

function DensityDipolePanel({
  geometryTable,
  dipoles,
  atoms,
  bonds
}: {
  geometryTable: TableDataset | null;
  dipoles: Record<string, unknown>[];
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
}) {
  const rows = buildDensityDipoleRows(dipoles);
  const [selectedIndex, setSelectedIndex] = useState(0);
  useEffect(() => {
    if (selectedIndex >= rows.length) {
      setSelectedIndex(0);
    }
  }, [rows.length, selectedIndex]);
  if (!rows.length) {
    return null;
  }
  const selected = rows[selectedIndex] ?? rows[0];
  const maxMagnitude = Math.max(...rows.map((row) => row.magnitude ?? 0), 1);
  return (
    <section className="density-dipole-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Density dipoles</p>
          <h3>Dipole vector, magnitude, and density context</h3>
        </div>
      </div>
      <div className="density-dipole-layout">
        <DensityDipoleVectorPlot geometryTable={geometryTable} atoms={atoms} bonds={bonds} row={selected} />
        <div className="density-dipole-grid">
          {rows.map((row, rowIndex) => (
            <button
              type="button"
              className={`density-dipole-card density-dipole-row${rowIndex === selectedIndex ? " selected" : ""}`}
              key={`${row.index}-${row.label}`}
              onClick={() => setSelectedIndex(rowIndex)}
            >
              <div>
                <strong>{row.label}</strong>
                <span>{formatNumber(row.magnitude, 4, " D")}</span>
              </div>
              <i style={{ width: `${Math.max(5, ((row.magnitude ?? 0) / maxMagnitude) * 100)}%` }} />
              <small>
                x {formatNullableNumber(row.vector.x, 4)} | y {formatNullableNumber(row.vector.y, 4)} | z {formatNullableNumber(row.vector.z, 4)}
              </small>
              {row.energy !== null && <em>{formatNumber(row.energy, 8, " Eh")}</em>}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}

function DensityDipoleVectorPlot({ geometryTable, atoms, bonds, row }: {
  geometryTable: TableDataset | null;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  row: ReturnType<typeof buildDensityDipoleRows>[number];
}) {
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showLabels, setShowLabels] = useState(false);
  return <div>
    {atoms.length ? <MoleculeViewer job={null} atoms={atoms} bonds={bonds}
      dipole={{ total_dipole_Debye: row.vector, magnitude_Debye: row.magnitude, stage: row.stage, density_kind: row.densityKind }}
      geometrySource={geometryTable ? { table_id: geometryTable.id, path: geometryTable.path, association: "unverified" } : null}
      projection={projection} showLabels={showLabels} onProjectionChange={setProjection} onShowLabelsChange={setShowLabels}
    /> : <div className="empty-state small">Select coordinates to inspect this density dipole in the molecular frame.</div>}
    <p className="quiet-text">{row.label}: μ = {formatNullableNumber(row.magnitude, 4)} D; components ({formatNullableNumber(row.vector.x, 4)}, {formatNullableNumber(row.vector.y, 4)}, {formatNullableNumber(row.vector.z, 4)}) D.</p>
  </div>;
}

function DensityAnalysisPassPanel({ analyses }: { analyses: Record<string, unknown>[] }) {
  if (!analyses.length) return null;
  return <TablePreview table={{ id: "density-analysis-passes", title: "Density analysis passes", propertyKey: "density_analysis", path: "density_analysis.analyses/by_stage", rows: analyses, columns: collectColumns(analyses) }} maxRows={25} />;
}

function DensitySidecarPanel({ sidecars }: { sidecars: Record<string, unknown>[] }) {
  if (!sidecars.length) {
    return null;
  }
  return (
    <section className="density-sidecar-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Sidecar density files</p>
          <h3>Files associated with the parsed output</h3>
        </div>
      </div>
      <div className="density-sidecar-grid">
        {sidecars.map((sidecar, index) => (
          <article className="density-sidecar-card" key={`${index}-${shortValue(sidecar.file)}`}>
            <strong>{formatPropertyTitle(String(sidecar.role ?? "density file"))}</strong>
            <code>{shortValue(sidecar.file)}</code>
            <span>{formatBytes(sidecar.size_bytes)}</span>
          </article>
        ))}
      </div>
    </section>
  );
}

function buildDensityAnalysisRows(density: Record<string, unknown>) {
  const direct = getArray(density.analyses).filter(isPlainObject);
  if (direct.length) {
    return direct;
  }
  const byStage = getRecord(density.by_stage);
  const rows: Record<string, unknown>[] = [];
  for (const [stage, nested] of Object.entries(byStage)) {
    const densityMap = getRecord(nested);
    for (const [densityKind, record] of Object.entries(densityMap)) {
      if (isPlainObject(record)) {
        rows.push({ stage, density_kind: densityKind, ...record });
      }
    }
  }
  return rows;
}

function densityDipoleLabel(dipole: Record<string, unknown>, index: number) {
  const stage = shortValue(dipole.stage);
  const method = shortValue(dipole.method);
  const kind = shortValue(dipole.density_kind);
  const parts = [stage !== "N/A" ? stage : "", method !== "N/A" ? method : "", kind !== "N/A" ? kind : ""].filter(Boolean);
  return parts.length ? parts.join(" / ") : `Dipole ${index + 1}`;
}

function buildDensityDipoleRows(dipoles: Record<string, unknown>[]) {
  return dipoles
    .map((dipole, index) => ({
      index,
      label: densityDipoleLabel(dipole, index),
      magnitude: firstNumber(dipole.magnitude_Debye, dipole["magnitude_debye"], dipole.magnitude),
      vector: vectorObject(dipole.total_dipole_Debye ?? dipole.total_dipole_debye ?? dipole.total_dipole),
      energy: firstNumber(dipole.energy_Eh, dipole.energy_eh),
      stage: shortValue(dipole.stage),
      densityKind: shortValue(dipole.density_kind)
    }));
}

function buildDensityClaimRouteRows(
  summary: Record<string, unknown>,
  analyses: Record<string, unknown>[],
  dipoles: Record<string, unknown>[],
  sidecars: Record<string, unknown>[],
  trustworthyTriples: boolean
): DensityClaimRouteRow[] {
  const artifacts = buildDensityArtifactCards(summary, analyses, sidecars);
  const artifactMap = new Map(artifacts.map((artifact) => [artifact.key, artifact]));
  const electronArtifact = artifactMap.get("electron-density");
  const spinArtifact = artifactMap.get("spin-density");
  const espArtifact = artifactMap.get("esp");
  const containerReady = artifactMap.get("container")?.ready === true;
  const stages = summarizeStringList(getArray(summary.stages), analyses.map((row) => row.stage));
  const densityKinds = summarizeStringList(getArray(summary.density_kinds), [
    ...analyses.map((row) => row.density_kind),
    ...dipoles.map((row) => row.density_kind)
  ]);
  const densityContext = `${densityKinds} ${stages}`.toLowerCase();
  const sourceDensity = densityInputFileName(analyses);
  const sourceName = densitySurfaceSourceName(analyses, sidecars);
  const analysisCount = toNumber(summary.analysis_count) ?? analyses.length;
  const multiplicity = firstNumber(summary.multiplicity, summary.spin_multiplicity, summary["spin multiplicity"]);
  const s2 = firstNumber(summary.s2, summary.s2_expectation, summary["<S^2>"], summary.spin_square);
  const hasOpenShellContext = spinArtifact?.ready === true || /spin|uhf|uks|unrestricted|open/.test(densityContext) || (multiplicity !== null && multiplicity > 1);
  const hasMethodQualifiedDensity = /mp2|mdci|autoci|relaxed|unrelaxed|oo-ri|post-hf|transition|state/.test(densityContext) || analyses.length > 1;
  const densityDifferenceReady = densityHasAnySidecarRole(sidecars, [
    "density_difference_cube",
    "density_difference_plot",
    "difference_density_cube",
    "difference_density_plot",
    "state_density_difference_cube",
    "transition_density_cube"
  ]);
  const routeStatus = (ready: boolean, partial: boolean): ProvenanceAuditStatus => ready ? "ok" : partial ? "warn" : "missing";
  const electronReady = electronArtifact?.ready === true;
  const spinReady = spinArtifact?.ready === true;
  const espReady = espArtifact?.ready === true && electronReady;
  const gridEvidence = sidecars.length
    ? `${sidecars.length} sidecar file(s); compatible grid metadata must still be checked in the cube headers.`
    : "no cube/plt sidecar files were reported.";
  const densityKindEvidence = densityKinds || "density kind not parsed";
  return [
    {
      key: "electron-density-surface-route",
      route: "Electron-density surface route",
      status: routeStatus(electronReady, containerReady || analysisCount > 0),
      claimTarget: "Total or method-qualified electron-density isosurface",
      currentEvidence: electronReady
        ? `Electron-density volume artifact ready: ${electronArtifact?.detail || "cube/plot sidecar"}.`
        : `Source ${sourceName}; ${containerReady ? "density container present" : "density container missing"}; ${analysisCount} analysis pass(es).`,
      requiredEvidence: "Density source, cube/plt/grid file, isovalue, opacity/color scale, source density, and ORCA plot keyword such as ELDENS.",
      allowedLanguage: "Allowed: electron-density isosurface of the stated SCF/MP2/state density at the reported isovalue.",
      forbiddenLanguage: "Forbidden: atom-charge map, dipole arrow, or orbital lobe presented as an electron-density surface.",
      handoff: "Generate or load Gaussian_Cube/gOpenMol grid; send density kind, grid, isovalue, palette, and source GBW/container to the molecular viewer."
    },
    {
      key: "spin-density-surface-route",
      route: "Spin-density surface route",
      status: routeStatus(spinReady, hasOpenShellContext),
      claimTarget: "Signed spin-density localization in an open-shell density",
      currentEvidence: spinReady
        ? `Spin-density volume artifact ready: ${spinArtifact?.detail || "signed cube/plot sidecar"}.`
        : `Open-shell cues ${hasOpenShellContext ? "present" : "not resolved"}; multiplicity ${multiplicity ?? "unknown"}; <S^2> ${s2 ?? "unknown"}.`,
      requiredEvidence: "Open-shell context, multiplicity, <S^2> or spin diagnostic when available, signed spin-density cube/plt, and positive/negative isovalues.",
      allowedLanguage: "Allowed: positive and negative spin-density lobes in the selected unrestricted/open-shell density.",
      forbiddenLanguage: "Forbidden: atom spin populations or local-spin labels shown as if they were a spin-density surface.",
      handoff: "Render both signs with separate colors and include multiplicity, <S^2>, density kind, and isovalue in the figure metadata."
    },
    {
      key: "esp-mapped-surface-route",
      route: "ESP mapped surface route",
      status: routeStatus(espReady, electronReady || espArtifact?.ready === true),
      claimTarget: "Electrostatic potential mapped onto a density carrier surface",
      currentEvidence: espReady
        ? `ESP cube and electron-density carrier are both ready; ${gridEvidence}`
        : `${espArtifact?.ready ? "ESP cube present" : "ESP cube missing"}; ${electronReady ? "density carrier present" : "density carrier missing"}.`,
      requiredEvidence: "Electron-density carrier cube and ESP cube with compatible grid/source density, ESP range, palette, units, and surface isovalue.",
      allowedLanguage: "Allowed: ESP mapped on the stated density surface with reported potential range and compatible grid.",
      forbiddenLanguage: "Forbidden: CHELPG/RESP atom charges, NPA charges, or a dipole arrow presented as an ESP mapped surface.",
      handoff: "Load the density cube as the surface and the ESP cube as the color field; lock signed palette limits before comparing structures."
    },
    {
      key: "density-difference-route",
      route: "Density-difference route",
      status: routeStatus(densityDifferenceReady, trustworthyTriples || sidecars.length > 1 || analysisCount > 1),
      claimTarget: "Signed density redistribution between two compatible states or methods",
      currentEvidence: densityDifferenceReady
        ? "Density-difference cube/plot sidecar is available."
        : `${trustworthyTriples ? "initial/final triples present" : "paired densities not fully proven"}; ${gridEvidence}`,
      requiredEvidence: "Two compatible densities or states, same geometry or declared alignment, compatible grid, signed difference cube, state labels, and normalization rule.",
      allowedLanguage: "Allowed: density difference between named states/methods on a shared grid, with positive/negative regions identified.",
      forbiddenLanguage: "Forbidden: subtract unrelated atom charges, compare unaligned grids, or call population differences density depletion/accumulation.",
      handoff: "Prepare signed difference cube externally or through a density algebra route, then view both signs with state labels and grid provenance."
    },
    {
      key: "method-qualified-density-route",
      route: "Method-qualified density route",
      status: routeStatus(hasMethodQualifiedDensity && analysisCount > 0, analysisCount > 0 || containerReady),
      claimTarget: "SCF, MP2 relaxed/unrelaxed, MDCI, AutoCI, state, or transition density used by name",
      currentEvidence: `${analysisCount} analysis pass(es); density kinds ${densityKindEvidence}; source density ${sourceDensity || "not reported"}.`,
      requiredEvidence: "SCF/MP2 relaxed/unrelaxed/final density provenance, ORCA plot command such as ELDENS, ELDENSMP2RE, ELDENSMP2UR, SPINDENSMP2RE, and analysis pass.",
      allowedLanguage: "Allowed: density surface for the explicitly named method and relaxation/state route.",
      forbiddenLanguage: "Forbidden: generic 'the density' when multiple density kinds, relaxed/unrelaxed variants, or state densities were parsed.",
      handoff: "Preserve the ORCA plot keyword, density file suffix, analysis-pass stage, and parser section in the exported protocol."
    },
    {
      key: "population-link-route",
      route: "Population-link route",
      status: routeStatus(analysisCount > 0, sidecars.length > 0 || dipoles.length > 0),
      claimTarget: "Atom overlay linked to the density or population pass without becoming a surface claim",
      currentEvidence: `${analysisCount} population/density analysis pass(es); ${dipoles.length} density dipole(s); ${sidecars.length} sidecar file(s).`,
      requiredEvidence: "Population pass linkage, atom overlay boundary, scheme name, selected density, stockholder/MBIS/Hirshfeld versus volumetric density route, and surface availability.",
      allowedLanguage: "Allowed: atom-colored population overlay linked to the reported density or stockholder partition.",
      forbiddenLanguage: "Forbidden: atom-color map is not a density, ESP, or spin-density surface.",
      handoff: "Use Populations/Charges for atom-indexed overlays; use Densities/Viewer only for cube/plt/grid surfaces with provenance."
    }
  ];
}

function buildDensityClaimRouteMatrixManifest(
  summary: Record<string, unknown>,
  analyses: Record<string, unknown>[],
  dipoles: Record<string, unknown>[],
  sidecars: Record<string, unknown>[],
  trustworthyTriples: boolean,
  rows: DensityClaimRouteRow[]
): DensityClaimRouteMatrixManifest {
  const stages = summarizeStringList(getArray(summary.stages), analyses.map((row) => row.stage));
  const densityKinds = summarizeStringList(getArray(summary.density_kinds), [
    ...analyses.map((row) => row.density_kind),
    ...dipoles.map((row) => row.density_kind)
  ]);
  const sourceDensity = densityInputFileName(analyses);
  const sourceName = densitySurfaceSourceName(analyses, sidecars);
  return {
    schema: "orca-workbench/density-claim-route-matrix.v1",
    source: {
      stages: stages || "not reported",
      densityKinds: densityKinds || "not reported",
      sourceDensity: sourceDensity && sourceDensity !== "N/A" ? sourceDensity : null,
      sourceName,
      trustworthyTriples
    },
    routeCount: rows.length,
    readyRoutes: rows.filter((row) => row.status === "ok").length,
    warningRoutes: rows.filter((row) => row.status === "warn").length,
    missingRoutes: rows.filter((row) => row.status === "missing").length,
    rows,
    caveats: [
      "Electron density, spin density, electrostatic potential, density differences, and atom-population overlays are different scientific objects.",
      "An atom-color map is not a density, ESP, or spin-density surface; volumetric claims require cube/plt/grid evidence.",
      "ESP mapped surfaces require compatible density-carrier and potential grids, fixed palette limits, and reported potential range.",
      "Method-qualified densities must keep the ORCA plot keyword and relaxed/unrelaxed/state provenance with the figure."
    ],
    researchAnchors: [
      "ORCA 6.1 plotting manual: ELDENS and SPINDENS are distinct plot quantities; post-HF densities use method-qualified ELDENS*/SPINDENS* keywords and cube/gOpenMol formats.",
      "NGL Volume API: molecular volume objects carry 3D grid data, statistics, isosurfaces, and color data separately.",
      "Scientific visualization practice: density-difference and ESP maps need compatible grids before visual comparison."
    ],
    exports: [
      "orca-density-claim-route-matrix.json",
      "orca-density-visualization-protocol.json",
      "electron-density cube or plot",
      "spin-density cube or plot when chemically relevant",
      "ESP cube and carrier density cube for mapped surfaces",
      "density-difference cube when comparing states or methods"
    ]
  };
}

function buildDensityVisualizationProtocolRows(
  summary: Record<string, unknown>,
  analyses: Record<string, unknown>[],
  dipoles: Record<string, unknown>[],
  sidecars: Record<string, unknown>[],
  trustworthyTriples: boolean
): DensityVisualizationProtocolRow[] {
  const artifacts = buildDensityArtifactCards(summary, analyses, sidecars);
  const artifactMap = new Map(artifacts.map((artifact) => [artifact.key, artifact]));
  const readyArtifacts = artifacts.filter((artifact) => artifact.ready);
  const stages = summarizeStringList(getArray(summary.stages), analyses.map((row) => row.stage));
  const densityKinds = summarizeStringList(getArray(summary.density_kinds), [
    ...analyses.map((row) => row.density_kind),
    ...dipoles.map((row) => row.density_kind)
  ]);
  const sourceDensity = densityInputFileName(analyses);
  const sourceName = densitySurfaceSourceName(analyses, sidecars);
  const electronArtifact = artifactMap.get("electron-density");
  const spinArtifact = artifactMap.get("spin-density");
  const espArtifact = artifactMap.get("esp");
  const containerReady = artifactMap.get("container")?.ready === true;
  const dipoleRows = buildDensityDipoleRows(dipoles);
  const analysisCount = toNumber(summary.analysis_count) ?? analyses.length;

  return [
    {
      key: "density-provenance",
      label: "Density provenance",
      value: stages || densityKinds || `${analysisCount} density pass(es)`,
      detail: `Density kinds: ${densityKinds || "not parsed"}; source density ${sourceDensity || "not reported"}; initial/final triples ${trustworthyTriples ? "present" : "not fully paired"}.`,
      status: analysisCount ? "ok" : "warn"
    },
    {
      key: "cube-grid-readiness",
      label: "Cube/grid readiness",
      value: `${readyArtifacts.length}/${artifacts.length} artifact(s) ready`,
      detail: `Container ${containerReady ? "ready" : "needed"}; grid defaults to 100 x 100 x 100 and Gaussian_Cube for portable surface handoff.`,
      status: readyArtifacts.some((artifact) => artifact.kind === "volume") ? "ok" : containerReady ? "warn" : "missing"
    },
    {
      key: "electron-density-surface",
      label: "Electron-density surface",
      value: electronArtifact?.ready ? "cube/plot ready" : "generate ELDENS cube",
      detail: "Use ELDENS for total SCF density; switch to method-qualified ELDENSMP2RE, ELDENSMP2UR, ELDENSMDCI, or ELDENSAUTOCI when that density is the scientific object.",
      status: densityArtifactStatus(electronArtifact, containerReady ? "warn" : "missing")
    },
    {
      key: "spin-density-surface",
      label: "Spin-density surface",
      value: spinArtifact?.ready ? "signed cube/plot ready" : "generate SPINDENS when open-shell",
      detail: "Render positive and negative spin-density lobes separately; pair the image with multiplicity, <S^2>, and density kind before local-spin language.",
      status: densityArtifactStatus(spinArtifact, densityKinds.toLowerCase().includes("spin") ? "missing" : "warn")
    },
    {
      key: "esp-mapped-surface",
      label: "ESP mapped surface",
      value: espArtifact?.ready ? "potential cube ready" : "needs ESP cube plus density carrier",
      detail: "Map electrostatic potential onto the chosen electron-density surface only when both the carrier density cube and the potential cube have matching grid provenance.",
      status: espArtifact?.ready && electronArtifact?.ready ? "ok" : electronArtifact?.ready ? "warn" : "missing"
    },
    {
      key: "dipole-vector-linkage",
      label: "Dipole/vector linkage",
      value: `${dipoleRows.length} density dipole(s)`,
      detail: "Keep total-vector components, magnitude, energy, stage, and density kind next to surface interpretation so polarity is not reduced to decoration.",
      status: dipoleRows.length ? "ok" : "warn"
    },
    {
      key: "population-pass-linkage",
      label: "Population pass linkage",
      value: `${analyses.length} analysis pass(es)`,
      detail: "Population-analysis passes qualify which SCF, MP2 relaxed, MP2 unrelaxed, or final density was used before atom-local density claims.",
      status: analyses.length ? "ok" : "warn"
    },
    {
      key: "plot-recipe",
      label: "Plot recipe",
      value: `orca_plot ${sourceName} -i`,
      detail: "Export the exact plot command, Gaussian_Cube format, isovalue 0.001 au default, grid, palette, and source gbw/density container with the report.",
      status: sourceName ? "ok" : "missing"
    },
    {
      key: "viewer-export-handoff",
      label: "Viewer/export handoff",
      value: "Gaussian_Cube + sidecars",
      detail: "Cube files are portable to molecular viewers; both-sign rendering is required for orbitals and spin density, while ESP maps need a signed color scale.",
      status: readyArtifacts.length || sidecars.length ? "ok" : "warn"
    }
  ];
}

function buildDensityVisualizationProtocolManifest(
  summary: Record<string, unknown>,
  analyses: Record<string, unknown>[],
  dipoles: Record<string, unknown>[],
  sidecars: Record<string, unknown>[],
  trustworthyTriples: boolean,
  protocolRows: DensityVisualizationProtocolRow[],
  claimRouteMatrix: DensityClaimRouteMatrixManifest
): DensityVisualizationProtocolManifest {
  const artifacts = buildDensityArtifactCards(summary, analyses, sidecars);
  const readyArtifacts = artifacts.filter((artifact) => artifact.ready);
  const stages = summarizeStringList(getArray(summary.stages), analyses.map((row) => row.stage));
  const densityKinds = summarizeStringList(getArray(summary.density_kinds), [
    ...analyses.map((row) => row.density_kind),
    ...dipoles.map((row) => row.density_kind)
  ]);
  const sourceDensity = densityInputFileName(analyses);
  const sourceName = densitySurfaceSourceName(analyses, sidecars);
  const dipoleRows = buildDensityDipoleRows(dipoles);

  return {
    schema: "orca-workbench/density-visualization-protocol.v1",
    provenance: {
      stages: stages || "not reported",
      densityKinds: densityKinds || "not reported",
      analysisCount: toNumber(summary.analysis_count) ?? analyses.length,
      trustworthyTriples,
      sourceDensity: sourceDensity && sourceDensity !== "N/A" ? sourceDensity : null,
      sourceName
    },
    artifacts: {
      cards: artifacts.map((artifact) => ({
        key: artifact.key,
        label: artifact.label,
        ready: artifact.ready,
        kind: artifact.kind,
        detail: artifact.detail,
        note: artifact.note
      })),
      readyCount: readyArtifacts.length,
      missingCount: artifacts.length - readyArtifacts.length,
      sidecars: sidecars.map((sidecar) => ({
        role: shortValue(sidecar.role),
        file: shortValue(sidecar.file),
        sizeBytes: toNumber(sidecar.size_bytes)
      }))
    },
    plotting: {
      sourceName,
      defaultFormat: "Gaussian_Cube",
      defaultGrid: "100 x 100 x 100",
      defaultIsovalue: 0.001,
      recommendedSurfaces: densityRecommendedSurfaces(sourceName)
    },
    claimRouteMatrix,
    dipoles: {
      count: dipoleRows.length,
      rows: dipoleRows.map((row) => ({
        label: row.label,
        magnitude: row.magnitude,
        vector: row.vector,
        energy: row.energy,
        stage: row.stage,
        densityKind: row.densityKind
      }))
    },
    populationPasses: {
      count: analyses.length,
      rows: analyses.map((row) => ({
        stage: shortValue(row.stage),
        densityKind: shortValue(row.density_kind),
        method: shortValue(row.method),
        level: shortValue(row.level),
        inputElectronDensityFile: shortValue(row.input_electron_density_file),
        optimizationCycle: toNumber(row.optimization_cycle),
        lines: `${shortValue(row.line_start)}-${shortValue(row.line_end)}`
      }))
    },
    reproducibility: {
      protocolRows,
      caveats: [
        "Density-derived images are scientific evidence only when the density kind, file provenance, grid, isovalue, sign convention, and color map are reported.",
        "Electron density and spin density answer different questions; spin-density surfaces must be tied to open-shell diagnostics and should normally show both signs.",
        "ESP mapped surfaces require a potential cube and a carrier density surface with compatible grid provenance.",
        "Atom-colored population overlays are not density, spin-density, or ESP surfaces unless a separate volumetric artifact supports that claim.",
        "Post-HF density plots need method-qualified ORCA plot commands such as ELDENSMP2RE, ELDENSMP2UR, ELDENSMDCI, or related spin-density variants when available."
      ],
      exports: [
        "orca-density-visualization-protocol.json",
        "orca-density-claim-route-matrix.json",
        "electron-density cube or plot",
        "spin-density cube or plot when chemically relevant",
        "ESP cube when mapping electrostatic potential",
        "source gbw/density container and ORCA Parser payload"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/detailed/densities.html"
      ]
    }
  };
}

function densityArtifactStatus(artifact: { ready: boolean } | undefined, fallback: ProvenanceAuditStatus): ProvenanceAuditStatus {
  if (!artifact) {
    return "missing";
  }
  return artifact.ready ? "ok" : fallback;
}

function densityRecommendedSurfaces(sourceName: string): DensityProtocolSurface[] {
  return [
    {
      key: "electron-density",
      label: "Electron density surface",
      command: `orca_plot ${sourceName} -i -> ELDENS or method-qualified ELDENS* -> Gaussian_Cube`,
      format: "Gaussian_Cube",
      isovalue: 0.001,
      grid: "100 x 100 x 100",
      palette: "sequential density",
      caveat: "Use the density keyword matching the interpreted wavefunction or correlated density."
    },
    {
      key: "spin-density",
      label: "Spin density both signs",
      command: `orca_plot ${sourceName} -i -> SPINDENS or method-qualified SPINDENS* -> Gaussian_Cube`,
      format: "Gaussian_Cube",
      isovalue: 0.001,
      grid: "100 x 100 x 100",
      palette: "signed positive/negative",
      caveat: "Show positive and negative lobes separately and keep spin diagnostics next to the view."
    },
    {
      key: "esp-mapped-density",
      label: "ESP mapped density surface",
      command: `orca_plot ${sourceName} -i -> ELDENS carrier + ESP cube -> molecular viewer color map`,
      format: "Gaussian_Cube",
      isovalue: 0.001,
      grid: "100 x 100 x 100",
      palette: "signed electrostatic potential",
      caveat: "The ESP cube and carrier density cube must share compatible geometry and grid provenance."
    }
  ];
}

function buildDensityArtifactCards(
  summary: Record<string, unknown>,
  analyses: Record<string, unknown>[],
  sidecars: Record<string, unknown>[]
) {
  const sourceDensity = densityInputFileName(analyses);
  return [
    {
      key: "container",
      label: "Density container",
      kind: "container",
      ready: densityHasSidecarRole(sidecars, "density_container") || summary.has_density_container === true,
      detail: densitySidecarFile(sidecars, "density_container") || "not found",
      note: sourceDensity ? `source density ${sourceDensity}` : "required for orca_plot density extraction"
    },
    {
      key: "index",
      label: "Density index",
      kind: "container",
      ready: densityHasSidecarRole(sidecars, "density_container_index") || summary.has_density_container_index === true,
      detail: densitySidecarFile(sidecars, "density_container_index") || "not found",
      note: "lists stored SCF, spin, MP2, state, or transition densities"
    },
    {
      key: "electron-density",
      label: "Electron-density cube/plot",
      kind: "volume",
      ready: densityHasAnySidecarRole(sidecars, ["electron_density_cube", "electron_density_plot", "volumetric_density_cube", "volumetric_density_plot"]),
      detail: densitySidecarFile(sidecars, "electron_density_cube", "electron_density_plot", "volumetric_density_cube", "volumetric_density_plot") || "generate cube/plt",
      note: "isosurface carrier for density and ESP maps"
    },
    {
      key: "spin-density",
      label: "Spin-density cube/plot",
      kind: "volume",
      ready: densityHasAnySidecarRole(sidecars, ["spin_density_cube", "spin_density_plot"]),
      detail: densitySidecarFile(sidecars, "spin_density_cube", "spin_density_plot") || "generate when open-shell spin density is needed",
      note: "render positive and negative spin-density lobes separately"
    },
    {
      key: "esp",
      label: "ESP cube",
      kind: "volume",
      ready: densityHasAnySidecarRole(sidecars, ["electrostatic_potential_cube", "electrostatic_potential_plot"]),
      detail: densitySidecarFile(sidecars, "electrostatic_potential_cube", "electrostatic_potential_plot") || "generate from chosen density",
      note: "map electrostatic potential onto a density or molecular surface"
    }
  ];
}

function densityInputFileName(analyses: Record<string, unknown>[]) {
  const final = analyses.find((analysis) => shortValue(analysis.stage).toLowerCase() === "final");
  const preferred = final ?? analyses[0];
  return preferred ? shortValue(preferred.input_electron_density_file) : "";
}

function densitySurfaceSourceName(analyses: Record<string, unknown>[], sidecars: Record<string, unknown>[]) {
  const densityFile = densityInputFileName(analyses);
  if (densityFile && densityFile !== "N/A") {
    const stem = densityFile.replace(/\.(scfp|scfr|pmp2re|pmp2ur|rmp2re|rmp2ur)$/i, ".gbw");
    return stem.endsWith(".gbw") ? stem : `${stem}.gbw`;
  }
  const container = densitySidecarFile(sidecars, "density_container");
  return container ? container.replace(/\.densities$/i, ".gbw") : "job.gbw";
}

function densitySurfaceModeLabel(kind: string) {
  if (kind === "electron_density") {
    return "electron density";
  }
  if (kind === "spin_density") {
    return "spin density";
  }
  if (kind === "density_difference") {
    return "density difference";
  }
  return "ESP mapped on density";
}

function densitySurfacePlotCommand(kind: string) {
  if (kind === "spin_density") {
    return "SPINDENS";
  }
  if (kind === "density_difference") {
    return "density algebra or state-density difference";
  }
  if (kind === "esp_on_density") {
    return "ELDENS plus Electrostatic Potential";
  }
  return "ELDENS";
}

function formatBytes(value: unknown) {
  const bytes = toNumber(value);
  if (bytes === null) {
    return "size unknown";
  }
  if (bytes < 1024) {
    return `${bytes.toFixed(0)} B`;
  }
  const units = ["KB", "MB", "GB"];
  let scaled = bytes / 1024;
  let unitIndex = 0;
  while (scaled >= 1024 && unitIndex < units.length - 1) {
    scaled /= 1024;
    unitIndex += 1;
  }
  return `${scaled.toFixed(scaled >= 10 ? 1 : 2)} ${units[unitIndex]}`;
}
