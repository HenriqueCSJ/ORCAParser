import type { ReactNode } from "react";
import type { PropertiesResponse, WorkbenchJob } from "../api";
import type { DomainItem } from "../workbenchDomain";
import { defineWorkbenchModule } from "./pluginRuntime";
import {
  buildDomainItems,
  countExportPackagePanels,
  countProvenanceAuditPanels,
  countSetupWorkbenchPanels,
  countVisibleKeyMatches,
  getDipoleObject,
  getNboObject,
  getSolvationObject,
  isNboTable,
  isOrbitalTable,
  isPopulationTable
} from "./moduleSelectors";
import { countWorkbenchSpectralDatasets } from "./spectralDatasets";
import type {
  TableDataset,
  WorkbenchModulePlugin,
  WorkbenchModuleRenderProps
} from "./types";

export type OverviewModuleRenderProps = WorkbenchModuleRenderProps & {
  job: WorkbenchJob;
  domains: DomainItem[];
  plugins: WorkbenchModulePlugin[];
};

export type WorkbenchModuleRegistryBindings = {
  renderOverview: (props: OverviewModuleRenderProps) => ReactNode;
  renderSetup: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderScf: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderSpectra: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderOrbitals: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderNbo: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderGeometry: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderBonding: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderCharges: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderElectrostatics: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderSolvation: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderOptimization: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderConformers: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderScan: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderPopulations: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderDensity: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderVibrations: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderExcited: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderTransitionOrbitals: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderMultireference: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderCoupled: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderEpr: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderTables: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderProvenance: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderRaw: (props: WorkbenchModuleRenderProps) => ReactNode;
  renderExports: (props: WorkbenchModuleRenderProps) => ReactNode;
  countBondingPanels: (properties: PropertiesResponse | null) => number;
  countChargeSpinPanels: (properties: PropertiesResponse | null, tables: TableDataset[]) => number;
  countTransitionOrbitalPanels: (properties: PropertiesResponse | null, visibleKeys: string[]) => number;
  countCasscfPanels: (properties: PropertiesResponse | null) => number;
};

// The registry owns plugin order, availability, and count contracts. Rendering is
// bound in from the host until each workspace finishes its own extraction batch.
export function createWorkbenchModuleRegistry(bindings: WorkbenchModuleRegistryBindings): WorkbenchModulePlugin[] {
  let plugins: WorkbenchModulePlugin[] = [];
  plugins = [
    defineWorkbenchModule("overview", {
      count: ({ properties }) => properties?.property_keys.length ?? 0,
      isAvailable: ({ job }) => Boolean(job),
      render: (props) => bindings.renderOverview({
        ...props,
        job: props.job as WorkbenchJob,
        domains: buildDomainItems(plugins, props.job, props.properties, props.visibleKeys, props.tables),
        plugins
      })
    }),
    defineWorkbenchModule("setup", {
      count: ({ properties, visibleKeys, job }) => countSetupWorkbenchPanels(properties, visibleKeys, job),
      isAvailable: ({ job }) => Boolean(job),
      render: bindings.renderSetup
    }),
    defineWorkbenchModule("scf", {
      count: ({ visibleKeys }) => countVisibleKeyMatches(visibleKeys, ["scf"]),
      render: bindings.renderScf
    }),
    defineWorkbenchModule("spectra", {
      count: ({ properties, visibleKeys, tables }) =>
        countWorkbenchSpectralDatasets(properties, tables) +
        countVisibleKeyMatches(visibleKeys, ["spectra", "spectrum", "absorption", "cd"]),
      render: bindings.renderSpectra
    }),
    defineWorkbenchModule("orbitals", {
      count: ({ job, visibleKeys, tables }) =>
        tables.filter(isOrbitalTable).length +
        countVisibleKeyMatches(visibleKeys, ["orbital", "mo", "frontier"]) +
        Number(Boolean(job?.summary?.homo_lumo_gap_eV)),
      render: bindings.renderOrbitals
    }),
    defineWorkbenchModule("nbo", {
      count: ({ properties, visibleKeys, tables }) =>
        Number(Boolean(getNboObject(properties))) * 2 +
        countVisibleKeyMatches(visibleKeys, ["nbo"]) +
        tables.filter(isNboTable).length,
      render: bindings.renderNbo
    }),
    defineWorkbenchModule("geometry", {
      count: ({ visibleKeys, tables }) =>
        countVisibleKeyMatches(visibleKeys, ["geometry", "final_snapshot", "coordinates"]) +
        tables.filter((table) => table.path.toLowerCase().includes("geometry")).length,
      render: bindings.renderGeometry
    }),
    defineWorkbenchModule("bonding", {
      count: ({ properties }) => bindings.countBondingPanels(properties),
      render: bindings.renderBonding
    }),
    defineWorkbenchModule("charges", {
      count: ({ properties, tables }) => bindings.countChargeSpinPanels(properties, tables),
      render: bindings.renderCharges
    }),
    defineWorkbenchModule("electrostatics", {
      count: ({ properties, visibleKeys }) => (
        countVisibleKeyMatches(visibleKeys, ["dipole", "solvation"]) +
        (getDipoleObject(properties) ? 1 : 0) +
        (getSolvationObject(properties) ? 1 : 0)
      ),
      render: bindings.renderElectrostatics
    }),
    defineWorkbenchModule("solvation", {
      count: ({ properties, visibleKeys }) =>
        (getSolvationObject(properties) ? 5 : 0) +
        countVisibleKeyMatches(visibleKeys, ["solvation", "cpcm", "smd", "alpb", "cosmors"]),
      render: bindings.renderSolvation
    }),
    defineWorkbenchModule("optimization", {
      count: ({ job, visibleKeys }) =>
        countVisibleKeyMatches(visibleKeys, ["geom_opt", "optimization", "trajectory", "job_series"]) +
        Number(Boolean(job?.summary?.opt_cycles)),
      render: bindings.renderOptimization
    }),
    defineWorkbenchModule("conformers", {
      count: ({ visibleKeys }) => countVisibleKeyMatches(visibleKeys, ["goat"]),
      render: bindings.renderConformers
    }),
    defineWorkbenchModule("scan", {
      count: ({ visibleKeys }) => countVisibleKeyMatches(visibleKeys, ["surface_scan"]),
      render: bindings.renderScan
    }),
    defineWorkbenchModule("populations", {
      count: ({ visibleKeys, tables }) =>
        tables.filter(isPopulationTable).length +
        countVisibleKeyMatches(visibleKeys, ["population", "mulliken", "loewdin", "mayer", "hirshfeld", "mbis", "chelpg", "nbo", "npa", "charge", "spin", "bond"]),
      render: bindings.renderPopulations
    }),
    defineWorkbenchModule("density", {
      count: ({ visibleKeys }) => countVisibleKeyMatches(visibleKeys, ["density_analysis"]),
      isAvailable: () => true,
      render: bindings.renderDensity
    }),
    defineWorkbenchModule("vibrations", {
      count: ({ visibleKeys }) => countVisibleKeyMatches(visibleKeys, ["vibrations", "frequency", "frequencies", "ir_spectrum"]),
      render: bindings.renderVibrations
    }),
    defineWorkbenchModule("excited", {
      count: ({ visibleKeys }) => countVisibleKeyMatches(visibleKeys, ["tddft", "cis", "excited", "eom", "steom", "rocis", "states"]),
      render: bindings.renderExcited
    }),
    defineWorkbenchModule("transition_orbitals", {
      count: ({ properties, visibleKeys }) => bindings.countTransitionOrbitalPanels(properties, visibleKeys),
      render: bindings.renderTransitionOrbitals
    }),
    defineWorkbenchModule("multireference", {
      count: ({ properties, visibleKeys }) =>
        Math.max(countVisibleKeyMatches(visibleKeys, ["casscf", "nevpt2", "qd", "soc"]), bindings.countCasscfPanels(properties)),
      render: bindings.renderMultireference
    }),
    defineWorkbenchModule("coupled", {
      count: ({ visibleKeys }) => countVisibleKeyMatches(visibleKeys, ["coupled_cluster", "eom_steom"]),
      render: bindings.renderCoupled
    }),
    defineWorkbenchModule("epr", {
      count: ({ visibleKeys }) => countVisibleKeyMatches(visibleKeys, ["epr"]),
      render: bindings.renderEpr
    }),
    defineWorkbenchModule("tables", {
      count: ({ tables, properties, visibleKeys }) => properties?.catalog?.table_queries?.schema === "orca-workbench/table-query.v1"
        ? properties.catalog.tables.filter(table => visibleKeys.includes(table.propertyKey)).length : tables.length,
      render: bindings.renderTables
    }),
    defineWorkbenchModule("provenance", {
      count: ({ job, properties, visibleKeys, tables }) => countProvenanceAuditPanels(job, properties, visibleKeys, tables),
      isAvailable: ({ job }) => Boolean(job),
      render: bindings.renderProvenance
    }),
    defineWorkbenchModule("raw", {
      count: ({ properties }) => properties?.property_keys.length ?? 0,
      render: bindings.renderRaw
    }),
    defineWorkbenchModule("exports", {
      count: ({ job, properties, tables, visibleKeys }) => countExportPackagePanels(job, properties, tables, visibleKeys),
      isAvailable: ({ job }) => Boolean(job),
      render: bindings.renderExports
    })
  ];
  return plugins;
}
