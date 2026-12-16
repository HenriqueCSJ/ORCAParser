import type { PropertyCatalog, PropertyTableDescriptor, WorkbenchJob } from "../api";
import type { BuiltinWorkbenchModuleId, TableDataset, WorkbenchModulePlugin } from "./types";
import { tableBlockTitle } from "./tableBlocks";
import { isGeometryTable } from "../modules/geometryTables";
import { isElectronicSpectraTable } from "./spectralDatasets";
import { isExcitedStateTable, isMultiReferenceTable, isNboTable, isOptimizationTable,
  isOrbitalTable, isPopulationTable, keyMatchesView } from "./moduleSelectors";
import { isWorkbenchSnapshot, memoizeSnapshot } from "./snapshotMemo";
import { casscfAnalysisFields } from "./propertyFields";

// Reuse the owners' column/path predicates on metadata; never build scientific
// models merely to decide which sections to request. Every spectral method
// follows the same shared electronic/vibrational dataset owners.
const buildDescriptorTables = (catalog: PropertyCatalog) => catalog.tables.map(table => ({
  ...table, title: tableBlockTitle(table.propertyKey, table.segments, table.block), rows: []
} as TableDataset & Pick<PropertyTableDescriptor, "segments">));
const sharedDescriptorTables = memoizeSnapshot(buildDescriptorTables);
const descriptorTables = (catalog: PropertyCatalog) => isWorkbenchSnapshot(catalog)
  ? sharedDescriptorTables(catalog) : buildDescriptorTables(catalog);
const population = ["final_snapshot", "mulliken", "loewdin", "hirshfeld", "mbis", "chelpg", "nbo"];
const molecular = ["geometry", "final_snapshot", "mayer", "nbo", "dipole", "scf", "metadata", "job_snapshot", "density_analysis", ...population];

export function builtinDataScope(id: BuiltinWorkbenchModuleId): NonNullable<WorkbenchModulePlugin["dataScope"]> {
  const compute: NonNullable<WorkbenchModulePlugin["dataScope"]> = ({catalog, job, visibleKeys}) => {
    const tables = descriptorTables(catalog).filter(table => visibleKeys.includes(table.propertyKey));
    const matches = catalog.property_keys.filter(key => keyMatchesView(key, id));
    const visibleMatches = matches.filter(key => visibleKeys.includes(key));
    const wanted = new Set<string>(matches);
    const fields: Record<string, string[]> = {};
    const fieldCapability = catalog.property_fields?.schema === "orca-workbench/property-fields.v1";
    let available = Boolean(visibleMatches.length);
    const add = (...keys: string[]) => keys.forEach(key => wanted.add(key));
    const addTables = (predicate: (table: TableDataset) => boolean) => {
      const found = tables.filter(predicate);
      found.forEach(table => wanted.add(table.propertyKey));
      available ||= found.length > 0;
    };
    switch (id) {
      case "overview": return {keys: [], available: Boolean(job)};
      case "tables":
        return {keys: catalog.table_queries?.schema === "orca-workbench/table-query.v1" ? [] : catalog.property_keys,
          available: tables.length > 0};
      case "raw": case "provenance": case "exports":
        return {keys: catalog.property_keys, available: Boolean(job)};
      case "setup":
        add("metadata", "job_snapshot", "basis_set"); addTables(isGeometryTable); available = Boolean(job); break;
      case "scf": add("scf"); break;
      case "spectra": {
        const contributors = tables.filter(isElectronicSpectraTable);
        contributors.forEach(table => wanted.add(table.propertyKey));
        available ||= contributors.length > 0;
        add("vibrations");
        if (fieldCapability) {
          for (const key of new Set(contributors.map(table => table.propertyKey))) {
            const descriptors = contributors.filter(table => table.propertyKey === key);
            const section = catalog.sections.find(section => section.key === key && section.kind === "object");
            if (section && descriptors.every(table => table.segments.length > 0)) {
              const names = new Set(descriptors.map(table => table.segments[0]));
              Object.defineProperty(fields, key, {value: section.fields.filter(name => names.has(name)), enumerable: true});
              wanted.delete(key);
            }
          }
        }
        available ||= catalog.property_keys.includes("vibrations"); break;
      }
      case "orbitals":
        addTables(isOrbitalTable); add("orbital_energies", "metadata", "job_snapshot");
        available ||= Boolean(job?.summary?.homo_lumo_gap_eV); break;
      case "nbo": add("nbo"); addTables(isNboTable); available ||= catalog.property_keys.includes("nbo"); break;
      case "geometry": case "bonding": case "charges": case "populations":
        add(...molecular); addTables(isGeometryTable); addTables(isPopulationTable);
        available ||= id === "bonding" ? ["mayer", "nbo", "final_snapshot"].some(key => catalog.property_keys.includes(key))
          : id === "charges" && population.some(key => catalog.property_keys.includes(key)); break;
      case "electrostatics":
        add(...molecular, "solvation", "density_analysis"); addTables(isGeometryTable); addTables(isPopulationTable); break;
      case "solvation": add("solvation"); break;
      case "optimization":
        add("geom_opt", "job_series", "vibrations", ...molecular); addTables(isOptimizationTable); addTables(isGeometryTable);
        available ||= Boolean(job?.summary?.opt_cycles); break;
      case "conformers": case "scan":
        add(...molecular); addTables(isGeometryTable); break;
      case "density":
        add("density_analysis", ...molecular); addTables(isGeometryTable); addTables(isPopulationTable); available = true; break;
      case "vibrations":
        add("vibrations", "metadata", "job_snapshot"); addTables(isGeometryTable); break;
      case "excited": case "transition_orbitals":
        add("tddft", "eom_steom", "nbo"); addTables(isExcitedStateTable); break;
      case "multireference":
        add("casscf"); addTables(isMultiReferenceTable); available ||= catalog.property_keys.includes("casscf");
        if (fieldCapability) {
          const names = casscfAnalysisFields({catalog});
          if (names) {fields.casscf = names; wanted.delete("casscf");}
        }
        break;
      case "coupled": add("coupled_cluster", "eom_steom", "metadata", "job_snapshot", "basis_set"); break;
      case "epr": add("epr", "casscf", "metadata", "job_snapshot", "basis_set"); break;
    }
    return {keys: catalog.property_keys.filter(key => wanted.has(key)), available,
      ...(Object.keys(fields).length ? {fields} : {})};
  };
  const shared = memoizeSnapshot((catalog: PropertyCatalog, job: WorkbenchJob | null, visibleKeys: string[]) =>
    compute({catalog, job, visibleKeys}));
  return context => isWorkbenchSnapshot(context.catalog) && isWorkbenchSnapshot(context.visibleKeys)
    && (context.job === null || isWorkbenchSnapshot(context.job))
    ? shared(context.catalog, context.job, context.visibleKeys) : compute(context);
}
