import type { GeometryAtom } from "../workbenchDomain";
import type { TableDataset } from "../workbenchModules/types";

type RecordValue = Record<string, unknown>;
const record = (value: unknown): value is RecordValue => value !== null && typeof value === "object" && !Array.isArray(value);
const number = (value: unknown): number | null => {
  if (typeof value !== "number" && (typeof value !== "string" || !value.trim())) return null;
  const result = Number(value);
  return Number.isFinite(result) ? result : null;
};
const first = (...values: unknown[]) => values.map(number).find(value => value !== null) ?? null;

export function vibrationDisplacementAtomRow(item: RecordValue): number | null {
  const direct = first(item.atom_row, item.atomRow, item.atom, item.row);
  const index = number(item.atom_index);
  const row = direct ?? (index === null ? null : index + 1);
  return row !== null && Number.isInteger(row) && row > 0 ? row : null;
}

export type VibrationDisplacementDataRow = RecordValue & {
  mode: number | null; source_row: number; atom_row: number | null; atom_index: number | null;
  atom_label: string; symbol: string | null; dx: number | null; dy: number | null; dz: number | null;
  magnitude: number | null; share: number | null; geometry_mapping: string; source_record: RecordValue;
};

/** Keep incomplete and unmapped source rows inspectable; missing components are never zero-filled. */
export function buildVibrationDisplacementData(mode: RecordValue, atoms: GeometryAtom[]): VibrationDisplacementDataRow[] {
  const atomByRow = new Map(atoms.map(atom => [atom.row, atom]));
  const source = Array.isArray(mode.displacements) ? mode.displacements.filter(record) : [];
  const rows = source.map((item, index) => {
    const row = vibrationDisplacementAtomRow(item);
    const atom = row === null ? undefined : atomByRow.get(row);
    const dx = first(item.dx, item.displacement_x, item.x);
    const dy = first(item.dy, item.displacement_y, item.y);
    const dz = first(item.dz, item.displacement_z, item.z);
    const magnitude = dx !== null && dy !== null && dz !== null ? Math.hypot(dx, dy, dz) : null;
    return {
      mode: number(mode.mode), source_row: index + 1, atom_row: row, atom_index: row === null ? null : row - 1,
      atom_label: atom ? `${atom.symbol}${atom.row}` : row === null ? "Unresolved atom" : `Atom ${row}`,
      symbol: atom?.symbol ?? null, dx, dy, dz, magnitude, share: null,
      geometry_mapping: atom ? "mapped by printed atom index" : row === null ? "atom index missing or invalid" : "geometry atom unavailable",
      source_record: item
    };
  });
  const complete = rows.every(row => row.magnitude !== null);
  const normSquared = rows.reduce((sum, row) => sum + (row.magnitude ?? 0) ** 2, 0);
  return rows.map(row => ({ ...row, share: complete && normSquared > 0 && row.magnitude !== null ? row.magnitude ** 2 / normSquared : null }));
}

export function resolveVibrationGeometrySource(tables: TableDataset[], selectedId: string) {
  // A geometry nested in this parser property has explicit ownership. The current legacy
  // parser normally supplies no such relationship; coordinate-table order is not evidence.
  const embedded = tables.filter(table => table.propertyKey === "vibrations");
  const chosen = tables.find(table => table.id === selectedId);
  const table = chosen ?? (embedded.length === 1 ? embedded[0] : tables.length === 1 ? tables[0] : null);
  const association = !table ? "unselected" : table.propertyKey === "vibrations" ? "embedded in frequency result" : chosen ? "user-selected; association unverified" : "only candidate; association unverified";
  return {
    table, association,
    confirmed: Boolean(table && table.propertyKey === "vibrations"),
    detail: !table
      ? tables.length ? "Select the geometry for these normal modes. The parser does not report an association." : "No coordinate table is available for these normal modes."
      : table.propertyKey === "vibrations"
        ? "Coordinates are embedded in the parsed frequency result."
        : "The parser does not link this coordinate table to the frequency result. Verify the geometry and atom order before interpreting the animation."
  };
}

export function vibrationAssignmentEvidence(mode: RecordValue, atoms: GeometryAtom[], geometryConfirmed: boolean) {
  const frequency = first(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency);
  const rows = buildVibrationDisplacementData(mode, atoms);
  const indices = rows.map(row => row.atom_row);
  const completeMapping = atoms.length > 0 && rows.length === atoms.length && new Set(indices).size === atoms.length
    && rows.every(row => row.magnitude !== null && row.atom_row !== null && atoms.some(atom => atom.row === row.atom_row));
  const signal = [first(mode.ir_intensity_km_mol, mode.intensity_km_mol, mode.ir_intensity, mode.intensity),
    first(mode.raman_activity, mode.raman_activity_A4_amu, mode.raman_intensity, mode.raman_intensity_A4_amu)];
  if (frequency === null) return { label: "frequency not reported", detail: "A spectral assignment requires a reported mode frequency.", tone: "muted" as const, completeMapping };
  if (frequency < 0 || mode.is_imaginary === true) return { label: "inspect imaginary displacement", detail: "An imaginary mode is a structural or reaction-coordinate diagnostic, not an absorption-band assignment.", tone: "warn" as const, completeMapping };
  if (frequency < 100 || mode.is_vibration === false) return { label: "inspect low-frequency mode", detail: "Check the reported classification and displacement before assigning this low-frequency or non-vibrational mode.", tone: "warn" as const, completeMapping };
  if (!rows.length) return { label: "displacements not reported", detail: "Frequency and intensity alone do not identify an atomic displacement pattern.", tone: "muted" as const, completeMapping };
  if (!completeMapping) return { label: "incomplete displacement mapping", detail: "Every atom requires one complete displacement vector in the selected geometry's atom order.", tone: "warn" as const, completeMapping };
  if (!geometryConfirmed) return { label: "verify geometry association", detail: "Displacement indices fit this geometry, but the parser does not establish that it belongs to this frequency result.", tone: "warn" as const, completeMapping };
  if (signal.every(value => value === null)) return { label: "intensity/activity not reported", detail: "The displacement pattern is available; IR/Raman activity is not reported for a spectral assignment.", tone: "muted" as const, completeMapping };
  if (!signal.some(value => value !== null && value > 0)) return { label: "no positive reported IR/Raman signal", detail: "The mode can be inspected, but no positive intensity or activity is reported in the available channels.", tone: "muted" as const, completeMapping };
  return { label: "evidence available for interpretation", detail: "Reported frequency, activity and mapped displacements are available. A chemical assignment still requires interpretation.", tone: "good" as const, completeMapping };
}

/** Flatten every supplied term, including nested assumptions/components and repeated temperature records. */
export function flattenVibrationThermochemistry(thermo: RecordValue): RecordValue[] {
  const rows: RecordValue[] = [];
  const visit = (value: unknown, path: string, inheritedUnit = "") => {
    if (record(value)) {
      if ("value" in value && !record(value.value) && !Array.isArray(value.value)) {
        const unit = typeof value.unit === "string" ? value.unit : inheritedUnit;
        rows.push({ key: path, value: value.value, unit });
        for (const [key, child] of Object.entries(value)) if (key !== "value" && key !== "unit") visit(child, `${path}.${key}`);
      } else for (const [key, child] of Object.entries(value)) visit(child, path ? `${path}.${key}` : key, inheritedUnit);
    } else if (Array.isArray(value)) {
      value.forEach((child, index) => visit(child, `${path}[${index}]`, inheritedUnit));
      if (!value.length) rows.push({ key: path, value: [], unit: inheritedUnit });
    } else rows.push({ key: path, value: value ?? null, unit: inheritedUnit });
  };
  visit(thermo, "");
  return rows;
}
