import type { PropertiesResponse, PropertyTableDescriptor } from "../api";
import { isWorkbenchSnapshot, markWorkbenchSnapshot, memoizeSnapshot } from "./snapshotMemo";

export const owns = (value: object, key: string) => Object.prototype.hasOwnProperty.call(value, key);
export const objectValue = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
export function propertyFieldSlots(snapshot: PropertiesResponse, key: string) {
  return snapshot.field_scopes && owns(snapshot.field_scopes, key) ? snapshot.field_scopes[key] : undefined;
}

export function hasPropertyFields(snapshot: PropertiesResponse, key: string, fields: readonly string[]) {
  const root = owns(snapshot.properties, key) ? snapshot.properties[key] : undefined;
  return fields.every(field => objectValue(root) && owns(root, field) || owns(propertyFieldSlots(snapshot, key) ?? {}, field));
}

// Slots are immutable object keys even when their values are null or scalar.
// Full-section callers retain their original complete object. Field consumers
// reuse the same input view when an unrelated member arrives later.
const fieldView = memoizeSnapshot((names: string[], ...slots: Array<{value: unknown}>) =>
  markWorkbenchSnapshot(Object.fromEntries(names.map((name, index) => [name, slots[index].value]))));
export function objectFieldView(snapshot: PropertiesResponse, key: string, names: string[]) {
  const root = owns(snapshot.properties, key) ? snapshot.properties[key] : undefined, slots = propertyFieldSlots(snapshot, key);
  if (slots && names.every(name => owns(slots, name))) return isWorkbenchSnapshot(snapshot)
    ? fieldView(names, ...names.map(name => slots[name])) : Object.fromEntries(names.map(name => [name, slots[name].value]));
  return objectValue(root) ? root : null;
}

const analysisFields = memoizeSnapshot((names: string[]) => names.filter(name => name !== "spectra"));
/** CASSCF state/active-space analysis consumes all reported fields except the
 * independent spectral bundle. The complete raw section remains a separate API.
 */
export function casscfAnalysisFields(snapshot: Pick<PropertiesResponse, "catalog">) {
  const section = snapshot.catalog?.sections.find(section => section.key === "casscf" && section.kind === "object");
  return section ? isWorkbenchSnapshot(snapshot.catalog) ? analysisFields(section.fields)
    : section.fields.filter(name => name !== "spectra") : undefined;
}
export function getCasscfAnalysisObject(snapshot: PropertiesResponse | null) {
  if (!snapshot) return null;
  const fields = casscfAnalysisFields(snapshot);
  return fields ? objectFieldView(snapshot, "casscf", fields)
    : objectValue(snapshot.properties.casscf) ? snapshot.properties.casscf : null;
}

export function resolvePropertyTable(snapshot: PropertiesResponse, descriptor: PropertyTableDescriptor): unknown[] | undefined {
  let value: unknown;
  let segments = descriptor.segments;
  if (owns(snapshot.properties, descriptor.propertyKey)) value = snapshot.properties[descriptor.propertyKey];
  else {
    const slots = propertyFieldSlots(snapshot, descriptor.propertyKey);
    if (!segments.length || !slots || !owns(slots, segments[0])) return undefined;
    value = slots[segments[0]].value; segments = segments.slice(1);
  }
  for (const name of segments) {
    if (value === null || typeof value !== "object" || !owns(value, name)) return undefined;
    value = (value as Record<string, unknown>)[name];
  }
  if (!Array.isArray(value)) throw new Error("The complete field does not match its table catalog.");
  if (isWorkbenchSnapshot(snapshot)) markWorkbenchSnapshot(value);
  return value;
}
