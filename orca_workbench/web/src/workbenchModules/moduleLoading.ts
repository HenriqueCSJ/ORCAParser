import type { WorkbenchModuleContext, WorkbenchModulePlugin } from "./types";
import { hasPropertyFields } from "./propertyFields";

export function moduleDataState(plugin: WorkbenchModulePlugin, context: WorkbenchModuleContext) {
  const catalog = context.properties?.catalog;
  if (!catalog) return {keys: [] as string[], ready: true, available: true};
  const declaration = plugin.dataScope?.({catalog, job: context.job, visibleKeys: context.visibleKeys})
    ?? {keys: catalog.property_keys, available: true};
  const keys = [...new Set(declaration.keys)];
  if (keys.some(key => !catalog.property_keys.includes(key))) throw new Error(`${plugin.id}: data scope contains an unavailable property.`);
  const fields: Record<string, string[]> = {};
  for (const [key, names] of Object.entries(declaration.fields ?? {})) {
    const section = catalog.sections.find(section => section.key === key && section.kind === "object");
    if (!section || names.some(name => !section.fields.includes(name))) throw new Error(`${plugin.id}: data scope contains an unavailable field.`);
    if (keys.includes(key)) continue;
    if (catalog.property_fields?.schema === "orca-workbench/property-fields.v1") {
      Object.defineProperty(fields, key, {value: section.fields.filter(name => names.includes(name)), enumerable: true});
    } else keys.push(key);
  }
  return {keys, available: declaration.available,
    ...(Object.keys(fields).length ? {fields} : {}),
    ready: keys.every(key => Object.prototype.hasOwnProperty.call(context.properties!.properties, key))
      && Object.entries(fields).every(([key, names]) => hasPropertyFields(context.properties!, key, names))};
}
