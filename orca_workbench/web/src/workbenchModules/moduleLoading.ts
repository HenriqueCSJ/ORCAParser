import type { WorkbenchModuleContext, WorkbenchModulePlugin } from "./types";

export function moduleDataState(plugin: WorkbenchModulePlugin, context: WorkbenchModuleContext) {
  const catalog = context.properties?.catalog;
  if (!catalog) return {keys: [] as string[], ready: true, available: true};
  const declaration = plugin.dataScope?.({catalog, job: context.job, visibleKeys: context.visibleKeys})
    ?? {keys: catalog.property_keys, available: true};
  const keys = [...new Set(declaration.keys)];
  if (keys.some(key => !catalog.property_keys.includes(key))) throw new Error(`${plugin.id}: data scope contains an unavailable property.`);
  return {keys, available: declaration.available,
    ready: keys.every(key => Object.prototype.hasOwnProperty.call(context.properties!.properties, key))};
}
