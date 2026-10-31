import type { WorkbenchModuleContext, WorkbenchModulePlugin } from "./types";
import { isWorkbenchSnapshot, memoizeSnapshot } from "./snapshotMemo";

export type WorkbenchModuleCapability = Readonly<{ count: number; available: boolean }>;

function compute(plugin: WorkbenchModulePlugin, context: WorkbenchModuleContext): WorkbenchModuleCapability {
  const count = plugin.count(context);
  return Object.freeze({ count, available: plugin.isAvailable ? plugin.isAvailable(context, count) : count > 0 });
}

const sharedCapability = memoizeSnapshot((plugin: WorkbenchModulePlugin, job: WorkbenchModuleContext["job"],
  properties: WorkbenchModuleContext["properties"], visibleKeys: string[], tables: WorkbenchModuleContext["tables"]) =>
  compute(plugin, { job, properties, visibleKeys, tables }));

/** Extensions explicitly opt into pure, snapshot-based capability evaluation. */
export function evaluateWorkbenchModule(plugin: WorkbenchModulePlugin, context: WorkbenchModuleContext) {
  return plugin.cacheCapabilities === true && isWorkbenchSnapshot(context.properties)
    && (context.job === null || isWorkbenchSnapshot(context.job))
    && isWorkbenchSnapshot(context.visibleKeys) && isWorkbenchSnapshot(context.tables)
    ? sharedCapability(plugin, context.job, context.properties, context.visibleKeys, context.tables)
    : compute(plugin, context);
}
