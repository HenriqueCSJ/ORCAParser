import type { WorkbenchModulePlugin } from "./types";
import { WORKBENCH_INTERFACE_CONTRACT } from "./types";

export type WorkbenchPluginBundle = {
  id: string;
  interfaceContract: typeof WORKBENCH_INTERFACE_CONTRACT;
  modules: readonly WorkbenchModulePlugin[];
};

/** Pure discovery; Vite supplies the module files, the existing registry stays authoritative. */
export function discoverWorkbenchPlugins(
  modules: Record<string, unknown>,
  builtins: readonly WorkbenchModulePlugin[]
): WorkbenchModulePlugin[] {
  const result: WorkbenchModulePlugin[] = [];
  const ids = new Set(builtins.map(plugin => plugin.id));
  const bundles = new Set<string>();
  for (const [source, value] of Object.entries(modules).sort(([a], [b]) => a.localeCompare(b))) {
    const exported = value as { WORKBENCH_PLUGIN?: WorkbenchPluginBundle };
    const bundle = exported?.WORKBENCH_PLUGIN;
    if (!bundle || typeof bundle.id !== "string" || !bundle.id.trim() || !Array.isArray(bundle.modules)
        || bundle.interfaceContract !== WORKBENCH_INTERFACE_CONTRACT) {
      throw new Error(`${source}: export a WORKBENCH_PLUGIN bundle with id, modules and interfaceContract ${WORKBENCH_INTERFACE_CONTRACT}.`);
    }
    if (bundles.has(bundle.id)) throw new Error(`${source}: duplicate plugin bundle ${bundle.id}.`);
    bundles.add(bundle.id);
    for (const plugin of bundle.modules) {
      if (!plugin || typeof plugin.id !== "string" || !/^[a-z][a-z0-9_-]*$/.test(plugin.id)
          || typeof plugin.label !== "string" || !plugin.label.trim()
          || typeof plugin.hint !== "string" || typeof plugin.scientificContract !== "string"
          || !["blue", "violet", "cyan", "green", "amber", "rose", "neutral"].includes(plugin.tone)
          || !["summary", "scientific", "utility"].includes(plugin.category)
          || !isStringArray(plugin.presentationPriority) || !isStringArray(plugin.researchSources)
          || !plugin.presentation || !isStringArray(plugin.presentation.evidenceChecklist)
          || ![plugin.presentation.primaryQuestion, plugin.presentation.recommendedView,
            plugin.presentation.auditSignal, plugin.presentation.scientistCaution].every(value => typeof value === "string")
          || typeof plugin.count !== "function" || typeof plugin.render !== "function"
          || (plugin.cacheCapabilities !== undefined && typeof plugin.cacheCapabilities !== "boolean")
          || (plugin.dataScope !== undefined && typeof plugin.dataScope !== "function")
          || (plugin.isAvailable !== undefined && typeof plugin.isAvailable !== "function")) {
        throw new Error(`${source}: invalid Workbench module contract.`);
      }
      if (ids.has(plugin.id)) throw new Error(`${source}: duplicate module id ${plugin.id}.`);
      ids.add(plugin.id);
      result.push(plugin);
    }
  }
  return result;
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(item => typeof item === "string");
}

/** Keep the built-in Workbench usable if extension metadata is incompatible. */
export function loadWorkbenchExtensions(modules: Record<string, unknown>, builtins: readonly WorkbenchModulePlugin[]) {
  try {
    return { plugins: discoverWorkbenchPlugins(modules, builtins), error: null };
  } catch (error) {
    return { plugins: [] as WorkbenchModulePlugin[], error: error instanceof Error ? error.message : String(error) };
  }
}
