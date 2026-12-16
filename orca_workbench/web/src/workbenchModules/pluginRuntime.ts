import { moduleManifest } from "./pluginManifest";
import type { BuiltinWorkbenchModuleId, WorkbenchModulePlugin, WorkbenchModuleRuntimeDefinition } from "./types";
import { builtinDataScope } from "./builtinDataScopes";

// Runtime definitions supply only behavior. Static scientific contracts,
// research anchors, tone, and presentation intent come from the manifest.
export function defineWorkbenchModule(id: BuiltinWorkbenchModuleId, runtime: WorkbenchModuleRuntimeDefinition): WorkbenchModulePlugin {
  return {
    ...moduleManifest(id),
    cacheCapabilities: true,
    dataScope: builtinDataScope(id),
    ...runtime
  };
}
