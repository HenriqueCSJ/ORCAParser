# Workbench source plugins

Add versioned `*.plugin.ts` or `*.plugin.tsx` bundles here, including in nested
folders. The host automatically discovers them at build time. Use
the source file `../pluginSdk.ts` and the
[interface standard](../../../../../docs/WORKBENCH_INTERFACE_STANDARD.md).

Every module must reuse existing parser values, shared instruments and shared UI.
Do not add a method-specific spectrum plotter or independent application theme.
