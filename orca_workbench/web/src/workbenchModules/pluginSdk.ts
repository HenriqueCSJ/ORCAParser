/** Public entry point for Workbench plugins; reuse the host's UI and instruments. */
export type * from "./types";
export { WORKBENCH_INTERFACE_CONTRACT } from "./types";
export type { WorkbenchPluginBundle } from "./pluginDiscovery";
export { adoptPropertySnapshot, markWorkbenchSnapshot, isWorkbenchSnapshot, memoizeSnapshot } from "./snapshotMemo";
export { evaluateWorkbenchModule } from "./moduleCapabilities";
export { moduleDataState } from "./moduleLoading";
export { objectFieldView, hasPropertyFields, resolvePropertyTable } from "./propertyFields";
export type { PropertyCatalog, PropertyTableDescriptor, PropertyTableBlock } from "../api";
export type { TableQuery, PropertyTableQueryPage } from "../api";
export type { TablePageSource, CompleteTableData } from "./tableQuerySource";
export { WorkbenchPanel, WorkbenchToolbar, WorkbenchField, WorkbenchNotice } from "../modules/WorkbenchUi";
export { DomainEmpty, TablePreview, ModuleAuditDrawer, SummaryField, Metric } from "../modules/ModulePanels";
export { SpectraMasterWorkbench } from "../modules/SpectraMasterWorkbench";
export { buildWorkbenchSpectralDatasets, countWorkbenchSpectralDatasets } from "./spectralDatasets";
export type { SpectralDataset, SpectralDatasetStick, SpectralAxisUnit } from "./spectralDatasets";
