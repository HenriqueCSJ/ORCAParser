import { useEffect, useMemo, useState } from "react";

import type { PropertiesResponse, WorkbenchJob } from "../api";
import { GeometryPublicationRenderer } from "../GeometryPublicationRenderer";
import type { TableDataset } from "../workbenchModules/types";
import type { MoleculeProjection } from "../workbenchDomain";
import { buildBondOrderSources } from "./BondingWorkspace";
import { buildChargeSpinSchemes } from "./ChargeSpinWorkspace";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, TablePreview } from "./ModulePanels";
import { extractGeometryAtoms, isGeometryTable } from "./geometryTables";
import { compactTableTitle, clamp, parseFiniteNumberInput } from "./workbenchShared";
import { buildGeometryBonds } from "./MoleculeGeometryBonds";
import { getDipoleObject } from "../workbenchModules/moduleSelectors";
import { GeometryBondPanel, GeometrySummaryCards, MoleculeViewer } from "./MoleculeViewer";
export function GeometryWorkspace({
  job,
  tables,
  properties,
  visibleKeys
}: {
  job: WorkbenchJob;
  tables: TableDataset[];
  properties: PropertiesResponse | null;
  visibleKeys: string[];
}) {
  const geometryTables = tables.filter(isGeometryTable);
  const [activeId, setActiveId] = useState("");
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showAtomLabels, setShowAtomLabels] = useState(false);
  const [bondOrderSourceKey, setBondOrderSourceKey] = useState("");
  const [bondOrderCutoffText, setBondOrderCutoffText] = useState("0.05");
  const activeTable = geometryTables.find((table) => table.id === activeId) ?? geometryTables[0] ?? null;
  const geometryAtoms = useMemo(() => activeTable ? extractGeometryAtoms(activeTable) : [], [activeTable]);
  const bondOrderSources = useMemo(() => buildBondOrderSources(properties, geometryAtoms), [geometryAtoms, properties]);
  const activeBondOrderSource = bondOrderSources.find((source) => source.key === bondOrderSourceKey) ?? bondOrderSources[0] ?? null;
  const bondOrderCutoff = clamp(parseFiniteNumberInput(bondOrderCutoffText, 0.05), 0, 5);
  const geometryBonds = useMemo(
    () => buildGeometryBonds(geometryAtoms, properties, activeBondOrderSource, bondOrderCutoff),
    [activeBondOrderSource, bondOrderCutoff, geometryAtoms, properties]
  );
  const dipole = getDipoleObject(properties);
  const propertySchemes = useMemo(
    () => buildChargeSpinSchemes(properties, tables, geometryAtoms),
    [geometryAtoms, properties, tables]
  );

  useEffect(() => {
    if (geometryTables.length && !geometryTables.some((table) => table.id === activeId)) {
      setActiveId(geometryTables[0].id);
    }
  }, [activeId, geometryTables]);

  useEffect(() => {
    if (bondOrderSources.length && !bondOrderSources.some((source) => source.key === bondOrderSourceKey)) {
      setBondOrderSourceKey(bondOrderSources[0].key);
    }
    if (!bondOrderSources.length && bondOrderSourceKey) {
      setBondOrderSourceKey("");
    }
  }, [bondOrderSourceKey, bondOrderSources]);

  if (!activeTable) {
    return (
      <DomainEmpty
        title="No coordinate table was detected"
        body="Geometry data is being kept as structured data because no honest coordinate projection can be built from the selected properties."
        fallback={properties ? <DomainWorkspace view="geometry" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  return (
    <div className="domain-visual-workspace geometry-workspace">
      <MoleculeViewer
        job={job}
        atoms={geometryAtoms}
        bonds={geometryBonds}
        projection={projection}
        showLabels={showAtomLabels}
        propertySchemes={propertySchemes}
        bondOrderSources={bondOrderSources}
        activeBondOrderSource={activeBondOrderSource}
        activeBondOrderSourceKey={activeBondOrderSource?.key ?? ""}
        bondOrderCutoff={bondOrderCutoff}
        bondOrderCutoffText={bondOrderCutoffText}
        dipole={dipole}
        properties={properties}
        onProjectionChange={setProjection}
        onShowLabelsChange={setShowAtomLabels}
        onBondOrderSourceKeyChange={setBondOrderSourceKey}
        onBondOrderCutoffTextChange={setBondOrderCutoffText}
      />
      <div className="geometry-ledger-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Geometry coordinates</p>
            <h3>{activeTable.title}</h3>
          </div>
          <select value={activeTable.id} title={activeTable.title} onChange={(event) => setActiveId(event.target.value)}>
            {geometryTables.map((table) => <option key={table.id} value={table.id}>{compactTableTitle(table.title)}</option>)}
          </select>
        </div>
        <GeometrySummaryCards atoms={geometryAtoms} bonds={geometryBonds} table={activeTable} />
      </div>
      <GeometryPublicationRenderer job={job} />
      <GeometryBondPanel atoms={geometryAtoms} bonds={geometryBonds} />
      <TablePreview table={activeTable} maxRows={10} />
    </div>
  );
}

export { MoleculeViewer } from "./MoleculeViewer";
