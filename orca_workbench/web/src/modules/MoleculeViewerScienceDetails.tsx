import {
  MoleculeRenderBudgetPanel,
  MoleculeRepresentationProtocolPanel,
  MoleculeSceneQualityPanel,
  MoleculeSurfaceReadinessPanel,
  MoleculeViewProtocolPanel,
  MoleculeViewerCapabilityPanel,
  MoleculeViewerDiagnostics,
  MoleculeViewerGatePanel,
  MoleculeViewerHandoffPanel
} from "./MoleculeViewerPanels";
import { buildMoleculeXyz } from "./MoleculeViewerProtocolExports";

type MoleculeViewerScienceDetailsProps = Record<string, any>;

export function MoleculeViewerScienceDetails({
  activePropertyScheme,
  displayedAtomLabelCount,
  hasDipoleVector,
  job,
  measurementRows,
  moleculeCapabilityManifest,
  moleculeCapabilityRows,
  moleculeDiagnostics,
  moleculeGate,
  moleculeRenderBudgetManifest,
  moleculeRenderBudgetRows,
  moleculeSurfaceReadinessManifest,
  moleculeSurfaceReadinessRecipe,
  moleculeSurfaceReadinessRows,
  moleculeViewProtocolManifest,
  moleculeViewProtocolRows,
  moleculeViewerHandoffManifest,
  moleculeViewerHandoffRows,
  projection,
  representationMode,
  showBondOrders,
  showLabels,
  visibleAtoms,
  visibleBonds,
  visibleDipoleVector,
  visibleInteractions
}: MoleculeViewerScienceDetailsProps) {
  return (
    <details className="molecule-science-details">
      <summary className="molecule-science-summary">
        <span>
          <strong>Viewer science and export protocols</strong>
          <small>Interpretation gate, figure reproducibility, renderer budget, capability matrix, handoff, surface boundary, and diagnostics.</small>
        </span>
        <em>{moleculeGate.verdict}</em>
      </summary>
      <div className="molecule-science-stack">
        <MoleculeViewerGatePanel gate={moleculeGate} />
        <MoleculeRepresentationProtocolPanel
          representation={representationMode}
          atomCount={visibleAtoms.length}
          bondCount={visibleBonds.length}
          contactCount={visibleInteractions.length}
          activePropertyScheme={activePropertyScheme}
          showLabels={showLabels}
          showBondOrders={showBondOrders}
        />
        <MoleculeViewProtocolPanel rows={moleculeViewProtocolRows} manifest={moleculeViewProtocolManifest} />
        <MoleculeSceneQualityPanel
          projection={projection}
          representation={representationMode}
          visibleAtomCount={visibleAtoms.length}
          visibleBondCount={visibleBonds.length}
          contactCount={visibleInteractions.length}
          activePropertyScheme={activePropertyScheme}
          showLabels={showLabels}
          displayedAtomLabelCount={displayedAtomLabelCount}
          measurementRows={measurementRows.length}
          hasDipoleVector={hasDipoleVector}
          showDipoleVector={visibleDipoleVector}
        />
        <MoleculeRenderBudgetPanel rows={moleculeRenderBudgetRows} manifest={moleculeRenderBudgetManifest} />
        <MoleculeViewerCapabilityPanel rows={moleculeCapabilityRows} manifest={moleculeCapabilityManifest} />
        <MoleculeViewerHandoffPanel
          rows={moleculeViewerHandoffRows}
          manifest={moleculeViewerHandoffManifest}
          xyz={buildMoleculeXyz(visibleAtoms, job?.name ?? "ORCA Workbench molecule")}
        />
        <MoleculeSurfaceReadinessPanel
          rows={moleculeSurfaceReadinessRows}
          manifest={moleculeSurfaceReadinessManifest}
          recipe={moleculeSurfaceReadinessRecipe}
        />
        <MoleculeViewerDiagnostics diagnostics={moleculeDiagnostics} />
      </div>
    </details>
  );
}
