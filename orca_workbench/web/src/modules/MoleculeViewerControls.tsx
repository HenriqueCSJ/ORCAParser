import type {
  BondOrderSource,
  ChargeSpinScheme,
  MoleculeBondDrawingMode,
  MoleculeMeasurementMode,
  MoleculeProjection,
  MoleculeRadiusModel,
  MoleculeRepresentationMode
} from "../workbenchDomain";
import { downloadCsv, downloadJson } from "./workbenchShared";
import {
  MOLECULE_ELEMENT_COLOR_SCHEME_INFO,
  MOLECULE_ELEMENT_COLOR_SCHEME_ORDER
} from "./moleculeElementPalettes";
import type { MoleculeElementColorScheme } from "./moleculeElementPalettes";
import { exportMoleculeMeasurements } from "./moleculeMeasurement";
import { MoleculeBondClassGlyph } from "./moleculeRenderPrimitives";
import {
  MOLECULE_BACKGROUND_LABELS,
  MOLECULE_BACKGROUND_ORDER,
  MOLECULE_BOND_CLASS_DESCRIPTIONS,
  MOLECULE_BOND_CLASS_LABELS,
  MOLECULE_BOND_CLASS_SHORT_LABELS,
  MOLECULE_BOND_DRAWING_DESCRIPTIONS,
  MOLECULE_DEPTH_CUE_OPTIONS,
  MOLECULE_PROPERTY_PALETTES,
  MOLECULE_PROPERTY_PALETTE_ORDER,
  MOLECULE_RADIUS_MODEL_DESCRIPTIONS,
  MOLECULE_ROTATION_PRESETS,
  moleculeBondClassKeys
} from "./moleculeViewerModel";
import type {
  MoleculeBackgroundMode,
  MoleculeDepthCueMode,
  MoleculePngBackground,
  MoleculePropertyLabelMode,
  MoleculePropertyPaletteKey
} from "./moleculeViewerModel";
import { moleculeRepresentationLabel } from "./MoleculeViewerScience";
import { downloadSvgElement, downloadSvgElementAsPng } from "./workbenchSvgExport";
import { downloadStandaloneSvgViewer } from "./MoleculeStandaloneExport";

export { GeometryBondPanel, GeometrySummaryCards } from "./MoleculeViewerPanels";

type MoleculeViewerControlsProps = Record<string, any>;

export function MoleculeViewerControls(props: MoleculeViewerControlsProps) {
  const {
    svgId = "moleculeStructurePlot",
    hasVolumeScene = false,
    fullscreenAction,
    volumeExportBlocked,
    activeBondOrderSource,
    activeBondOrderSourceKey,
    activePropertyScheme,
    activePropertySchemeId,
    activateMoleculeRotationMode,
    applyRotationPreset,
    aromaticRingOverlays,
    bondClassCounts,
    bondDrawingMode,
    bondThicknessScale,
    bondOrderCutoffText,
    bondOrderSources,
    clampedSceneZoom,
    commandDockRef,
    depthCueMode,
    dipoleVectorScale,
    elementColorScheme,
    enabledBondClassCount,
    fitMoleculeView,
    liveFit,
    setLiveFit,
    handleMoleculeToolMenuToggle,
    hasDrawableDipoleVector,
    hideCarbonHydrogens,
    hideHydrogens,
    isFocusMode,
    isFreeProjection,
    measurementEnabled,
    measurementMode,
    measurementRecords,
    measurementRows,
    moleculeBackgroundMode,
    moleculeDragMode,
    moleculeInspectorContent,
    getMoleculeViewProtocolManifest,
    onBondOrderCutoffTextChange,
    onBondOrderSourceKeyChange,
    onProjectionChange,
    onShowLabelsChange,
    labelColorMode,
    labelCustomColor,
    labelDensity,
    labelPropertyColors,
    labelPropertySchemeId,
    labelPropertySchemeIds,
    labelSize,
    measurementColor,
    pngExportBackground,
    pngExportScale,
    projection,
    propertyPalette,
    propertyLabelMode,
    propertyPaletteKey,
    propertySchemes,
    radiusModel,
    readout,
    representationMode,
    resetMoleculeView,
    rollMolecule,
    setActivePropertySchemeId,
    setBondDrawingMode,
    setBondThicknessScale,
    setDepthCueMode,
    setDipoleVectorScale,
    setElementColorScheme,
    setHideCarbonHydrogens,
    setHideHydrogens,
    setIsFocusMode,
    setLabelColorMode,
    setLabelCustomColor,
    setLabelDensity,
    setLabelPropertyColor,
    setLabelPropertySchemeId,
    setLabelSize,
    setMeasurementColor,
    setMeasurementEnabled,
    setMeasurementRecords,
    setMeasurementMode,
    setMeasurementRows,
    setMoleculeBackgroundMode,
    setMoleculeDragMode,
    setPngExportBackground,
    setPngExportScale,
    setPropertyLabelMode,
    setPropertyPaletteKey,
    setRadiusModel,
    setRepresentationMode,
    setSceneZoom,
    setShowAromaticRingCircles,
    setShowAxes,
    setShowBondOrderLabels,
    setShowBondOrders,
    setShowDipoleVector,
    setShowIntermolecularInteractions,
    setShowMeasurementLabels,
    setShowPropertyScale,
    showAromaticRingCircles,
    showAxes,
    showBondOrderLabels,
    showBondOrders,
    showIntermolecularInteractions,
    showLabels,
    showMeasurementLabels,
    showPropertyScale,
    toggleBondClass,
    toggleLabelPropertyScheme,
    visibleBondClasses,
    visibleDipoleVector,
    bondOrderLabelColor,
    parserBondOrderCount,
    setBondOrderLabelColor
  } = props;
  const propertyLabelsVisible = propertyLabelMode !== "none";

  return (
    <div className="molecule-command-dock" aria-label="Molecule viewer command dock" ref={commandDockRef}>
      <div className="molecule-command-actions">
        <div className="molecule-controls" role="group" aria-label="Molecule viewer menus">
          <details className="molecule-tool-menu molecule-tool-menu-view" data-menu-title="View" onToggle={handleMoleculeToolMenuToggle}>
            <summary>View</summary>
            <div className="molecule-tool-menu-panel">
              <fieldset className="molecule-menu-section">
                <legend>Orientation</legend>
                <label>
                  Projection
                  <select aria-label="Projection" value={projection} onChange={(event) => onProjectionChange(event.target.value as MoleculeProjection)}>
                    <option value="iso">isometric</option>
                    <option value="xy">xy</option>
                    <option value="xz">xz</option>
                    <option value="yz">yz</option>
                    <option value="free">free rotation</option>
                  </select>
                </label>
                {isFreeProjection && (
                  <div className="molecule-view-preset-group" role="group" aria-label="Molecule view presets">
                    {MOLECULE_ROTATION_PRESETS.map((preset) => (
                      <button
                        type="button"
                        className="secondary-action"
                        key={preset.key}
                        title={preset.title}
                        aria-label={`View ${preset.label}`}
                        onClick={() => applyRotationPreset(preset)}
                      >
                        {preset.label}
                      </button>
                    ))}
                    <button type="button" className="secondary-action" aria-label="Roll view left" title="Roll molecular frame left by 15°" onClick={() => rollMolecule(-Math.PI / 12)}>
                      Roll -
                    </button>
                    <button type="button" className="secondary-action" aria-label="Roll view right" title="Roll molecular frame right by 15°" onClick={() => rollMolecule(Math.PI / 12)}>
                      Roll +
                    </button>
                  </div>
                )}
                <label className="inline-toggle" title="Show the molecular orientation triad">
                  <input type="checkbox" aria-label="Axes" checked={showAxes} onChange={(event) => setShowAxes(event.target.checked)} />
                  Orientation axes
                </label>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Framing</legend>
                <label className="molecule-zoom-control">
                  Zoom
                  <input
                    type="range"
                    min="0.65"
                    max="1.8"
                    step="0.05"
                    aria-label="Molecule zoom"
                    value={clampedSceneZoom}
                    onChange={(event) => setSceneZoom(Number(event.target.value))}
                  />
                    <span>{Math.round(clampedSceneZoom * 100)}%</span>
                  </label>
                <div className="molecule-menu-actions">
                  <button type="button" className="secondary-action" onClick={resetMoleculeView}>Reset view</button>
                  <button type="button" className="secondary-action" aria-pressed={isFocusMode} onClick={() => setIsFocusMode((current: boolean) => !current)}>
                    {isFocusMode ? "Dock viewer" : "Focus viewer"}
                  </button>
                </div>
              </fieldset>
            </div>
          </details>
          <details className="molecule-tool-menu molecule-tool-menu-appearance molecule-tool-menu-style" data-menu-title="Appearance" onToggle={handleMoleculeToolMenuToggle}>
            <summary>Appearance</summary>
            <div className="molecule-tool-menu-panel">
              <fieldset className="molecule-menu-section">
                <legend>Molecular representation</legend>
                <label title="Primary molecular representation">
                  Representation
                  <select
                    aria-label="Quick molecule representation"
                    value={representationMode}
                    onChange={(event) => setRepresentationMode(event.target.value as MoleculeRepresentationMode)}
                  >
                    <option value="ball-stick">Ball and stick</option>
                    <option value="licorice">Licorice</option>
                    <option value="spacefill">Space filling</option>
                    <option value="schematic">2D schematic</option>
                  </select>
                </label>
                <label title={MOLECULE_RADIUS_MODEL_DESCRIPTIONS[radiusModel as MoleculeRadiusModel]}>
                  Atomic radii
                  <select
                    aria-label="Quick atomic radius model"
                    value={radiusModel}
                    onChange={(event) => setRadiusModel(event.target.value as MoleculeRadiusModel)}
                  >
                    <option value="auto">Automatic</option>
                    <option value="covalent">Covalent</option>
                    <option value="vdw">van der Waals</option>
                  </select>
                </label>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Colors and depth</legend>
                <label>
                  Element colors
                  <select aria-label="Element color scheme" value={elementColorScheme} onChange={(event) => setElementColorScheme(event.target.value as MoleculeElementColorScheme)}>
                    {MOLECULE_ELEMENT_COLOR_SCHEME_ORDER.map((schemeKey) => (
                      <option key={schemeKey} value={schemeKey}>{MOLECULE_ELEMENT_COLOR_SCHEME_INFO[schemeKey].label}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Background
                  <select aria-label="Molecule background" value={moleculeBackgroundMode} onChange={(event) => setMoleculeBackgroundMode(event.target.value as MoleculeBackgroundMode)}>
                    {MOLECULE_BACKGROUND_ORDER.map((mode) => (
                      <option key={mode} value={mode}>{MOLECULE_BACKGROUND_LABELS[mode]}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Depth cue
                  <select aria-label="Molecule depth cue" value={depthCueMode} onChange={(event) => setDepthCueMode(event.target.value as MoleculeDepthCueMode)}>
                    {Object.entries(MOLECULE_DEPTH_CUE_OPTIONS).map(([value, option]) => (
                      <option key={value} value={value}>{option.label}</option>
                    ))}
                  </select>
                </label>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Hydrogens</legend>
                <label className="inline-toggle" title="Hide all hydrogen atoms in the molecule display">
                  <input type="checkbox" aria-label="Hide H" checked={hideHydrogens} onChange={(event) => setHideHydrogens(event.target.checked)} />
                  Hide all hydrogens
                </label>
                <label className="inline-toggle" title="Hide hydrogens attached to carbon using the current displayed connectivity">
                  <input type="checkbox" aria-label="Hide C-H" checked={hideCarbonHydrogens} onChange={(event) => setHideCarbonHydrogens(event.target.checked)} />
                  Hide carbon-bound hydrogens
                </label>
              </fieldset>
            </div>
          </details>
          <details className="molecule-tool-menu molecule-tool-menu-properties" data-menu-title="Properties" onToggle={handleMoleculeToolMenuToggle}>
            <summary>Properties</summary>
            <div className="molecule-tool-menu-panel">
              <fieldset className="molecule-menu-section">
                <legend>Atom coloring</legend>
                <label>
                  Atom property
                  <select aria-label="Atom property" value={activePropertySchemeId} onChange={(event) => setActivePropertySchemeId(event.target.value)}>
                    <option value="element">element colors</option>
                    {propertySchemes.map((scheme: ChargeSpinScheme) => (
                      <option key={scheme.id} value={scheme.id}>
                        {scheme.label} {scheme.kind}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Property palette
                  <select
                    aria-label="Property color palette"
                    value={propertyPaletteKey}
                    disabled={!activePropertyScheme}
                    title={propertyPalette.provenance}
                    onChange={(event) => setPropertyPaletteKey(event.target.value as MoleculePropertyPaletteKey)}
                  >
                    {MOLECULE_PROPERTY_PALETTE_ORDER.map((paletteKey) => (
                      <option key={paletteKey} value={paletteKey}>
                        {MOLECULE_PROPERTY_PALETTES[paletteKey].shortLabel}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="inline-toggle" title={activePropertyScheme ? "Show the atom-property gradient scale" : "Select an atom property to show a gradient scale"}>
                  <input type="checkbox" aria-label="Molecule property color scale" checked={showPropertyScale} disabled={!activePropertyScheme} onChange={(event) => setShowPropertyScale(event.target.checked)} />
                  Show color scale
                </label>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Dipole vector</legend>
                <label className="inline-toggle" title="Show the parsed total dipole vector on the molecular frame">
                  <input type="checkbox" checked={visibleDipoleVector} disabled={!hasDrawableDipoleVector} onChange={(event) => setShowDipoleVector(event.target.checked)} />
                  Dipole
                </label>
                <label className="molecule-zoom-control" title="Scale the displayed dipole arrow without changing the parsed vector components">
                  Arrow size
                  <input
                    type="range"
                    min="0.25"
                    max="1.6"
                    step="0.01"
                    aria-label="Dipole vector scale"
                    value={dipoleVectorScale}
                    disabled={!hasDrawableDipoleVector}
                    onChange={(event) => setDipoleVectorScale(Number(event.target.value))}
                  />
                  <span>{dipoleVectorScale.toFixed(2)}x</span>
                </label>
                {!hasDrawableDipoleVector && <p className="molecule-menu-hint">No complete dipole vector is available.</p>}
              </fieldset>
            </div>
          </details>
          <details className="molecule-tool-menu molecule-tool-menu-labels" data-menu-title="Labels" onToggle={handleMoleculeToolMenuToggle}>
            <summary>Labels</summary>
            <div className="molecule-tool-menu-panel">
              <fieldset className="molecule-menu-section">
                <legend>Visibility</legend>
                <div className="molecule-menu-actions">
                  <button
                    type="button"
                    className={`secondary-action${showLabels ? " active" : ""}`}
                    aria-pressed={showLabels}
                    aria-label="Toggle molecule atom and property labels"
                    title={showLabels ? "Hide atom, property, and interaction labels" : "Show atom, property, and interaction labels"}
                    onClick={() => onShowLabelsChange(!showLabels)}
                  >
                    {showLabels ? "Hide atom/property labels" : "Show atom/property labels"}
                  </button>
                </div>
                <p className="molecule-menu-hint">Measurement and bond-order values have their own visibility controls.</p>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Property labels</legend>
                <div className="molecule-menu-actions">
                  <button
                    type="button"
                    className={`secondary-action${propertyLabelsVisible ? " active" : ""}`}
                    aria-pressed={propertyLabelsVisible}
                    disabled={!propertySchemes.length && !activePropertyScheme}
                    title={propertyLabelsVisible ? "Hide charge/spin property labels while keeping atom labels available" : "Show charge/spin property labels"}
                    onClick={() => setPropertyLabelMode((current: MoleculePropertyLabelMode) => current === "none" ? "active" : "none")}
                  >
                    {propertyLabelsVisible ? "Hide property labels" : "Show property labels"}
                  </button>
                </div>
                <label>
                  Label property
                  <select
                    aria-label="Molecule label property"
                    value={labelPropertySchemeId}
                    disabled={propertyLabelMode === "selected" || (!propertySchemes.length && !activePropertyScheme)}
                    onChange={(event) => setLabelPropertySchemeId(event.target.value)}
                  >
                    <option value="active">active atom color property</option>
                    {propertySchemes.map((scheme: ChargeSpinScheme) => (
                      <option key={scheme.id} value={scheme.id}>
                        {scheme.label} {scheme.kind}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Label scope
                  <select aria-label="Molecule property labels" value={propertyLabelMode} onChange={(event) => setPropertyLabelMode(event.target.value)}>
                    <option value="active">active property</option>
                    <option value="selected">selected stack</option>
                    <option value="selected-atom">selected atom only</option>
                    <option value="none">none</option>
                  </select>
                </label>
                {propertyLabelMode === "selected" && (
                  <div className="molecule-label-property-picker" role="group" aria-label="Molecule label properties">
                    {propertySchemes.length ? propertySchemes.map((scheme: ChargeSpinScheme, index: number) => {
                      const color = labelPropertyColors[scheme.id] ?? (scheme.kind === "spin"
                        ? ["#be123c", "#7c2d12", "#6d28d9", "#0f766e"][index % 4]
                        : ["#0e7490", "#7c3aed", "#be123c", "#166534"][index % 4]);
                      return (
                        <label className="molecule-label-property-row" key={scheme.id}>
                          <input
                            type="checkbox"
                            checked={labelPropertySchemeIds.includes(scheme.id)}
                            onChange={(event) => toggleLabelPropertyScheme(scheme.id, event.target.checked)}
                          />
                          <span>{scheme.label} {scheme.kind}</span>
                          <input
                            type="color"
                            aria-label={`${scheme.label} ${scheme.kind} label color`}
                            value={color}
                            onChange={(event) => setLabelPropertyColor(scheme.id, event.target.value)}
                          />
                        </label>
                      );
                    }) : (
                      <span className="molecule-label-property-empty">No charge/spin schemes</span>
                    )}
                  </div>
                )}
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Text and placement</legend>
                <label className="molecule-zoom-control" title="Control smart label density for atom/property labels and independent measurement/BO annotations">
                  Label density
                  <input
                    type="range"
                    min="0.2"
                    max="3"
                    step="0.05"
                    aria-label="Molecule label amount"
                    value={labelDensity}
                    onChange={(event) => setLabelDensity(Number(event.target.value))}
                  />
                  <span>{Number(labelDensity) === 1 ? "smart" : `${Number(labelDensity).toFixed(2)}x`}</span>
                </label>
                <div className="molecule-menu-actions">
                  <button
                    type="button"
                    className="secondary-action"
                    title="Reset label density to the collision-aware smart placement default"
                    onClick={() => setLabelDensity(1)}
                  >
                    Smart positioning
                  </button>
                </div>
                <label className="molecule-zoom-control" title="Scale atom, property, bond-order, interaction, and measurement annotation text">
                  Text size
                  <input
                    type="range"
                    min="0.75"
                    max="1.45"
                    step="0.05"
                    aria-label="Molecule label size"
                    value={labelSize}
                    onChange={(event) => setLabelSize(Number(event.target.value))}
                  />
                  <span>{Math.round(Number(labelSize) * 100)}%</span>
                </label>
                <label>
                  Text color
                  <select aria-label="Molecule label color mode" value={labelColorMode} onChange={(event) => setLabelColorMode(event.target.value)}>
                    <option value="auto">auto contrast</option>
                    <option value="dark">dark text</option>
                    <option value="light">light text</option>
                    <option value="custom">custom</option>
                  </select>
                </label>
                <label>
                  Custom color
                  <input
                    type="color"
                    aria-label="Molecule custom label color"
                    value={labelCustomColor}
                    disabled={labelColorMode !== "custom"}
                    onChange={(event) => setLabelCustomColor(event.target.value)}
                  />
                </label>
              </fieldset>
            </div>
          </details>
          <details className="molecule-tool-menu molecule-tool-menu-bonds molecule-tool-menu-wide" data-menu-title="Bonds" onToggle={handleMoleculeToolMenuToggle}>
            <summary>Bonds</summary>
            <div className="molecule-tool-menu-panel">
              <fieldset className="molecule-menu-section">
                <legend>Bond orders</legend>
                <label>
                  Bond-order source
                  <select
                    aria-label="Bond order source"
                    value={activeBondOrderSourceKey}
                    disabled={!bondOrderSources.length}
                    onChange={(event) => onBondOrderSourceKeyChange(event.target.value)}
                  >
                    {bondOrderSources.length ? bondOrderSources.map((source: BondOrderSource) => (
                      <option key={source.key} value={source.key}>
                        {source.shortLabel} ({source.rows.length})
                      </option>
                    )) : (
                      <option value="">inferred display</option>
                    )}
                  </select>
                </label>
                <label>
                  Bond-order cutoff
                  <input
                    type="number"
                    min="0"
                    max="5"
                    step="0.01"
                    aria-label="Bond order cutoff"
                    value={bondOrderCutoffText}
                    disabled={!activeBondOrderSource}
                    onChange={(event) => onBondOrderCutoffTextChange(event.target.value)}
                  />
                </label>
                <label className="inline-toggle" title="Use parser bond orders to weight covalent bonds and expose bond-order labels/readouts">
                  <input type="checkbox" checked={showBondOrders} onChange={(event) => setShowBondOrders(event.target.checked)} />
                  Bond orders
                </label>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Drawing</legend>
                <label>
                  Bond drawing
                  <select
                    aria-label="Bond drawing mode"
                    value={bondDrawingMode}
                    title={MOLECULE_BOND_DRAWING_DESCRIPTIONS[bondDrawingMode as MoleculeBondDrawingMode]}
                    disabled={!showBondOrders}
                    onChange={(event) => setBondDrawingMode(event.target.value as MoleculeBondDrawingMode)}
                  >
                    <option value="clean">Single-line sticks</option>
                    <option value="multiplicity">Bond geometry</option>
                  </select>
                </label>
                <label className="molecule-zoom-control" title="Adjust displayed bond stroke thickness without changing connectivity or bond-order values">
                  Thickness
                  <input
                    type="range"
                    min="0.55"
                    max="2.4"
                    step="0.05"
                    aria-label="Molecule bond thickness"
                    value={bondThicknessScale}
                    onChange={(event) => setBondThicknessScale(Number(event.target.value))}
                  />
                  <span>{Number(bondThicknessScale).toFixed(2)}x</span>
                </label>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Value labels</legend>
                <label className="inline-toggle" title="Show active bond-order values as independent bond annotations">
                  <input
                    type="checkbox"
                    aria-label="BO values"
                    checked={showBondOrderLabels}
                    disabled={!parserBondOrderCount || !showBondOrders}
                    onChange={(event) => setShowBondOrderLabels(event.target.checked)}
                  />
                  Show bond-order values
                </label>
                <label>
                  Value color
                  <input
                    type="color"
                    aria-label="Bond order value color"
                    value={bondOrderLabelColor}
                    disabled={!parserBondOrderCount || !showBondOrderLabels}
                    onChange={(event) => setBondOrderLabelColor(event.target.value)}
                  />
                </label>
                <span className="molecule-menu-hint">
                  Values: {activeBondOrderSource ? activeBondOrderSource.shortLabel : parserBondOrderCount ? "parsed bond orders" : "none parsed"}
                </span>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Visible layers</legend>
                <label className="inline-toggle" title={aromaticRingOverlays.length ? "Show aromatic ring circles" : "No aromatic ring circuits detected in the displayed connectivity"}>
                  <input type="checkbox" aria-label="Rings" checked={showAromaticRingCircles} disabled={!aromaticRingOverlays.length} onChange={(event) => setShowAromaticRingCircles(event.target.checked)} />
                  Aromatic ring circles
                </label>
                <label className="inline-toggle" title="Show distance-screened interfragment contacts as a dashed noncovalent layer">
                  <input type="checkbox" aria-label="Intermolecular" checked={showIntermolecularInteractions} onChange={(event) => setShowIntermolecularInteractions(event.target.checked)} />
                  Intermolecular contacts
                </label>
                <div className="molecule-bond-class-controls" role="group" aria-label="Bond classes">
                  <span className="molecule-bond-class-title">Bond layers {enabledBondClassCount}/{moleculeBondClassKeys().length}</span>
                  <div className="molecule-bond-class-options">
                    {moleculeBondClassKeys().map((key) => (
                      <label
                        className={`molecule-bond-class-chip ${visibleBondClasses[key] ? "active" : "muted"}`}
                        key={key}
                        title={`${MOLECULE_BOND_CLASS_LABELS[key]}: ${MOLECULE_BOND_CLASS_DESCRIPTIONS[key]}`}
                      >
                        <input type="checkbox" checked={visibleBondClasses[key]} onChange={(event) => toggleBondClass(key, event.target.checked)} />
                        <MoleculeBondClassGlyph bondClass={key} />
                        <span>{MOLECULE_BOND_CLASS_SHORT_LABELS[key]}</span>
                        <strong>{bondClassCounts[key] ?? 0}</strong>
                      </label>
                    ))}
                  </div>
                </div>
              </fieldset>
            </div>
          </details>
          <details className="molecule-tool-menu molecule-tool-menu-measure" data-menu-title="Measure" onToggle={handleMoleculeToolMenuToggle}>
            <summary>Measure</summary>
            <div className="molecule-tool-menu-panel">
              <fieldset className="molecule-menu-section">
                <legend>Atom picking</legend>
                <label className="inline-toggle" title="Enable atom-click measurement picks">
                  <input
                    type="checkbox"
                    checked={measurementEnabled}
                    onChange={(event) => setMeasurementEnabled(event.target.checked)}
                  />
                  Enable measure
                </label>
                <label>
                  Type
                  <select
                    aria-label="Measure"
                    value={measurementMode}
                    disabled={!measurementEnabled}
                    onChange={(event) => setMeasurementMode(event.target.value as MoleculeMeasurementMode)}
                  >
                    <option value="distance">distance</option>
                    <option value="angle">angle</option>
                    <option value="dihedral">dihedral</option>
                  </select>
                </label>
                <div className="molecule-menu-actions">
                  <button type="button" className="secondary-action" disabled={!measurementRows.length} onClick={() => setMeasurementRows([])}>Clear picks</button>
                </div>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Value labels</legend>
                <label className="inline-toggle" title="Show measurement value labels independently from atom/property labels">
                  <input
                    type="checkbox"
                    checked={showMeasurementLabels}
                    onChange={(event) => setShowMeasurementLabels(event.target.checked)}
                  />
                  Values
                </label>
                <label>
                  Value color
                  <input
                    type="color"
                    aria-label="Measurement value color"
                    value={measurementColor}
                    onChange={(event) => setMeasurementColor(event.target.value)}
                  />
                </label>
              </fieldset>
              <fieldset className="molecule-menu-section">
                <legend>Recorded measurements</legend>
                <p className="molecule-menu-hint">{measurementRecords.length} saved {measurementRecords.length === 1 ? "measurement" : "measurements"}</p>
                <div className="molecule-menu-actions">
                  <button type="button" className="secondary-action" disabled={!measurementRecords.length} onClick={() => setMeasurementRecords([])}>Clear measurements</button>
                  <button type="button" disabled={!measurementRecords.length} onClick={() => downloadCsv("orca-molecule-measurements.csv", exportMoleculeMeasurements(measurementRecords), ["id", "sequence", "mode", "value", "unit", "atom_rows", "atom_order", "coordinates_A"])}>Export measurements CSV</button>
                  <button type="button" disabled={!measurementRecords.length} onClick={() => downloadJson("orca-molecule-measurements.json", exportMoleculeMeasurements(measurementRecords))}>Export measurements JSON</button>
                </div>
              </fieldset>
            </div>
          </details>
          <details className="molecule-tool-menu molecule-tool-menu-inspector" data-menu-title="Inspect" onToggle={handleMoleculeToolMenuToggle}>
            <summary>Inspect</summary>
            <div className="molecule-tool-menu-panel">
              {moleculeInspectorContent}
            </div>
          </details>
          <details className="molecule-tool-menu molecule-tool-menu-export" data-menu-title="Export" onToggle={handleMoleculeToolMenuToggle}>
            <summary>Export</summary>
            <div className="molecule-tool-menu-panel">
              <fieldset className="molecule-menu-section">
                <legend>Image</legend>
                <div className="molecule-menu-actions">
                  <button type="button" disabled={Boolean(volumeExportBlocked)} title={volumeExportBlocked} onClick={() => downloadSvgElement(svgId, "orca-molecule-structure.svg")}>{hasVolumeScene ? "Export SVG with surface image" : "Export SVG"}</button>
                </div>
                <div className="molecule-export-settings" role="group" aria-label="Molecule publication image export">
                  <label>
                    PNG scale
                    <select aria-label="Molecule PNG scale" value={pngExportScale} onChange={(event) => setPngExportScale(Number(event.target.value))}>
                      <option value={2}>2x</option>
                      <option value={4}>4x</option>
                      <option value={6}>6x</option>
                      <option value={8}>8x</option>
                    </select>
                  </label>
                  <label>
                    Background
                    <select aria-label="Molecule PNG background" value={pngExportBackground} onChange={(event) => setPngExportBackground(event.target.value as MoleculePngBackground)}>
                      <option value="white">white</option>
                      <option value="transparent">transparent</option>
                    </select>
                  </label>
                  <div className="molecule-menu-actions">
                    <button
                      type="button"
                      disabled={Boolean(volumeExportBlocked)}
                      title={volumeExportBlocked}
                      onClick={() => downloadSvgElementAsPng(
                        svgId,
                        `orca-molecule-publication-${pngExportScale}x-${pngExportBackground}.png`,
                        pngExportScale,
                        { background: pngExportBackground }
                      )}
                    >
                      {hasVolumeScene ? "Export PNG" : "Export publication PNG"}
                    </button>
                  </div>
                </div>
              </fieldset>
              {!hasVolumeScene && <fieldset className="molecule-menu-section">
                <legend>Interactive viewer</legend>
                <div className="molecule-menu-actions">
                  <button type="button" onClick={() => downloadStandaloneSvgViewer(svgId, "orca-molecule-viewer.html", "ORCA molecule viewer", getMoleculeViewProtocolManifest(), readout)}>Export standalone HTML</button>
                </div>
              </fieldset>}
              {hasVolumeScene && <p className="molecule-menu-hint">Surface images retain the current camera as a raster layer. Download the cube and save density view settings to retain the underlying field.</p>}
              {volumeExportBlocked && <p className="molecule-menu-hint" role="status">{volumeExportBlocked}</p>}
              <fieldset className="molecule-menu-section">
                <legend>Quick image</legend>
                <div className="molecule-menu-actions">
                  <button type="button" disabled={Boolean(volumeExportBlocked)} title={volumeExportBlocked} onClick={() => downloadSvgElementAsPng(svgId, "orca-molecule-structure.png", 4, { background: "white" })}>Export PNG 4x</button>
                </div>
                <p className="molecule-menu-hint">4x PNG with a white background.</p>
              </fieldset>
            </div>
          </details>
        </div>
        <div className="molecule-quick-actions" role="group" aria-label="Immediate molecule viewer controls">
          <button
            type="button"
            className={`secondary-action${moleculeDragMode === "rotate" ? " active" : ""}`}
            aria-pressed={moleculeDragMode === "rotate"}
            onClick={activateMoleculeRotationMode}
          >
            Rotate
          </button>
          <button
            type="button"
            className={`secondary-action${moleculeDragMode === "pan" ? " active" : ""}`}
            aria-pressed={moleculeDragMode === "pan"}
            onClick={() => setMoleculeDragMode("pan")}
          >
            Pan
          </button>
          <button type="button" className="secondary-action" aria-label="Fit molecule view" onClick={fitMoleculeView}>Fit</button>
          {fullscreenAction}
          <label className="inline-toggle" title="Continuously resize and recenter the structure as its orientation changes">
            <input type="checkbox" aria-label="Live fit" checked={liveFit} onChange={(event) => setLiveFit(event.target.checked)} />Live fit
          </label>
          <div className="molecule-camera-status" aria-label="Molecule display settings">
            <span>{moleculeRepresentationLabel(representationMode)}</span>
            <span>{activePropertyScheme ? `${activePropertyScheme.label} ${activePropertyScheme.kind}` : "Element colors"}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
