import type { GeometryAtom } from "../workbenchDomain";
import type { VolumeMetadata } from "./volumeModel";
import { sectionIndexAtAtom } from "./volumeSectionModel";
import type { SectionDefinition, SectionPlacement } from "./volumeSectionModel";
import "./volumeSectionControls.css";

export function VolumeSectionNavigation({ field, axis, index, onAxis, onIndex }: {
  field: VolumeMetadata; axis: number; index: number; onAxis: (value: number) => void; onIndex: (value: number) => void;
}) {
  return <div className="volume-section-navigation">
    <label>Plane<select aria-label="Density section plane" value={axis} onChange={event => onAxis(Number(event.target.value))}><option value={2}>Grid axes 1–2</option><option value={1}>Grid axes 1–3</option><option value={0}>Grid axes 2–3</option></select></label>
    <label className="volume-section-position">Position <output>{index + 1} / {field.shape[axis]}</output><input aria-label="Density slice index" type="range" min="0" max={field.shape[axis] - 1} step="1" value={index} onChange={event => onIndex(Number(event.target.value))} /></label>
    <div className="section-step-buttons"><button type="button" aria-label="Previous section" disabled={index <= 0} onClick={() => onIndex(index - 1)}>Previous</button><button type="button" aria-label="Center section" onClick={() => onIndex(Math.floor((field.shape[axis] - 1) / 2))}>Center</button><button type="button" aria-label="Next section" disabled={index >= field.shape[axis] - 1} onClick={() => onIndex(index + 1)}>Next</button></div>
  </div>;
}

export function VolumeSectionControls({ field, atoms, placement, onPlacement, axis, onIndex, definition }: {
  field: VolumeMetadata | null; atoms: GeometryAtom[]; placement: SectionPlacement; onPlacement: (value: SectionPlacement) => void;
  axis: number; index: number; onAxis: (value: number) => void; onIndex: (value: number) => void; definition: SectionDefinition;
}) {
  const change = (patch: Partial<SectionPlacement>) => onPlacement({ ...placement, ...patch });
  const atomOptions = atoms.map((atom,i) => <option key={i} value={i}>{atom.label}</option>);
  return <div className="volume-section-placement">
    <h4>Section plane</h4>
    <label>Placement<select aria-label="Section placement" value={placement.mode} onChange={event => change({ mode: event.target.value as SectionPlacement["mode"] })}>
      <option value="grid">Grid plane</option><option value="atoms" disabled={atoms.length < 3}>Through three atoms</option><option value="custom">Point and normal</option>
    </select></label>
    {placement.mode === "grid" ? <>
      {atoms.length > 0 && <label>Nearest plane through atom<select aria-label="Section through atom" value="" onChange={event => { if (field) onIndex(sectionIndexAtAtom(field,axis,Number(event.target.value))); }}><option value="" disabled>Choose an atom</option>{atomOptions}</select></label>}
    </> : <>
      {placement.mode === "atoms" ? <><div className="section-atom-triple">{["A","B","C"].map((letter,i) => <label key={letter}>Atom {letter}<select aria-label={`Plane atom ${letter}`} value={placement.atomIndices[i]} onChange={event => { const indices = [...placement.atomIndices] as SectionPlacement["atomIndices"]; indices[i] = Number(event.target.value); change({ atomIndices: indices }); }}>{atomOptions}</select></label>)}</div><p>A → B sets the horizontal direction; C sets the positive side of the plane.</p></> : <>
        <fieldset><legend>Point on plane / Å</legend><div className="section-vector">{["x","y","z"].map((name,i) => <label key={name}>{name}<input aria-label={`Plane point ${name}`} type="number" step="any" value={placement.point[i]} onChange={event => { const point = [...placement.point] as SectionPlacement["point"]; point[i] = event.target.value; change({ point }); }} /></label>)}</div></fieldset>
        <fieldset><legend>Normal direction</legend><div className="section-vector">{["x","y","z"].map((name,i) => <label key={name}>{name}<input aria-label={`Plane normal ${name}`} type="number" step="any" value={placement.normal[i]} onChange={event => { const normal = [...placement.normal] as SectionPlacement["normal"]; normal[i] = event.target.value; change({ normal }); }} /></label>)}</div></fieldset>
      </>}
      <label>Normal offset / Å<input aria-label="Section normal offset" type="number" step="0.1" value={placement.offset} onChange={event => change({ offset: event.target.value })} /></label>
      <details><summary>Sampling and orientation</summary><label>Longest side / samples<input aria-label="Section sampling" type="number" min="16" max="512" step="1" value={placement.resolution} onChange={event => change({ resolution: event.target.value })} /></label><label>In-plane rotation / °<input aria-label="Plane in-plane rotation" type="number" step="5" value={placement.rotation} onChange={event => change({ rotation: event.target.value })} /></label><p>Trilinear interpolation of the retained grid. More section samples add no wavefunction information. The density is sampled on a plane, without slab averaging.</p></details>
    </>}
    {definition.ok ? <div className="section-plane-readout"><strong>{definition.description}</strong><span>{definition.sampling}</span></div> : <p className="section-validation" role="alert">{definition.error}</p>}
  </div>;
}
