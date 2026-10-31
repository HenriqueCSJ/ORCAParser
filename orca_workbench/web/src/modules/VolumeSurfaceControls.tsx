import { useId } from "react";
import { volumeNumber } from "./volumeModel";
import type { VolumeMetadata } from "./volumeModel";
import { suggestedSurfaceCutoff, surfaceCutoffRange, surfaceCutoffPosition, surfaceCutoffAtPosition, surfaceCutoffMessage } from "./volumeSurfaceModel";

export function VolumeSurfaceControls({ field, cutoff, onCutoff, sign, onSign, opacity, onOpacity, pending, displayedCutoff }: {
  field: VolumeMetadata; cutoff: string; onCutoff: (value: string) => void;
  sign: string; onSign: (value: string) => void; opacity: number; onOpacity: (value: number) => void;
  pending: boolean; displayedCutoff?: number;
}) {
  const { minimum, maximum } = surfaceCutoffRange(field), level = Number(cutoff);
  const message = surfaceCutoffMessage(field, cutoff, sign), noteId = useId();
  return <div className="volume-surface-controls" role="group" aria-label="Isosurface controls">
    <div className="volume-cutoff-entry">
      <label>Isosurface cutoff<input aria-label="Density isovalue" aria-describedby={noteId} aria-invalid={!cutoff.trim() || !Number.isFinite(level) || level <= 0} type="number" min="0" step="any" value={cutoff} onChange={event => onCutoff(event.target.value)} /></label>
      <span className="volume-control-unit">{field.units}</span>
      <button type="button" onClick={() => onCutoff(String(suggestedSurfaceCutoff(field)))} title="Restore the starting display cutoff; this does not enclose a specified population">Reset</button>
    </div>
    <label className="volume-cutoff-slider">Surface extent
      <input aria-label="Isosurface cutoff slider" aria-valuetext={`${volumeNumber(level)} ${field.units}; logarithmic cutoff scale`} type="range" min="0" max="1000" step="1" value={surfaceCutoffPosition(level, minimum, maximum)} onChange={event => onCutoff(String(surfaceCutoffAtPosition(Number(event.target.value), minimum, maximum)))} />
      <span><span>Larger surface</span><span>Smaller surface</span></span>
    </label>
    <label>Signs<select aria-label="Density surface signs" value={sign} onChange={event => onSign(event.target.value)}><option value="positive">Positive</option><option value="both">Positive and negative</option><option value="negative">Negative</option></select></label>
    <label>Opacity <output>{Math.round(opacity * 100)}%</output><input aria-label="Density opacity" type="range" min="0.05" max="1" step="0.01" value={opacity} onChange={event => onOpacity(Number(event.target.value))} /></label>
    <div id={noteId} className="volume-cutoff-note" role="status">{message || (pending ? displayedCutoff != null ? `Showing ${volumeNumber(displayedCutoff)} ${field.units} while the new surface is prepared…` : "Preparing surface…" : "Cutoff is an absolute field value. Lower values usually show a larger surface.")}</div>
  </div>;
}
