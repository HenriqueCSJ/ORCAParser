import { useState } from "react";
import type { VolumeMetadata } from "./volumeModel";
import { orbitalColorIndex, orbitalIdentityLabel, orbitalOverlayIssue, orbitalPhasePair } from "./orbitalSceneModel";

export function OrbitalSceneControls({ field, fields, selected, onToggle, onClear, positive, negative, activeVisible, onToggleActive }: {
  field: VolumeMetadata; fields: VolumeMetadata[]; selected: string[];
  onToggle: (id: string) => void; onClear: () => void; positive: string; negative: string;
  activeVisible: boolean; onToggleActive: () => void;
}) {
  const [query, setQuery] = useState("");
  const orbitals = fields.filter(item => item.kind === "orbital");
  if (field.kind !== "orbital" || orbitals.length < 2) return null;
  return <details className="orbital-scene-controls" open={selected.length > 0 || undefined}>
    <summary>Show orbitals together <span>{selected.length + Number(activeVisible)} visible</span></summary>
    <div className="orbital-scene-toolbar"><label>Find a loaded orbital<input type="search" value={query} onChange={event => setQuery(event.target.value)} /></label><button type="button" disabled={!selected.length && activeVisible} onClick={onClear}>Show only active orbital</button></div>
    <div className="orbital-scene-list">
      {orbitals.filter(item => item.id === field.id || selected.includes(item.id) || item.label.toLowerCase().includes(query.toLowerCase())).map(item => {
        const isActive = item.id === field.id, issue = isActive ? null : orbitalOverlayIssue(field, item);
        const pair = isActive ? { positive, negative } : orbitalPhasePair(orbitalColorIndex(fields, field.id, item.id));
        return <label key={item.id} className={issue ? "orbital-scene-unavailable" : ""} title={issue ?? item.label}>
          <input type="checkbox" aria-label={`Show ${item.label} together`} checked={isActive ? activeVisible : selected.includes(item.id)} disabled={Boolean(issue)} onChange={() => isActive ? onToggleActive() : onToggle(item.id)} />
          <span className="orbital-phase-swatches"><i style={{ background: pair.positive }} title="Positive phase" /><i style={{ background: pair.negative }} title="Negative phase" /></span>
          <span><strong>{orbitalIdentityLabel(item)}{isActive ? " · active" : ""}</strong><small>{issue ?? item.label}</small></span>
        </label>;
      })}
    </div>
    <p>Independent orbital surfaces in the same coordinate frame. Cutoff, signs and opacity apply to all; positive and negative colors indicate orbital phase. The fields are not added.</p>
  </details>;
}
