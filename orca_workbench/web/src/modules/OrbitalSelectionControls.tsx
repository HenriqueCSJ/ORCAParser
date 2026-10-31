import { useState } from "react";
import { orbitalChannelLabel, orbitalSelectionKey } from "./volumeGenerationModel";
import type { OrbitalSelection, PrintedWavefunctionChannel } from "./volumeGenerationModel";

export function OrbitalSelectionControls({ channels, selected, disabled, onChange }: {
  channels: PrintedWavefunctionChannel[];
  selected: OrbitalSelection[];
  disabled: boolean;
  onChange: (selected: OrbitalSelection[]) => void;
}) {
  const [queries, setQueries] = useState<Record<string, string>>({});
  const keys = new Set(selected.map(orbitalSelectionKey));
  const ordered = [...channels].sort((a, b) => {
    const rank = (spin: string) => spin === "alpha" ? 0 : spin === "beta" ? 1 : 2;
    return rank(a.spin) - rank(b.spin);
  });
  return <fieldset className="volume-orbital-selection" disabled={disabled}>
    <legend>Choose orbitals</legend>
    <p>Select several to show together. ORCA indices start at 0.</p>
    <div className={`volume-orbital-channels${channels.length === 1 ? " volume-orbital-single" : ""}`}>
      {ordered.map(channel => {
        const label = orbitalChannelLabel(channel), query = queries[channel.id] ?? "";
        const rows = channel.mo_indices.map((index, row) => ({ index, occupation: channel.occupations[row] }))
          .filter(item => !query.trim() || String(item.index).includes(query.trim()));
        return <section className="volume-orbital-channel" key={channel.id} aria-label={`${label} orbitals`}>
          <h5>{label}</h5>
          <input aria-label={`Find ${label} orbital index`} type="search" inputMode="numeric" value={query} placeholder="Find index" onChange={event => setQueries(current => ({ ...current, [channel.id]: event.target.value }))} />
          <div className="volume-orbital-column-head" aria-hidden="true"><span>MO</span><span title="Occupation">Occ.</span></div>
          <div className="volume-orbital-list" tabIndex={0} aria-label={`${label} orbital list`}>
            {rows.map(({ index, occupation }) => {
              const item = { channel: channel.id, orbital_index: index }, key = orbitalSelectionKey(item);
              const known = occupation != null && Number.isFinite(occupation);
              const occupationText = known ? String(occupation) : "unknown";
              return <label className="volume-orbital-row" key={index} title={`${label} · MO ${index} · occupation ${occupationText}`}>
                <input type="checkbox" aria-label={`${label} MO ${index}, occupation ${occupationText}`} checked={keys.has(key)} onChange={event => onChange(event.target.checked ? [...selected, item] : selected.filter(value => orbitalSelectionKey(value) !== key))} />
                <span>{index}</span><span className={!known ? "volume-orbital-unknown" : undefined}>{occupationText}</span>
              </label>;
            })}
            {!rows.length && <p className="volume-orbital-no-match">No matching index</p>}
          </div>
        </section>;
      })}
    </div>
    <div className="volume-orbital-selection-summary"><span>{selected.length} selected</span><button type="button" disabled={!selected.length || disabled} onClick={() => onChange([])}>Clear selection</button></div>
  </fieldset>;
}
