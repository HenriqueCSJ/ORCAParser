import { isWorkbenchSnapshot, memoizeSnapshot } from "../workbenchModules/snapshotMemo";
import { firstNumber, getArray, getRecord, isPlainObject, toNumber } from "./workbenchShared";

export type CmoSpin = "" | "a" | "b";
export type CmoSource = {
  path: string;
  block: number | null;
  density: string;
  root: number | null;
  supplemental: boolean;
};
type CmoEntry = { record: Record<string, unknown>; orcaIndex: number; nboIndex: number; source: CmoSource };
export type NboCmoLookup = Record<CmoSpin, Map<number, CmoEntry | null>>;
export type NboCmoEndpoint = {
  orcaIndex: number | null;
  spin: CmoSpin;
  nboIndex: number | null;
  character: string;
  status: string;
  source: CmoSource | null;
};
export type NboCmoPair = { from: NboCmoEndpoint; to: NboCmoEndpoint };

function orbitalIndex(value: unknown, minimum = 0): number | null {
  const number = toNumber(value);
  return number !== null && Number.isInteger(number) && number >= minimum ? number : null;
}

function spinValue(value: unknown): CmoSpin | null {
  const spin = String(value ?? "").trim().toLowerCase();
  if (!spin) return "";
  if (spin === "a" || spin === "alpha") return "a";
  if (spin === "b" || spin === "beta") return "b";
  return null;
}

function cmoSource(nbo: Record<string, unknown>, path: string): CmoSource {
  const section = path.replace(/^nbo\./, "");
  const supplement = getArray(nbo.supplemental_nbo_blocks).filter(isPlainObject)
    .find(block => getArray(block.provided_sections).includes(section));
  const metadata = supplement ?? nbo;
  return {
    path,
    block: orbitalIndex(metadata.nbo_block_index),
    density: String(metadata.density_kind ?? metadata.density_context ?? "unreported"),
    root: orbitalIndex(metadata.root),
    supplemental: Boolean(supplement)
  };
}

// Parser-owned ORCA indices are already zero-based. Only legacy NBO-only records
// need the one-to-zero conversion; never subtract from orca_orbital_index again.
const sharedCmoLookup = memoizeSnapshot((nbo: Record<string, unknown>) => buildNboCmoLookupUncached(nbo));

export function buildNboCmoLookup(nbo: Record<string, unknown> | null): NboCmoLookup {
  return isWorkbenchSnapshot(nbo) ? sharedCmoLookup(nbo) : buildNboCmoLookupUncached(nbo);
}

function buildNboCmoLookupUncached(nbo: Record<string, unknown> | null): NboCmoLookup {
  const lookup: NboCmoLookup = { "": new Map(), a: new Map(), b: new Map() };
  if (!nbo) return lookup;
  const sources: Array<[CmoSpin, string, unknown[]]> = [
    ["", "nbo.cmo_analysis", getArray(nbo.cmo_analysis)],
    ["a", "nbo.alpha_spin.cmo_analysis", getArray(getRecord(nbo.alpha_spin).cmo_analysis)],
    ["b", "nbo.beta_spin.cmo_analysis", getArray(getRecord(nbo.beta_spin).cmo_analysis)]
  ];
  // Older saved payloads used alpha/beta; do not merge aliases into one channel.
  if (!sources[1][2].length) sources[1] = ["a", "nbo.alpha.cmo_analysis", getArray(getRecord(nbo.alpha).cmo_analysis)];
  if (!sources[2][2].length) sources[2] = ["b", "nbo.beta.cmo_analysis", getArray(getRecord(nbo.beta).cmo_analysis)];
  for (const [spin, path, rows] of sources) {
    for (const record of rows.filter(isPlainObject)) {
      const directReported = record.orca_orbital_index !== null && record.orca_orbital_index !== undefined;
      const direct = orbitalIndex(record.orca_orbital_index);
      const printed = orbitalIndex(record.nbo_mo_index ?? record.mo_index, 1);
      if (directReported && direct === null) continue;
      const index = direct ?? (printed !== null ? printed - 1 : null);
      if (index === null) continue;
      // Duplicate or contradictory identities must not quietly select the last row.
      if (lookup[spin].has(index) || (printed !== null && printed - 1 !== index)) {
        lookup[spin].set(index, null);
      } else {
        lookup[spin].set(index, { record, orcaIndex: index, nboIndex: printed ?? index + 1, source: cmoSource(nbo, path) });
      }
    }
  }
  return lookup;
}

function summarizeCmo(record: Record<string, unknown>): string {
  const contributions = getArray(record.nbo_contributions).filter(isPlainObject).map(row => {
    const coefficient = toNumber(row.coefficient);
    return {
      label: String(row.character_label ?? row.nbo_desc ?? row.raw ?? "").trim(),
      score: firstNumber(row.approx_percent, row.percent) ??
        (toNumber(row.weight) !== null ? Number(row.weight) * 100 : coefficient !== null ? coefficient ** 2 * 100 : null)
    };
  }).filter(row => row.label).sort((left, right) => (right.score ?? -1) - (left.score ?? -1));
  return contributions.length
    ? contributions.slice(0, 2).map(row => row.label).join(" + ")
    : String(record.character_label ?? record.nbo_desc ?? "").trim();
}

function resolveEndpoint(transition: Record<string, unknown>, side: "from" | "to", lookup: NboCmoLookup): NboCmoEndpoint {
  const label = String(transition[`${side}_orbital`] ?? transition[side] ?? "").trim().match(/^(\d+)(a|b|alpha|beta)?$/i);
  const explicitIndex = transition[`${side}_index`];
  const index = explicitIndex !== null && explicitIndex !== undefined ? orbitalIndex(explicitIndex) : label ? Number(label[1]) : null;
  const reportedSpin = transition[`${side}_spin`];
  const spin = spinValue(reportedSpin ?? label?.[2]);
  const result: NboCmoEndpoint = { orcaIndex: index, spin: spin ?? "", nboIndex: null, character: "", status: "CMO not printed for this orbital", source: null };
  if (index === null || spin === null || (label && Number(label[1]) !== index) ||
      (reportedSpin && label?.[2] && spin !== spinValue(label[2]))) {
    return { ...result, status: "Orbital identity unavailable or inconsistent" };
  }
  let entry: CmoEntry | null | undefined;
  const spinResolved = lookup.a.size > 0 || lookup.b.size > 0;
  if (spinResolved && !spin) return { ...result, status: "Spin required for CMO pairing" };
  if (spinResolved && spin) entry = lookup[spin].get(index);
  else entry = lookup[""].get(index);
  if (entry === null) return { ...result, status: "Ambiguous CMO identity" };
  if (!entry) return result;
  const character = summarizeCmo(entry.record);
  return { ...result, nboIndex: entry.nboIndex, character, source: entry.source, status: character ? "paired" : "CMO character not printed" };
}

export function pairTransitionCmo(transition: Record<string, unknown>, lookup: NboCmoLookup): NboCmoPair {
  return { from: resolveEndpoint(transition, "from", lookup), to: resolveEndpoint(transition, "to", lookup) };
}

export function formatTransitionCmo(pair: NboCmoPair): string {
  if (!pair.from.character && !pair.to.character) return "";
  return `${pair.from.character || `MO ${pair.from.orcaIndex ?? "?"}`} -> ${pair.to.character || `MO ${pair.to.orcaIndex ?? "?"}`}`;
}

export function cmoEndpointCaption(endpoint: NboCmoEndpoint): string {
  if (!endpoint.source || endpoint.nboIndex === null) return endpoint.status;
  const source = endpoint.source;
  return `ORCA ${endpoint.orcaIndex}${endpoint.spin} = NBO CMO ${endpoint.nboIndex}${endpoint.spin}; ${source.path}${source.block !== null ? `, block ${source.block}` : ""}${source.supplemental ? " (supplemental)" : ""}; ${source.density}${source.root !== null ? `, root ${source.root}` : ""}`;
}

export function cmoPairExportFields(pair: NboCmoPair): Record<string, unknown> {
  return Object.fromEntries((["from", "to"] as const).flatMap(side => {
    const endpoint = pair[side];
    return Object.entries({
      orca_index: endpoint.orcaIndex, spin: endpoint.spin, nbo_cmo_index: endpoint.nboIndex,
      nbo_character: endpoint.character, cmo_status: endpoint.status,
      cmo_source: endpoint.source?.path ?? null, cmo_block: endpoint.source?.block ?? null,
      cmo_density: endpoint.source?.density ?? null, cmo_root: endpoint.source?.root ?? null,
      cmo_supplemental: endpoint.source?.supplemental ?? null
    }).map(([key, value]) => [`${side}_${key}`, value]);
  }));
}
