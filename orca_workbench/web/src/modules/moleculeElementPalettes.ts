export type MoleculeElementColorScheme = "cpk" | "classic-cpk" | "jmol" | "pubchem";

export type MoleculeElementColorSchemeInfo = {
  key: MoleculeElementColorScheme;
  label: string;
  shortLabel: string;
  provenance: string;
  description: string;
};

export type MoleculeElementLegendRow = {
  symbol: string;
  count: number;
  color: string;
  stroke: string;
};

export const MOLECULE_ELEMENT_COLOR_SCHEME_ORDER: MoleculeElementColorScheme[] = ["cpk", "classic-cpk", "jmol", "pubchem"];

export const MOLECULE_ELEMENT_COLOR_SCHEME_INFO: Record<MoleculeElementColorScheme, MoleculeElementColorSchemeInfo> = {
  cpk: {
    key: "cpk",
    label: "CPK / Jmol",
    shortLabel: "CPK",
    provenance: "Jmol/RasMol CPK element-color convention",
    description: "General molecular-viewer palette with white hydrogen, gray carbon, red oxygen, blue nitrogen, halogen greens/browns/purples, and metal group colors."
  },
  "classic-cpk": {
    key: "classic-cpk",
    label: "Classic CPK",
    shortLabel: "classic",
    provenance: "Corey-Pauling-Koltun classroom/model convention",
    description: "High-contrast CPK variant with black carbon, white hydrogen, red oxygen, blue nitrogen, yellow sulfur, and orange phosphorus."
  },
  jmol: {
    key: "jmol",
    label: "Jmol",
    shortLabel: "Jmol",
    provenance: "Jmol default element colors",
    description: "Full periodic-table Jmol element palette for publication figures that should match common molecular-viewer expectations."
  },
  pubchem: {
    key: "pubchem",
    label: "PubChem",
    shortLabel: "PubChem",
    provenance: "PubChem3D-style element coloring",
    description: "PubChem-like display palette with dark carbon and conventional heteroatom colors for web-structure visual parity."
  }
};

const CPK_ELEMENT_COLORS: Record<string, string> = {
  H: "#ffffff",
  He: "#d9ffff",
  Li: "#cc80ff",
  Be: "#c2ff00",
  B: "#ffb5b5",
  C: "#909090",
  N: "#3050f8",
  O: "#ff0d0d",
  F: "#90e050",
  Ne: "#b3e3f5",
  Na: "#ab5cf2",
  Mg: "#8aff00",
  Al: "#bfa6a6",
  Si: "#f0c8a0",
  P: "#ff8000",
  S: "#ffff30",
  Cl: "#1ff01f",
  Ar: "#80d1e3",
  K: "#8f40d4",
  Ca: "#3dff00",
  Sc: "#e6e6e6",
  Ti: "#bfc2c7",
  V: "#a6a6ab",
  Cr: "#8a99c7",
  Mn: "#9c7ac7",
  Fe: "#e06633",
  Co: "#f090a0",
  Ni: "#50d050",
  Cu: "#c88033",
  Zn: "#7d80b0",
  Ga: "#c28f8f",
  Ge: "#668f8f",
  As: "#bd80e3",
  Se: "#ffa100",
  Br: "#a62929",
  Kr: "#5cb8d1",
  Rb: "#702eb0",
  Sr: "#00ff00",
  Y: "#94ffff",
  Zr: "#94e0e0",
  Nb: "#73c2c9",
  Mo: "#54b5b5",
  Tc: "#3b9e9e",
  Ru: "#248f8f",
  Rh: "#0a7d8c",
  Pd: "#006985",
  Ag: "#c0c0c0",
  Cd: "#ffd98f",
  In: "#a67573",
  Sn: "#668080",
  Sb: "#9e63b5",
  Te: "#d47a00",
  I: "#940094",
  Xe: "#429eb0",
  Cs: "#57178f",
  Ba: "#00c900",
  La: "#70d4ff",
  Ce: "#ffffc7",
  Pr: "#d9ffc7",
  Nd: "#c7ffc7",
  Pm: "#a3ffc7",
  Sm: "#8fffc7",
  Eu: "#61ffc7",
  Gd: "#45ffc7",
  Tb: "#30ffc7",
  Dy: "#1fffc7",
  Ho: "#00ff9c",
  Er: "#00e675",
  Tm: "#00d452",
  Yb: "#00bf38",
  Lu: "#00ab24",
  Hf: "#4dc2ff",
  Ta: "#4da6ff",
  W: "#2194d6",
  Re: "#267dab",
  Os: "#266696",
  Ir: "#175487",
  Pt: "#d0d0e0",
  Au: "#ffd123",
  Hg: "#b8b8d0",
  Tl: "#a6544d",
  Pb: "#575961",
  Bi: "#9e4fb5",
  Po: "#ab5c00",
  At: "#754f45",
  Rn: "#428296",
  Fr: "#420066",
  Ra: "#007d00",
  Ac: "#70abfa",
  Th: "#00baff",
  Pa: "#00a1ff",
  U: "#008fff",
  Np: "#0080ff",
  Pu: "#006bff",
  Am: "#545cf2",
  Cm: "#785ce3",
  Bk: "#8a4fe3",
  Cf: "#a136d4",
  Es: "#b31fd4",
  Fm: "#b31fba",
  Md: "#b30da6",
  No: "#bd0d87",
  Lr: "#c70066",
  Rf: "#cc0059",
  Db: "#d1004f",
  Sg: "#d90045",
  Bh: "#e00038",
  Hs: "#e6002e",
  Mt: "#eb0026",
  Ds: "#ef001f",
  Rg: "#f2001a",
  Cn: "#f50015",
  Nh: "#f70010",
  Fl: "#f9000c",
  Mc: "#fb0008",
  Lv: "#fd0004",
  Ts: "#fe0002",
  Og: "#ff0000"
};

const JMOL_ELEMENT_COLOR_OVERRIDES: Record<string, string> = {
  H: "#ffffff",
  C: "#909090",
  N: "#3050f8",
  O: "#ff0d0d",
  F: "#90e050",
  P: "#ff8000",
  S: "#ffff30",
  Cl: "#1ff01f",
  Br: "#a62929",
  I: "#940094",
  Fe: "#e06633",
  Cu: "#c88033",
  Zn: "#7d80b0",
  Ag: "#c0c0c0",
  Au: "#ffd123",
  Hg: "#b8b8d0"
};

const PUBCHEM_ELEMENT_COLOR_OVERRIDES: Record<string, string> = {
  H: "#ffffff",
  B: "#ffb5b5",
  C: "#2f3338",
  N: "#3050f8",
  O: "#ff0d0d",
  F: "#90e050",
  Si: "#daa520",
  P: "#ff8000",
  S: "#f6d32d",
  Cl: "#1ff01f",
  Br: "#a62929",
  I: "#940094",
  Li: "#b85cff",
  Na: "#ab5cf2",
  K: "#8f40d4",
  Mg: "#8aff00",
  Ca: "#3dff00",
  Fe: "#e06633",
  Co: "#f090a0",
  Ni: "#50d050",
  Cu: "#c88033",
  Zn: "#7d80b0",
  Ag: "#c0c0c0",
  Au: "#ffd123",
  Hg: "#b8b8d0"
};

const CLASSIC_CPK_ELEMENT_COLOR_OVERRIDES: Record<string, string> = {
  H: "#ffffff",
  C: "#1f2933",
  N: "#3050f8",
  O: "#ff0d0d",
  F: "#1ff01f",
  P: "#ff8000",
  S: "#ffff30",
  Cl: "#1ff01f",
  Br: "#8b1a1a",
  I: "#5b1a8e",
  B: "#ffb5b5",
  Si: "#daa520"
};

export function elementColorSchemeInfo(scheme: string): MoleculeElementColorSchemeInfo {
  return MOLECULE_ELEMENT_COLOR_SCHEME_INFO[scheme as MoleculeElementColorScheme] ?? MOLECULE_ELEMENT_COLOR_SCHEME_INFO.cpk;
}

export function normalizeElementColorScheme(scheme: string): MoleculeElementColorScheme {
  return MOLECULE_ELEMENT_COLOR_SCHEME_INFO[scheme as MoleculeElementColorScheme]
    ? scheme as MoleculeElementColorScheme
    : "cpk";
}

export function moleculeElementColorPalette(atoms: Array<{ symbol: string }>, scheme: string) {
  const normalizedScheme = normalizeElementColorScheme(scheme);
  const info = elementColorSchemeInfo(normalizedScheme);
  return {
    key: info.key,
    label: info.label,
    short_label: info.shortLabel,
    provenance: info.provenance,
    description: info.description,
    elements: elementLegendRows(atoms, normalizedScheme)
  };
}

export function elementColor(symbol: string, scheme: MoleculeElementColorScheme = "cpk") {
  const normalized = normalizeElementSymbol(symbol);
  if (scheme === "classic-cpk") {
    return CLASSIC_CPK_ELEMENT_COLOR_OVERRIDES[normalized] ?? CPK_ELEMENT_COLORS[normalized] ?? "#b0b7c3";
  }
  if (scheme === "jmol") {
    return JMOL_ELEMENT_COLOR_OVERRIDES[normalized] ?? CPK_ELEMENT_COLORS[normalized] ?? "#b0b7c3";
  }
  if (scheme === "pubchem") {
    return PUBCHEM_ELEMENT_COLOR_OVERRIDES[normalized] ?? CPK_ELEMENT_COLORS[normalized] ?? "#b0b7c3";
  }
  return CPK_ELEMENT_COLORS[normalized] ?? "#b0b7c3";
}

export function elementStroke(symbol: string) {
  return normalizeElementSymbol(symbol) === "H" ? "#94a3b8" : "#ffffff";
}

export function elementLegendRows(atoms: Array<{ symbol: string }>, scheme: MoleculeElementColorScheme): MoleculeElementLegendRow[] {
  const counts = new Map<string, number>();
  const order: string[] = [];
  for (const atom of atoms) {
    const symbol = normalizeElementSymbol(atom.symbol);
    if (!symbol) {
      continue;
    }
    if (!counts.has(symbol)) {
      order.push(symbol);
      counts.set(symbol, 0);
    }
    counts.set(symbol, (counts.get(symbol) ?? 0) + 1);
  }
  return order.map((symbol) => ({
    symbol,
    count: counts.get(symbol) ?? 0,
    color: elementColor(symbol, scheme),
    stroke: elementStroke(symbol)
  }));
}

export function normalizeElementSymbol(value: string) {
  const match = value.trim().match(/[A-Za-z]{1,2}/);
  if (!match) {
    return "";
  }
  const raw = match[0].toLowerCase();
  return raw.charAt(0).toUpperCase() + raw.slice(1);
}
