// Exact parity against the retained implementation; no private outputs or ORCA runs.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const { performance } = require("node:perf_hooks");
const ts = require("typescript");
const cache = new Map();

function loadModule(filename) {
  const absolute = path.resolve(filename);
  if (cache.has(absolute)) return cache.get(absolute);
  const compiled = ts.transpileModule(fs.readFileSync(absolute, "utf8"), {
    fileName: absolute,
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX }
  }).outputText;
  const module = { exports: {} };
  cache.set(absolute, module.exports);
  const localRequire = name => {
    if (!name.startsWith(".")) return require(name);
    const dependency = path.resolve(path.dirname(absolute), name);
    if (name.endsWith(".json")) return require(dependency);
    return loadModule(fs.existsSync(`${dependency}.ts`) ? `${dependency}.ts` : `${dependency}.tsx`);
  };
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}

const current = loadModule(path.resolve(__dirname, "../src/modules/moleculeConnectivity.ts"));
const baseline = loadModule(path.resolve(__dirname, "fixtures/molecule-connectivity-bruteforce.ts"));
const { forEachMoleculeNeighborPair } = loadModule(path.resolve(__dirname, "../src/modules/moleculeSpatialIndex.ts"));
const { inferredBondCutoff } = loadModule(path.resolve(__dirname, "../src/modules/moleculeViewerModel.ts"));
const atomicProperties = require("../src/data/atomicProperties.json");
const atom = (row, symbol, xAng, yAng = 0, zAng = 0) => ({ row, symbol, label: `${row - 1}-${symbol}`, x: xAng, y: yAng, z: zAng, xAng, yAng, zAng });
const parserBond = (from, to, bondOrder = 1) => ({ from, to, distanceAng: current.distanceBetweenAtoms(from, to), source: "parser", bondOrder });

function randomGeometry(count, seed, symbols = ["C", "H", "O", "N", "S", "Cl", "Br", "I", "Fe", "Dy"]) {
  let state = seed;
  const random = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 2 ** 32; };
  const side = Math.cbrt(count) * 2.1;
  return Array.from({ length: count }, (_, index) => atom(count * 2 - index * 2, symbols[Math.floor(random() * symbols.length)], (random() - .5) * side, (random() - .5) * side, (random() - .5) * side));
}

function separatedChains(count) {
  // Realistic nearest-neighbor density with many independent short chains.
  return Array.from({ length: count }, (_, index) => atom(index + 1, "C", index % 100 * 1.42, Math.floor(index / 100) % 100 * 10, Math.floor(index / 10000) * 10));
}

if (process.argv.includes("--benchmark")) {
  const results = [];
  current.inferDisplayGeometryBonds(separatedChains(500));
  baseline.inferDisplayGeometryBonds(separatedChains(500));
  for (const count of [1000, 3000, 10000, 50000]) {
    const atoms = separatedChains(count);
    let pairVisits = 0;
    forEachMoleculeNeighborPair(atoms, 2.75, () => { pairVisits += 1; });
    const start = performance.now();
    const bonds = current.inferDisplayGeometryBonds(atoms);
    const indexedMs = performance.now() - start;
    let bruteForceMs = null;
    if (count <= 3000) {
      const oldStart = performance.now();
      const oldBonds = baseline.inferDisplayGeometryBonds(atoms);
      bruteForceMs = performance.now() - oldStart;
      assert.deepEqual(bonds, oldBonds);
    }
    assert.equal(bonds.length, count - Math.ceil(count / 100));
    results.push({ atoms: count, bonds: bonds.length, candidatePairs: pairVisits, bruteForcePairs: count * (count - 1) / 2,
      indexedMs: +indexedMs.toFixed(2), bruteForceMs: bruteForceMs === null ? null : +bruteForceMs.toFixed(2), speedup: bruteForceMs === null ? null : +(bruteForceMs / indexedMs).toFixed(1) });
  }
  console.log(JSON.stringify({ benchmark: "Synthetic separated 100-carbon chains; connectivity only, not rendering", results }, null, 2));
} else {
  const test = require("node:test");

  test("spatial candidates retain input order, negative coordinates and exact cell-boundary neighbors", () => {
    const atoms = [atom(19, "C", -Number.EPSILON), atom(2, "C", 2.75), atom(3, "C", -2.75), atom(8, "C", 0), atom(9, "C", 100)];
    const actual = [];
    forEachMoleculeNeighborPair(atoms, 2.75, (from, to) => actual.push([from.row, to.row]));
    const expected = [];
    for (let i = 0; i < atoms.length; i++) for (let j = i + 1; j < atoms.length; j++) {
      if (current.distanceBetweenAtoms(atoms[i], atoms[j]) <= 2.75) expected.push([atoms[i].row, atoms[j].row]);
    }
    assert.deepEqual(actual, expected);
  });

  test("spatial bond inference is identical for dense, sparse and mixed-metal geometries", () => {
    for (const seed of [1, 17, 401, 8001, 104729]) {
      const atoms = randomGeometry(180, seed);
      assert.deepEqual(current.inferDisplayGeometryBonds(atoms), baseline.inferDisplayGeometryBonds(atoms), `seed ${seed}`);
    }
    assert.deepEqual(current.inferDisplayGeometryBonds(separatedChains(503)), baseline.inferDisplayGeometryBonds(separatedChains(503)));
    assert.deepEqual(current.inferDisplayGeometryBonds([]), []);
    assert.deepEqual(current.inferDisplayGeometryBonds([atom(10, "Xx", 0)]), []);
  });

  test("all element pairs retain inclusive cutoffs and metal-metal assignments", () => {
    const symbols = atomicProperties.elements.map(element => element.symbol).concat("Xx");
    for (let i = 0; i < symbols.length; i++) for (let j = i; j < symbols.length; j++) {
      const from = atom(15, symbols[i], -11);
      const to = atom(3, symbols[j], 0);
      const cutoff = inferredBondCutoff(from, to);
      for (const offset of [-1e-9, 0, 1e-9]) {
        to.xAng = to.x = from.xAng + cutoff + offset;
        assert.deepEqual(current.inferDisplayGeometryBonds([from, to]), baseline.inferDisplayGeometryBonds([from, to]), `${symbols[i]}/${symbols[j]} at cutoff ${offset}`);
      }
    }
  });

  test("equal-distance valence ties retain original atom order even when row identities are shuffled", () => {
    const atoms = [atom(20, "C", 0), atom(7, "H", 1), atom(3, "H", -1), atom(40, "H", 0, 1), atom(22, "H", 0, -1), atom(9, "H", 0, 0, 1), atom(31, "H", 0, 0, -1)];
    const bonds = current.inferDisplayGeometryBonds(atoms);
    assert.deepEqual(bonds, baseline.inferDisplayGeometryBonds(atoms));
    assert.equal(bonds.length, 4);
    assert.ok(!bonds.some(bond => bond.from.row === 9 || bond.to.row === 9));
  });

  test("hydrogen, halogen and distant parser contacts retain strengths, limits and ordering", () => {
    const atoms = [atom(1, "O", 0), atom(2, "H", .96), atom(3, "O", 3), atom(4, "Cl", 0, 10), atom(5, "O", 3, 10), atom(6, "C", 0, 20), atom(7, "C", 100, 20)];
    const covalent = [{ ...parserBond(atoms[0], atoms[1]), source: "inferred", bondOrder: null }];
    const parser = [parserBond(atoms[5], atoms[6], .02)];
    const actual = current.buildIntermolecularInteractions(atoms, parser, covalent);
    assert.deepEqual(actual, baseline.buildIntermolecularInteractions(atoms, parser, covalent));
    assert.ok(actual.some(value => value.kind === "hydrogen-bond"));
    assert.ok(actual.some(value => value.kind === "halogen-contact"));
    assert.ok(actual.some(value => value.kind === "bond-order-contact" && value.distanceAng === 100));
    for (const seed of [9, 203, 7727]) {
      const random = randomGeometry(150, seed);
      const bonds = baseline.inferDisplayGeometryBonds(random);
      const sources = bonds.map((bond, index) => ({ ...bond, source: "parser", bondOrder: index % 3 === 0 ? .2 : .3 }));
      const components = current.buildCovalentComponentBonds(random, sources);
      assert.deepEqual(components, baseline.buildCovalentComponentBonds(random, sources));
      assert.deepEqual(current.buildIntermolecularInteractions(random, sources, components), baseline.buildIntermolecularInteractions(random, sources, components));
    }
  });

  test("existing contact display caps remain exact without limiting bond inference", () => {
    const atoms = Array.from({ length: 1200 }, (_, index) => atom(index + 1, "C", index % 2 * 3, Math.floor(index / 2) * 10));
    const contacts = current.buildIntermolecularInteractions(atoms, [], []);
    assert.equal(contacts.length, 160);
    assert.deepEqual(contacts, baseline.buildIntermolecularInteractions(atoms, [], []));
    assert.deepEqual(current.buildIntermolecularInteractions([...atoms, atom(1201, "C", 50000)], [], []), []);
    const crowded = randomGeometry(240, 340);
    const capped = current.buildIntermolecularInteractions(crowded, [], []);
    const counts = new Map();
    for (const contact of capped) for (const row of [contact.from.row, contact.to.row]) counts.set(row, (counts.get(row) || 0) + 1);
    assert.ok([...counts.values()].every(count => count <= 4));
    assert.deepEqual(capped, baseline.buildIntermolecularInteractions(crowded, [], []));
  });

  test("large sparse geometry visits local neighbors and preserves the final atom and bond", () => {
    const atoms = separatedChains(10000);
    let pairs = 0;
    forEachMoleculeNeighborPair(atoms, 2.75, () => { pairs += 1; });
    assert.ok(pairs < atoms.length * 3, `${pairs} candidate pairs`);
    const bonds = current.inferDisplayGeometryBonds(atoms);
    assert.equal(bonds.length, 9900);
    assert.equal(bonds.at(-1).to.row, 10000);
    assert.equal(atoms.length, 10000);
  });

  test("extreme coordinates fall back without losing the original numerical behavior", () => {
    const atoms = [atom(8, "H", 1e30), atom(2, "C", 1e30), atom(6, "Fe", 0), atom(5, "Fe", 2.4), atom(11, "N", NaN)];
    assert.deepEqual(current.inferDisplayGeometryBonds(atoms), baseline.inferDisplayGeometryBonds(atoms));
  });

  test("projection and depth reductions retain fit, empty and degenerate semantics", () => {
    const { projectMoleculeAtoms } = loadModule(path.resolve(__dirname, "../src/modules/moleculeSceneProjection.ts"));
    const { moleculeDepthRange } = loadModule(path.resolve(__dirname, "../src/modules/moleculeRenderPrimitives.tsx"));
    const { coordinateRanges } = loadModule(path.resolve(__dirname, "../src/modules/moleculeReadouts.ts"));
    assert.deepEqual(projectMoleculeAtoms([], "xy", 1040, 660), []);
    assert.deepEqual(moleculeDepthRange([]), { min: 0, span: 1 });
    assert.equal(coordinateRanges([]), "N/A");
    const atoms = [atom(1, "C", 0, 0, 0), atom(2, "C", 2, 4, 6)];
    const projected = projectMoleculeAtoms(atoms, "xy", 1040, 660);
    assert.deepEqual(projected.map(({ x, y, depth }) => ({ x, y, depth })), [{ x: 385, y: 600, depth: -3 }, { x: 655, y: 60, depth: 3 }]);
    assert.deepEqual(moleculeDepthRange(projected), { min: -3, span: 6 });
    assert.deepEqual(projected, projectMoleculeAtoms(atoms, "xy", 1040, 660, undefined, undefined, undefined, undefined, undefined, atoms.map(point => ({ ...point }))));
    const single = projectMoleculeAtoms([atoms[0]], "xy", 1040, 660);
    assert.deepEqual(moleculeDepthRange(single), { min: 0, span: 1 });
    assert.equal(single[0].x, 520);
    assert.equal(single[0].y, 330);
    assert.deepEqual(moleculeDepthRange([{ depth: -0 }, { depth: 0 }]), { min: -0, span: 1 });
    assert.deepEqual(moleculeDepthRange([{ depth: NaN }, { depth: 1 }]), { min: NaN, span: 1 });
  });

  test("150000 atoms project, depth-cue, size and place a dipole without argument-limit overflow", () => {
    const { projectMoleculeAtoms } = loadModule(path.resolve(__dirname, "../src/modules/moleculeSceneProjection.ts"));
    const { moleculeDepthRange } = loadModule(path.resolve(__dirname, "../src/modules/moleculeRenderPrimitives.tsx"));
    const { coordinateRanges } = loadModule(path.resolve(__dirname, "../src/modules/moleculeReadouts.ts"));
    const { projectMoleculeDipoleArrow } = loadModule(path.resolve(__dirname, "../src/modules/MoleculeDipoleVector.tsx"));
    const atoms = Array.from({ length: 150000 }, (_, index) => atom(index + 1, "C", index % 100 * 1.42, Math.floor(index / 100) % 100 * 1.42, Math.floor(index / 10000) * 1.42));
    const projected = projectMoleculeAtoms(atoms, "xy", 1040, 660);
    assert.equal(projected.length, 150000);
    assert.equal(projected.at(-1).atom, atoms.at(-1));
    assert.ok(projected.every(point => [point.x, point.y, point.depth, point.radius].every(Number.isFinite)));
    const depth = moleculeDepthRange(projected);
    assert.ok(Math.abs(depth.span - 19.88) < 1e-12);
    assert.equal(coordinateRanges(atoms), "140.58 x 140.58 x 19.88 Å");
    const arrow = projectMoleculeDipoleArrow({ x: 1, y: 1, z: 0 }, "xy", projected, 1040, 660, Math.SQRT2, 1);
    assert.ok(arrow);
    assert.ok([arrow.start.x, arrow.start.y, arrow.end.x, arrow.end.y, arrow.label.x, arrow.label.y].every(Number.isFinite));
  });
}
