"use strict";
// Published model reuse, mutable caller compatibility and coordinate ownership.
const assert = require("node:assert/strict");
const path = require("node:path");
const test = require("node:test");

function freeze(value) {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    Object.values(value).forEach(freeze);
    Object.freeze(value);
  }
  return value;
}

function payload() {
  return { property_keys: ["geometry", "mayer", "mulliken", "casscf", "nbo"], properties: {
    geometry: { atoms: [{ element: "C", x: 0, y: 0, z: 0 }, { element: "H", x: 1, y: 0, z: 0 }] },
    mayer: { bond_orders: [{ atom_i: 0, symbol_i: "C", atom_j: 1, symbol_j: "H", bond_order: .75 }] },
    mulliken: { atomic_charges: [{ atom_index: 0, element: "C", charge: -.1 }, { atom_index: 1, element: "H", charge: .1 }] },
    casscf: { state_blocks: [{ block_index: 0, multiplicity: 1, roots: [{ root: 0, energy_Eh: -1, relative_energy_eV: 0 }] }] },
    nbo: { cmo_analysis: [{ mo_index: 1, orca_orbital_index: 0 }] }
  } };
}

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { middlewareMode: true } });
  try {
    const { adoptPropertySnapshot, isWorkbenchSnapshot, markWorkbenchSnapshot: mark, memoizeSnapshot } = await server.ssrLoadModule("/src/workbenchModules/snapshotMemo.ts");
    const { evaluateWorkbenchModule: evaluate } = await server.ssrLoadModule("/src/workbenchModules/moduleCapabilities.ts");
    const { collectTableDatasets } = await server.ssrLoadModule("/src/workbenchModules/moduleSelectors.ts");
    const { extractGeometryAtoms, isGeometryTable } = await server.ssrLoadModule("/src/modules/geometryTables.ts");
    const { buildBondOrderSources } = await server.ssrLoadModule("/src/modules/bondOrderSources.ts");
    const { buildChargeSpinSchemes } = await server.ssrLoadModule("/src/modules/ChargeSpinWorkspace.tsx");
    const { buildCasscfScientificStates } = await server.ssrLoadModule("/src/modules/casscfWorkflowModel.ts");
    const { buildNboCmoLookup } = await server.ssrLoadModule("/src/modules/nboCmoModel.ts");
    const { defineWorkbenchModule } = await server.ssrLoadModule("/src/workbenchModules/pluginRuntime.ts");
    const { discoverWorkbenchPlugins } = await server.ssrLoadModule("/src/workbenchModules/pluginDiscovery.ts");
    const published = () => adoptPropertySnapshot(freeze(payload()));
    const context = () => {
      const properties = published();
      return { properties, visibleKeys: properties.property_keys, tables: collectTableDatasets(properties, properties.property_keys),
        job: mark(freeze({ id: "a", warnings: ["printed"] })) };
    };

    await test("publication is explicit and leaves scientific data unchanged", () => {
      const raw = freeze(payload()), before = JSON.stringify(raw);
      assert.equal(isWorkbenchSnapshot(raw), false);
      assert.strictEqual(adoptPropertySnapshot(raw), raw);
      assert.ok(isWorkbenchSnapshot(raw) && isWorkbenchSnapshot(raw.property_keys) && isWorkbenchSnapshot(raw.properties.casscf));
      assert.equal(JSON.stringify(raw), before);
    });

    await test("reference memo handles A/B/A, falsey values, failures and synchronous ownership", () => {
      let calls = 0;
      const build = memoizeSnapshot((a, b) => ({ a, b, call: ++calls }));
      const a = {}, b = {}, first = build(a, null);
      assert.strictEqual(build(a, null), first);
      assert.notStrictEqual(build(a, b), first);
      assert.notStrictEqual(build(a, undefined), first);
      assert.strictEqual(build(a, null), first);
      assert.equal(calls, 3);
      let zeroCalls = 0;
      const zero = memoizeSnapshot(() => { zeroCalls++; return 0; });
      assert.equal(zero(a), 0); assert.equal(zero(a), 0); assert.equal(zeroCalls, 1);
      let failed = true, attempts = 0;
      const retry = memoizeSnapshot(() => { attempts++; if (failed) throw Error("retry"); return undefined; });
      assert.throws(() => retry(a), /retry/); failed = false;
      assert.equal(retry(a), undefined); assert.equal(retry(a), undefined); assert.equal(attempts, 2);
      assert.throws(() => memoizeSnapshot(() => Promise.resolve(1))(a), /synchronous/);
    });

    await test("capabilities reuse each published context and isolate every source/selection key", () => {
      const ctx = context(); let counts = 0, availability = 0;
      const plugin = { cacheCapabilities: true, count: c => { counts++; return c.job.warnings.length; },
        isAvailable: (_c, count) => { availability++; return count > 0; } };
      const first = evaluate(plugin, ctx);
      assert.strictEqual(evaluate(plugin, { ...ctx }), first);
      assert.deepEqual(first, { count: 1, available: true });
      assert.ok(Object.isFrozen(first));
      const alternatives = [
        { ...ctx, job: mark(freeze({ id: "b", warnings: ["one", "two"] })) },
        { ...ctx, properties: published() },
        { ...ctx, visibleKeys: mark(["mayer"]) },
        { ...ctx, tables: mark([]) }
      ];
      alternatives.forEach(other => assert.notStrictEqual(evaluate(plugin, other), first));
      assert.strictEqual(evaluate(plugin, ctx), first);
      assert.equal(counts, 5); assert.equal(availability, 5);
      assert.notStrictEqual(evaluate({ ...plugin }, ctx), first);
    });

    await test("legacy/dynamic plugins and mutable context inputs recompute; failed capabilities retry", () => {
      const ctx = context(); let calls = 0;
      const plugin = { count: () => ++calls };
      assert.equal(evaluate(plugin, ctx).count, 1); assert.equal(evaluate(plugin, ctx).count, 2);
      const cached = { ...plugin, cacheCapabilities: true };
      for (const mutable of [{ ...ctx, job: { ...ctx.job } }, { ...ctx, visibleKeys: [...ctx.visibleKeys] },
        { ...ctx, tables: [...ctx.tables] }, { ...ctx, properties: payload() }]) {
        assert.notEqual(evaluate(cached, mutable).count, evaluate(cached, mutable).count);
      }
      let fail = true, attempts = 0;
      const retry = { cacheCapabilities: true, count: () => { attempts++; if (fail) throw Error("retry capability"); return 0; } };
      assert.throws(() => evaluate(retry, ctx), /retry capability/); fail = false;
      assert.deepEqual(evaluate(retry, ctx), { count: 0, available: false });
      evaluate(retry, ctx); assert.equal(attempts, 2);
      const builtin = defineWorkbenchModule("scf", { count: () => 1, render: () => null });
      assert.equal(builtin.cacheCapabilities, true);
      const extension = { ...builtin, id: "snapshot-probe", cacheCapabilities: false };
      const bundle = value => ({ id: "probe", interfaceContract: "orca-workbench/interface.v1", modules: [value] });
      assert.equal(discoverWorkbenchPlugins({ probe: { WORKBENCH_PLUGIN: bundle(extension) } }, []).length, 1);
      assert.throws(() => discoverWorkbenchPlugins({ probe: { WORKBENCH_PLUGIN: bundle({ ...extension, cacheCapabilities: "yes" }) } }, []), /invalid Workbench/);
    });

    await test("table/coordinate snapshots reuse; mutable selections and standalone geometry stay fresh", () => {
      const p = published(), keys = p.property_keys;
      const tables = collectTableDatasets(p, keys);
      assert.strictEqual(collectTableDatasets(p, keys), tables);
      const table = tables.find(isGeometryTable), atoms = extractGeometryAtoms(table);
      assert.ok(isWorkbenchSnapshot(tables) && isWorkbenchSnapshot(table) && isWorkbenchSnapshot(atoms));
      assert.strictEqual(extractGeometryAtoms(table), atoms);
      const selected = ["geometry"];
      assert.equal(collectTableDatasets(p, selected).length, 1);
      selected.push("mayer"); assert.equal(collectTableDatasets(p, selected).length, 2);
      const mutable = { ...table, rows: table.rows.map(row => ({ ...row })) };
      const before = extractGeometryAtoms(mutable); mutable.rows[1].x = 3;
      assert.equal(before[1].xAng, 1); assert.equal(extractGeometryAtoms(mutable)[1].xAng, 3);
    });

    await test("bond normalization is shared while each coordinate frame retains its own distances", () => {
      const p = published(), before = JSON.stringify(p), table = collectTableDatasets(p, p.property_keys).find(isGeometryTable);
      const a = extractGeometryAtoms(table);
      const b = extractGeometryAtoms(mark({ ...table, rows: table.rows.map((row, i) => ({ ...row, x: i * 2 })) }));
      const base = buildBondOrderSources(p, []), first = buildBondOrderSources(p, a), second = buildBondOrderSources(p, b);
      assert.strictEqual(buildBondOrderSources(p, []), base);
      assert.strictEqual(buildBondOrderSources(p, a), first);
      assert.equal(base[0].rows[0].distanceAng, null);
      assert.equal(first[0].rows[0].distanceAng, 1); assert.equal(second[0].rows[0].distanceAng, 2);
      assert.equal(first[0].rows[0].key, second[0].rows[0].key);
      assert.equal(first[0].rows[0].value, second[0].rows[0].value);
      const mutable = a.map(atom => ({ ...atom }));
      assert.equal(buildBondOrderSources(p, mutable)[0].rows[0].distanceAng, 1);
      mutable[1].x = mutable[1].xAng = 4;
      assert.equal(buildBondOrderSources(p, mutable)[0].rows[0].distanceAng, 4);
      const mismatch = mark(a.map((atom, i) => ({ ...atom, symbol: i ? atom.symbol : "O" })));
      assert.equal(buildBondOrderSources(p, mismatch)[0].rows[0].distanceAng, null);
      assert.equal(JSON.stringify(p), before);
      const legacy = payload(); buildBondOrderSources(legacy, []);
      legacy.properties.mayer.bond_orders[0].bond_order = 0;
      assert.equal(buildBondOrderSources(legacy, [])[0].rows[0].value, 0);
    });

    await test("population sources are coordinate independent and mutable tables are not cached", () => {
      const p = published();
      const first = buildChargeSpinSchemes(p, [], []);
      assert.strictEqual(buildChargeSpinSchemes(p, [], [{ row: 999, symbol: "O" }]), first);
      const tables = collectTableDatasets(p, p.property_keys);
      assert.strictEqual(buildChargeSpinSchemes(p, tables), buildChargeSpinSchemes(p, tables));
      const mutable = [...tables];
      assert.notStrictEqual(buildChargeSpinSchemes(p, mutable), buildChargeSpinSchemes(p, mutable));
      const legacy = payload(); buildChargeSpinSchemes(legacy, []);
      legacy.properties.mulliken.atomic_charges[0].charge = -.7;
      assert.ok(buildChargeSpinSchemes(legacy, []).some(scheme => scheme.rows.some(row => row.value === -.7)));
    });

    await test("CASSCF/CMO projections retain source revisions and standalone mutation compatibility", () => {
      const p = published(), cas = p.properties.casscf, nbo = p.properties.nbo;
      const first = buildCasscfScientificStates(cas), lookup = buildNboCmoLookup(nbo);
      assert.strictEqual(buildCasscfScientificStates(cas), first);
      assert.strictEqual(buildNboCmoLookup(nbo), lookup);
      assert.equal(first[0].absoluteEnergyEh, -1); assert.ok(lookup[""].has(0));
      const newer = payload(); newer.properties.casscf.state_blocks[0].roots[0].energy_Eh = -2;
      adoptPropertySnapshot(freeze(newer));
      assert.equal(buildCasscfScientificStates(newer.properties.casscf)[0].absoluteEnergyEh, -2);
      assert.strictEqual(buildCasscfScientificStates(cas), first);
      const legacy = payload(); buildCasscfScientificStates(legacy.properties.casscf); buildNboCmoLookup(legacy.properties.nbo);
      legacy.properties.casscf.state_blocks[0].roots[0].energy_Eh = -3;
      legacy.properties.nbo.cmo_analysis.push({ mo_index: 3, orca_orbital_index: 2 });
      assert.equal(buildCasscfScientificStates(legacy.properties.casscf)[0].absoluteEnergyEh, -3);
      assert.ok(buildNboCmoLookup(legacy.properties.nbo)[""].has(2));
    });
  } finally { await server.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
