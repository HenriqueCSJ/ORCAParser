// Actual SCF workspace analysis over the parser's independently scoped sections.
const assert = require("node:assert/strict");
const path = require("node:path");

function fixture() {
  const block = (block_index, energies, algorithm, line_start, convergence_signal, events) => {
    const rows = energies.map((energy_Eh, index) => ({ iteration: index + 1, energy_Eh, delta_Eh: index ? energy_Eh - energies[index - 1] : null, rms_density_change: 0.01 / (index + 1), max_density_change: 0.02 / (index + 1), algorithm, line: line_start + index }));
    return { block_index, line_start, line_end: line_start + 20, cycles: rows.length, algorithms: [algorithm], convergence_signal, events, rows, final_row: rows.at(-1) };
  };
  const blocks = [block(1, [-10, -11], "DIIS", 10, "Early check signals convergence", []), block(2, [-20, -22, -23], "SOSCF", 50, "Final check signals convergence", [{ event: "TRAH final-block-only event", after_iteration: 2, line: 60 }])];
  return {
    scf_iteration_blocks: blocks,
    scf_iterations: blocks[1].rows,
    scf_algorithm_events: blocks[1].events,
    scf_algorithm_summary: { block_count: 2, final_block_index: 2, final_iteration: 3, algorithms: ["SOSCF"], convergence_signal: "Final check signals convergence" },
    scf_cycles: 3,
    final_single_point_energy_Eh: -999,
    total_energy_Eh: -998,
    electronic_energy_Eh: -1000,
    nuclear_repulsion_Eh: 2,
    dft_components: { N_alpha: 5, N_beta: 4, E_xc_Eh: -7 },
    s_squared: 9,
    spin_contamination: 8,
    scf_convergence: { last_energy_change: 1e-12, energy_tolerance: 1e-6, last_max_density_change: 1e-10, max_density_tolerance: 1e-5 }
  };
}

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { middlewareMode: true } });
  try {
    const { buildScfSelectedAnalysis } = await server.ssrLoadModule("/src/modules/ScfWorkspace.tsx");
    const { buildScfFileFinalRows, resolveScfBlockData } = await server.ssrLoadModule("/src/modules/scfBlockModel.ts");
    const scf = fixture();
    const early = buildScfSelectedAnalysis(scf, 1);
    const protocol = early.wavefunctionProtocolManifest;
    assert.deepEqual(early.scope, { kind: "iteration-block", blockIndex: 1, parserFinalBlockIndex: 2, lineStart: 10, lineEnd: 30, finalFileSectionsAssociated: false });
    assert.deepEqual(early.events, [], "An empty event list in the earlier block must not borrow final-block events");
    assert.deepEqual(early.thresholdRows, [], "Global last SCF CONVERGENCE is not associated with the earlier block");
    assert.deepEqual(early.dft, {});
    assert.equal(early.selectedScf.final_single_point_energy_Eh, undefined);
    assert.equal(early.selectedScf.spin_contamination, undefined);
    assert.equal(protocol.energy.lastIterationEnergyEh, -11);
    for (const key of ["finalEnergyEh", "totalEnergyEh", "electronicEnergyEh", "nuclearRepulsionEh", "closureEh"]) assert.equal(protocol.energy[key], null, key);
    assert.equal(protocol.spin.sSquared, null);
    assert.equal(protocol.spin.spinContamination, null);
    assert.equal(protocol.spin.nAlpha, null);
    assert.equal(protocol.convergence.signal, "Early check signals convergence");
    assert.equal(protocol.convergence.cycles, 2);
    assert.equal(protocol.convergence.thresholdStatus, "not-reported");
    assert.equal(protocol.algorithm.path, "DIIS");
    assert.equal(protocol.algorithm.usedTrah, false);
    assert.equal(protocol.trace.rowCount, 2);
    assert.deepEqual(early.downstreamHandoffManifest.scope, early.scope);
    assert.equal(early.downstreamHandoffManifest.counts.pass, 0);
    const thresholdEvidence = early.qualityGate.evidence.find(row => row.key === "thresholds");
    assert.equal(thresholdEvidence.status, "missing");
    assert.match(thresholdEvidence.detail, /not reported/);

    const final = buildScfSelectedAnalysis(scf, 2);
    assert.equal(final.wavefunctionProtocolManifest.energy.lastIterationEnergyEh, -23);
    assert.equal(final.wavefunctionProtocolManifest.energy.finalEnergyEh, null, "The last block index alone does not associate independent last-section queries");
    assert.deepEqual(final.thresholdRows, []);
    assert.equal(final.wavefunctionProtocolManifest.spin.spinContamination, null);
    assert.equal(final.wavefunctionProtocolManifest.convergence.signal, "Final check signals convergence");
    assert.deepEqual(final.wavefunctionProtocolManifest.algorithm.events.map(({ blockIndex, iteration, line }) => ({ blockIndex, iteration, line })), [{ blockIndex: 2, iteration: 2, line: 60 }]);
    const globalRows = buildScfFileFinalRows(scf);
    assert.equal(globalRows.find(row => row.field === "final_single_point_energy_Eh").value, -999);
    assert.equal(globalRows.find(row => row.field === "scf_convergence.energy_tolerance").value, 1e-6);
    assert.ok(globalRows.every(row => /association not reported/.test(row.scope)));
    assert.ok(!globalRows.some(row => row.field.startsWith("scf_iteration")));

    const interrupted = fixture();
    delete interrupted.scf_iteration_blocks[0].cycles;
    delete interrupted.scf_iteration_blocks[0].convergence_signal;
    const interruptedAnalysis = buildScfSelectedAnalysis(interrupted, 1);
    assert.equal(interruptedAnalysis.wavefunctionProtocolManifest.convergence.cycles, null);
    assert.equal(interruptedAnalysis.qualityGate.evidence.find(row => row.key === "convergence").status, "missing", "Iteration count and the final block marker cannot certify a block without its own convergence marker");

    const legacy = fixture();
    delete legacy.scf_iteration_blocks;
    const legacyAnalysis = buildScfSelectedAnalysis(legacy, null);
    assert.equal(legacyAnalysis.scope.kind, "file-summary");
    assert.equal(legacyAnalysis.scope.blockIndex, null);
    assert.equal(legacyAnalysis.activeBlock, null, "A legacy trace must not invent a block 1 identity");
    assert.ok(legacyAnalysis.rows.every(row => row.blockIndex === 2), "The legacy trace retains its actual parser summary block identity");
    assert.equal(legacyAnalysis.wavefunctionProtocolManifest.energy.finalEnergyEh, -999);
    assert.equal(legacyAnalysis.thresholdRows.length, 2);
    assert.equal(legacyAnalysis.wavefunctionProtocolManifest.convergence.thresholdStatus, "within-reported-tolerances");
    delete legacy.scf_convergence;
    const missing = buildScfSelectedAnalysis(legacy, null);
    assert.equal(missing.wavefunctionProtocolManifest.convergence.thresholdStatus, "not-reported");
    assert.equal(missing.qualityGate.evidence.find(row => row.key === "thresholds").status, "missing");
    assert.equal(missing.downstreamHandoffManifest.counts.pass, 0);
    assert.deepEqual(resolveScfBlockData(scf, 999).data, {});
    console.log("PASS: earlier/final SCF blocks retain local trace, convergence marker, event source and scope; unassociated energy/threshold/spin/DFT data remain file-level; unknown thresholds and interrupted blocks cannot pass; legacy file-summary scope remains explicit.");
  } finally { await server.close(); }
}

module.exports = { fixture };
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
