# Parser and Workbench repair, 31 October 2026

The active checkout mixed an older parser with a later Workbench and synchronization copies containing newer implementations. The repaired canonical modules restore the matching parser, writer and CLI contracts; original versions were backed up before edits and synchronization copies were retained.

## Changes

- Plugin discovery and test collection exclude synchronization-copy modules. Wheels omit those Python modules and include the Workbench launchers, runtime extras and built frontend.
- CASSCF/NEVPT2 joins use root, multiplicity and available calculation/method/block identity. Ambiguous matches remain explicit; QD mixing does not inherit an unreported CASSCF correspondence.
- Convergence evidence and transition tables stop at their calculation/method boundaries. Missing confirmation remains distinct from explicit failure.
- TDDFT energy, root and density records are bounded to their own optimization cycle. The matching trajectory and writer contracts are restored.
- Kabsch alignment uses the rotation appropriate to row-vector coordinates. Optimization and scan detection search the complete output.
- Scan geometries require a unique printed step association and complete coordinates; missing/reordered frames cannot shift later steps.
- SCF iteration histories, final NBO-block selection, shared batch naming and bounded CLI comparison memory are restored from the reviewed later implementation.
- CLI and Workbench exports reserve an unused name for the whole requested output family. Existing JSON/native sidecars, CSV folders, Markdown/HDF5 exports and comparison reports are preserved. Concurrent exporters using this reservation mechanism cannot choose the same name. Direct writer API calls retain their exact-path semantics.

## Repeating real-output checks

Keep the private input selection outside the repository as a JSON array of absolute output paths. Run:

```text
python tools/validate_real_outputs.py --files-from <private-selection.json> --report <fresh-report.json>
```

The tool reads selected inputs, invokes the Workbench parser service with exports disabled, and checks results against independently observed printed energies, coordinates, SCF counts, TDDFT cycle records, frequency/spectral rows, scan geometry identities and matched NEVPT2 rows. It retains parser warnings and records incomplete-output rejection separately. It does not run ORCA or assess physical validity.

Ordinary regression commands:

```text
python -m pytest -q
cd orca_workbench/web
npm run build
npm run test:job-details
```

Third-party pytest/Pydantic plugin loading was disabled for the broad validation run to avoid unrelated environment metadata delays; focused normal-startup tests also run without those settings. No parser bootstrap bypass is needed.

## Observed validation

- Broad Python run: 632 passed, one optional fixture test skipped, 943.53 seconds. It started before the final scan/TDDFT boundary additions; 38 targeted checks over the final code passed afterward, including standard startup.
- Separate ordinary-import/API checks: seven passed, without disabling environment plugins or bypassing parser bootstrap.
- Read-only selection of 14 real D: outputs: 13 completed outputs parsed and one incomplete output rejected as expected. Independent checks matched 2,300 printed values/identities, including 200 NEVPT2 root energies across two CASSCF outputs. Repeated supplementary checks are not added to these totals. Warnings from the original calculations and parser ambiguity notes are retained.
- Real HTTP/API jobs: optimization and CASSCF parsed, properties/snapshots/provenance serialized, and a pre-existing JSON sentinel was preserved during export. Two repeated command-line runs also preserved the original and prior exports.
- Frontend production build and job-details browser regression passed. The existing large-bundle warning remains.
- The current wheel was built with fresh metadata, unpacked outside the checkout, imported and exercised through backend health and frontend serving. It contains neither synchronization copies nor raw scientific outputs.
- Byte compilation, whitespace checking and tracked-private-artifact guard passed.

These checks validate the named software behavior on selected inputs. They do not establish physical validity, exhaustive archive coverage, native field accuracy or scientific artifact approval. No electronic-structure calculation was started.
