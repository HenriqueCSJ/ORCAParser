# Workbench Home and the Compound workflow direction

Date: 2026-09-18. Status: Home implemented; input generation and visual workflow authoring are proposed, not implemented.

Visual acceptance update: the user rejected this Home as "ugly, bland and boring".
Three new static Home concepts were delivered in displayed order: Night Workshop,
Cobalt Desk, Copper Studio, preserved under ignored `output/home-concepts-2026-09-18/`.
All three concepts were subsequently rejected. The user explicitly requested
that drastic changes be set aside and the existing screen be made more pleasant
with icons and hints. The resulting incremental polish retains the layout and
actions: Lucide icons, restrained blue/green/violet icon backgrounds, clearer
file-format labels and visible help, softer card edges and hover/focus feedback,
a more useful empty-session message and accessible link cues. Visible hints are
associated with actions using `aria-describedby`; decorative icons are hidden
from assistive technology. Reduced-motion preferences are respected.

The icon dependency is pinned to `lucide-react` 1.47.0; only the used icons are
imported. See [Lucide React documentation](https://lucide.dev/guide/react).
Root verified the rebuilt app at the normal desktop viewport and 390px width,
the path disclosure/help, lack of horizontal document overflow at 390px, and no
browser console errors. Build passed with the existing bundle warning. The
package audit reports seven advisories in existing development/build packages;
none names Lucide. Dependency upgrades outside the icon addition were not made.
No application logic, parser, scientific viewer, or calculation behavior changed
in this polish pass; no new tests or calculations were introduced.

Visual acceptance remains for the user to judge. The rejected options are
historical references only, and no visual-option selection is pending. Full
continuity: Obsidian `2026-09-18 ORCAParser2 Home visual alternatives` and
`2026-09-18 ORCAParser2 Home icons and hints polish`.

Polish-turn roster: `/root` (implementation, live checks and documentation;
complete; 1 worker) and `/root/home_polish_review` (advisory copy/accessibility
review; complete; 0 workers), both observed `gpt-6-astra`, family `other`, effort
`ultra`. Worker start registration was verified.

## Product intent

Workbench should support a scientist's calculation lifecycle: prepare, connect, inspect, and reuse. The immediate change gives existing analysis features an intentional entry point. The longer-term direction is a visual input/workflow authoring area inspired by MySQL Workbench's canvas interaction, with ORCA Compound as an export target.

The previous startup entered the Densities module because it was the only available module without a selected calculation. The nominal welcome canvas was consequently bypassed. The new Home sits outside analysis-module selection.

## Delivered Home

- Open one or more ORCA output files, or recursively discover outputs in a folder, through the existing native picker/backend paths.
- Open the existing field viewer without first loading an output.
- Open local paths through an expandable form; retain the existing sample-loading action.
- Return to the active workspace or open a calculation from the current batch. The current workspace stays mounted while Home is visible, preserving its local controls and selections.
- Show the planned input/workflow builder separately, with an expandable explanation and links to the official manual. There is no nonfunctional builder button.
- Prevent overlapping intake submissions while discovery, picker, or batch-start requests are pending; preserve the selection if a native picker is cancelled. Announce status messages and move keyboard focus when switching Home/workspace.

The current session is the current in-memory batch, not persistent project storage or a history of every import. A subsequent import replaces the batch; page reload starts a new frontend session. Saved projects and reliable reopening need their own data model. The UI explicitly describes the reload boundary.

Implementation: `orca_workbench/web/src/modules/WorkbenchHome.tsx`, shell integration in `App.tsx`, and existing-theme styles in `workbenchTheme.css`. The legacy broad smoke test's intake selector now follows the Home path form. No parsing, field mathematics, renderer, or calculation-execution behavior was changed.

## What the ORCA 6.1 documentation establishes

Compound can be inline or called from an external `.cmp` file. Calculation blocks accept ordinary ORCA inputs and variable substitution; steps are numbered from 1. Geometry may be supplied explicitly, inherited, or read from another step. Processor count and MaxCore belong to the outer input and are ignored inside steps. This supports a shared workflow resource profile and explicit generated step names. [Manual §8.2](https://www.faccts.de/docs/orca/6.1/manual/contents/workflowsautomatization/compound.html)

`NewStep`/`StepEnd` are the preferred delimiters. `Read_Geom` selects geometry; `ReadMOs` selects orbitals from a prior step. `ReadProperty` reads named values and can report absence; an explicit filename overrides the step selector. Arrays, matrices, expressions, inclusive integer loops, conditions, and program-flow commands are documented. Nested Compound blocks are prohibited. The reviewed reference does not establish user-defined subroutines or workflow checkpoint/resume. [Manual §8.3](https://www.faccts.de/docs/orca/6.1/manual/contents/workflowsautomatization/compounddetails.html)

The examples include scans, numerical polarizabilities, gradient extrapolation, multireference work, and an iterative optimization that checks frequencies before deciding whether to adjust the geometry and repeat. Some examples depend on external utilities or Unix shell commands. [Manual §8.4](https://www.faccts.de/docs/orca/6.1/manual/contents/workflowsautomatization/compound_examples.html)

There is a documentation discrepancy: §8.2 describes forwarding an outer simple-input line, whereas the tutorial says the simple-input keyword feature is no longer supported. Generate explicit method settings inside steps and verify them against the selected ORCA version before promising support. [Compound tutorial](https://www.faccts.de/docs/orca/6.1/tutorials/workflows/compound.html)

These are documentation findings, not executed validation of generated inputs. No Compound input or quantum-chemistry calculation was generated or run in this iteration.

## Proposed product architecture

These are design recommendations, not claims about existing Workbench or automatic ORCA behavior.

1. **One input editor first.** A geometry source, charge/multiplicity, method/basis, calculation task, resources, validation messages, and readable ORCA input preview. Support expert edits without silently claiming that arbitrary text can round-trip into forms.
2. **A calculation canvas.** A node library on the left, connected steps in the centre, selected-step settings on the right, and script preview in a resizable lower panel. Provide click/keyboard alternatives to dragging. Initial scope: geometry, optimization, frequencies, single point, and a property result.
3. **Explicit connections.** Separate execution order from geometry, orbital, and property links. A line must identify what is transferred; changing visual positions must not change step identity. Reject missing inputs and invalid connections with node-local explanations.
4. **A compiler between canvas and Compound.** Save a versioned workflow document with stable node IDs, parameters, typed connections, and structured control blocks. Validate it, establish execution order, then emit readable `.inp`/`.cmp` text with a node-to-step mapping. The graph is the authoring source; generated text is an export. Arbitrary script import is a separate future feature.
5. **Structured complexity.** Add bounded loop and decision containers after simple chains work. Reusable visual groups can expand during generation. An unrestricted cyclic graph would leave execution semantics ambiguous; a basic acyclic dependency graph cannot express every documented Compound workflow.
6. **Results return to their steps.** Retain generated names and node/step identities so ORCA Parser can normalize returned outputs and Workbench can associate analyses with their originating calculation. All ORCA text extraction stays in `orca_parser`.

The first useful workflow is geometry, optimization, frequencies, a higher-level single point, then extraction of selected results. A later frequency decision could rerun optimization under a user-defined bounded policy. This is a candidate authoring template, not a universally valid chemistry protocol.

An exportable workflow is the first delivery target. Running ORCA, cluster submission, distributed scheduling, caching, retry policies, and restart/resume require separate explicit implementations. A canvas does not supply them automatically. Method/state compatibility and missing-property checks must precede any execution integration. File paths, unique names, version differences, and external-command portability need validation before complex templates are offered.

## Verification and remaining limits

The frontend production build passes, with the existing large-bundle warning. Root inspected the actual served Home at desktop and 390-pixel width, opened the empty field viewer, verified a control survived Home/Return, and opened one retained output through the Home path form. Current-session population and return navigation were checked. The independent source review identified focus handoff, which was repaired.

Native Windows picker interaction and full cross-module/browser automation were not rerun in this iteration. The broad smoke script was updated and syntax-checked, not executed. Scientific calculations, generated Compound execution, persistent project restore, and scientific figure approval are outside this checkpoint.

## Agent roster

All identities below were runtime-observed; worker starts were confirmed in the permanent identity ledger.

- `/root`: `gpt-6-astra`, family `other`, effort `ultra`; product decisions, implementation, source verification, browser checks, documentation and Obsidian sync; completed; 2 workers.
- `/root/compound_research`: `gpt-6-astra`, family `other`, effort `ultra`; advisory official ORCA 6.1 research; completed; 0 workers.
- `/root/home_review`: `gpt-6-astra`, family `other`, effort `ultra`; advisory source review of Home, lifecycle, accessibility, and responsive rules; completed; 0 workers.
