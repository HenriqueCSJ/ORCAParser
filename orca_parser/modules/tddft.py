"""
Module for TDDFT/CIS excited-state parsing.

Extracts:
  - %tddft / %cis input settings from the echoed input block
  - Excited-state manifolds and per-state excitation amplitudes
  - Natural transition orbital (NTO) blocks
  - Absorption and CD spectra tables via the shared ORCA spectrum parser
  - CIS/TDDFT total-energy summary
  - Excited-state geometry-optimization targets and root-follow metadata
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..job_family_registry import CalculationFamilyPlugin
from ..output.csv_section_registry import TDDFT_CSV_SECTION_PLUGIN
from ..output.markdown_section_registry import TDDFT_MARKDOWN_SECTION_PLUGIN
from ..parser_section_plugin import ParserSectionAlias, ParserSectionPlugin
from ..plugin_bundle import PluginBundle, PluginMetadata
from ..render_options import RenderOptions
from ..source_index import SourceMarker
from .base import BaseModule
from .spectrum_parser import (
    SPECTRUM_TABLES,
    parse_spectrum_row,
    parse_spectrum_table,
    split_state_label,
)
from .transition_orbitals import (
    build_orbital_pair_dict,
    parse_natural_transition_orbitals,
    split_orbital_label,
)


_HARTREE_TO_EV = 27.211386245988
# Keep this tolerance intentionally small: it is meant to link the NTO block
# back to the corresponding TDDFT root for the same printed state, not to
# "fix" ORCA numbering by aggressively rematching nearby roots.
_NTO_ENERGY_MATCH_TOLERANCE_EV = 0.005
_SIGNIFICANT_TRANSITION_WEIGHT_THRESHOLD = 0.10
_SIGNIFICANT_NTO_OCCUPATION_THRESHOLD = 0.10
_MINIMUM_RECOMMENDED_ROOT_COUNT = 5
_TRAJECTORY_NEAR_DEGENERACY_EV = 0.10
_TRAJECTORY_STATE_MIXING_EV = 0.15
_TRAJECTORY_BRIGHT_OSCILLATOR_STRENGTH = 0.05
_TRAJECTORY_FOSC_JUMP_ABS = 0.10
_TRAJECTORY_FOSC_JUMP_FACTOR = 2.0
_TRAJECTORY_WAVELENGTH_SHIFT_NM = 5.0


class TDDFTModule(BaseModule):
    """Parses TDDFT/TDA/CIS excited-state output."""

    name = "tddft"

    _INPUT_BLOCK_START_RE = re.compile(r"^\|\s*\d+>\s*%(tddft|cis)\b", re.I)
    _INPUT_LINE_RE = re.compile(
        r"^\|\s*\d+>\s*([A-Za-z][\w-]*)\s*(?:=)?\s*(.+?)\s*$"
    )
    _INPUT_END_RE = re.compile(r"^\|\s*\d+>\s*end\b", re.I)

    _EXCITED_STATES_HEADER_RE = re.compile(
        r"^\s*(?P<method>(?:TD-DFT|CIS)(?:/[A-Za-z0-9-]+)?)\s+EXCITED STATES"
        r"(?:\s+\((?P<manifold>[^)]+)\))?\s*$",
        re.I,
    )
    _PRINT_THRESHOLD_RE = re.compile(
        r"printed if larger than\s+([-\d.eE+]+)", re.I
    )
    _STATE_RE = re.compile(
        r"^\s*STATE\s+(?P<state>\d+)\s*:\s*E=\s*(?P<energy_au>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s+au"
        r"\s+(?P<energy_ev>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s+eV"
        r"\s+(?P<energy_cm1>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s+cm\*\*-1"
        r"(?:\s+<S\*\*2>\s*=\s*(?P<s_squared>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?))?"
        r"(?:\s+Sym:\s*(?P<symmetry>\S+))?"
        r"(?:\s+Mult\s+(?P<multiplicity>\d+))?",
        re.I,
    )
    _EXCITATION_RE = re.compile(
        r"^\s*(?P<from_orbital>\d+[A-Za-z]+)\s*->\s*(?P<to_orbital>\d+[A-Za-z]+)\s*:\s*"
        r"(?P<weight>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)"
        r"(?:\s*\(c=\s*(?P<coefficient>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\))?",
        re.I,
    )

    _NTO_HEADER_RE = re.compile(
        r"^\s*NATURAL TRANSITION ORBITALS FOR STATE\s+(?P<state>\d+)\s*$",
        re.I,
    )
    _NTO_FILE_RE = re.compile(
        r"Natural Transition Orbitals were saved in\s+(\S+)", re.I
    )
    _NTO_THRESHOLD_RE = re.compile(
        r"Threshold for printing occupation numbers\s+([-\d.eE+]+)", re.I
    )
    _NTO_ENERGY_RE = re.compile(
        r"^\s*E=\s*(?P<energy_au>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s+au"
        r"\s+(?P<energy_ev>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s+eV"
        r"\s+(?P<energy_cm1>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s+cm\*\*-1",
        re.I,
    )
    _NTO_PAIR_RE = re.compile(
        r"^\s*(?P<from_orbital>\d+[A-Za-z]+)\s*->\s*(?P<to_orbital>\d+[A-Za-z]+)\s*:\s*n=\s*"
        r"(?P<occupation>[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)",
        re.I,
    )

    _CENTER_OF_MASS_RE = re.compile(
        r"Center of mass\s*=\s*\(\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\s*\)",
        re.I,
    )
    _ANALYTIC_GRADIENT_RE = re.compile(
        r"WARNING:\s*\((?:CIS/TDDFT|TDDFT/CIS)\)\s*:\s*Analytic excited state gradients requested",
        re.I,
    )
    _GEOM_OPT_CYCLE_RE = re.compile(
        r"(?:GEOMETRY\s+OPTIMIZATION\s+CYCLE|OPTIMIZATION\s+CYCLE)\s+(\d+)",
        re.I,
    )
    _GEOM_OPT_CYCLE_MARKER = SourceMarker("tddft:geometry_cycle", _GEOM_OPT_CYCLE_RE)
    _SOURCE_MARKERS = (_GEOM_OPT_CYCLE_MARKER,)
    _FOLLOW_IROOT_RE = re.compile(r"Follow IRoot\s+\.+\s+(\S+)", re.I)
    _ROOT_FOLLOW_OVERLAP_RE = re.compile(
        r"Largest overlap:\s*(?:\.{3}\s*)?([-\d.eE+]+)",
        re.I,
    )
    _ROOT_FOLLOW_RATIO_RE = re.compile(
        r"Ratio second largest/largest:\s*(?:\.{3}\s*)?([-\d.eE+]+)",
        re.I,
    )
    _STATE_OF_INTEREST_RE = re.compile(r"State of interest\s+\.+\s+(\d+)", re.I)
    _BLOCK_IROOT_RE = re.compile(r"^\s*IROOT\s+(\d+)\s*$", re.I)
    _INPUT_ELECTRON_DENSITY_RE = re.compile(
        r"Input electron density\s+\.+\s+(\S+)",
        re.I,
    )
    _CISPRE_JOB_TITLE_RE = re.compile(
        r"Job title:\s+ORCA Job:\s+(.+)$",
        re.I,
    )
    _ROOT_UPDATE_RE = re.compile(
        r"The IROOT now is:\s*(?:\.{3}\s*)?(\d+)",
        re.I,
    )
    _EXCITED_STATE_GRADIENT_DONE_RE = re.compile(
        r"EXCITED STATE GRADIENT DONE",
        re.I,
    )
    _TOTAL_ENERGY_HEADER = "CIS/TD-DFT TOTAL ENERGY"
    _TOTAL_SCF_RE = re.compile(r"E\(SCF\)\s*=\s*([-\d.]+)\s+Eh", re.I)
    _TOTAL_DELTA_RE = re.compile(
        r"DE\(([^)]+)\)\s*=\s*([-\d.]+)\s+Eh(?:\s+\(Root\s+(\d+)\))?",
        re.I,
    )
    _TOTAL_ENERGY_RE = re.compile(r"E\(tot\)\s*=\s*([-\d.]+)\s+Eh", re.I)
    _MAX_MEMORY_RE = re.compile(
        r"Maximum memory used throughout the entire .*?:\s*([-\d.]+)\s*MB",
        re.I,
    )

    _SPECTRUM_TABLES = SPECTRUM_TABLES

    def parse(self, lines):
        self.source_index_for(lines, self._SOURCE_MARKERS)
        data: Dict[str, Any] = {}

        input_blocks = self._parse_input_blocks(lines)
        if input_blocks:
            data["input_blocks"] = input_blocks
            if len(input_blocks) == 1:
                data["input"] = input_blocks[0]

        excited_state_blocks = self._parse_excited_state_blocks(lines)
        if excited_state_blocks:
            # Preserve ORCA root numbering and add a separate energy-based view.
            self._annotate_excited_state_energy_ranks(excited_state_blocks)
            self._annotate_significant_transitions(excited_state_blocks)
            data["excited_state_blocks"] = excited_state_blocks
            data["excited_states"] = [
                state
                for block in excited_state_blocks
                for state in block.get("states", [])
            ]
            final_blocks = self._final_excited_state_blocks(excited_state_blocks)
            data["final_excited_state_blocks"] = final_blocks
            data["final_excited_state_block"] = (
                self._select_primary_final_state_block(
                    final_blocks,
                    input_blocks=input_blocks,
                )
                or excited_state_blocks[-1]
            )

        total_energy_blocks = self._parse_total_energy_blocks(lines)
        has_tddft_context = self._has_tddft_cis_context(
            lines=lines,
            input_blocks=input_blocks,
            excited_state_blocks=excited_state_blocks,
            total_energy_blocks=total_energy_blocks,
        )

        nto_states = self._parse_nto_states(lines) if has_tddft_context else []
        if nto_states:
            # NTO sections also carry ORCA root labels. Annotate them against the
            # final excited-state block so downstream code can see both:
            #   1. ORCA root identity (`state`)
            #   2. energy ordering (`energy_rank`)
            # plus a consistency diagnostic for suspicious files.
            self._annotate_nto_state_matches(
                nto_states,
                excited_state_blocks[-1].get("states", []) if excited_state_blocks else [],
            )
            self._annotate_significant_nto_pairs(nto_states)
            data["nto_states"] = nto_states

        spectra, spectra_history = (
            self._parse_spectra(lines) if has_tddft_context else ({}, [])
        )
        if spectra_history:
            self._annotate_spectrum_transition_assignments(
                spectra_history=spectra_history,
                excited_state_blocks=excited_state_blocks,
                nto_states=nto_states,
            )
        if spectra:
            data["spectra"] = spectra
        if spectra_history:
            data["spectra_history"] = spectra_history

        if total_energy_blocks:
            data["total_energy_blocks"] = total_energy_blocks
            data["total_energy"] = total_energy_blocks[-1]

        excited_state_optimization = self._parse_excited_state_optimization(
            lines=lines,
            input_blocks=input_blocks,
            excited_state_blocks=excited_state_blocks,
            total_energy_blocks=total_energy_blocks,
        )
        if excited_state_optimization:
            data["excited_state_optimization"] = excited_state_optimization

        if not data:
            return None

        trajectory = self._build_tddft_trajectory(
            input_blocks=input_blocks,
            excited_state_blocks=excited_state_blocks,
            spectra_history=spectra_history,
            total_energy_blocks=total_energy_blocks,
            excited_state_optimization=excited_state_optimization,
        )
        if trajectory:
            data["trajectory"] = trajectory

        summary = self._build_summary(
            input_blocks=input_blocks,
            excited_state_blocks=excited_state_blocks,
            nto_states=nto_states,
            spectra=spectra,
            total_energy_blocks=total_energy_blocks,
            trajectory=trajectory,
        )
        if excited_state_optimization:
            summary.update(
                {
                    "iroot": excited_state_optimization.get("target_root"),
                    "irootmult": excited_state_optimization.get("target_multiplicity"),
                    "followiroot": excited_state_optimization.get("followiroot"),
                    "target_state_label": excited_state_optimization.get("target_state_label"),
                }
            )
        if summary:
            data["summary"] = summary

        return data

    def _parse_input_blocks(self, lines: List[str]) -> List[Dict[str, Any]]:
        input_end = self.find_line(lines, "****END OF INPUT****")
        if input_end == -1:
            input_end = len(lines)

        blocks: List[Dict[str, Any]] = []
        i = 0
        while i < input_end:
            start_match = self._INPUT_BLOCK_START_RE.match(lines[i])
            if not start_match:
                i += 1
                continue

            block_name = start_match.group(1).lower()
            block: Dict[str, Any] = {
                "block": block_name,
                "settings": {},
                "raw_lines": [],
            }

            j = i + 1
            while j < input_end:
                line = lines[j]
                if self._INPUT_END_RE.match(line):
                    break
                block["raw_lines"].append(line.strip())
                line_match = self._INPUT_LINE_RE.match(line)
                if line_match:
                    key = line_match.group(1).lower()
                    value = self._parse_scalar(line_match.group(2))
                    block["settings"][key] = value
                j += 1

            blocks.append(block)
            i = j + 1

        return blocks

    def _parse_excited_state_blocks(self, lines: List[str]) -> List[Dict[str, Any]]:
        blocks: List[Dict[str, Any]] = []
        block_index = 0
        i = 0

        while i < len(lines):
            header_match = self._EXCITED_STATES_HEADER_RE.match(lines[i].strip())
            if not header_match:
                i += 1
                continue

            block: Dict[str, Any] = {
                "block_index": block_index,
                "method": header_match.group("method").upper(),
                "manifold": header_match.group("manifold"),
                "header": lines[i].strip(),
                "line_start": i + 1,
                "states": [],
            }
            block.update(self._step_metadata(lines, i))

            print_threshold = self._find_print_threshold(lines, i + 1, i + 8)
            if print_threshold is not None:
                block["print_threshold"] = print_threshold

            current_state: Optional[Dict[str, Any]] = None
            j = i + 1
            while j < len(lines):
                line = lines[j]
                stripped = line.strip()

                if j != i and self._EXCITED_STATES_HEADER_RE.match(stripped):
                    break
                if self._is_excited_state_boundary(stripped):
                    break

                state_match = self._STATE_RE.match(line)
                if state_match:
                    if current_state is not None:
                        block["states"].append(current_state)
                    current_state = self._build_state_dict(
                        state_match=state_match,
                        block=block,
                        order_in_block=len(block["states"]) + 1,
                    )
                    j += 1
                    continue

                transition_match = self._EXCITATION_RE.match(line)
                if transition_match and current_state is not None:
                    current_state["transitions"].append(
                        self._build_excitation_dict(transition_match)
                    )

                j += 1

            if current_state is not None:
                block["states"].append(current_state)

            if block["states"]:
                block["state_count"] = len(block["states"])
                block["line_end"] = j
                blocks.append(block)
                block_index += 1

            i = j

        return blocks

    def _parse_nto_states(self, lines: List[str]) -> List[Dict[str, Any]]:
        return parse_natural_transition_orbitals(lines)

    def _has_tddft_cis_context(
        self,
        *,
        lines: List[str],
        input_blocks: List[Dict[str, Any]],
        excited_state_blocks: List[Dict[str, Any]],
        total_energy_blocks: List[Dict[str, Any]],
    ) -> bool:
        """Return whether shared NTO/spectrum tables belong to TDDFT/CIS.

        ORCA prints the same NTO and UV/CD table grammar from STEOM/CASSCF
        drivers.  Those modules own their surrounding context, so the TDDFT
        parser only consumes shared tables when a TDDFT/CIS signal is present.
        """

        if input_blocks or excited_state_blocks or total_energy_blocks:
            return True

        input_echo = self.context.get("input_echo") or {}
        block_names = {str(name).lower() for name in input_echo.get("block_names") or []}
        if block_names & {"tddft", "cis"}:
            return True

        bang_tokens = {str(token).upper() for token in input_echo.get("bang_tokens") or []}
        if bang_tokens & {"TDDFT", "TDA", "CIS"}:
            return True

        for line in lines:
            upper = line.upper()
            if "TD-DFT EXCITED STATES" in upper or "CIS EXCITED STATES" in upper:
                return True
            if "TD-DFT/TDA-EXCITATION SPECTRA" in upper:
                return True
            if self._TOTAL_ENERGY_HEADER in upper:
                return True

        return False

    def _annotate_excited_state_energy_ranks(
        self,
        excited_state_blocks: List[Dict[str, Any]],
    ) -> None:
        """Annotate each parsed state with its energy rank inside the block.

        ORCA root numbers are authoritative and must remain unchanged. The extra
        energy-rank field makes it explicit when `STATE 1` is not the lowest
        excitation, which happens in real TDDFT outputs.
        """
        for block in excited_state_blocks:
            states = block.get("states", [])
            ranked_states = sorted(
                states,
                key=lambda state: (
                    state.get("energy_eV", float("inf")),
                    state.get("state", float("inf")),
                    state.get("order_in_block", float("inf")),
                ),
            )
            for energy_rank, state in enumerate(ranked_states, start=1):
                state["energy_rank"] = energy_rank

            if states:
                block["energy_order_matches_root_order"] = all(
                    state.get("state") == state.get("energy_rank")
                    for state in states
                )

    def _final_excited_state_blocks(
        self,
        excited_state_blocks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Return the latest state block for each final-step manifold."""
        if not excited_state_blocks:
            return []

        preferred_context = (
            "optimization_step_spectrum"
            if any(
                block.get("source_context") == "optimization_step_spectrum"
                for block in excited_state_blocks
            )
            else "final_single_point_tddft"
        )
        context_blocks = [
            block
            for block in excited_state_blocks
            if block.get("source_context") == preferred_context
        ] or list(excited_state_blocks)
        max_step = max(
            self._sort_number(block.get("step_index"))
            for block in context_blocks
            if block.get("step_index") not in (None, "")
        )
        final_step_blocks = [
            block
            for block in context_blocks
            if self._sort_number(block.get("step_index")) == max_step
        ]

        grouped: Dict[Any, List[Dict[str, Any]]] = {}
        for block in final_step_blocks:
            grouped.setdefault(
                self._normalize_manifold(block.get("manifold")),
                [],
            ).append(block)

        final_blocks = [
            max(blocks, key=lambda block: int(block.get("line_start") or 0))
            for blocks in grouped.values()
        ]
        final_blocks.sort(key=lambda block: int(block.get("line_start") or 0))
        return final_blocks

    def _select_primary_final_state_block(
        self,
        final_blocks: List[Dict[str, Any]],
        *,
        input_blocks: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Choose the final block used by legacy single-table renderers."""
        if not final_blocks:
            return None

        target_block = next(
            (
                block
                for block in input_blocks
                if block.get("block") in {"tddft", "cis"}
            ),
            {},
        )
        target_manifold = self._normalize_manifold(
            (target_block.get("settings") or {}).get("irootmult")
        )
        if target_manifold:
            for block in final_blocks:
                if self._normalize_manifold(block.get("manifold")) == target_manifold:
                    return block

        for preferred in ("singlet", None):
            for block in final_blocks:
                if self._normalize_manifold(block.get("manifold")) == preferred:
                    return block
        return final_blocks[0]

    def _annotate_nto_state_matches(
        self,
        nto_states: List[Dict[str, Any]],
        reference_states: List[Dict[str, Any]],
    ) -> None:
        """Attach energy-rank and energy-consistency metadata to NTO states.

        We keep the ORCA root index from the NTO header as-is, then add:
          - `energy_rank` inherited from the matching TDDFT root
          - root-to-root energy delta
          - nearest-by-energy TDDFT root within a small tolerance

        This preserves ORCA identity while making downstream validation easy.
        The goal is to make energy ordering explicit, not to silently replace
        the printed ORCA root numbering with a new numbering scheme.
        """
        if not reference_states:
            return

        states_by_root = {
            state.get("state"): state
            for state in reference_states
            if state.get("state") is not None
        }

        for nto_state in nto_states:
            root = nto_state.get("state")
            root_state = states_by_root.get(root)
            matching_states = self._states_within_energy_tolerance(
                nto_state.get("energy_eV"),
                reference_states,
                _NTO_ENERGY_MATCH_TOLERANCE_EV,
            )
            if root_state is not None:
                if root_state.get("energy_rank") is not None:
                    nto_state["energy_rank"] = root_state.get("energy_rank")

                root_delta = self._energy_delta_ev(
                    nto_state.get("energy_eV"),
                    root_state.get("energy_eV"),
                )
                if root_delta is not None:
                    nto_state["root_energy_delta_eV"] = root_delta
                    nto_state["root_energy_match_within_tolerance"] = (
                        root_delta <= _NTO_ENERGY_MATCH_TOLERANCE_EV
                    )

            matched_state, matched_delta = self._nearest_state_by_energy(
                nto_state.get("energy_eV"),
                reference_states,
            )
            if matched_state is None or matched_delta is None:
                continue

            nto_state["energy_matched_state"] = matched_state.get("state")
            nto_state["energy_matched_delta_eV"] = matched_delta
            if matched_state.get("energy_rank") is not None:
                nto_state["energy_matched_rank"] = matched_state.get("energy_rank")
            nto_state["energy_match_within_tolerance"] = (
                matched_delta <= _NTO_ENERGY_MATCH_TOLERANCE_EV
            )
            if root_state is not None:
                # Near-degenerate roots can share the same energy window. Treat
                # the NTO as internally consistent when its same-root TDDFT
                # state is among the roots that match within tolerance.
                nto_state["energy_match_consistent"] = (
                    any(
                        candidate.get("state") == root_state.get("state")
                        for candidate in matching_states
                    )
                )

    def _annotate_significant_transitions(
        self,
        excited_state_blocks: List[Dict[str, Any]],
    ) -> None:
        """Annotate each TDDFT root with its reportable CI contributions.

        We keep all raw transitions because ORCA already applies its own print
        threshold, but we also expose a parser-level "significant" view using a
        stable chemistry-facing cutoff so markdown/CSV/reporting code can stay
        consistent.
        """
        for block in excited_state_blocks:
            for state in block.get("states", []):
                transitions = list(state.get("transitions", []))
                significant = []
                for transition in transitions:
                    meets_threshold = (
                        (transition.get("weight") or 0.0)
                        >= _SIGNIFICANT_TRANSITION_WEIGHT_THRESHOLD
                    )
                    transition["meets_reporting_threshold"] = meets_threshold
                    if meets_threshold:
                        significant.append(transition)

                significant.sort(
                    key=lambda item: item.get("weight", 0.0),
                    reverse=True,
                )
                state["significant_transition_weight_threshold"] = (
                    _SIGNIFICANT_TRANSITION_WEIGHT_THRESHOLD
                )
                state["significant_transitions"] = significant
                state["significant_transition_count"] = len(significant)

    def _annotate_significant_nto_pairs(
        self,
        nto_states: List[Dict[str, Any]],
    ) -> None:
        """Annotate each NTO root with the pairs worth reporting.

        NTO files can contain long tails of tiny occupations. Keep the raw pairs,
        but add a chemistry-oriented filtered view so downstream code can report
        every meaningful pair without drowning in numerical noise.
        """
        for nto_state in nto_states:
            pairs = list(nto_state.get("pairs", []))
            significant = []
            for pair in pairs:
                meets_threshold = (
                    (pair.get("occupation") or 0.0)
                    >= _SIGNIFICANT_NTO_OCCUPATION_THRESHOLD
                )
                pair["meets_reporting_threshold"] = meets_threshold
                if meets_threshold:
                    significant.append(pair)

            significant.sort(
                key=lambda item: item.get("occupation", 0.0),
                reverse=True,
            )
            nto_state["significant_occupation_threshold"] = (
                _SIGNIFICANT_NTO_OCCUPATION_THRESHOLD
            )
            nto_state["significant_pairs"] = significant
            nto_state["significant_pair_count"] = len(significant)

    def _annotate_spectrum_transition_assignments(
        self,
        *,
        spectra_history: List[Dict[str, Any]],
        excited_state_blocks: List[Dict[str, Any]],
        nto_states: List[Dict[str, Any]],
    ) -> None:
        """Attach parser-proven state/NTO assignments to spectrum rows.

        Spectrum tables only print root labels and oscillator/CD quantities. The
        Workbench needs row-local annotations, but the browser must not invent
        them by nearest-energy matching across unrelated tables. This method
        annotates a spectrum row only when the parser can link it to the same
        source context, optimization step, manifold, ORCA root, and excitation
        energy.
        """

        nto_by_root: Dict[Any, List[Dict[str, Any]]] = {}
        for nto_state in nto_states:
            nto_by_root.setdefault(nto_state.get("state"), []).append(nto_state)

        block_cache: Dict[Tuple[Any, Any, Optional[str]], Optional[Dict[str, Any]]] = {}
        for table in spectra_history:
            table_index = table.get("table_index")
            for transition in table.get("transitions", []):
                transition["source_context"] = table.get("source_context")
                transition["step_index"] = table.get("step_index")
                transition["spectrum_table_index"] = table_index

                block = self._matched_spectrum_state_block(
                    table=table,
                    transition=transition,
                    excited_state_blocks=excited_state_blocks,
                    block_cache=block_cache,
                )
                if block is not None:
                    state = self._matched_spectrum_state(block, transition)
                    if state is not None:
                        self._copy_state_assignment_to_spectrum_transition(
                            transition,
                            state,
                            block,
                        )

                nto_state = self._matched_spectrum_nto_state(
                    transition,
                    nto_by_root.get(transition.get("to_root"), []),
                )
                if nto_state is not None:
                    self._copy_nto_assignment_to_spectrum_transition(
                        transition,
                        nto_state,
                    )

    def _matched_spectrum_state_block(
        self,
        *,
        table: Dict[str, Any],
        transition: Dict[str, Any],
        excited_state_blocks: List[Dict[str, Any]],
        block_cache: Dict[Tuple[Any, Any, Optional[str]], Optional[Dict[str, Any]]],
    ) -> Optional[Dict[str, Any]]:
        manifold = self._spectrum_transition_manifold(transition)
        cache_key = (table.get("source_context"), table.get("step_index"), manifold)
        if cache_key in block_cache:
            return block_cache[cache_key]

        candidates = [
            block
            for block in excited_state_blocks
            if block.get("source_context") == table.get("source_context")
            and block.get("step_index") == table.get("step_index")
            and self._normalize_manifold(block.get("manifold")) == manifold
        ]
        table_start = table.get("line_start")
        if table_start is not None:
            before_table = [
                block
                for block in candidates
                if block.get("line_start") is not None
                and int(block["line_start"]) <= int(table_start)
            ]
            if before_table:
                block_cache[cache_key] = max(
                    before_table,
                    key=lambda block: int(block.get("line_start") or 0),
                )
                return block_cache[cache_key]

        block_cache[cache_key] = (
            max(candidates, key=lambda block: int(block.get("line_start") or 0))
            if candidates
            else None
        )
        return block_cache[cache_key]

    def _matched_spectrum_state(
        self,
        block: Dict[str, Any],
        transition: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        root = transition.get("to_root")
        if root is None:
            return None

        for state in block.get("states", []):
            if state.get("state") != root:
                continue
            delta = self._energy_delta_ev(
                transition.get("energy_eV"),
                state.get("energy_eV"),
            )
            if delta is not None and delta <= _NTO_ENERGY_MATCH_TOLERANCE_EV:
                transition["state_assignment_delta_eV"] = delta
                return state
        return None

    def _copy_state_assignment_to_spectrum_transition(
        self,
        transition: Dict[str, Any],
        state: Dict[str, Any],
        block: Dict[str, Any],
    ) -> None:
        transition["assignment_source"] = "matched_excited_state_block"
        transition["assignment_source_context"] = block.get("source_context")
        transition["assignment_step_index"] = block.get("step_index")
        transition["assignment_block_index"] = block.get("block_index")
        transition["assignment_state"] = state.get("state")
        transition["assignment_energy_rank"] = state.get("energy_rank")
        transition["assignment_manifold"] = block.get("manifold")
        transition["significant_transition_weight_threshold"] = state.get(
            "significant_transition_weight_threshold"
        )
        transition["significant_transitions"] = [
            dict(item) for item in state.get("significant_transitions", [])
        ]
        transition["significant_transition_count"] = state.get(
            "significant_transition_count",
            len(transition["significant_transitions"]),
        )

    def _matched_spectrum_nto_state(
        self,
        transition: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        best_state: Optional[Dict[str, Any]] = None
        best_delta: Optional[float] = None
        for nto_state in candidates:
            if nto_state.get("energy_match_consistent") is False:
                continue
            delta = self._energy_delta_ev(
                transition.get("energy_eV"),
                nto_state.get("energy_eV"),
            )
            if delta is None or delta > _NTO_ENERGY_MATCH_TOLERANCE_EV:
                continue
            if best_delta is None or delta < best_delta:
                best_state = nto_state
                best_delta = delta

        if best_state is not None and best_delta is not None:
            transition["nto_assignment_delta_eV"] = best_delta
        return best_state

    def _copy_nto_assignment_to_spectrum_transition(
        self,
        transition: Dict[str, Any],
        nto_state: Dict[str, Any],
    ) -> None:
        transition["nto_assignment_source"] = "matched_nto_state"
        transition["nto_assignment_state"] = nto_state.get("state")
        transition["nto_assignment_energy_rank"] = nto_state.get("energy_rank")
        transition["significant_occupation_threshold"] = nto_state.get(
            "significant_occupation_threshold"
        )
        transition["significant_pairs"] = [
            dict(item) for item in nto_state.get("significant_pairs", [])
        ]
        transition["significant_pair_count"] = nto_state.get(
            "significant_pair_count",
            len(transition["significant_pairs"]),
        )

    def _nearest_state_by_energy(
        self,
        energy_eV: Any,
        reference_states: List[Dict[str, Any]],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
        """Return the TDDFT state closest in energy to the supplied value."""
        if energy_eV is None:
            return None, None

        best_state: Optional[Dict[str, Any]] = None
        best_delta: Optional[float] = None
        target = float(energy_eV)
        for state in reference_states:
            delta = self._energy_delta_ev(target, state.get("energy_eV"))
            if delta is None:
                continue
            if best_delta is None or delta < best_delta:
                best_state = state
                best_delta = delta
        return best_state, best_delta

    def _states_within_energy_tolerance(
        self,
        energy_eV: Any,
        reference_states: List[Dict[str, Any]],
        tolerance_eV: float,
    ) -> List[Dict[str, Any]]:
        """Return all reference states with energies within the requested tolerance."""
        matches: List[Dict[str, Any]] = []
        for state in reference_states:
            delta = self._energy_delta_ev(energy_eV, state.get("energy_eV"))
            if delta is not None and delta <= tolerance_eV:
                matches.append(state)
        return matches

    def _energy_delta_ev(self, left: Any, right: Any) -> Optional[float]:
        """Safely compute an absolute energy difference in eV."""
        if left is None or right is None:
            return None
        return abs(float(left) - float(right))

    def _parse_spectra(
        self, lines: List[str]
    ) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
        spectra: Dict[str, Dict[str, Any]] = {}
        spectra_history: List[Dict[str, Any]] = []
        last_center_of_mass: Optional[Dict[str, float]] = None

        i = 0
        while i < len(lines):
            com_match = self._CENTER_OF_MASS_RE.search(lines[i])
            if com_match:
                last_center_of_mass = {
                    "x": float(com_match.group(1)),
                    "y": float(com_match.group(2)),
                    "z": float(com_match.group(3)),
                }

            table, next_index = parse_spectrum_table(
                lines,
                i,
                len(lines),
                stop_phrases=(self._TOTAL_ENERGY_HEADER,),
                allow_soc_prefix=False,
            )
            if table is None:
                i = max(next_index, i + 1)
                continue

            if last_center_of_mass is not None:
                table["center_of_mass"] = dict(last_center_of_mass)
            table["table_index"] = len(spectra_history)
            table["line_start"] = i + 1
            table["line_end"] = next_index
            table.update(self._step_metadata(lines, i))
            for transition in table.get("transitions", []):
                transition["table_index"] = table["table_index"]

            if table["transitions"]:
                kind = table["kind"]
                spectra[kind] = table
                spectra_history.append(dict(table))

            i = max(next_index, i + 1)

        return spectra, spectra_history

    def _parse_total_energy_blocks(self, lines: List[str]) -> List[Dict[str, Any]]:
        blocks: List[Dict[str, Any]] = []
        header_indices = self.find_all_lines(lines, self._TOTAL_ENERGY_HEADER)

        for block_index, idx in enumerate(header_indices):
            block_end = (
                header_indices[block_index + 1]
                if block_index + 1 < len(header_indices)
                else len(lines)
            )
            # A new cycle can print its root/density settings before its
            # total-energy heading. Those settings cannot belong to this block.
            block_end = next(
                (index for index in range(idx + 1, block_end)
                 if self._GEOM_OPT_CYCLE_RE.search(lines[index])),
                block_end,
            )
            block: Dict[str, Any] = {"block_index": block_index}

            for line in lines[idx : min(idx + 20, block_end)]:
                scf_match = self._TOTAL_SCF_RE.search(line)
                if scf_match:
                    block["scf_energy_Eh"] = float(scf_match.group(1))

                delta_match = self._TOTAL_DELTA_RE.search(line)
                if delta_match:
                    block["excitation_method"] = delta_match.group(1)
                    block["delta_energy_Eh"] = float(delta_match.group(2))
                    if delta_match.group(3) is not None:
                        block["root"] = int(delta_match.group(3))

                total_match = self._TOTAL_ENERGY_RE.search(line)
                if total_match:
                    block["total_energy_Eh"] = float(total_match.group(1))

            for line in lines[idx : min(idx + 40, block_end)]:
                memory_match = self._MAX_MEMORY_RE.search(line)
                if memory_match:
                    block["maximum_memory_MB"] = float(memory_match.group(1))
                    break

            cycle_number = self._nearest_geometry_optimization_cycle(lines, idx)
            if cycle_number is not None:
                block["optimization_cycle"] = cycle_number

            followiroot_runtime = self._followiroot_setting_in_block(lines, idx, block_end)
            if followiroot_runtime is None:
                followiroot_runtime = self._nearest_followiroot_setting(lines, idx)
            if followiroot_runtime is not None:
                block["followiroot_runtime"] = followiroot_runtime

            for line in lines[idx:block_end]:
                state_match = self._STATE_OF_INTEREST_RE.search(line)
                if state_match:
                    block["state_of_interest"] = int(state_match.group(1))

                iroot_match = self._BLOCK_IROOT_RE.match(line.strip())
                if iroot_match:
                    block["current_iroot"] = int(iroot_match.group(1))

                density_match = self._INPUT_ELECTRON_DENSITY_RE.search(line)
                if density_match:
                    block["input_electron_density"] = density_match.group(1)

            if len(block) > 1:
                blocks.append(block)

        return blocks

    def _parse_excited_state_optimization(
        self,
        lines: List[str],
        input_blocks: List[Dict[str, Any]],
        excited_state_blocks: List[Dict[str, Any]],
        total_energy_blocks: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        has_geom_opt = (
            self.find_line(lines, "Geometry Optimization Run") != -1
            or any(self._GEOM_OPT_CYCLE_RE.search(line) for line in lines)
        )
        if not has_geom_opt:
            return None

        target_block = next(
            (
                block
                for block in input_blocks
                if block.get("block") in {"tddft", "cis"}
            ),
            None,
        )
        if not target_block:
            return None

        settings = target_block.get("settings", {})
        has_explicit_target = (
            "iroot" in settings
            or "irootmult" in settings
            or "followiroot" in settings
            or "socgrad" in settings
        )
        analytic_gradients_requested = any(
            self._ANALYTIC_GRADIENT_RE.search(line)
            for line in lines[:5000]
        )
        gradient_count = sum(
            1 for line in lines if self._EXCITED_STATE_GRADIENT_DONE_RE.search(line)
        )
        if not has_explicit_target and not analytic_gradients_requested and gradient_count == 0:
            return None

        first_block = excited_state_blocks[0] if excited_state_blocks else {}
        final_block = excited_state_blocks[-1] if excited_state_blocks else {}
        manifold = self._normalize_manifold(
            settings.get("irootmult")
            or final_block.get("manifold")
            or first_block.get("manifold")
        )
        target_root = self.safe_int(settings.get("iroot"))
        root_updates = [
            int(match.group(1))
            for line in lines
            if (match := self._ROOT_UPDATE_RE.search(line))
        ]
        root_following_records = self._parse_root_following_records(lines)
        root_following_by_cycle = {
            record.get("optimization_cycle"): record
            for record in root_following_records
            if record.get("optimization_cycle") is not None
        }
        cycle_records = [
            {
                "block_index": block.get("block_index"),
                "optimization_cycle": block.get("optimization_cycle"),
                "root": block.get("root"),
                "state_of_interest": block.get("state_of_interest"),
                "current_iroot": block.get("current_iroot"),
                "delta_energy_Eh": block.get("delta_energy_Eh"),
                "delta_energy_eV": (
                    block["delta_energy_Eh"] * _HARTREE_TO_EV
                    if block.get("delta_energy_Eh") is not None
                    else None
                ),
                "total_energy_Eh": block.get("total_energy_Eh"),
                "followiroot_runtime": block.get("followiroot_runtime"),
                "input_electron_density": block.get("input_electron_density"),
                **{
                    key: value
                    for key, value in root_following_by_cycle.get(
                        block.get("optimization_cycle"), {}
                    ).items()
                    if key
                    in {
                        "root_following_overlap",
                        "transition_density_overlap",
                        "root_following_second_largest_ratio",
                        "updated_iroot",
                    }
                },
            }
            for block in total_energy_blocks
        ]
        job_titles = [
            match.group(1).strip()
            for line in lines
            if (match := self._CISPRE_JOB_TITLE_RE.search(line))
        ]

        final_root = None
        final_state_of_interest = None
        final_density = None
        if total_energy_blocks:
            final_block_energy = total_energy_blocks[-1]
            if final_block_energy.get("current_iroot") is not None:
                final_root = final_block_energy.get("current_iroot")
            elif final_block_energy.get("root") is not None:
                final_root = final_block_energy.get("root")
            final_state_of_interest = final_block_energy.get("state_of_interest")
            final_density = final_block_energy.get("input_electron_density")

        summary: Dict[str, Any] = {
            "input_block": target_block.get("block"),
            "input_nroots": settings.get("nroots"),
            "target_root": target_root,
            "target_multiplicity": manifold,
            "target_state_label": self._format_state_label(manifold, target_root),
            "followiroot": self._parse_bool_like(settings.get("followiroot")),
            "firkeepfirstref": self._parse_bool_like(settings.get("firkeepfirstref")),
            "firen_thresh_eV": settings.get("firenthresh"),
            "firs2_thresh": settings.get("firs2thresh"),
            "firsthresh": settings.get("firsthresh"),
            "firminoverlap": settings.get("firminoverlap"),
            "firdynoverlap": self._parse_bool_like(settings.get("firdynoverlap")),
            "firdynoverratio": settings.get("firdynoverratio"),
            "socgrad": self._parse_bool_like(settings.get("socgrad")),
            "analytic_excited_state_gradients": analytic_gradients_requested,
            "gradient_block_count": gradient_count,
            "root_follow_updates": root_updates,
            "root_following_records": root_following_records,
            "final_root": final_root,
            "final_state_of_interest": final_state_of_interest,
            "input_electron_density": final_density,
            "cispre_job_title": job_titles[-1] if job_titles else None,
            "cycle_records": cycle_records,
        }

        return {
            key: value
            for key, value in summary.items()
            if value not in (None, [], {})
        }

    def _build_tddft_trajectory(
        self,
        *,
        input_blocks: List[Dict[str, Any]],
        excited_state_blocks: List[Dict[str, Any]],
        spectra_history: List[Dict[str, Any]],
        total_energy_blocks: List[Dict[str, Any]],
        excited_state_optimization: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build a cycle-aware TDDFT/CIS trajectory diagnostic view.

        The ordinary spectra payload keeps the final/latest table for classic
        UV-vis reporting. This view keeps every optimization-cycle table
        separate and joins it to the same-cycle excited-state roots.
        """
        if not excited_state_blocks and not spectra_history:
            return {}

        target_block = next(
            (
                block
                for block in input_blocks
                if block.get("block") in {"tddft", "cis"}
            ),
            {},
        )
        settings = target_block.get("settings", {})
        excopt = excited_state_optimization or {}
        root_following_records = list(excopt.get("root_following_records") or [])
        cycle_records = list(excopt.get("cycle_records") or [])
        if not cycle_records and total_energy_blocks:
            cycle_records = [
                {
                    "optimization_cycle": block.get("optimization_cycle"),
                    "root": block.get("root"),
                    "current_iroot": block.get("current_iroot"),
                    "state_of_interest": block.get("state_of_interest"),
                    "delta_energy_Eh": block.get("delta_energy_Eh"),
                    "total_energy_Eh": block.get("total_energy_Eh"),
                    "followiroot_runtime": block.get("followiroot_runtime"),
                }
                for block in total_energy_blocks
            ]

        cycle_payloads = self._trajectory_cycle_payloads(
            cycle_records=cycle_records,
            root_following_records=root_following_records,
            default_target_root=self.safe_int(settings.get("iroot")),
        )
        absorption_lookup = self._trajectory_absorption_lookup(spectra_history)
        selected_state_blocks = self._select_trajectory_state_blocks(
            excited_state_blocks,
            spectra_history,
        )

        state_rows: List[Dict[str, Any]] = []
        seen_state_keys = set()
        for block in selected_state_blocks:
            cycle_payload = self._trajectory_payload_for_step(block, cycle_payloads)
            for state in block.get("states", []):
                row = self._trajectory_row_from_state(
                    block=block,
                    state=state,
                    absorption_lookup=absorption_lookup,
                    cycle_payload=cycle_payload,
                )
                seen_state_keys.add(
                    (
                        row.get("source_context"),
                        row.get("step_index"),
                        row.get("orca_root_printed"),
                        self._normalize_manifold(
                            row.get("normalized_manifold") or row.get("manifold")
                        ),
                    )
                )
                state_rows.append(row)

        for table in spectra_history:
            if table.get("kind") != "absorption_electric_dipole":
                continue
            cycle_payload = self._trajectory_payload_for_step(table, cycle_payloads)
            for transition in table.get("transitions") or []:
                root = transition.get("to_root")
                state_key = (
                    table.get("source_context"),
                    table.get("step_index"),
                    root,
                    self._spectrum_transition_manifold(transition),
                )
                if root is None or state_key in seen_state_keys:
                    continue
                state_rows.append(
                    self._trajectory_row_from_spectrum(
                        table=table,
                        transition=transition,
                        cycle_payload=cycle_payload,
                    )
                )

        if not state_rows:
            return {}

        self._normalize_trajectory_state_labels(state_rows)
        step_summaries = self._build_trajectory_step_summaries(state_rows)
        target_manifold = self._normalize_manifold(
            excopt.get("target_multiplicity")
            or settings.get("irootmult")
            or (selected_state_blocks[0].get("manifold") if selected_state_blocks else None)
        )
        final_summary = self._build_trajectory_final_summary(
            step_summaries,
            target_manifold=target_manifold,
        )

        return {
            "kind": "tddft_cis_optimization_trajectory",
            "state_rows": state_rows,
            "step_summaries": step_summaries,
            "final_summary": final_summary,
            "root_following_records": root_following_records,
            "classification_thresholds": {
                "near_degeneracy_eV": _TRAJECTORY_NEAR_DEGENERACY_EV,
                "state_mixing_eV": _TRAJECTORY_STATE_MIXING_EV,
                "bright_oscillator_strength": _TRAJECTORY_BRIGHT_OSCILLATOR_STRENGTH,
                "fosc_jump_abs": _TRAJECTORY_FOSC_JUMP_ABS,
                "fosc_jump_factor": _TRAJECTORY_FOSC_JUMP_FACTOR,
                "wavelength_shift_nm": _TRAJECTORY_WAVELENGTH_SHIFT_NM,
            },
        }

    def _select_trajectory_state_blocks(
        self,
        excited_state_blocks: List[Dict[str, Any]],
        spectra_history: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Choose one state block per step/manifold for trajectory joins.

        ORCA can print a TDDFT state block more than once for the same
        optimization cycle. The trajectory view should describe the state set
        associated with the same-cycle spectrum, so prefer the block nearest
        before the electric-dipole spectrum table.
        """
        if not excited_state_blocks:
            return []

        absorption_starts: Dict[Tuple[Any, Any], int] = {}
        for table in spectra_history:
            if table.get("kind") != "absorption_electric_dipole":
                continue
            key = (table.get("source_context"), table.get("step_index"))
            line_start = table.get("line_start")
            if line_start is None:
                continue
            if key not in absorption_starts or int(line_start) < absorption_starts[key]:
                absorption_starts[key] = int(line_start)

        grouped: Dict[Tuple[Any, Any, Any], List[Dict[str, Any]]] = {}
        for block in excited_state_blocks:
            grouped.setdefault(
                (
                    block.get("source_context"),
                    block.get("step_index"),
                    self._normalize_manifold(block.get("manifold")),
                ),
                [],
            ).append(block)

        selected: List[Dict[str, Any]] = []
        for key, blocks in grouped.items():
            source_context, step_index, _ = key
            table_start = absorption_starts.get((source_context, step_index))
            if table_start is not None:
                before_table = [
                    block
                    for block in blocks
                    if block.get("line_start") is not None
                    and int(block["line_start"]) <= table_start
                ]
                if before_table:
                    selected.append(
                        max(before_table, key=lambda block: int(block["line_start"]))
                    )
                    continue
            selected.append(
                max(
                    blocks,
                    key=lambda block: int(block.get("line_start") or 0),
                )
            )

        selected.sort(key=lambda block: int(block.get("line_start") or 0))
        return selected

    def _trajectory_cycle_payloads(
        self,
        *,
        cycle_records: List[Dict[str, Any]],
        root_following_records: List[Dict[str, Any]],
        default_target_root: Optional[int],
    ) -> Dict[Any, Dict[str, Any]]:
        payloads: Dict[Any, Dict[str, Any]] = {}
        for record in cycle_records:
            cycle = record.get("optimization_cycle")
            if cycle is None:
                continue
            payloads.setdefault(cycle, {}).update(record)

        for record in root_following_records:
            cycle = record.get("optimization_cycle")
            if cycle is None:
                continue
            payloads.setdefault(cycle, {}).update(record)

        for payload in payloads.values():
            followed_root = (
                payload.get("current_iroot")
                or payload.get("updated_iroot")
                or payload.get("root")
                or payload.get("state_of_interest")
                or default_target_root
            )
            if followed_root is not None:
                payload["followed_or_target_root"] = followed_root

        if default_target_root is not None:
            payloads.setdefault(None, {})["followed_or_target_root"] = (
                default_target_root
            )

        return payloads

    def _trajectory_absorption_lookup(
        self, spectra_history: List[Dict[str, Any]]
    ) -> Dict[Tuple[Any, Any, Any, Any], Dict[str, Any]]:
        lookup: Dict[Tuple[Any, Any, Any, Any], Dict[str, Any]] = {}
        for table in spectra_history:
            if table.get("kind") != "absorption_electric_dipole":
                continue
            for transition in table.get("transitions") or []:
                root = transition.get("to_root")
                if root is None:
                    continue
                transition_manifold = self._spectrum_transition_manifold(transition)
                lookup[
                    (
                        table.get("source_context"),
                        table.get("step_index"),
                        root,
                        transition_manifold,
                    )
                ] = transition
        return lookup

    def _lookup_trajectory_absorption(
        self,
        absorption_lookup: Dict[Tuple[Any, Any, Any, Any], Dict[str, Any]],
        *,
        source_context: Any,
        step_index: Any,
        root: Any,
        manifold: Any,
    ) -> Optional[Dict[str, Any]]:
        normalized_manifold = self._normalize_manifold(manifold)
        transition = absorption_lookup.get(
            (source_context, step_index, root, normalized_manifold)
        )
        if transition is not None:
            return transition
        if normalized_manifold is not None:
            return None

        candidates = [
            candidate
            for (candidate_context, candidate_step, candidate_root, _), candidate
            in absorption_lookup.items()
            if candidate_context == source_context
            and candidate_step == step_index
            and candidate_root == root
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None

    def _trajectory_payload_for_step(
        self,
        item: Dict[str, Any],
        cycle_payloads: Dict[Any, Dict[str, Any]],
    ) -> Dict[str, Any]:
        cycle = item.get("optimization_cycle")
        if cycle in cycle_payloads:
            return cycle_payloads[cycle]
        return cycle_payloads.get(None, {})

    def _trajectory_row_from_state(
        self,
        *,
        block: Dict[str, Any],
        state: Dict[str, Any],
        absorption_lookup: Dict[Tuple[Any, Any, Any, Any], Dict[str, Any]],
        cycle_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        root = state.get("state")
        normalized_manifold = self._normalize_manifold(
            state.get("manifold") or block.get("manifold")
        )
        spectrum_transition = self._lookup_trajectory_absorption(
            absorption_lookup,
            source_context=block.get("source_context"),
            step_index=block.get("step_index"),
            root=root,
            manifold=normalized_manifold,
        )
        quality_flags: List[str] = []
        if spectrum_transition is None:
            quality_flags.append("missing_electric_dipole_spectrum")

        dominant = max(
            state.get("transitions") or [],
            key=lambda transition: transition.get("weight", 0.0),
            default={},
        )
        significant = state.get("significant_transitions") or []
        row = {
            "source_context": block.get("source_context"),
            "step_index": block.get("step_index"),
            "optimization_cycle": block.get("optimization_cycle"),
            "optimization_cycle_label": block.get("optimization_cycle_label"),
            "excited_state_block_index": block.get("block_index"),
            "spectrum_table_index": "",
            "method": state.get("method") or block.get("method"),
            "manifold": state.get("manifold") or block.get("manifold"),
            "normalized_manifold": normalized_manifold or "",
            "orca_root_printed": root,
            "energy_rank": state.get("energy_rank"),
            "state_label": self._ranked_state_label(
                state.get("manifold") or block.get("manifold"),
                state.get("energy_rank"),
            ),
            "state_label_meaning": "energy_ranked_state",
            "excitation_energy_au": state.get("energy_au"),
            "excitation_energy_eV": state.get("energy_eV"),
            "excitation_energy_cm1": state.get("energy_cm1"),
            "wavelength_nm": (
                spectrum_transition.get("wavelength_nm")
                if spectrum_transition
                else state.get("wavelength_nm")
            ),
            "oscillator_strength": (
                spectrum_transition.get("oscillator_strength")
                if spectrum_transition
                else None
            ),
            "transition_dipole_x": (
                spectrum_transition.get("dx_au") if spectrum_transition else None
            ),
            "transition_dipole_y": (
                spectrum_transition.get("dy_au") if spectrum_transition else None
            ),
            "transition_dipole_z": (
                spectrum_transition.get("dz_au") if spectrum_transition else None
            ),
            "transition_dipole_norm_or_T2": (
                spectrum_transition.get("dipole_strength_au2")
                if spectrum_transition
                else None
            ),
            "spin_expectation": state.get("s_squared"),
            "symmetry": state.get("symmetry", ""),
            "multiplicity": state.get("multiplicity", ""),
            "dominant_transition": self._format_transition_label(dominant),
            "dominant_transition_weight": dominant.get("weight", ""),
            "dominant_transition_coefficient": dominant.get("coefficient", ""),
            "significant_transitions": "; ".join(
                self._format_transition_label(transition)
                for transition in significant
                if self._format_transition_label(transition)
            ),
            "significant_transition_weights": "; ".join(
                f"{float(transition.get('weight')):.6f}"
                for transition in significant
                if transition.get("weight") is not None
            ),
            "followed_or_target_root": cycle_payload.get("followed_or_target_root", ""),
            "is_followed_or_target_root": (
                root == cycle_payload.get("followed_or_target_root")
                if cycle_payload.get("followed_or_target_root") is not None
                else ""
            ),
            "root_following_overlap": cycle_payload.get("root_following_overlap", ""),
            "transition_density_overlap": cycle_payload.get(
                "transition_density_overlap", ""
            ),
            "root_following_second_largest_ratio": cycle_payload.get(
                "root_following_second_largest_ratio", ""
            ),
            "parse_quality_flag": "; ".join(quality_flags),
        }
        if spectrum_transition is not None:
            row["spectrum_table_index"] = spectrum_transition.get("table_index", "")
        return row

    def _trajectory_row_from_spectrum(
        self,
        *,
        table: Dict[str, Any],
        transition: Dict[str, Any],
        cycle_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        root = transition.get("to_root")
        normalized_manifold = self._spectrum_transition_manifold(transition)
        return {
            "source_context": table.get("source_context"),
            "step_index": table.get("step_index"),
            "optimization_cycle": table.get("optimization_cycle"),
            "optimization_cycle_label": table.get("optimization_cycle_label"),
            "excited_state_block_index": "",
            "spectrum_table_index": table.get("table_index", ""),
            "method": "",
            "manifold": normalized_manifold or "",
            "normalized_manifold": normalized_manifold or "",
            "orca_root_printed": root,
            "energy_rank": "",
            "state_label": "",
            "state_label_meaning": "energy_ranked_state",
            "excitation_energy_au": "",
            "excitation_energy_eV": transition.get("energy_eV"),
            "excitation_energy_cm1": transition.get("energy_cm1"),
            "wavelength_nm": transition.get("wavelength_nm"),
            "oscillator_strength": transition.get("oscillator_strength"),
            "transition_dipole_x": transition.get("dx_au"),
            "transition_dipole_y": transition.get("dy_au"),
            "transition_dipole_z": transition.get("dz_au"),
            "transition_dipole_norm_or_T2": transition.get("dipole_strength_au2"),
            "spin_expectation": "",
            "symmetry": "",
            "multiplicity": "",
            "dominant_transition": "",
            "dominant_transition_weight": "",
            "dominant_transition_coefficient": "",
            "significant_transitions": "",
            "significant_transition_weights": "",
            "followed_or_target_root": cycle_payload.get("followed_or_target_root", ""),
            "is_followed_or_target_root": (
                root == cycle_payload.get("followed_or_target_root")
                if cycle_payload.get("followed_or_target_root") is not None
                else ""
            ),
            "root_following_overlap": cycle_payload.get("root_following_overlap", ""),
            "transition_density_overlap": cycle_payload.get(
                "transition_density_overlap", ""
            ),
            "root_following_second_largest_ratio": cycle_payload.get(
                "root_following_second_largest_ratio", ""
            ),
            "parse_quality_flag": "missing_excited_state_block",
        }

    def _normalize_trajectory_state_labels(
        self,
        state_rows: List[Dict[str, Any]],
    ) -> None:
        grouped: Dict[Tuple[Any, Any], List[Dict[str, Any]]] = {}
        for row in state_rows:
            grouped.setdefault(
                (
                    row.get("source_context"),
                    row.get("step_index"),
                    self._normalize_manifold(row.get("normalized_manifold") or row.get("manifold")),
                ),
                [],
            ).append(row)

        for rows in grouped.values():
            ranked = sorted(
                rows,
                key=lambda row: (
                    self._sort_number(row.get("excitation_energy_eV")),
                    self._sort_number(row.get("orca_root_printed")),
                ),
            )
            for rank, row in enumerate(ranked, start=1):
                if not row.get("energy_rank"):
                    row["energy_rank"] = rank
                if not row.get("state_label"):
                    row["state_label"] = self._ranked_state_label(
                        row.get("manifold"),
                        row.get("energy_rank"),
                    )

    def _build_trajectory_step_summaries(
        self,
        state_rows: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        grouped: Dict[Tuple[Any, Any], List[Dict[str, Any]]] = {}
        for row in state_rows:
            grouped.setdefault(
                (
                    row.get("source_context"),
                    row.get("step_index"),
                    self._normalize_manifold(row.get("normalized_manifold") or row.get("manifold")),
                ),
                [],
            ).append(row)

        summaries: List[Dict[str, Any]] = []
        for _, rows in grouped.items():
            ranked_rows = sorted(
                rows,
                key=lambda row: (
                    self._sort_number(row.get("energy_rank")),
                    self._sort_number(row.get("excitation_energy_eV")),
                    self._sort_number(row.get("orca_root_printed")),
                ),
            )
            first = ranked_rows[0]
            summary: Dict[str, Any] = {
                "source_context": first.get("source_context"),
                "step_index": first.get("step_index"),
                "optimization_cycle": first.get("optimization_cycle"),
                "optimization_cycle_label": first.get("optimization_cycle_label"),
                "manifold": first.get("normalized_manifold") or first.get("manifold") or "",
                "state_count": len(ranked_rows),
                "followed_or_target_root": first.get("followed_or_target_root", ""),
                "root_following_overlap": first.get("root_following_overlap", ""),
                "transition_density_overlap": first.get("transition_density_overlap", ""),
                "root_following_second_largest_ratio": first.get(
                    "root_following_second_largest_ratio", ""
                ),
            }

            followed_state = next(
                (
                    row
                    for row in ranked_rows
                    if row.get("orca_root_printed")
                    == summary.get("followed_or_target_root")
                ),
                None,
            )
            if followed_state:
                summary["followed_or_target_state_label"] = followed_state.get(
                    "state_label", ""
                )

            for rank in range(1, 6):
                row = next(
                    (
                        candidate
                        for candidate in ranked_rows
                        if candidate.get("energy_rank") == rank
                    ),
                    None,
                )
                if row is None:
                    continue
                prefix = f"S{rank}"
                summary[f"{prefix}_orca_root"] = row.get("orca_root_printed", "")
                summary[f"{prefix}_energy_eV"] = row.get("excitation_energy_eV", "")
                summary[f"{prefix}_wavelength_nm"] = row.get("wavelength_nm", "")
                summary[f"{prefix}_oscillator_strength"] = row.get(
                    "oscillator_strength", ""
                )
                summary[f"{prefix}_dominant_transition"] = row.get(
                    "dominant_transition", ""
                )

            self._annotate_step_energy_gaps(summary, ranked_rows)
            self._annotate_step_brightness(summary, ranked_rows)
            summary["near_degeneracy_flag"] = self._step_has_near_degeneracy(
                ranked_rows
            )
            summary["state_mixing_flag"] = self._step_has_state_mixing(ranked_rows)
            summaries.append(summary)

        summaries.sort(
            key=lambda item: (
                self._sort_number(item.get("step_index")),
                str(item.get("source_context") or ""),
            )
        )
        self._annotate_step_sequence_flags(summaries)
        return summaries

    def _annotate_step_energy_gaps(
        self,
        summary: Dict[str, Any],
        ranked_rows: List[Dict[str, Any]],
    ) -> None:
        rows_by_rank = {row.get("energy_rank"): row for row in ranked_rows}
        s1 = rows_by_rank.get(1)
        s2 = rows_by_rank.get(2)
        s3 = rows_by_rank.get(3)
        if s1 and s2:
            gap = self._signed_energy_gap(s2, s1)
            if gap is not None:
                summary["S2_minus_S1_eV"] = gap
        if s1 and s3:
            gap = self._signed_energy_gap(s3, s1)
            if gap is not None:
                summary["S3_minus_S1_eV"] = gap

    def _annotate_step_brightness(
        self,
        summary: Dict[str, Any],
        ranked_rows: List[Dict[str, Any]],
    ) -> None:
        rows_with_fosc = [
            row
            for row in ranked_rows
            if row.get("oscillator_strength") not in (None, "")
        ]
        if not rows_with_fosc:
            return

        brightest = max(
            rows_with_fosc,
            key=lambda row: float(row.get("oscillator_strength") or 0.0),
        )
        summary["brightest_all_state_label"] = brightest.get("state_label", "")
        summary["brightest_all_orca_root"] = brightest.get("orca_root_printed", "")
        summary["brightest_all_oscillator_strength"] = brightest.get(
            "oscillator_strength", ""
        )
        summary["brightest_all_wavelength_nm"] = brightest.get("wavelength_nm", "")

        window_rows = [
            row
            for row in rows_with_fosc
            if row.get("wavelength_nm") not in (None, "")
            and 240.0 <= float(row.get("wavelength_nm")) <= 310.0
        ]
        if window_rows:
            brightest_window = max(
                window_rows,
                key=lambda row: float(row.get("oscillator_strength") or 0.0),
            )
            summary["brightest_240_310_state_label"] = brightest_window.get(
                "state_label", ""
            )
            summary["brightest_240_310_orca_root"] = brightest_window.get(
                "orca_root_printed", ""
            )
            summary["brightest_240_310_oscillator_strength"] = (
                brightest_window.get("oscillator_strength", "")
            )
            summary["brightest_240_310_wavelength_nm"] = brightest_window.get(
                "wavelength_nm", ""
            )

        s1 = next((row for row in ranked_rows if row.get("energy_rank") == 1), None)
        if s1 and s1.get("oscillator_strength") not in (None, ""):
            brightest_f = float(brightest.get("oscillator_strength") or 0.0)
            if brightest_f:
                summary["S1_fosc_fraction_of_brightest"] = (
                    float(s1.get("oscillator_strength") or 0.0) / brightest_f
                )
            if s1.get("wavelength_nm") not in (None, "") and brightest.get(
                "wavelength_nm"
            ) not in (None, ""):
                summary["brightest_minus_S1_wavelength_nm"] = (
                    float(brightest.get("wavelength_nm"))
                    - float(s1.get("wavelength_nm"))
                )

    def _annotate_step_sequence_flags(
        self,
        summaries: List[Dict[str, Any]],
    ) -> None:
        previous: Optional[Dict[str, Any]] = None
        for summary in summaries:
            summary["oscillator_strength_jump_flag"] = False
            summary["possible_root_flip_flag"] = False
            if previous is not None:
                previous_f = previous.get("S1_oscillator_strength")
                current_f = summary.get("S1_oscillator_strength")
                summary["oscillator_strength_jump_flag"] = self._has_fosc_jump(
                    previous_f,
                    current_f,
                )
                previous_root = previous.get("followed_or_target_root")
                current_root = summary.get("followed_or_target_root")
                if previous_root not in (None, "") and current_root not in (None, ""):
                    summary["possible_root_flip_flag"] = previous_root != current_root

                if (
                    not summary["possible_root_flip_flag"]
                    and summary.get("near_degeneracy_flag")
                    and summary.get("root_following_second_largest_ratio")
                    not in (None, "")
                ):
                    summary["possible_root_flip_flag"] = (
                        float(summary["root_following_second_largest_ratio"]) >= 0.5
                    )

                if (
                    not summary["possible_root_flip_flag"]
                    and summary.get("near_degeneracy_flag")
                    and previous.get("brightest_all_orca_root") not in (None, "")
                    and summary.get("brightest_all_orca_root") not in (None, "")
                ):
                    summary["possible_root_flip_flag"] = (
                        previous.get("brightest_all_orca_root")
                        != summary.get("brightest_all_orca_root")
                    )
            previous = summary

    def _build_trajectory_final_summary(
        self,
        step_summaries: List[Dict[str, Any]],
        *,
        target_manifold: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not step_summaries:
            return {}

        optimization_steps = [
            step
            for step in step_summaries
            if step.get("source_context") == "optimization_step_spectrum"
        ]
        steps = optimization_steps or step_summaries
        if target_manifold:
            target_steps = [
                step
                for step in steps
                if self._normalize_manifold(step.get("manifold")) == target_manifold
            ]
            if target_steps:
                steps = target_steps
        elif any(self._normalize_manifold(step.get("manifold")) == "singlet" for step in steps):
            steps = [
                step
                for step in steps
                if self._normalize_manifold(step.get("manifold")) == "singlet"
            ]
        initial = steps[0]
        final = steps[-1]
        final_summary: Dict[str, Any] = {
            "source_context": final.get("source_context"),
            "manifold": final.get("manifold", ""),
            "final_step_index": final.get("step_index"),
            "final_optimization_cycle": final.get("optimization_cycle"),
            "final_S1_energy_eV": final.get("S1_energy_eV", ""),
            "final_S1_wavelength_nm": final.get("S1_wavelength_nm", ""),
            "final_S1_oscillator_strength": final.get("S1_oscillator_strength", ""),
            "final_S1_orca_root": final.get("S1_orca_root", ""),
            "final_S2_minus_S1_eV": final.get("S2_minus_S1_eV", ""),
            "final_brightest_state_label": final.get("brightest_all_state_label", ""),
            "final_brightest_orca_root": final.get("brightest_all_orca_root", ""),
            "final_brightest_oscillator_strength": final.get(
                "brightest_all_oscillator_strength", ""
            ),
            "step_count": len(steps),
            "near_degeneracy_step_count": sum(
                1 for step in steps if step.get("near_degeneracy_flag")
            ),
            "state_mixing_step_count": sum(
                1 for step in steps if step.get("state_mixing_flag")
            ),
            "oscillator_strength_jump_count": sum(
                1 for step in steps if step.get("oscillator_strength_jump_flag")
            ),
            "possible_root_flip_count": sum(
                1 for step in steps if step.get("possible_root_flip_flag")
            ),
        }

        s2_s1_gaps = [
            float(step["S2_minus_S1_eV"])
            for step in steps
            if step.get("S2_minus_S1_eV") not in (None, "")
        ]
        if s2_s1_gaps:
            final_summary["minimum_S2_minus_S1_eV"] = min(s2_s1_gaps)

        s1_wavelengths = [
            float(step["S1_wavelength_nm"])
            for step in steps
            if step.get("S1_wavelength_nm") not in (None, "")
        ]
        if s1_wavelengths:
            final_summary["maximum_S1_wavelength_nm"] = max(s1_wavelengths)

        s1_energies = [
            float(step["S1_energy_eV"])
            for step in steps
            if step.get("S1_energy_eV") not in (None, "")
        ]
        if s1_energies:
            final_summary["minimum_S1_energy_eV"] = min(s1_energies)

        s1_fosc_steps = [
            step
            for step in steps
            if step.get("S1_oscillator_strength") not in (None, "")
        ]
        if s1_fosc_steps:
            max_fosc_step = max(
                s1_fosc_steps,
                key=lambda step: float(step.get("S1_oscillator_strength") or 0.0),
            )
            final_summary["maximum_S1_oscillator_strength"] = max_fosc_step.get(
                "S1_oscillator_strength"
            )
            final_summary["step_of_maximum_S1_oscillator_strength"] = (
                max_fosc_step.get("step_index")
            )

        final_summary["brightest_state_change_count"] = self._count_value_changes(
            [step.get("brightest_all_orca_root") for step in steps]
        )
        final_summary["trajectory_class"] = self._classify_trajectory(
            initial,
            final,
            final_summary,
        )
        return final_summary

    def _classify_trajectory(
        self,
        initial: Dict[str, Any],
        final: Dict[str, Any],
        final_summary: Dict[str, Any],
    ) -> str:
        if final_summary.get("step_count", 0) < 2:
            return "insufficient_data"
        if final_summary.get("possible_root_flip_count", 0):
            return "mixed_or_state_instability"

        initial_wavelength = initial.get("S1_wavelength_nm")
        final_wavelength = final.get("S1_wavelength_nm")
        if initial_wavelength in (None, "") or final_wavelength in (None, ""):
            return "insufficient_data"
        delta_nm = float(final_wavelength) - float(initial_wavelength)
        if delta_nm >= _TRAJECTORY_WAVELENGTH_SHIFT_NM:
            return "red_relaxation_like"
        if delta_nm <= -_TRAJECTORY_WAVELENGTH_SHIFT_NM:
            return "blue_relaxation_like"
        if (
            final_summary.get("near_degeneracy_step_count", 0)
            or final_summary.get("state_mixing_step_count", 0)
        ):
            return "mixed_or_state_instability"
        return "insufficient_data"

    def _step_has_near_degeneracy(self, ranked_rows: List[Dict[str, Any]]) -> bool:
        low_rows = [
            row
            for row in ranked_rows
            if row.get("energy_rank") not in (None, "")
            and int(row.get("energy_rank")) <= 5
        ]
        for left, right in zip(low_rows, low_rows[1:]):
            gap = self._signed_energy_gap(right, left)
            if gap is not None and gap < _TRAJECTORY_NEAR_DEGENERACY_EV:
                return True
        return False

    def _step_has_state_mixing(self, ranked_rows: List[Dict[str, Any]]) -> bool:
        bright_low_rows = [
            row
            for row in ranked_rows
            if row.get("energy_rank") not in (None, "")
            and int(row.get("energy_rank")) <= 5
            and row.get("oscillator_strength") not in (None, "")
            and float(row.get("oscillator_strength")) >= _TRAJECTORY_BRIGHT_OSCILLATOR_STRENGTH
        ]
        if len(bright_low_rows) < 2:
            return False
        for left, right in zip(bright_low_rows, bright_low_rows[1:]):
            gap = self._signed_energy_gap(right, left)
            if gap is not None and gap < _TRAJECTORY_STATE_MIXING_EV:
                return True
        return False

    def _has_fosc_jump(self, previous: Any, current: Any) -> bool:
        if previous in (None, "") or current in (None, ""):
            return False
        previous_value = float(previous)
        current_value = float(current)
        if abs(current_value - previous_value) > _TRAJECTORY_FOSC_JUMP_ABS:
            return True
        smaller = min(abs(previous_value), abs(current_value))
        larger = max(abs(previous_value), abs(current_value))
        return (
            smaller > 0.0
            and larger >= _TRAJECTORY_BRIGHT_OSCILLATOR_STRENGTH
            and larger / smaller > _TRAJECTORY_FOSC_JUMP_FACTOR
        )

    def _signed_energy_gap(
        self,
        higher: Dict[str, Any],
        lower: Dict[str, Any],
    ) -> Optional[float]:
        high_energy = higher.get("excitation_energy_eV")
        low_energy = lower.get("excitation_energy_eV")
        if high_energy in (None, "") or low_energy in (None, ""):
            return None
        return float(high_energy) - float(low_energy)

    def _format_transition_label(self, transition: Dict[str, Any]) -> str:
        from_orbital = transition.get("from_orbital")
        to_orbital = transition.get("to_orbital")
        if from_orbital and to_orbital:
            return f"{from_orbital} -> {to_orbital}"
        return ""

    def _ranked_state_label(self, manifold: Any, rank: Any) -> str:
        if rank in (None, ""):
            return ""
        normalized = self._normalize_manifold(manifold)
        prefix = {
            "singlet": "S",
            "doublet": "D",
            "triplet": "T",
            "quartet": "Q",
            "spin-flip": "SF",
            "soc": "SOC",
        }.get(normalized or "", "S")
        return f"{prefix}{rank}"

    def _spectrum_transition_manifold(
        self,
        transition: Dict[str, Any],
    ) -> Optional[str]:
        suffix = str(transition.get("to_state_suffix") or "").strip()
        match = re.match(r"(\d+)", suffix)
        if not match:
            return None
        multiplicity = int(match.group(1))
        return {
            1: "singlet",
            2: "doublet",
            3: "triplet",
            4: "quartet",
        }.get(multiplicity)

    def _sort_number(self, value: Any) -> float:
        if value in (None, ""):
            return float("inf")
        return float(value)

    def _count_value_changes(self, values: List[Any]) -> int:
        cleaned = [value for value in values if value not in (None, "")]
        return sum(
            1
            for previous, current in zip(cleaned, cleaned[1:])
            if previous != current
        )

    def _build_summary(
        self,
        input_blocks: List[Dict[str, Any]],
        excited_state_blocks: List[Dict[str, Any]],
        nto_states: List[Dict[str, Any]],
        spectra: Dict[str, Dict[str, Any]],
        total_energy_blocks: List[Dict[str, Any]],
        trajectory: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        summary: Dict[str, Any] = {}

        if input_blocks:
            first_block = input_blocks[0]
            summary["input_block"] = first_block.get("block")
            for key in ("nroots", "tda", "donto"):
                if key in first_block.get("settings", {}):
                    summary[key] = first_block["settings"][key]

        if excited_state_blocks:
            final_blocks = self._final_excited_state_blocks(excited_state_blocks)
            final_block = (
                self._select_primary_final_state_block(
                    final_blocks,
                    input_blocks=input_blocks,
                )
                or excited_state_blocks[-1]
            )
            summary["excited_state_block_count"] = len(excited_state_blocks)
            summary["final_state_manifold_count"] = len(final_blocks)
            summary["final_method"] = final_block.get("method")
            if final_block.get("manifold") is not None:
                summary["final_manifold"] = final_block.get("manifold")
            final_states = list(final_block.get("states", []))
            summary["final_state_count"] = len(final_states)
            # Surface the ordering diagnostic in the summary so markdown, CSV,
            # and CLI code do not need to recompute it.
            summary["final_state_order_matches_root_order"] = final_block.get(
                "energy_order_matches_root_order"
            )
            summary["significant_transition_weight_threshold"] = (
                _SIGNIFICANT_TRANSITION_WEIGHT_THRESHOLD
            )
            summary["minimum_recommended_root_count"] = (
                _MINIMUM_RECOMMENDED_ROOT_COUNT
            )
            ranked_states = sorted(
                final_states,
                key=lambda state: state.get("energy_rank", float("inf")),
            )
            summary["recommended_lowest_roots"] = [
                {
                    "state": state.get("state"),
                    "energy_rank": state.get("energy_rank"),
                    "energy_eV": state.get("energy_eV"),
                    "wavelength_nm": state.get("wavelength_nm"),
                }
                for state in ranked_states[:_MINIMUM_RECOMMENDED_ROOT_COUNT]
            ]

        if nto_states:
            summary["nto_state_count"] = len(nto_states)
            summary["nto_energy_match_tolerance_eV"] = _NTO_ENERGY_MATCH_TOLERANCE_EV
            summary["significant_nto_occupation_threshold"] = (
                _SIGNIFICANT_NTO_OCCUPATION_THRESHOLD
            )
            # All NTOs should link back to the same-root TDDFT state within the
            # accepted tolerance; if not, the file is worth a closer look.
            summary["nto_root_alignment_consistent"] = all(
                nto_state.get("energy_match_consistent", True)
                for nto_state in nto_states
            )

        if spectra:
            summary["spectrum_tables"] = sorted(spectra)

        if total_energy_blocks:
            final_energy = total_energy_blocks[-1]
            if "root" in final_energy:
                summary["final_root"] = final_energy["root"]
            if "delta_energy_Eh" in final_energy:
                summary["delta_energy_Eh"] = final_energy["delta_energy_Eh"]

        if trajectory:
            summary["trajectory_state_row_count"] = len(
                trajectory.get("state_rows") or []
            )
            summary["trajectory_step_count"] = len(
                trajectory.get("step_summaries") or []
            )
            final_summary = trajectory.get("final_summary") or {}
            if final_summary.get("trajectory_class"):
                summary["trajectory_class"] = final_summary.get("trajectory_class")

        return summary

    def _step_metadata(self, lines: List[str], index: int) -> Dict[str, Any]:
        cycle = self._nearest_geometry_optimization_cycle(lines, index)
        if cycle is None:
            return {
                "source_context": "final_single_point_tddft",
                "step_index": 1,
                "optimization_cycle_label": "single_point_or_initial_spectrum",
            }
        return {
            "source_context": "optimization_step_spectrum",
            "step_index": cycle,
            "optimization_cycle": cycle,
            "optimization_cycle_label": f"optimization_cycle_{cycle}",
        }

    def _parse_root_following_records(
        self,
        lines: List[str],
    ) -> List[Dict[str, Any]]:
        records: Dict[Any, Dict[str, Any]] = {}
        current_cycle: Optional[int] = None

        for index, line in enumerate(lines):
            cycle_match = self._GEOM_OPT_CYCLE_RE.search(line)
            if cycle_match:
                current_cycle = int(cycle_match.group(1))

            overlap_match = self._ROOT_FOLLOW_OVERLAP_RE.search(line)
            ratio_match = self._ROOT_FOLLOW_RATIO_RE.search(line)
            root_update_match = self._ROOT_UPDATE_RE.search(line)
            if not (overlap_match or ratio_match or root_update_match):
                continue

            cycle = current_cycle
            if cycle is None:
                cycle = self._nearest_geometry_optimization_cycle(lines, index)
            key: Any = cycle if cycle is not None else f"line_{index + 1}"
            record = records.setdefault(
                key,
                {
                    "line_start": index + 1,
                    **self._step_metadata(lines, index),
                },
            )
            record["line_end"] = index + 1
            if overlap_match:
                overlap = float(overlap_match.group(1))
                record["root_following_overlap"] = overlap
                record["transition_density_overlap"] = overlap
            if ratio_match:
                record["root_following_second_largest_ratio"] = float(
                    ratio_match.group(1)
                )
            if root_update_match:
                record["updated_iroot"] = int(root_update_match.group(1))

        return sorted(
            records.values(),
            key=lambda record: (
                self._sort_number(record.get("step_index")),
                self._sort_number(record.get("line_start")),
            ),
        )

    def _nearest_geometry_optimization_cycle(
        self, lines: List[str], index: int
    ) -> Optional[int]:
        source_index = self.source_index
        if (source_index is not None and 0 <= index < len(lines)
                and source_index.applies_to(lines) and source_index.supports(self._SOURCE_MARKERS)):
            event = source_index.at_or_before(self._GEOM_OPT_CYCLE_MARKER.key, index)
            return int(event.groups[0]) if event is not None else None
        for j in range(index, -1, -1):
            match = self._GEOM_OPT_CYCLE_RE.search(lines[j])
            if match:
                return int(match.group(1))
        return None

    def _nearest_followiroot_setting(
        self, lines: List[str], index: int
    ) -> Optional[bool]:
        for j in range(index, max(-1, index - 1200), -1):
            match = self._FOLLOW_IROOT_RE.search(lines[j])
            if match:
                return self._parse_bool_like(match.group(1))
        return None

    def _followiroot_setting_in_block(
        self, lines: List[str], start: int, stop: int
    ) -> Optional[bool]:
        for line in lines[start:stop]:
            match = self._FOLLOW_IROOT_RE.search(line)
            if match:
                return self._parse_bool_like(match.group(1))
        return None

    def _find_print_threshold(
        self, lines: List[str], start: int, stop: int
    ) -> Optional[float]:
        for j in range(start, min(stop, len(lines))):
            match = self._PRINT_THRESHOLD_RE.search(lines[j])
            if match:
                return self.safe_float(match.group(1))
        return None

    def _build_state_dict(
        self,
        state_match: re.Match,
        block: Dict[str, Any],
        order_in_block: int,
    ) -> Dict[str, Any]:
        energy_cm1 = float(state_match.group("energy_cm1"))
        state_data: Dict[str, Any] = {
            "block_index": block["block_index"],
            "source_context": block.get("source_context"),
            "step_index": block.get("step_index"),
            "optimization_cycle": block.get("optimization_cycle"),
            "optimization_cycle_label": block.get("optimization_cycle_label"),
            "method": block.get("method"),
            "manifold": block.get("manifold"),
            "order_in_block": order_in_block,
            "state": int(state_match.group("state")),
            "energy_au": float(state_match.group("energy_au")),
            "energy_eV": float(state_match.group("energy_ev")),
            "energy_cm1": energy_cm1,
            "wavelength_nm": self._wavelength_from_cm1(energy_cm1),
            "transitions": [],
        }

        if state_match.group("s_squared") is not None:
            state_data["s_squared"] = float(state_match.group("s_squared"))
        if state_match.group("symmetry") is not None:
            state_data["symmetry"] = state_match.group("symmetry")
        if state_match.group("multiplicity") is not None:
            state_data["multiplicity"] = int(state_match.group("multiplicity"))

        return state_data

    def _build_excitation_dict(self, match: re.Match) -> Dict[str, Any]:
        transition = self._build_orbital_pair_dict(
            from_orbital=match.group("from_orbital"),
            to_orbital=match.group("to_orbital"),
        )
        transition["weight"] = float(match.group("weight"))
        if match.group("coefficient") is not None:
            transition["coefficient"] = float(match.group("coefficient"))
        return transition

    def _build_orbital_pair_dict(
        self, from_orbital: str, to_orbital: str
    ) -> Dict[str, Any]:
        return build_orbital_pair_dict(from_orbital, to_orbital)

    def _parse_spectrum_row(
        self, line: str, value_fields: List[str]
    ) -> Optional[Dict[str, Any]]:
        return parse_spectrum_row(line, value_fields)

    def _is_excited_state_boundary(self, stripped: str) -> bool:
        upper = stripped.upper()
        return (
            upper.startswith("NATURAL TRANSITION ORBITALS FOR STATE")
            or upper.startswith("STORING AMPLITUDES IN GBW FILE")
            or "ABSORPTION SPECTRUM VIA TRANSITION" in upper
            or "CD SPECTRUM VIA TRANSITION" in upper
            or self._TOTAL_ENERGY_HEADER in upper
        )

    def _is_nto_boundary(self, stripped: str) -> bool:
        upper = stripped.upper()
        return (
            "ABSORPTION SPECTRUM VIA TRANSITION" in upper
            or "CD SPECTRUM VIA TRANSITION" in upper
            or self._TOTAL_ENERGY_HEADER in upper
            or upper.startswith("TD-DFT/TDA-EXCITATION SPECTRA")
        )

    def _split_orbital_label(self, label: str) -> Tuple[Optional[int], Optional[str]]:
        return split_orbital_label(label)

    def _split_state_label(self, label: str) -> Tuple[Optional[int], Optional[str]]:
        return split_state_label(label)

    def _parse_scalar(self, value: str) -> Any:
        cleaned = value.strip().strip('"').strip("'")
        lowered = cleaned.lower()

        if lowered in {"true", "yes", "on"}:
            return True
        if lowered in {"false", "no", "off"}:
            return False
        if "," in cleaned:
            parts = [part.strip() for part in cleaned.split(",")]
            if parts and all(
                re.fullmatch(r"[-+]?\d+", part)
                or re.fullmatch(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", part)
                for part in parts
            ):
                parsed: List[Any] = []
                for part in parts:
                    if re.fullmatch(r"[-+]?\d+", part):
                        parsed.append(int(part))
                    else:
                        parsed.append(float(part))
                return parsed
        if re.fullmatch(r"[-+]?\d+", cleaned):
            return int(cleaned)
        if re.fullmatch(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", cleaned):
            return float(cleaned)
        return cleaned

    def _parse_bool_like(self, value: Any) -> Optional[bool]:
        if isinstance(value, bool):
            return value
        if value is None:
            return None
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "on"}:
                return True
            if lowered in {"false", "no", "off"}:
                return False
        return None

    def _normalize_manifold(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip().lower()
        if not cleaned:
            return None
        if cleaned.endswith("s"):
            cleaned = cleaned[:-1]
        aliases = {
            "singlet": "singlet",
            "doublet": "doublet",
            "triplet": "triplet",
            "quartet": "quartet",
            "sf": "spin-flip",
            "spin-flip": "spin-flip",
            "soc": "soc",
        }
        return aliases.get(cleaned, cleaned)

    def _format_state_label(
        self, manifold: Optional[str], root: Optional[int]
    ) -> Optional[str]:
        if root is None:
            return None
        prefix_map = {
            "singlet": "S",
            "triplet": "T",
            "soc": "SOC",
            "spin-flip": "SF",
        }
        prefix = prefix_map.get((manifold or "").lower())
        if prefix == "SOC":
            return f"{prefix}{root}"
        if prefix:
            return f"{prefix}{root}"
        return f"root {root}"

    def _wavelength_from_cm1(self, energy_cm1: float) -> Optional[float]:
        if not energy_cm1:
            return None
        return 1.0e7 / energy_cm1


def _matches_excited_state_optimization(
    meta: Dict[str, Any],
    data: Dict[str, Any],
    context: Dict[str, Any],
    deltascf: Dict[str, Any],
    excited_state_optimization: Dict[str, Any],
) -> bool:
    """Match excited-state optimizations from the same module that parses them."""

    del meta, data, context, deltascf
    return bool(excited_state_optimization)


def _excited_state_target_label_from_payload(excopt: Dict[str, Any]) -> str:
    """Return a compact target label such as S1/T2/root 3."""

    label = str(excopt.get("target_state_label") or "").strip()
    if label:
        return label
    root = excopt.get("target_root")
    if root is None:
        root = excopt.get("final_root")
    if root is None:
        return ""
    return f"root {root}"


def _build_excited_state_optimization_label(
    meta: Dict[str, Any],
    data: Dict[str, Any],
    deltascf: Dict[str, Any],
    excited_state_optimization: Dict[str, Any],
) -> str:
    del meta, data, deltascf
    target = _excited_state_target_label_from_payload(excited_state_optimization)
    if target:
        return f"Excited-state optimization ({target})"
    return "Excited-state optimization"


def _build_excited_state_target_label(
    meta: Dict[str, Any],
    data: Dict[str, Any],
    deltascf: Dict[str, Any],
    excited_state_optimization: Dict[str, Any],
) -> str:
    del meta, data, deltascf
    return _excited_state_target_label_from_payload(excited_state_optimization)


def _render_excited_state_optimization_markdown_sections(
    data: Dict[str, Any],
    format_number: Callable[[Any, str], str],
    make_table: Callable[[List[tuple]], str],
    render_options: RenderOptions,
) -> List[tuple[str, str]]:
    """Render excited-state optimization sections from the owning TDDFT module."""

    from ..job_series import get_geom_opt_series
    from ..output import job_state as _job_state
    from ..output.markdown_sections_basic import render_geom_opt_section
    from ..output.markdown_sections_state import render_excited_state_opt_section

    sections: List[tuple[str, str]] = []

    excited_body = render_excited_state_opt_section(
        data,
        get_excited_state_opt_data=_job_state.get_excited_state_opt_data,
        excited_state_target_label=_job_state.excited_state_target_label,
        yes_no_unknown=_job_state.yes_no_unknown,
        format_number=format_number,
        make_table=make_table,
    )
    if excited_body:
        sections.append(("Excited-State Geometry Optimization", excited_body))

    geom_opt = get_geom_opt_series(data)
    geom_opt_body = (
        render_geom_opt_section(
            geom_opt,
            format_number=format_number,
            make_table=make_table,
            cycle_preview_count=render_options.geom_opt_cycle_preview_count,
        )
        if geom_opt
        else ""
    )
    if geom_opt_body:
        sections.append(("Geometry Optimization", geom_opt_body))

    return sections


def _render_excited_state_optimization_comparison_sections(
    datasets: List[Dict[str, Any]],
    labels: List[str],
    format_number: Callable[[Any, str], str],
    make_table: Callable[[List[tuple]], str],
    render_options: RenderOptions,
) -> List[tuple[str, str]]:
    """Render excited-state optimization comparison output from the TDDFT module."""

    del format_number, render_options

    from ..job_family_registry import get_calculation_family_plugin
    from ..output import job_state as _job_state

    if not any(
        get_calculation_family_plugin(dataset).family == "excited_state_optimization"
        for dataset in datasets
    ):
        return []

    rows = [("", "electronic state", "target", "input", "followiroot", "SOC grad", "final root")]
    for label, dataset in zip(labels, datasets):
        if get_calculation_family_plugin(dataset).family != "excited_state_optimization":
            rows.append((label, "—", "—", "—", "—", "—", "—"))
            continue
        excited_state_optimization = _job_state.get_excited_state_opt_data(dataset)
        rows.append((
            label,
            _job_state.electronic_state_label(dataset, ground_state_label="ground-state") or "ground-state",
            _job_state.excited_state_target_label(excited_state_optimization) or "—",
            (
                f"%{excited_state_optimization.get('input_block')}"
                if excited_state_optimization.get("input_block")
                else "—"
            ),
            (
                _job_state.yes_no_unknown(excited_state_optimization.get("followiroot"))
                if "followiroot" in excited_state_optimization
                else "—"
            ),
            (
                _job_state.yes_no_unknown(excited_state_optimization.get("socgrad"))
                if "socgrad" in excited_state_optimization
                else "—"
            ),
            (
                str(excited_state_optimization.get("final_root"))
                if excited_state_optimization.get("final_root") is not None
                else "—"
            ),
        ))
    return [("Excited-State Optimization", make_table(rows))]


def _write_excited_state_optimization_csv_sections(
    data: Dict[str, Any],
    directory: Path,
    stem: str,
    write_csv: Callable[[Path, str, List[Dict[str, Any]], List[str]], Path],
) -> List[Path]:
    """Write excited-state optimization CSV output from the TDDFT module."""

    from ..output import job_state as _job_state
    from ..output.csv_sections_basic import write_geom_opt_section
    from ..output.csv_sections_state import write_excited_state_optimization_section

    files = write_excited_state_optimization_section(
        data,
        directory,
        stem,
        write_csv=write_csv,
        electronic_state_label=lambda dataset: _job_state.electronic_state_label(
            dataset,
            ground_state_label="Ground-state",
        ),
        get_excited_state_opt_data=_job_state.get_excited_state_opt_data,
        excited_state_target_label=_job_state.excited_state_target_label,
        bool_to_label=_job_state.bool_to_label,
        format_simple_vector=_job_state.format_simple_vector,
    )
    files.extend(
        write_geom_opt_section(
            data,
            directory,
            stem,
            write_csv=write_csv,
        )
    )
    return files


PLUGIN_BUNDLES = (
    PluginBundle(
        metadata=PluginMetadata(
            key="excited_state_optimization",
            name="Excited-State Optimization Family",
            short_help="Built-in excited-state optimization family behavior owned by the TDDFT module.",
            description=(
                "Owns normalized excited-state-optimization family "
                "classification plus the family-specific markdown and CSV "
                "hooks used by downstream renderers."
            ),
            docs_path="README.md",
            examples=(
                "orca_parser excited_opt.out --markdown",
                "orca_parser *.out --compare",
            ),
        ),
        calculation_families=(
            CalculationFamilyPlugin(
                cache_version="1",
                family="excited_state_optimization",
                default_calculation_label="Excited-State Geometry Optimization",
                matcher=_matches_excited_state_optimization,
                electronic_state_kind="excited_state_optimization",
                build_special_electronic_state_label=_build_excited_state_optimization_label,
                build_state_target_label=_build_excited_state_target_label,
                render_markdown_sections=_render_excited_state_optimization_markdown_sections,
                render_comparison_sections=_render_excited_state_optimization_comparison_sections,
                csv_writers=(_write_excited_state_optimization_csv_sections,),
                comparison_order=20,
            ),
        ),
        parser_sections=(
            ParserSectionPlugin("tddft", TDDFTModule, source_markers=TDDFTModule._SOURCE_MARKERS, cache_version="1"),
        ),
        parser_aliases=(
            ParserSectionAlias(name="tddft", section_keys=("tddft",)),
        ),
        markdown_sections=(
            TDDFT_MARKDOWN_SECTION_PLUGIN,
        ),
        csv_sections=(
            TDDFT_CSV_SECTION_PLUGIN,
        ),
    ),
)
