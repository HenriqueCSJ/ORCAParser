"""Lexical reuse preserves source bounds and isolates simultaneous parser inputs."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import threading

import pytest

from orca_parser import ORCAParser
from orca_parser.modules.base import BaseModule
from orca_parser.modules import casscf, density_analysis
from orca_parser.modules.tddft import TDDFTModule
from orca_parser.parser_section_plugin import ParserSectionPlugin
from orca_parser.source_index import SourceIndex, SourceMarker


def test_markers_share_one_pass_and_queries_never_scan_source():
    class Lines(list):
        scans = 0
        def __iter__(self):
            self.scans += 1
            return super().__iter__()
    lines = Lines(["header", "  ROOT 4 ", "ROOT 5", "end"])
    pattern = re.compile(r"ROOT (\d+)")
    index = SourceIndex(lines, [SourceMarker("one", pattern), SourceMarker("alias", pattern), SourceMarker("absent", "missing")])
    assert lines.scans == 1
    assert index.events("one")[0] is index.events("alias")[0]
    assert index.at_or_before("one", 0) is None
    assert index.at_or_before("one", 1).groups == ("4",)
    for _ in range(100):
        assert index.count_through("one", 2) == 2
        assert index.at_or_before("one", 3).groups == ("5",)
    assert lines.scans == 1
    assert index.first("absent") is None
    with pytest.raises(KeyError): index.events("undeclared")
    with pytest.raises(TypeError): index._events["one"] = ()


def test_empty_index_does_not_visit_lines_and_marker_declaration_is_frozen():
    class Lines(list):
        def __iter__(self): raise AssertionError("No marker needs a scan")
    assert SourceIndex(Lines(["unused"]), []).supports(())
    declarations = [SourceMarker("root", "ROOT")]
    plugin = ParserSectionPlugin("fixture", BaseModule, source_markers=declarations)
    declarations.clear()
    assert len(plugin.source_markers) == 1


@pytest.mark.parametrize("pattern", [re.compile(r"STATE (Alpha|Beta)(?: (\d+))?", re.I),
    re.compile(r"POINT (X|Y)", re.I), re.compile(r"[A-z] (\u0041)", re.I),
    re.compile(r"(?P<kind>STATE) (ALPHA)", re.I), re.compile(r"(?i:STATE) (ALPHA)")])
def test_regex_acceleration_preserves_unicode_and_original_capture_text(pattern):
    lines = ["STATE ALPHA 7", "  state Beta", "ſTATE alpha", "POINT X", "POİNT Y", "_ a", "state ALPHA"]
    index = SourceIndex(lines, [SourceMarker("test", pattern)])
    expected = [(i, match.groups()) for i,line in enumerate(lines) if (match := pattern.search(line))]
    assert [(event.line, event.groups) for event in index.events("test")] == expected


@pytest.mark.parametrize("marker", [SourceMarker("", "ROOT"), SourceMarker("bad", " ROOT"),
    SourceMarker("bad", ""), SourceMarker("bad", re.compile(b"ROOT")), SourceMarker("bad", re.compile("ROOT"), True)])
def test_invalid_marker_is_rejected_before_publication(marker):
    with pytest.raises(ValueError): SourceIndex([], [marker])


def test_key_collisions_reject_conflicting_grammar_but_identical_keys_do_not_double_count():
    marker = SourceMarker("root", "ROOT")
    index = SourceIndex(["ROOT"], [marker, marker])
    assert index.count_through("root", 0) == 1
    with pytest.raises(ValueError, match="Conflicting source marker"):
        SourceIndex([], [marker, SourceMarker("root", "OTHER")])


def test_changed_buffer_length_cannot_be_indexed_or_reused():
    class ChangingLines(list):
        def __iter__(self):
            self.append("unexpected")
            return super().__iter__()
    with pytest.raises(ValueError, match="changed"):
        SourceIndex(ChangingLines(["ROOT"]), [SourceMarker("root", "ROOT")])
    lines = ["ROOT"]
    index = SourceIndex(lines, [SourceMarker("root", "ROOT")])
    lines.clear()
    assert not index.applies_to(lines)


def test_casscf_index_matches_legacy_prefix_scopes_including_case_and_empty_prefixes():
    lines = ["before", "  ORCA-CASSCF  ", "orca-casscf", "NEVPT2 Results", "root", "QD-NEVPT2 RESULTS", "ORCA-CASSCF"]
    index = SourceIndex(lines, casscf._SOURCE_MARKERS)
    for position in range(-3, len(lines) + 3):
        assert casscf._calculation_occurrence(lines, position, index) == casscf._calculation_occurrence(lines, position)
        for heading in ["CASSCF", "NEVPT2 Results", "QD-NEVPT2 Results"]:
            assert casscf._method_context(lines, heading, position, index) == casscf._method_context(lines, heading, position)
    assert casscf._calculation_occurrence(lines, 2, index) == 0
    assert casscf._method_context(lines, "CASSCF", 2, index)["method_occurrence"] == 1


def test_distinct_cycle_grammars_and_final_boundary_match_legacy_results():
    lines = ["before", "OPTIMIZATION CYCLE 3", "x", "GEOMETRY  OPTIMIZATION   CYCLE 4", "x",
        "GEOMETRY OPTIMIZATION CYCLE 7", "x", "FINAL ENERGY EVALUATION AT THE STATIONARY POINT", "x",
        "GEOMETRY OPTIMIZATION CYCLE 7", "x"]
    index = SourceIndex(lines, (*density_analysis._SOURCE_MARKERS, *TDDFTModule._SOURCE_MARKERS))
    module = TDDFTModule({})
    expected = [module._nearest_geometry_optimization_cycle(lines, i) for i in range(len(lines))]
    module.bind_source_index(index)
    assert [module._nearest_geometry_optimization_cycle(lines, i) for i in range(len(lines))] == expected
    assert expected[3] == 4
    for position in range(-1, len(lines) + 1):
        assert density_analysis._stage_for_line(lines, position, index) == density_analysis._stage_for_line(lines, position)
    assert density_analysis._stage_for_line(lines, 3, index)["optimization_cycle"] is None
    assert density_analysis._stage_for_line(lines, 7, index)["stage"] == "initial"
    assert density_analysis._stage_for_line(lines, 8, index)["stage"] == "final"


def test_slices_and_foreign_indexes_fall_back_without_inheriting_absolute_coordinates():
    lines = ["GEOMETRY OPTIMIZATION CYCLE 7", "ORCA-CASSCF", "unscoped", "end"]
    index = SourceIndex(lines, (*TDDFTModule._SOURCE_MARKERS, *casscf._SOURCE_MARKERS, *density_analysis._SOURCE_MARKERS))
    module = TDDFTModule({})
    module.bind_source_index(index)
    sliced = lines[2:]
    assert not index.applies_to(sliced)
    assert module._nearest_geometry_optimization_cycle(sliced, 0) is None
    assert "method_occurrence" not in casscf._method_context(sliced, "CASSCF", 0, index)
    assert density_analysis._stage_for_line(sliced, 0, index)["stage"] == "single_point"
    foreign = SourceIndex(lines, [SourceMarker("unrelated", "ROOT")])
    assert casscf._method_context(lines, "CASSCF", 2, foreign)["method_occurrence"] == 0
    module.bind_source_index(foreign)
    new = module.source_index_for(lines, TDDFTModule._SOURCE_MARKERS)
    assert new is not foreign and new.supports(TDDFTModule._SOURCE_MARKERS)


def test_parser_shares_plugin_index_only_within_its_own_parse(monkeypatch, tmp_path):
    from orca_parser import parser as parser_module
    marker = SourceMarker("extension:anchor", "ANCHOR")
    barrier = threading.Barrier(2)
    seen = []
    lock = threading.Lock()
    class Plugin(BaseModule):
        def parse(self, lines):
            barrier.wait(timeout=10)
            with lock: seen.append(self.source_index)
            assert self.source_index.applies_to(lines)
            return {"count": self.source_index.count_through(marker.key, len(lines))}
    plugins = (ParserSectionPlugin("first", Plugin, source_markers=(marker,)),
               ParserSectionPlugin("second", Plugin, source_markers=(marker,)))
    monkeypatch.setattr(parser_module, "iter_active_parser_section_plugins", lambda active: plugins)
    paths = []
    for number in [1, 2]:
        path = tmp_path / f"{number}.out"
        path.write_text("Program Version 6.1.0\n" + "ANCHOR\n" * number + "ORCA TERMINATED NORMALLY\n", encoding="utf-8")
        paths.append(path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        data = list(pool.map(lambda path: ORCAParser(path).parse(), paths))
    assert [item["first"]["count"] for item in data] == [1, 2]
    assert all(item["first"] == item["second"] for item in data)
    assert len({id(index) for index in seen}) == 2
    assert sorted(sum(other is index for other in seen) for index in {id(value): value for value in seen}.values()) == [2, 2]
    for item in data:
        json.dumps(item)  # The index and compiled regexes never enter exported context.
