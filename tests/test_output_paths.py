from pathlib import Path

import pytest

from orca_parser.__main__ import _build_output_stems
from orca_parser.output_paths import build_output_stems
from orca_parser.output_paths import reserve_output_stem


def test_existing_exports_and_active_reservations_are_preserved(tmp_path):
    (tmp_path / "job.json").write_text("native ORCA sidecar", encoding="utf-8")
    (tmp_path / "job__2_csv").mkdir()
    with reserve_output_stem(tmp_path, "job", [".json", "_csv"]) as first:
        assert first == "job__3"
        with reserve_output_stem(tmp_path, "job", [".json", "_csv"]) as second:
            assert second == "job__4"
    assert (tmp_path / "job.json").read_text(encoding="utf-8") == "native ORCA sidecar"
    assert not list(tmp_path.glob("*.lock"))


def test_reservation_is_released_when_a_writer_fails(tmp_path):
    with pytest.raises(RuntimeError):
        with reserve_output_stem(tmp_path, "job", [".md"]):
            raise RuntimeError("writer failed")
    with reserve_output_stem(tmp_path, "job", [".md"]) as stem:
        assert stem == "job"


@pytest.mark.parametrize("flat_outdir", [False, True])
def test_same_parent_out_and_log_have_distinct_output_names(flat_outdir):
    files = [Path("archive/job.out"), Path("archive/job.log")]
    stems = build_output_stems(files, flat_outdir=flat_outdir)
    assert len({stem.casefold() for stem in stems}) == 2
    assert stems[0].endswith("__out")
    assert stems[1].endswith("__log")
    assert _build_output_stems(files, flat_outdir=flat_outdir) == stems


def test_generated_names_do_not_overwrite_original_or_other_generated_names():
    files = [
        Path("a/job.out"), Path("b/job.out"), Path("c/a__job.out"),
        Path("d/a__job__2.out"), Path("x/a/job.out"), Path("x_a/job.out"),
    ]
    stems = build_output_stems(files, flat_outdir=True)
    assert len(set(stem.casefold() for stem in stems)) == len(files)
    assert stems[2:4] == ["a__job", "a__job__2"]


def test_parent_prefixes_are_shortest_unique_and_unique_inputs_keep_names():
    files = [
        Path("a/EtOH/S1/job.out"), Path("a/EtOH/S1b/job.out"),
        Path("b/EtOH/S1/job.out"), Path("archive/unique.out"),
    ]
    assert build_output_stems(files, flat_outdir=True) == [
        "a__EtOH__S1__job", "S1b__job", "b__EtOH__S1__job", "unique",
    ]
    assert build_output_stems(files, flat_outdir=False) == ["job", "job", "job", "unique"]


def test_sanitized_parent_collisions_and_repeated_paths_terminate_uniquely():
    files = [Path("a!/job.out"), Path("a?/job.out"), Path("a?/job.out")]
    stems = build_output_stems(files, flat_outdir=True)
    assert len({stem.casefold() for stem in stems}) == len(files)


def test_unique_name_reservation_is_case_insensitive():
    files = [Path("a/job.out"), Path("b/JOB.out"), Path("c/A__JOB.out")]
    stems = build_output_stems(files, flat_outdir=True)
    assert len({stem.casefold() for stem in stems}) == len(files)
    assert stems[2] == "A__JOB"


def test_long_parent_paths_keep_generated_filename_components_bounded():
    shared = Path("a" * 80) / ("b" * 80) / ("c" * 80)
    files = [shared / "job.out", shared / "job.log"]
    stems = build_output_stems(files, flat_outdir=True)
    assert len(set(stems)) == 2
    assert all(len(stem + ".json") <= 255 for stem in stems)
    assert all(stem.startswith("c" * 80) for stem in stems)

    files = [Path("one") / shared / "job.out", Path("two") / shared / "job.out"]
    stems = build_output_stems(files, flat_outdir=True)
    assert len(set(stems)) == 2
    assert all(len(stem + ".json") <= 255 for stem in stems)
