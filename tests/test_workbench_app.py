import queue
from types import SimpleNamespace

import pytest

pytest.importorskip("tkinter")

from orca_workbench import app
from orca_workbench.service import ExportOptions, WorkbenchResult


def test_desktop_preview_reuses_prepared_provenance(monkeypatch, tmp_path):
    item = WorkbenchResult(path=tmp_path / "fixture.out", status="parsed", provenance_text="Prepared source details")
    previews = []
    host = SimpleNamespace(tree=SimpleNamespace(selection=lambda: ["item"]), item_by_key={"key": "item"},
        results={"key": item}, _format_outputs=lambda result: "outputs", _set_preview_text=lambda *values: previews.append(values))
    def forbidden(data):
        raise AssertionError("Prepared provenance was recalculated")
    monkeypatch.setattr(app, "build_provenance_text", forbidden)
    for _ in range(2):
        app.OrcaWorkbenchApp._on_tree_select(host, None)
    assert [preview[1] for preview in previews] == ["Prepared source details"] * 2


def test_desktop_batch_continues_after_unexpected_job_error(monkeypatch, tmp_path):
    paths = [tmp_path / "a" / "job.out", tmp_path / "b" / "job.out"]
    stems = []

    def parse(path, **kwargs):
        stems.append(kwargs["export_options"].output_stem)
        if path == paths[0]:
            raise RuntimeError("fixture failure")
        return WorkbenchResult(path=path, status="parsed")

    monkeypatch.setattr(app, "parse_orca_file", parse)
    host = SimpleNamespace(event_queue=queue.Queue())
    app.OrcaWorkbenchApp._run_parse_batch(host, paths, None, {}, ExportOptions(output_dir=tmp_path / "exports"))
    events = list(host.event_queue.queue)
    assert [value.status for event, value in events if event == "result"] == ["failed", "parsed"]
    assert events[-1] == ("done", None)
    assert len(set(stems)) == 2


def test_desktop_batch_planning_error_emits_results_and_done(monkeypatch, tmp_path):
    def fail(*args):
        raise OSError("fixture planning failure")

    monkeypatch.setattr(app, "batch_export_options", fail)
    host = SimpleNamespace(event_queue=queue.Queue())
    app.OrcaWorkbenchApp._run_parse_batch(host, [tmp_path / "job.out"], None, {}, ExportOptions())
    events = list(host.event_queue.queue)
    assert any(event == "batch_warning" for event, _value in events)
    assert [value.status for event, value in events if event == "result"] == ["failed"]
    assert events[-1] == ("done", None)
