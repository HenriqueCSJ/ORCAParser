from __future__ import annotations

import importlib
import sys
import uuid

from orca_parser.plugin_discovery import bootstrap_plugin_bundles


def test_discovery_ignores_sync_copies_without_executing_them(tmp_path, monkeypatch):
    package_name = f"discovery_fixture_{uuid.uuid4().hex}"
    package = tmp_path / package_name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "valid_plugin.py").write_text(
        "from orca_parser.plugin_bundle import PluginBundle, PluginMetadata\n"
        "PLUGIN_BUNDLE = PluginBundle(metadata=PluginMetadata(\n"
        f"    key='{package_name}', name='Fixture plugin', short_help='Test plugin'))\n",
        encoding="utf-8",
    )
    for name in ("valid_plugin-NotebookAW.py", "valid_plugin (conflicted copy).py", "_private.py"):
        (package / name).write_text(
            "raise AssertionError('Backup/private module must not execute')\n",
            encoding="utf-8",
        )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    discovered = bootstrap_plugin_bundles([package_name])

    assert [bundle.metadata.key for bundle in discovered] == [package_name]
    assert bootstrap_plugin_bundles([package_name]) == ()
    assert f"{package_name}.valid_plugin-NotebookAW" not in sys.modules
