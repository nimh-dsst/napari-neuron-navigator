"""Startup with real Qt project controls and isolated temporary data."""

from dataclasses import replace
from pathlib import Path

import pytest

from napari_neuron_navigator.analysis.region_profile import (
    build_region_profile,
    default_region_profile_path,
)
from napari_neuron_navigator.provenance_store import ProvenanceStore
from napari_neuron_navigator.startup_settings import StartupSettings
from napari_neuron_navigator.temporary_projects import is_temporary
from tests.test_provenance_widget import create_population, wait_task, write_source
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414
from tests.test_region_profile_stage1 import _write_source
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414


@pytest.fixture
def defaults(tmp_path):
    root = tmp_path / "projects"
    root.mkdir()
    source = tmp_path / "neurons.parquet"
    write_source(source)
    return StartupSettings(
        project_root=str(root),
        parquet=str(source),
        atlas="allen_mouse_100um",
    )


def test_settings_dialog_validation_cancel_and_launch(
    owner, qt_app, defaults, monkeypatch
):
    from napari_neuron_navigator.widgets.startup_settings import StartupSettingsDialog

    def edit(dialog):
        assert not dialog.auto_start.isEnabled()
        dialog.root.setText(defaults.project_root)
        dialog.count.setValue(3)
        dialog.storage_limit.setValue(250)
        dialog.atlas.setCurrentText(defaults.atlas)
        dialog.parquet.setText("missing.parquet")
        dialog._save()
        assert dialog.error.text()
        assert StartupSettings.load() == StartupSettings()
        dialog.parquet.setText(defaults.parquet)
        assert dialog.auto_start.isEnabled()
        dialog._save()
        return dialog.result()

    monkeypatch.setattr(StartupSettingsDialog, "exec", edit)
    owner._settings_btn.click()
    wait_task(qt_app, owner)
    assert StartupSettings.load() == replace(defaults, max_projects=3, max_mib=250)
    assert owner._atlas_combo.currentText() == defaults.atlas
    store = owner._workflow.store
    assert store is not None, owner._recipe_status.text()
    assert is_temporary(store)
    assert store.folder.parent == Path(defaults.project_root)
    assert store.data["sources"][store.data["active_source"]]["neuron_count"] == 4
    assert not list(store.folder.rglob("*.parquet"))
    monkeypatch.setattr(StartupSettingsDialog, "exec", lambda dialog: dialog.Rejected)
    owner._settings_btn.click()
    assert owner._workflow.store is store
    assert owner._project_task is None


def test_quick_start_follows_saved_automatic_startup_setting(
    owner, defaults, qt_app, monkeypatch
):
    from napari_neuron_navigator.widgets.startup_settings import StartupSettingsDialog

    def toggle(dialog):
        dialog.auto_start.toggle()
        dialog._save()
        return dialog.result()

    monkeypatch.setattr(StartupSettingsDialog, "exec", toggle)
    owner._startup_settings = defaults
    owner._update_recipe_gates()
    button = owner._quick_start_btn
    assert button.text() == "Quick Start"
    assert not button.isHidden()
    assert not button.isEnabled()
    owner._apply_startup_settings()
    wait_task(qt_app, owner)
    store = owner._workflow.store
    assert store is not None
    assert not button.isEnabled()
    assert owner._source_load_btn.isEnabled()
    button.click()
    assert owner._project_task is None

    owner._settings_btn.click()
    assert button.isEnabled()
    owner._settings_btn.click()
    assert not button.isEnabled()
    assert owner._workflow.store is store
    assert owner._project_task is None


def test_restart_loads_settings_and_requests_cache(
    defaults, profile_atlas, viewer_model, qt_app, tmp_path, monkeypatch
):
    from napari_neuron_navigator.flatmap_region_cache import (
        REGION_CACHE_MANIFEST_FILENAME,
    )
    from napari_neuron_navigator.widgets.flatmap import FlatmapProjectionWidget
    from napari_neuron_navigator.widgets.neuron_viewer import NeuronViewerWidget

    source = Path(defaults.parquet)
    _write_source(source)
    profile = tmp_path / "external-profile.parquet"
    build_region_profile(source, profile_atlas, output_path=profile)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / REGION_CACHE_MANIFEST_FILENAME).touch()
    replace(defaults, flatmap_cache=str(cache), regional_profile=str(profile)).save()
    atlases, caches = [], []
    monkeypatch.setattr(
        NeuronViewerWidget,
        "_start_cached_template_autoload",
        lambda widget: atlases.append(widget._atlas_combo.currentText()),
    )
    monkeypatch.setattr(
        FlatmapProjectionWidget,
        "_request_cache_directory_open",
        lambda _widget, path, **kwargs: caches.append(path),
    )
    widget = NeuronViewerWidget(viewer_model)
    try:
        qt_app.processEvents()
        wait_task(qt_app, widget)
        assert atlases == [defaults.atlas]
        assert caches == [str(cache)]
        assert widget._db is not None, widget._recipe_status.text()
        assert widget._regional_profile_sidecar_path() == profile
        assert widget._region_report._sidecar_path == profile
        assert widget._regional_clustering._sidecar_path == profile
        other = tmp_path / "other.parquet"
        write_source(other)
        widget._load_parquet_path(other)
        assert widget._regional_profile_sidecar_path() == default_region_profile_path(
            other
        )
        assert widget._region_report._sidecar_path is None
        assert widget._regional_clustering._sidecar_path is None
    finally:
        widget._on_neuron_viewer_destroyed()
        widget.close()
        widget.deleteLater()
        qt_app.processEvents()


def test_manual_load_and_save_as_switch_autosaves(
    owner, defaults, tmp_path, qt_app, monkeypatch
):
    from qtpy.QtWidgets import QFileDialog

    owner._startup_settings = replace(defaults, parquet="")
    owner._update_recipe_gates()
    assert owner._source_load_btn.isEnabled()
    assert owner._quick_start_btn.isEnabled()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: ("", ""))
    owner._source_load_btn.click()
    assert not list(Path(defaults.project_root).iterdir())
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *_: (defaults.parquet, "")
    )
    owner._source_load_btn.click()
    wait_task(qt_app, owner)
    old = owner._workflow.store
    assert old is not None, owner._recipe_status.text()
    assert "Temporary" in owner._recipe_folder_label.text()
    create_population(owner)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    owner._save_project_as_btn.click()
    assert owner._workflow.store is old
    assert "empty folder" in owner._recipe_status.text()
    destination = tmp_path / "permanent"
    destination.mkdir()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *_: str(destination)
    )
    owner._save_project_as_btn.click()
    permanent = owner._workflow.store
    assert permanent.folder == destination, owner._recipe_status.text()
    assert not is_temporary(permanent)
    assert owner._current_project_path == destination
    assert old._lock_stream is None
    assert len(owner._workflow.active_set().members) == 4
    previous = old.manifest_path.read_bytes()
    owner._checkpoint_recipe_project()
    assert old.manifest_path.read_bytes() == previous
    assert permanent.head != old.head
    permanent.close()
    reopened = ProvenanceStore.open(destination)
    assert reopened.head == permanent.head
    reopened.close()


def test_default_parquet_with_manual_project_keeps_original_active(
    owner, defaults, qt_app, tmp_path, monkeypatch
):
    from qtpy.QtWidgets import QFileDialog

    owner._startup_settings = replace(defaults, project_root="")
    owner._apply_startup_settings()
    assert owner._workflow.store is None
    original = owner._create_recipe_project(tmp_path / "manual")
    assert owner._quick_start_btn.text() == "Load Default"
    owner._quick_start_btn.click()
    wait_task(qt_app, owner)
    assert owner._db.parquet_path == Path(defaults.parquet)
    copy = tmp_path / "copy"
    copy.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(copy))
    owner._save_project_as_btn.click()
    assert owner._workflow.store is original
    assert (copy / "project.json").exists()


def test_invalid_quick_start_keeps_the_open_project(owner, defaults, qt_app, tmp_path):
    import pandas as pd

    owner._startup_settings = defaults
    owner._apply_startup_settings()
    wait_task(qt_app, owner)
    before = owner._workflow.store
    bad = tmp_path / "table.parquet"
    pd.DataFrame({"file_id": ["cell-a"]}).to_parquet(bad)
    owner._startup_settings = replace(defaults, parquet=str(bad), auto_start=False)
    owner._update_recipe_gates()
    owner._quick_start_btn.click()
    wait_task(qt_app, owner)
    assert owner._workflow.store is before
    assert owner._db.parquet_path == Path(defaults.parquet)
    assert list(Path(defaults.project_root).iterdir()) == [before.folder]
    assert "subject" in owner._recipe_status.text()


def test_quick_start_retention_with_cancel_and_confirm(
    owner, defaults, qt_app, monkeypatch
):
    from qtpy.QtWidgets import QMessageBox

    owner._startup_settings = replace(defaults, auto_start=False, max_projects=1)
    owner._update_recipe_gates()
    owner._apply_startup_settings()
    assert owner._workflow.store is None
    owner._quick_start_btn.click()
    wait_task(qt_app, owner)
    first = owner._workflow.store.folder
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.Cancel)
    owner._quick_start_btn.click()
    wait_task(qt_app, owner)
    second = owner._workflow.store.folder
    assert first != second and first.exists()
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.Yes)
    owner._quick_start_btn.click()
    wait_task(qt_app, owner)
    assert owner._workflow.store.folder.exists()
    assert not first.exists() and not second.exists()
    assert Path(defaults.parquet).is_file()


def test_missing_default_and_cancel_leave_no_project(owner, defaults, qt_app):
    owner._startup_settings = defaults
    owner._apply_startup_settings()
    owner._project_task[1].cancelled.set()
    wait_task(qt_app, owner)
    assert owner._workflow.store is None
    Path(defaults.parquet).unlink()
    owner._apply_startup_settings()
    wait_task(qt_app, owner)
    assert "neurons.parquet" in owner._recipe_status.text()
    assert not list(Path(defaults.project_root).iterdir())
    assert not owner._quick_start_btn.isEnabled()
    assert owner._source_load_btn.isEnabled()
    assert owner._settings_btn.isEnabled()
