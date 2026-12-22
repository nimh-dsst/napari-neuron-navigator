"""Per-user settings and conservative cleanup of managed project folders."""

import shutil
from dataclasses import replace

import pytest

from napari_neuron_navigator import startup_settings
from napari_neuron_navigator.neuron_provenance import ProvenanceError
from napari_neuron_navigator.provenance_store import ProvenanceStore
from napari_neuron_navigator.startup_settings import StartupSettings
from napari_neuron_navigator.temporary_projects import (
    cleanup_candidates,
    create_temporary_project,
    is_temporary,
    remove_temporary_project,
)
from tests.test_provenance_widget import write_source


def test_existing_preferences_default_to_color():
    startup_settings._preferences().setValue("startup", '{"max_projects": 7}')
    assert StartupSettings.load() == StartupSettings(max_projects=7)
    assert StartupSettings.load().color_query_results is True
    somas = StartupSettings.load().somas
    assert somas.remove_outside_data
    assert somas.symbol == "square"
    assert somas.color == "#ffffff"


def test_soma_preferences_round_trip_without_changing_the_startup_record():
    settings = StartupSettings(max_projects=7, color_query_results=False)
    settings.save()
    previous = startup_settings._preferences().value("startup")
    somas = replace(
        settings.somas, remove_outside_data=False, symbol="diamond", color="#204080"
    )
    updated = replace(settings, somas=somas)
    updated.save()
    assert StartupSettings.load() == updated
    assert startup_settings._preferences().value("startup") == previous
    for invalid in ({"symbol": "bad"}, {"color": "#zzz"}, {"remove_outside_data": 1}):
        with pytest.raises(ValueError):
            replace(somas, **invalid)


def test_invalid_defaults_leave_saved_values_intact(tmp_path):
    assert StartupSettings.load() == StartupSettings()
    source = tmp_path / "neurons.parquet"
    write_source(source)
    settings = StartupSettings(
        project_root=str(tmp_path),
        max_projects=2,
        max_mib=450,
        atlas="allen_mouse_50um",
        parquet=str(source),
        auto_start=False,
    )
    settings.save()
    for values in (
        {"max_projects": 0},
        {"max_mib": -1},
        {"atlas": "unknown"},
        {"color_query_results": "false"},
        {"project_root": str(source)},
        {"flatmap_cache": str(tmp_path)},
        {"parquet": "", "regional_profile": str(source)},
        {"regional_profile": str(source)},
    ):
        with pytest.raises(ValueError):
            replace(settings, **values).save()
    source.unlink()
    assert StartupSettings.load() == settings
    startup_settings._preferences().setValue("startup", "broken")
    with pytest.raises(ValueError, match="Settings"):
        StartupSettings.load()


def test_count_cleanup_protects_active_permanent_and_foreign_files(tmp_path):
    settings = StartupSettings(project_root=str(tmp_path), max_projects=1)
    active = create_temporary_project(settings.project_root)
    assert is_temporary(active)
    old = create_temporary_project(settings.project_root)
    old.close()
    manual = ProvenanceStore.create(tmp_path / "NN-manual")
    manual.close()
    shutil.copytree(old.folder, tmp_path / "NN-copy")
    foreign = create_temporary_project(settings.project_root)
    foreign.close()
    note = foreign.folder / "notes.txt"
    note.write_text("keep")
    candidates = cleanup_candidates(settings)
    assert [p.folder for p in candidates] == [old.folder]
    remove_temporary_project(candidates[0])
    assert not old.folder.exists()
    assert note.read_text() == "keep"
    assert (tmp_path / "NN-copy" / "project.json").is_file()
    assert manual.manifest_path.is_file()
    assert active.manifest_path.is_file()
    active.close()


def test_total_size_and_changes_after_confirmation(tmp_path):
    settings = StartupSettings(project_root=str(tmp_path), max_mib=1)
    stores = [create_temporary_project(settings.project_root) for _ in range(2)]
    for store in stores:
        artifact = store.folder / "provenance" / "artifacts" / ("a" * 64 + ".npy.gz")
        artifact.write_bytes(b"x" * 600_000)
        store.close()
    assert not cleanup_candidates(replace(settings, max_mib=2))
    (candidate,) = cleanup_candidates(settings)
    assert candidate.folder == stores[0].folder
    locked = ProvenanceStore(candidate.folder)
    locked._acquire()
    with pytest.raises(ProvenanceError):
        remove_temporary_project(candidate)
    locked.close()
    (candidate.folder / "user.parquet").write_text("keep")
    with pytest.raises(ProvenanceError):
        remove_temporary_project(candidate)
    assert candidate.folder.exists()


def test_cleanup_skips_links_and_malformed_manifests(tmp_path):
    settings = StartupSettings(project_root=str(tmp_path), max_projects=1)
    target = create_temporary_project(settings.project_root)
    target.close()
    broken = create_temporary_project(settings.project_root)
    broken.close()
    broken.manifest_path.write_text("{}")
    try:
        (tmp_path / "NN-link").symlink_to(target.folder, target_is_directory=True)
    except OSError:
        pytest.skip("Cannot create directory links on this platform")
    assert cleanup_candidates(settings) == []
