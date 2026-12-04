"""Project reopening restores real layers, their data and Data-table links."""

import time
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest

from napari_neuron_navigator.analysis.heatmap import build_node_counts_volume
from napari_neuron_navigator.neuron_provenance import ReplayCancelled
from napari_neuron_navigator.project_layers import prepare_project_layers
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414
from tests.test_provenance_widget import wait_task, write_source


def setup_project(owner, tmp_path):
    source = tmp_path / "neurons.parquet"
    write_source(source)
    folder = tmp_path / "project"
    owner._create_recipe_project(folder)
    owner._load_parquet_path(source)
    atlas = SimpleNamespace(
        atlas_name="layer_fixture",
        version="1",
        resolution=(10.0,) * 3,
        annotation=np.ones((12, 8, 8), dtype=np.uint16),
        structures={},
    )
    owner._atlas = atlas
    owner._neuron_table.populate(["s1/shared", "s3/shared"])
    return source, folder, atlas


def heatmap(source, atlas, identifiers):
    with duckdb.connect() as connection:
        return build_node_counts_volume(
            connection, str(source), atlas, file_ids=identifiers
        )


def wait_autosave(app, owner):
    deadline = time.monotonic() + 10
    while owner._recipe_layer_timer.isActive() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert not owner._recipe_layer_timer.isActive(), owner._recipe_status.text()
    assert not owner._workflow.store.error


def reopen_without_close_checkpoint(owner, folder, app):
    owner._workflow.store.close()
    owner._workflow.store = None
    owner.viewer.layers.clear()
    owner._open_recipe_project(folder)
    wait_task(app, owner)


def test_heatmaps_autosave_rebuild_display_and_membership(owner, qt_app, tmp_path):
    source, folder, atlas = setup_project(owner, tmp_path)
    before = source.read_bytes()
    combined = heatmap(source, atlas, ["s1/shared", "s3/shared"])
    owner._add_selected_neuron_heatmap_layer(combined, ["s1/shared", "s3/shared"])
    single = heatmap(source, atlas, ["s3/shared"])
    individual = owner._add_selected_neuron_heatmap_layer(
        single, ["s3/shared"], creation_mode="individual", color=(0.2, 0.6, 0.8, 1.0)
    )
    individual.name = "My neuron"
    individual.opacity = 0.37
    individual.visible = False
    individual.gamma = 0.8
    individual.translate = (1, 2, 3)
    colors = individual.colormap.colors.copy()
    wait_autosave(qt_app, owner)
    store = owner._workflow.store
    saved = store.get_artifact(store.data["interface_state"])
    assert len(saved["layers"]) == 2
    assert all("recipe" in item and "array" not in item for item in saved["layers"])
    assert store.state()["entries"][0]["heatmap_layer_names"] == ["alpha Heatmap"]
    reopen_without_close_checkpoint(owner, folder, qt_app)
    assert len(owner.viewer.layers) == 2, owner._recipe_layers_status.text()
    np.testing.assert_array_equal(owner.viewer.layers["alpha Heatmap"].data, combined)
    restored = owner.viewer.layers["My neuron"]
    np.testing.assert_array_equal(restored.data, single)
    np.testing.assert_allclose(restored.colormap.colors, colors)
    assert restored.opacity == pytest.approx(0.37)
    assert restored.gamma == pytest.approx(0.8)
    assert not restored.visible
    np.testing.assert_array_equal(restored.translate, (1, 2, 3))
    assert owner._current_selected_neuron_heatmap_layers_by_file_id() == {
        "s1/shared": ("alpha Heatmap",),
        "s3/shared": ("alpha Heatmap", "My neuron"),
    }
    assert source.read_bytes() == before
    assert not list(folder.rglob("*.parquet"))


def test_cached_layers_restore_and_deleted_layers_stay_deleted(owner, qt_app, tmp_path):
    source, folder, atlas = setup_project(owner, tmp_path)
    owner._add_selected_neuron_heatmap_layer(
        heatmap(source, atlas, ["s1/shared"]), ["s1/shared"]
    )
    mask_data = np.zeros((12, 8, 8), dtype=np.uint8)
    mask_data[1, 2, 3] = 1
    owner.viewer.add_labels(
        mask_data, name="Saved mask", metadata={"mask_query_source": True}
    )
    wait_autosave(qt_app, owner)
    reopen_without_close_checkpoint(owner, folder, qt_app)
    np.testing.assert_array_equal(owner.viewer.layers["Saved mask"].data, mask_data)
    owner.viewer.layers.remove("alpha Heatmap")
    wait_autosave(qt_app, owner)
    reopen_without_close_checkpoint(owner, folder, qt_app)
    assert [layer.name for layer in owner.viewer.layers] == ["Saved mask"]
    assert owner._current_selected_neuron_heatmap_layers_by_file_id() == {}


def test_older_project_heatmap_cells_recover_layers(owner, qt_app, tmp_path):
    source, folder, atlas = setup_project(owner, tmp_path)
    owner._neuron_table.set_heatmap_layers_by_file_id(
        {"s1/shared": ("alpha Heatmap",), "s3/shared": ("beta Heatmap",)}
    )
    with owner._workflow.change("data.checkpoint", {}):
        pass
    assert not owner._workflow.store.data.get("interface_state")
    reopen_without_close_checkpoint(owner, folder, qt_app)
    assert [layer.name for layer in owner.viewer.layers] == [
        "alpha Heatmap",
        "beta Heatmap",
    ]
    for name, identifier in [
        ("alpha Heatmap", "s1/shared"),
        ("beta Heatmap", "s3/shared"),
    ]:
        np.testing.assert_array_equal(
            owner.viewer.layers[name].data, heatmap(source, atlas, [identifier])
        )
    assert "default node-count settings" in owner._recipe_layers_status.text()


def test_missing_atlas_retains_recipes_for_later_recovery(
    owner, qt_app, tmp_path, monkeypatch
):
    source, folder, atlas = setup_project(owner, tmp_path)
    owner._add_selected_neuron_heatmap_layer(
        heatmap(source, atlas, ["s1/shared"]), ["s1/shared"]
    )
    wait_autosave(qt_app, owner)
    monkeypatch.setattr(
        "napari_neuron_navigator.workers.cached_brainglobe_atlas_dir", lambda *_: None
    )
    owner._atlas = None
    reopen_without_close_checkpoint(owner, folder, qt_app)
    assert len(owner._recipe_pending_layers) == 1
    assert "Load atlas" in owner._recipe_layers_status.text()
    assert not owner.viewer.layers
    owner._atlas = atlas
    owner._retry_recipe_layers_for_atlas()
    wait_task(qt_app, owner)
    assert not owner._recipe_pending_layers
    assert owner.viewer.layers["alpha Heatmap"].metadata["file_ids"] == ["s1/shared"]


def test_cancelled_or_changed_rebuild_never_publishes_another_volume(
    owner, qt_app, tmp_path, monkeypatch
):
    source, _folder, atlas = setup_project(owner, tmp_path)
    volume = heatmap(source, atlas, ["s1/shared"])
    owner._add_selected_neuron_heatmap_layer(volume, ["s1/shared"])
    wait_autosave(qt_app, owner)
    store = owner._workflow.store
    head = store.head
    with pytest.raises(ReplayCancelled):
        prepare_project_layers(
            store, store.state(), atlas=atlas, cancelled=lambda: True
        )
    assert store.head == head
    monkeypatch.setattr(
        "napari_neuron_navigator.analysis.heatmap.build_node_counts_volume",
        lambda *_args, **_kwargs: volume + 1,
    )
    result = prepare_project_layers(store, store.state(), atlas=atlas)
    assert not result.layers and len(result.pending) == 1
    assert "differs from the saved result" in result.notes[0]
    np.testing.assert_array_equal(owner.viewer.layers["alpha Heatmap"].data, volume)
