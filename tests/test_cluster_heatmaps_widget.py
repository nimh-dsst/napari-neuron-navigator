"""Cluster heatmaps through Data and Analysis, with real Qt and napari layers."""

import time

import numpy as np
import pytest

from tests.test_project_layer_rebuild import (
    reopen_without_close_checkpoint,
    setup_project,
    wait_autosave,
)
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414

pytestmark = pytest.mark.filterwarnings(
    "ignore::pydantic.warnings.PydanticDeprecatedSince20"
)


def wait_for_heatmaps(analysis, app):
    deadline = time.monotonic() + 15
    while analysis._worker_thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert analysis._worker_thread is None, analysis._progress_label.text()


@pytest.fixture
def restored(owner, qt_app, tmp_path):
    """Four files share one display ID. Only two are in the Data table."""
    _, folder, atlas = setup_project(owner, tmp_path)
    analysis = owner._analysis_tab
    analysis.set_atlas(atlas)
    store = owner._cluster_assignment_store
    files = [f"s{i}/shared" for i in range(1, 5)]
    store.add(
        name="Soma comparison",
        assignment_id="first",
        assignments=dict(zip(files, [1, 1, 7, None])),
        input_file_ids=files,
        label_colors={1: [1, 0, 0, 1], 7: [0, 1, 0, 1]},
    )
    store.add(
        name="Refinement",
        assignment_id="second",
        assignments={files[2]: 1, files[3]: 7},
        input_file_ids=files[2:],
        label_colors={1: [0, 0, 1, 1], 7: [1, 0, 1, 1]},
        activate=False,
    )
    store.load_state(store.to_state())
    owner._apply_active_cluster_assignment()
    assert analysis._last_cluster_result is None
    try:
        yield folder
    finally:
        wait_for_heatmaps(analysis, qt_app)
        # Viewer teardown changes the axes when it removes the final image.
        analysis._last_heatmap_requests = []


def test_data_batch_snapshots_active_assignment_filters_and_colors(
    owner, restored, qt_app, monkeypatch
):
    analysis = owner._analysis_tab
    assert analysis.layout().itemAt(0).widget() is analysis._progress_section
    assert analysis.layout().itemAt(1).widget() is analysis._scroll_area
    assert analysis._progress_section.isAncestorOf(analysis._progress_bar)
    owner._neuron_table.select_file_ids(["s3/shared"])
    assert analysis._heat_cluster_combo.currentText() == "All neurons"
    monkeypatch.setattr(analysis, "_selected_heat_region", lambda: (11, "MOs"))
    monkeypatch.setattr(
        analysis, "_represented_region_ids_for_selection", lambda _: [11]
    )
    analysis._depth_bin_spin.setValue(2)
    analysis._heat_node_type_combo.set_selected_node_types([1])
    analysis._heat_soma_radius_enabled_cb.setChecked(True)
    analysis._heat_soma_radius_spin.setValue(50)

    action = owner._add_all_cluster_heatmaps_action
    action.trigger()
    assert "Progress" in owner._render_status_label.text()
    assert not analysis._progress_bar.isHidden()
    assert not analysis._add_all_cluster_heatmaps_btn.isEnabled()
    first_thread = analysis._worker_thread
    action.trigger()
    assert "Wait" in owner._render_status_label.text()
    assert analysis._worker_thread is first_thread

    # Switch runs before Qt delivers the first worker result.
    store = owner._cluster_assignment_store
    store.rename("first", "Renamed")
    store.set_active("second")
    owner._apply_active_cluster_assignment()
    analysis._depth_bin_spin.setValue(1)
    analysis._heat_node_type_combo.set_selected_node_types(None)
    analysis._heat_soma_radius_enabled_cb.setChecked(False)
    monkeypatch.setattr(analysis, "_selected_heat_region", lambda: None)
    wait_for_heatmaps(analysis, qt_app)
    assert analysis._progress_bar.isHidden()
    assert analysis._add_all_cluster_heatmaps_btn.isEnabled()
    layers = owner.viewer.layers
    assert [layer.name for layer in layers] == [
        "Soma comparison 1",
        "Soma comparison 7",
    ]
    for layer, label, files, color in (
        (layers[0], 1, ["s1/shared", "s2/shared"], [1, 0, 0, 1]),
        (layers[1], 7, ["s3/shared"], [0, 1, 0, 1]),
    ):
        assert layer.metadata["heatmap_cluster"] == label
        assert layer.metadata["source_file_ids"] == files
        assert layer.metadata["comparison_assignment_id"] == "first"
        assert layer.metadata["comparison_assignment_name"] == "Soma comparison"
        signature = layer.metadata["comparison_filter_signature"]
        assert signature["region_ids"] == [11]
        assert signature["node_types"] == [1]
        assert signature["soma_radius_um"] == 50
        assert signature["depth_bin_factor"] == 2
        assert layer.data.sum() == len(files)
        np.testing.assert_allclose(layer.colormap.colors[-1], color)

    owner._neuron_table.select_file_ids([])
    action.trigger()
    wait_for_heatmaps(analysis, qt_app)
    assert [layer.name for layer in layers][2:] == ["Refinement 1", "Refinement 7"]
    assert layers[2].metadata["source_file_ids"] == ["s3/shared"]
    assert layers[3].metadata["source_file_ids"] == ["s4/shared"]
    np.testing.assert_allclose(layers[2].colormap.colors[-1], [0, 0, 1, 1])
    assert len({layer.metadata["comparison_source_id"] for layer in layers}) == 4


def test_individual_and_batch_collisions_rebuild_only_the_latest_layers(
    owner, restored, qt_app
):
    analysis = owner._analysis_tab
    layers = owner.viewer.layers
    original = owner.viewer.add_image(np.ones((12, 8, 8)), name="Soma comparison 1")
    analysis._heat_cluster_combo.setCurrentIndex(1)
    for _ in range(2):
        analysis._run_heat_btn.click()
        wait_for_heatmaps(analysis, qt_app)
    analysis._depth_bin_spin.setValue(2)
    analysis._add_all_cluster_heatmaps_btn.click()
    wait_for_heatmaps(analysis, qt_app)
    assert [layer.name for layer in layers] == [
        "Soma comparison 1",
        "Soma comparison 1 (2)",
        "Soma comparison 1 (3)",
        "Soma comparison 1 (4)",
        "Soma comparison 7",
    ]
    assert layers[0] is original
    assert (
        len({layer.metadata["comparison_source_id"] for layer in list(layers)[1:]}) == 4
    )
    latest = layers[3]
    source_id = latest.metadata["comparison_source_id"]
    latest.name = "Keep this name"
    layers.remove(layers[4])
    owner._cluster_assignment_store.set_active("second")
    owner._apply_active_cluster_assignment()
    owner.viewer.dims.order = (2, 0, 1)
    wait_for_heatmaps(analysis, qt_app)
    assert len(layers) == 4
    assert layers["Keep this name"] is latest
    assert latest.metadata["comparison_source_id"] == source_id
    assert latest.metadata["comparison_filter_signature"]["depth_axis"] == 2
    assert latest.metadata["depth_axis"] == 2
    assert latest.data.shape == (12, 8, 4)
    assert latest.data.sum() == 2
    np.testing.assert_array_equal(latest.scale, [1, 1, 2])
    assert layers[1].data.shape == layers[2].data.shape == (12, 8, 8)
    assert layers[0] is original


def test_data_reports_missing_inputs_and_busy_workers(owner, tmp_path, monkeypatch):
    action = owner._add_all_cluster_heatmaps_action
    analysis = owner._analysis_tab
    action.trigger()
    assert "Parquet" in owner._render_status_label.text()
    _, _, atlas = setup_project(owner, tmp_path)
    action.trigger()
    assert "atlas" in owner._render_status_label.text()
    analysis.set_atlas(atlas)
    analysis.setEnabled(False)
    action.trigger()
    assert "project status" in owner._render_status_label.text()
    analysis.setEnabled(True)
    action.trigger()
    assert "assignment" in owner._render_status_label.text()
    owner._cluster_assignment_store.add(name="Empty", assignments={}, input_file_ids=[])
    action.trigger()
    assert "assignment" in owner._render_status_label.text()
    for attr in ("_selected_heatmap_current_request", "_search_heatmap_request"):
        with monkeypatch.context() as patch:
            patch.setattr(owner, attr, object())
            action.trigger()
            assert "Wait" in owner._render_status_label.text()
    with monkeypatch.context() as patch:
        patch.setattr(analysis, "_worker_thread", object())
        action.trigger()
        assert "Analysis" in owner._render_status_label.text()
    owner._cluster_assignment_store.add(
        name="One", assignments={"s1/shared": 1}, input_file_ids=["s1/shared"]
    )
    monkeypatch.setattr(analysis, "_selected_heat_region", lambda: (99, "absent"))
    action.trigger()
    assert "no represented" in owner._render_status_label.text()
    assert analysis._worker_thread is None
    assert len(owner.viewer.layers) == 0


def test_blur_modes_use_heatmap_labels_and_keep_source_data(owner, restored, qt_app):
    analysis = owner._analysis_tab
    owner._add_all_cluster_heatmaps_action.trigger()
    wait_for_heatmaps(analysis, qt_app)
    combo = owner._tools_create_mode_combo
    assert owner._create_blur_btn.text() == "Create Blurred Heatmap"
    sources = list(owner.viewer.layers)
    assert len(sources) == 2
    owner._mask_sigma_spin.setValue(0)
    for index, label, mode in (
        (0, "Separate heatmaps", "separate"),
        (1, "Merged heatmap", "merged"),
    ):
        combo.setCurrentIndex(index)
        assert combo.currentText() == label
        assert owner._current_tools_create_mode() == mode
        owner._select_heatmap_layer_names([layer.name for layer in sources])
        owner._create_blur_btn.click()
    assert len(owner.viewer.layers) == 5, owner._tools_status_label.text()
    assert [layer.data.sum() for layer in owner.viewer.layers] == [2, 1, 2, 1, 3]
    # A separate blur can inherit its original's comparison metadata. Removing
    # the original must never turn its blur into a target for axis re-binning.
    blurred = owner.viewer.layers[2]
    before = blurred.data
    owner.viewer.layers.remove(sources[0])
    owner.viewer.dims.order = (2, 0, 1)
    wait_for_heatmaps(analysis, qt_app)
    assert blurred.data is before
    assert blurred.metadata["depth_axis"] == 0
    assert sources[1].metadata["depth_axis"] == 2


def test_changed_atlas_stops_pending_batch(owner, restored, qt_app):
    analysis = owner._analysis_tab
    owner._add_all_cluster_heatmaps_action.trigger()
    analysis.set_atlas(None)
    wait_for_heatmaps(analysis, qt_app)
    assert not owner.viewer.layers
    assert not analysis._pending_heatmap_requests
    assert "atlas changed" in analysis._progress_label.text()


def test_non_cluster_heatmap_keeps_name_and_replacement(owner, restored, qt_app):
    analysis = owner._analysis_tab
    analysis._heat_soma_radius_enabled_cb.setChecked(True)
    analysis._heat_soma_radius_spin.setValue(50)
    for _ in range(2):
        analysis._run_heat_btn.click()
        wait_for_heatmaps(analysis, qt_app)
        assert len(owner.viewer.layers) == 1
        layer = owner.viewer.layers[0]
        assert layer.name == "Node Count (50 μm soma radius) Heatmap"
        assert layer.metadata["heatmap_cluster"] is None
        assert layer.data.sum() == 4


def test_worker_failure_stops_queue_and_allows_retry(
    owner, restored, qt_app, monkeypatch
):
    from napari_neuron_navigator.analysis import heatmap

    def fail(*args, **kwargs):
        raise ValueError("Synthetic volume failure")

    analysis = owner._analysis_tab
    with monkeypatch.context() as patch:
        patch.setattr(heatmap, "build_node_counts_volume", fail)
        owner._add_all_cluster_heatmaps_action.trigger()
        wait_for_heatmaps(analysis, qt_app)
        assert "Synthetic volume failure" in analysis._progress_label.text()
        assert not owner.viewer.layers
        assert not analysis._pending_heatmap_requests
        assert analysis._progress_bar.isHidden()
        assert analysis._add_all_cluster_heatmaps_btn.isEnabled()
    owner._add_all_cluster_heatmaps_action.trigger()
    wait_for_heatmaps(analysis, qt_app)
    assert len(owner.viewer.layers) == 2


def test_project_reopens_with_saved_cluster_names_and_source_ids(
    owner, restored, qt_app
):
    analysis = owner._analysis_tab
    owner._add_all_cluster_heatmaps_action.trigger()
    wait_for_heatmaps(analysis, qt_app)
    layers = owner.viewer.layers
    layers[0].name = "Cluster 1 Heatmap"
    ids = [layer.metadata["comparison_source_id"] for layer in layers]
    wait_autosave(qt_app, owner)
    analysis._last_heatmap_requests = []
    reopen_without_close_checkpoint(owner, restored, qt_app)
    assert [layer.name for layer in layers] == [
        "Cluster 1 Heatmap",
        "Soma comparison 7",
    ]
    assert [layer.metadata["comparison_source_id"] for layer in layers] == ids
