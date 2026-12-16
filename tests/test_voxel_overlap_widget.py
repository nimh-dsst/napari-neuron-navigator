"""Exercise overlap generation through Tools to saved masks with real layers."""

import shutil

import numpy as np
import pandas as pd
import pytest

from tests.test_mask_query_widget import _wait
from tests.test_provenance_widget import create_population
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414
from tests.test_voxel_overlap import overlap_data as overlap_data  # noqa: PLC0414

pytestmark = pytest.mark.filterwarnings(
    "ignore::pydantic.warnings.PydanticDeprecatedSince20"
)


@pytest.fixture(autouse=True)
def finish_analysis_before_viewer_teardown(owner, qt_app):
    yield
    analysis = owner._analysis_tab
    # Clearing viewer layers changes dimension order; don't start a heatmap
    # refresh after the owning widget has been destroyed.
    analysis._last_heatmap_requests = []
    _wait(qt_app, lambda: analysis._worker_thread is None)
    analysis._last_heatmap_requests = []


def test_analysis_overlap_to_tools_masks(owner, qt_app, overlap_data, tmp_path):
    quoted_path, atlas = overlap_data
    path = tmp_path / "overlap.parquet"
    shutil.copyfile(quoted_path, path)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(path)
    owner._atlas = atlas
    identifiers = ["a/shared", "b/shared", "c/shared"]
    create_population(owner, identifiers)
    analysis = owner._analysis_tab
    analysis._atlas = atlas
    analysis._cluster_region_scope_combo.setCurrentText("Current Table")
    analysis._update_button_states()
    # A clustering name/run and the unrelated heatmap depth factor are not required.
    analysis._depth_bin_spin.setValue(3)
    assert analysis._run_overlap_btn.isEnabled()
    analysis._run_overlap_btn.click()
    _wait(qt_app, lambda: analysis._worker_thread is None)
    heatmaps = [
        layer for layer in owner.viewer.layers if layer.metadata.get("voxel_overlap")
    ]
    assert len(heatmaps) == 2, analysis._progress_label.text()
    for layer in heatmaps:
        assert owner._heatmap_layer_eligibility(layer) == (True, "")
        np.testing.assert_array_equal(layer.scale, [1.0, 1.0, 1.0])
        assert layer.data.shape == atlas.annotation.shape
        assert layer.metadata["source_file_ids"] == identifiers
    assert sorted(layer.data.sum() for layer in heatmaps) == [5, 11]

    owner._select_heatmap_layer_names([layer.name for layer in heatmaps])
    assert owner._threshold_heatmaps_btn.isEnabled()
    owner._threshold_heatmaps_btn.click()
    assert owner._tabs.tabText(owner._tabs.currentIndex()) == "Histogram"
    assert owner._histogram_mask_section.is_expanded()
    assert set(owner._selected_histogram_layers()) == set(heatmaps)
    owner._mask_lower_threshold_spin.setValue(1)
    owner._mask_use_upper_bound_cb.setChecked(False)
    owner._create_mask_btn.click()
    _wait(qt_app, lambda: owner._histogram_mask_thread is None)
    masks = owner._generated_mask_layers()
    assert len(masks) == 2, owner._histogram_status_label.text()
    expected = np.zeros(atlas.annotation.shape, dtype=np.uint8)
    expected[1, 2, 3] = expected[0, 1, 2] = 1
    for mask in masks:
        np.testing.assert_array_equal(mask.data, expected)
        assert (
            mask.metadata["mask_sources"][0]["metadata"]["voxel_overlap"][
                "minimum_neurons"
            ]
            == 2
        )
        np.testing.assert_array_equal(mask.scale, [1.0, 1.0, 1.0])

    # An impossible coverage minimum gives two empty outputs with a clear count.
    analysis._overlap_min_neurons_spin.setValue(4)
    analysis._run_overlap_btn.click()
    _wait(qt_app, lambda: analysis._worker_thread is None)
    empty_layers = [
        layer
        for layer in owner.viewer.layers
        if layer.metadata.get("voxel_overlap", {}).get("minimum_neurons") == 4
    ]
    assert len(empty_layers) == 2
    assert all(not layer.data.any() for layer in empty_layers)
    assert "0 shared voxels" in analysis._progress_label.text()


def test_overlap_available_after_voxel_clustering_and_cluster_heatmaps(
    owner, qt_app, overlap_data, tmp_path
):
    quoted_path, atlas = overlap_data
    path = tmp_path / "overlap.parquet"
    frame = pd.read_parquet(quoted_path)
    frame.loc[np.isfinite(frame[["x", "y", "z"]]).all(axis=1)].to_parquet(path)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(path)
    owner._atlas = atlas
    create_population(owner, ["a/shared", "b/shared", "c/shared"])
    analysis = owner._analysis_tab
    analysis.set_atlas(atlas)
    analysis._cluster_region_scope_combo.setCurrentText("Current Table")
    analysis._clustering_name_input.setText("Voxel overlap cohort")
    analysis._n_clusters_spin.setValue(2)
    analysis._run_corr_btn.click()
    _wait(qt_app, lambda: analysis._worker_thread is None)
    assert analysis._last_cluster_result is not None, analysis._progress_label.text()
    assert analysis._run_overlap_btn.isEnabled()
    analysis._add_all_cluster_heatmaps_btn.click()
    _wait(qt_app, lambda: analysis._worker_thread is None)
    assert any(
        layer.metadata.get("heatmap_cluster") is not None
        for layer in owner.viewer.layers
    ), analysis._progress_label.text()
    assert analysis._run_overlap_btn.isEnabled()
    clustered = analysis._last_cluster_result
    analysis._clustering_method_combo.setCurrentText("Soma Location")
    assert not analysis._run_overlap_btn.isEnabled()
    assert "Method to Voxel Correlation" in analysis._overlap_status_label.text()
    analysis._clustering_method_combo.setCurrentText("Voxel Correlation")
    assert analysis._run_overlap_btn.isEnabled()
    assert analysis._last_cluster_result is clustered
    analysis._run_overlap_btn.click()
    _wait(qt_app, lambda: analysis._worker_thread is None)
    assert (
        len(
            [
                layer
                for layer in owner.viewer.layers
                if layer.metadata.get("voxel_overlap")
            ]
        )
        == 2
    )


@pytest.mark.parametrize("restored", [False, True])
def test_overlap_reuses_run_exclusions_after_controls_change(
    owner, qt_app, overlap_data, tmp_path, monkeypatch, restored
):
    from napari_neuron_navigator.analysis.clustering import (
        ClusterExclusionRule,
        ClusterRegionFilter,
    )

    quoted_path, atlas = overlap_data
    path = tmp_path / "overlap.parquet"
    frame = pd.read_parquet(quoted_path)
    frame = frame.loc[np.isfinite(frame[["x", "y", "z"]]).all(axis=1)].copy()
    extra = frame.loc[frame.file_id.isin(["a/shared", "b/shared"])].head(2).copy()
    extra["file_id"] = ["a/shared", "b/shared"]
    extra[["x", "y", "z"]] = [6.25, 6.25, 31.25]
    pd.concat([frame, extra]).to_parquet(path)
    excluded = np.zeros(atlas.annotation.shape, dtype=np.uint8)
    excluded[0, 0, 1] = 1
    atlas.get_structure_mask = lambda _acronym: excluded.copy()
    regions = ClusterRegionFilter(
        exclude_rules=(ClusterExclusionRule(1, "excluded", (1,), ("excluded",)),)
    )
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(path)
    owner._atlas = atlas
    create_population(owner, ["a/shared", "b/shared", "c/shared"])
    analysis = owner._analysis_tab
    analysis.set_atlas(atlas)
    analysis._cluster_region_scope_combo.setCurrentText("Current Table")
    monkeypatch.setattr(analysis, "_selected_cluster_region_filter", lambda: regions)
    analysis._voxel_node_type_mode_combo.setCurrentIndex(1)  # Include selected.
    analysis._voxel_node_type_combo.set_selected_node_types((2,))
    analysis._corrected_pearson_cb.setChecked(True)
    analysis._clustering_name_input.setText("Filtered voxel run")
    analysis._n_clusters_spin.setValue(2)
    analysis._run_corr_btn.click()
    _wait(qt_app, lambda: analysis._worker_thread is None)
    assert analysis._last_cluster_result is not None, analysis._progress_label.text()
    assignment_id = owner._cluster_assignment_store.active.assignment_id
    if restored:
        store = owner._cluster_assignment_store
        store.load_state(store.to_state())
        owner._apply_active_cluster_assignment()
        assert store.active.runtime_result is None

    # A completed run's exclusions must not disappear when the live controls
    # are edited, nor when the assignment is restored without its runtime data.
    monkeypatch.setattr(analysis, "_selected_cluster_region_filter", lambda: None)
    analysis._voxel_node_type_mode_combo.setCurrentIndex(0)
    analysis._corrected_pearson_cb.setChecked(False)
    analysis._run_overlap_btn.click()
    _wait(qt_app, lambda: analysis._worker_thread is None)
    heatmaps = [
        layer for layer in owner.viewer.layers if layer.metadata.get("voxel_overlap")
    ]
    assert len(heatmaps) == 2, analysis._progress_label.text()
    assert "Filtered voxel run" in analysis._overlap_inputs_label.text()
    assert sorted(layer.data.sum() for layer in heatmaps) == [4, 10]
    for layer in heatmaps:
        assert layer.data[0, 0, 1] == 0
        metadata = layer.metadata["voxel_overlap"]
        assert metadata["use_corrected_pearson"] is True
        assert metadata["excluded_file_ids"] == ["c/shared"]
        assert metadata["correlation_run"]["assignment_id"] == assignment_id

    # The explicit opt-out previews the currently edited settings instead.
    analysis._overlap_use_active_run_cb.setChecked(False)
    analysis._run_overlap_btn.click()
    _wait(qt_app, lambda: analysis._worker_thread is None)
    heatmaps = [
        layer for layer in owner.viewer.layers if layer.metadata.get("voxel_overlap")
    ]
    assert len(heatmaps) == 2
    assert all(layer.data[0, 0, 1] > 0 for layer in heatmaps)
    assert "current Clustering settings" in analysis._overlap_inputs_label.text()
