"""Independent count/coverage checks on an asymmetric native atlas grid."""

from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from napari_neuron_navigator.analysis.clustering import (
    ClusterExclusionRule,
    ClusterRegionFilter,
    ClusterRegionRule,
)
from napari_neuron_navigator.analysis.correlation import (
    compute_pearson_correlation_matrix,
    count_correlation_input_nodes,
)
from napari_neuron_navigator.analysis.mask import build_binary_mask_from_threshold_range
from napari_neuron_navigator.analysis.region_filter import PreparedClusterRegionFilter
from napari_neuron_navigator.analysis.voxel_filter import VoxelNodeFilter
from napari_neuron_navigator.analysis.voxel_overlap import (
    build_voxel_overlap_volumes,
    overlap_filters_from_correlation_run,
)


@pytest.fixture
def overlap_data(tmp_path):
    # Three neurons share display/node IDs; file identity is all that separates them.
    # Tuple coordinates are native atlas order (SWC x, y, z).
    rows = []
    for file_id, point, count, node_type in [
        ("a/shared", (1, 2, 3), 3, 2),
        ("b/shared", (1, 2, 3), 2, 2),
        ("c/shared", (1, 2, 3), 1, 3),
        ("a/shared", (0, 1, 2), 1, 2),
        ("b/shared", (0, 1, 2), 4, 2),
        ("c/shared", (0, 0, 1), 7, 3),
        ("a/shared", (-1, 0, 0), 1, 2),
        ("b/shared", (-1, 0, 0), 1, 2),
        ("a/shared", (2, 0, 0), 1, 2),
        ("b/shared", (2, 0, 0), 1, 2),
        ("a/shared", (float("nan"), 0, 0), 1, 2),
        ("a/shared", (float("inf"), 0, 0), 1, 2),
    ]:
        for index in range(count):
            rows.append(
                {
                    "file_id": file_id,
                    "neuron_id": "shared",
                    "subject": file_id[0],
                    "node_id": 7 + 11 * index,
                    "parent_id": -1,
                    "type": node_type,
                    "region_id": 1,
                    "region_acronym": "test",
                    "region_name": "Test",
                    "x": (point[0] + 0.25) * 25,
                    "y": (point[1] + 0.25) * 25,
                    "z": (point[2] + 0.25) * 25,
                }
            )
    path = tmp_path / "neuron's overlap.parquet"
    pd.DataFrame(rows).to_parquet(path)
    atlas = SimpleNamespace(
        annotation=np.ones((2, 3, 4), dtype=np.int32),
        resolution=(25.0, 25.0, 25.0),
        atlas_name="test",
        structures={},
    )
    return str(path), atlas


def test_overlap_counts_distinct_files_and_nodes_with_axis_order(overlap_data):
    path, atlas = overlap_data
    with duckdb.connect() as conn:
        result = build_voxel_overlap_volumes(conn, path, atlas)
        # The shared helper must leave no stale scope/view state behind.
        repeated = build_voxel_overlap_volumes(conn, path, atlas, minimum_neurons=3)
    expected_nodes = np.zeros((2, 3, 4), dtype=np.float32)
    expected_neurons = expected_nodes.copy()
    expected_nodes[1, 2, 3], expected_neurons[1, 2, 3] = 6, 3
    expected_nodes[0, 1, 2], expected_neurons[0, 1, 2] = 5, 2
    np.testing.assert_array_equal(result.node_counts, expected_nodes)
    np.testing.assert_array_equal(result.neuron_counts, expected_neurons)
    assert result.metadata["overlap_voxel_count"] == 2
    assert repeated.node_counts.sum() == 6
    assert repeated.neuron_counts.sum() == 3
    # Either metric gives exactly the same overlap mask at lower bound 1.
    for volume in (result.node_counts, result.neuron_counts):
        np.testing.assert_array_equal(
            build_binary_mask_from_threshold_range(volume, lower_threshold=1),
            expected_nodes > 0,
        )


def test_selected_files_are_deduplicated_and_no_selection_stays_empty(overlap_data):
    path, atlas = overlap_data
    with duckdb.connect() as conn:
        result = build_voxel_overlap_volumes(
            conn,
            path,
            atlas,
            file_ids=["a/shared", "a/shared", "b/shared"],
        )
        assert result.node_counts[1, 2, 3] == 5
        assert result.neuron_counts[1, 2, 3] == 2
        assert result.metadata["input_neuron_count"] == 2
        for ids in ([], ["a/shared"], ["missing"], ["a/shared", "c/shared"]):
            empty = build_voxel_overlap_volumes(
                conn,
                path,
                atlas,
                file_ids=ids,
                minimum_neurons=3,
            )
            assert not empty.node_counts.any()
            assert not empty.neuron_counts.any()


@pytest.mark.parametrize("corrected", [True, False])
def test_overlap_uses_correlation_region_and_node_filters(overlap_data, corrected):
    path, atlas = overlap_data
    include = np.zeros(atlas.annotation.shape, dtype=bool)
    include[0, 1, 2] = include[1, 2, 3] = True
    exclude = np.zeros_like(include)
    exclude[0, 1, 2] = True
    prepared = PreparedClusterRegionFilter(
        region_filter=ClusterRegionFilter(),
        resolution_um=atlas.resolution,
        atlas_shape=include.shape,
        include_mask=include,
        exclude_masks=(exclude,),
        exclude_mask=exclude,
    )
    settings = VoxelNodeFilter(node_type_mode="include", node_types=(2,))
    with duckdb.connect() as conn:
        result = build_voxel_overlap_volumes(
            conn,
            path,
            atlas,
            prepared_region_filter=prepared,
            voxel_node_filter=settings,
            use_corrected_pearson=corrected,
        )
        count = count_correlation_input_nodes(
            conn,
            path,
            None,
            25.0,
            prepared_region_filter=prepared,
            voxel_node_filter=settings,
        )
    assert count == 5
    # Filtering leaves one occupied voxel: corrected Pearson excludes every
    # remaining constant neuron, whereas legacy Pearson retains their counts.
    assert result.node_counts.sum() == (0 if corrected else 5)
    assert result.neuron_counts[1, 2, 3] == (0 if corrected else 2)
    assert result.metadata["excluded_neuron_count"] == (3 if corrected else 1)
    assert "c/shared" in result.metadata["excluded_file_ids"]


@pytest.mark.parametrize("corrected", [True, False])
def test_overlap_obeys_legacy_voxel_map(overlap_data, corrected):
    path, atlas = overlap_data
    voxel_map = np.full(atlas.annotation.shape, -1, dtype=np.int32)
    voxel_map[0, 1, 2] = 47  # ID need not equal its flattened array index.
    with duckdb.connect() as conn:
        result = build_voxel_overlap_volumes(
            conn,
            path,
            atlas,
            voxel_id_map=voxel_map,
            use_corrected_pearson=corrected,
        )
    assert result.node_counts.sum() == (0 if corrected else 5)
    assert result.neuron_counts.sum() == (0 if corrected else 2)


@pytest.mark.parametrize("corrected", [True, False])
def test_overlap_matches_pearson_eligible_neurons(tmp_path, corrected):
    from tests.test_correlation import _write_count_vectors

    path = tmp_path / "constant-neuron.parquet"
    _write_count_vectors(path, [[2, 1, 0], [0, 1, 3], [1, 1, 1]])
    atlas = SimpleNamespace(annotation=np.ones((3, 1, 1)), resolution=(25.0,) * 3)
    with duckdb.connect() as conn:
        correlations = compute_pearson_correlation_matrix(
            conn,
            str(path),
            None,
            25.0,
            use_corrected_pearson=corrected,
        )
        result = build_voxel_overlap_volumes(
            conn,
            str(path),
            atlas,
            use_corrected_pearson=corrected,
        )
    assert set(result.metadata["represented_file_ids"]) == set(correlations.swc_id_1)
    assert result.metadata["zero_variance_file_ids"] == ["file-2"]
    assert result.metadata["use_corrected_pearson"] is corrected
    np.testing.assert_array_equal(
        result.node_counts[:, 0, 0],
        [0, 2, 0] if corrected else [3, 3, 4],
    )
    np.testing.assert_array_equal(
        result.neuron_counts[:, 0, 0],
        [0, 2, 0] if corrected else [2, 3, 2],
    )


def test_saved_run_eligibility_is_preserved_for_subset(tmp_path):
    from tests.test_correlation import _write_count_vectors

    path = tmp_path / "subset.parquet"
    _write_count_vectors(path, [[1, 1, 0], [2, 2, 0], [0, 0, 3]])
    atlas = SimpleNamespace(annotation=np.ones((3, 1, 1)), resolution=(25.0,) * 3)
    with duckdb.connect() as conn:
        original = compute_pearson_correlation_matrix(conn, str(path), None, 25.0)
        result = build_voxel_overlap_volumes(
            conn,
            str(path),
            atlas,
            file_ids=["file-0", "file-1"],
            correlation_eligible_file_ids=tuple(original.swc_id_1.unique()),
        )
        subset = build_voxel_overlap_volumes(
            conn,
            str(path),
            atlas,
            file_ids=["file-0", "file-1"],
        )
    # The original third voxel provided variance for these two neurons. Keep
    # the completed run's decision rather than reclassifying this subset.
    np.testing.assert_array_equal(result.node_counts[:, 0, 0], [3, 3, 0])
    np.testing.assert_array_equal(result.neuron_counts[:, 0, 0], [2, 2, 0])
    assert not subset.node_counts.any()


def test_restore_recorded_correlation_filters():
    regions = ClusterRegionFilter(
        include_rules=(
            ClusterRegionRule(1, "include", (1, 2), ("include", "child"), 0.2),
        ),
        exclude_rules=(ClusterExclusionRule(3, "exclude", (3,), ("exclude",), 0.1),),
    )
    nodes = VoxelNodeFilter(
        node_type_mode="exclude",
        node_types=(1,),
        require_dendrite_labels=True,
        exclude_within_soma_um=200.0,
    )
    saved = {
        "analysis_method": "voxel_correlation",
        "region_filter": regions.to_dict(),
        "extra_metadata": {
            "voxel_node_filter": nodes.to_dict(),
            "correlation": {"use_corrected_pearson": True},
        },
    }
    restored = overlap_filters_from_correlation_run(saved)
    assert restored["region_filter"] == regions
    assert restored["voxel_node_filter"] == nodes
    assert restored["use_corrected_pearson"] is True


@pytest.mark.parametrize("minimum", [0, 1, -2, 2.5])
def test_overlap_rejects_invalid_minimum(overlap_data, minimum):
    path, atlas = overlap_data
    with duckdb.connect() as conn, pytest.raises(ValueError, match="Minimum neurons"):
        build_voxel_overlap_volumes(conn, path, atlas, minimum_neurons=minimum)


def test_overlap_worker_preserves_filter_snapshot(overlap_data):
    from tests.test_workers import _import_workers_module

    path, atlas = overlap_data
    worker = _import_workers_module().VoxelOverlapWorker(
        path,
        atlas,
        file_ids=["a/shared", "b/shared", "c/shared"],
        voxel_node_filter=VoxelNodeFilter(node_type_mode="include", node_types=(2,)),
    )
    results, errors = [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert errors == []
    assert len(results) == 1
    result = results[0]
    assert result.node_counts.sum() == 10
    assert result.metadata["voxel_node_filter"]["input_neuron_count"] == 3
    assert result.metadata["source_parquet"] == path
    assert result.metadata["excluded_neuron_count"] == 1
