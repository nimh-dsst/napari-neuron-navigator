"""Exact voxel-level checks for editor operations; no Qt or atlas download."""

from types import SimpleNamespace

import numpy as np
import pytest

from napari_neuron_navigator.analysis.mask_atlas import region_operand, region_overlap
from napari_neuron_navigator.analysis.mask_operations import (
    MaskOperationCancelled,
    combine_masks,
    detect_objects,
    editable_copy,
    foreground,
    morphology,
    split_hemispheres,
)
from napari_neuron_navigator.mask_models import MaskGrid, native_atlas_grid


@pytest.fixture
def atlas():
    annotation = np.zeros((3, 4, 7), dtype=np.uint16)
    annotation[0, 0, 0] = 11
    annotation[0, 0, 1] = 12
    annotation[0, 0, 5] = 11
    hemispheres = np.ones(annotation.shape, dtype=np.uint8)
    hemispheres[:, :, :3] = 2  # lower indices are RIGHT; boundary is not shape/2
    return SimpleNamespace(
        atlas_name="asymmetric",
        version="1",
        resolution=(10, 20, 30),
        annotation=annotation,
        hemispheres=hemispheres,
        left_hemisphere_value=1,
        right_hemisphere_value=2,
        space=SimpleNamespace(
            origin=("a", "s", "r"), axes_description=("ap", "si", "rl")
        ),
        structures={
            10: {"id": 10, "acronym": "P", "name": "Parent", "structure_id_path": [10]},
            11: {
                "id": 11,
                "acronym": "A",
                "name": "First",
                "structure_id_path": [10, 11],
            },
            12: {
                "id": 12,
                "acronym": "B",
                "name": "Second",
                "structure_id_path": [10, 12],
            },
        },
    )


@pytest.mark.parametrize("connectivity,expected", [(6, 3), (18, 2), (26, 1)])
def test_objects_use_3d_face_edge_corner_connectivity(connectivity, expected):
    data = np.zeros((12, 4, 4), dtype=np.uint8)
    data[7, 0, 0] = data[8, 1, 0] = data[9, 2, 1] = 1
    components, objects = detect_objects(data, connectivity)
    assert len(objects) == expected
    assert sum(obj.voxels for obj in objects) == 3
    assert components.max() == expected


def test_touching_labels_stay_separate_and_selected_labels_are_exact():
    data = np.zeros((3, 3, 3), dtype=np.uint64)
    data[1, 1, 1], data[1, 1, 2] = 300, 2**60 + 7
    _, objects = detect_objects(data)
    assert {obj.source_label for obj in objects} == {300, 2**60 + 7}
    assert len(detect_objects(data, merge_labels=True)[1]) == 1
    assert len(detect_objects(data, labels=[300])[1]) == 1
    assert foreground(data, [2**60 + 7]).sum() == 1


def test_objects_spanning_slabs_are_one_object():
    data = np.zeros((20, 2, 2), dtype=np.uint8)
    data[:, 0, 0] = 1
    _, objects = detect_objects(data)
    assert len(objects) == 1
    assert objects[0].bounds == ((0, 20), (0, 1), (0, 1))


def test_morphology_edges_radius_and_original_are_preserved():
    data = np.ones((3, 3, 3), dtype=np.uint8)
    before = data.copy()
    eroded = morphology(data, "erode")
    assert eroded.sum() == 1 and eroded[1, 1, 1] == 1
    np.testing.assert_array_equal(data, before)
    seed = np.zeros((5, 5, 5), dtype=np.uint8)
    seed[2, 2, 2] = 1
    dilated = morphology(seed, "dilate", radius_um=1, spacing=(1, 2, 3))
    assert dilated.sum() == 3
    assert not dilated[2, 1, 2]
    assert morphology(seed, "dilate", radius_um=0, spacing=(1, 2, 3)).sum() == 1
    assert (
        morphology(np.zeros_like(seed), "dilate", radius_um=5, spacing=(1, 1, 1)).sum()
        == 0
    )
    assert morphology(data, "erode", radius_um=1, spacing=(1, 1, 1)).sum() == 1
    with pytest.raises(ValueError, match="positive iterations"):
        morphology(seed, "dilate", iterations=0)


def test_boolean_operations_multiple_inputs_empty_and_foreground_policy():
    a = np.array([0, 2, -3, 7]).reshape(1, 2, 2)
    b = np.array([1, 3, 1, 0]).reshape(1, 2, 2)
    np.testing.assert_array_equal(combine_masks([a, b], "union"), np.ones_like(a))
    np.testing.assert_array_equal(
        combine_masks([a, b, b], "intersection").ravel(), [0, 1, 0, 0]
    )
    assert combine_masks([np.zeros_like(a), b], "intersection").sum() == 0
    with pytest.raises(ValueError, match="NaN"):
        combine_masks([np.full((1, 1, 1), np.nan)], "union")
    with pytest.raises(MaskOperationCancelled):
        combine_masks([a, b], "union", cancel=lambda: True)


def test_hemisphere_partition_bridged_mask_is_disjoint_exhaustive_and_named(atlas):
    data = np.ones(atlas.annotation.shape, dtype=np.uint8)
    sides = split_hemispheres(data, atlas)
    assert sides["right"].sum() == 3 * 4 * 3
    assert sides["left"].sum() == 3 * 4 * 4
    assert not np.any(sides["left"] & sides["right"])
    np.testing.assert_array_equal(sides["left"] + sides["right"], data)
    relative = split_hemispheres(data, atlas, reference="right")
    np.testing.assert_array_equal(relative["ipsilateral"], sides["right"])
    del atlas.hemispheres
    with pytest.raises(ValueError, match="hemisphere labels"):
        split_hemispheres(data, atlas)


def test_overlap_parent_counts_background_percentages_and_region_union(atlas):
    data = np.zeros(atlas.annotation.shape, dtype=np.uint8)
    data[0, 0, :2] = 1
    data[1, 0, 0] = 1  # background
    rows = {row["region_id"]: row for row in region_overlap(data, atlas, rollup=True)}
    assert rows[10]["voxels"] == 2
    assert rows[11]["voxels"] == rows[12]["voxels"] == rows[0]["voxels"] == 1
    assert rows[10]["mask_percent"] == pytest.approx(200 / 3)
    assert rows[11]["volume_um3"] == 6000
    combined, ids = region_operand(atlas, [10, 11], include_descendants=True)
    assert ids == [10, 11, 12]
    assert combined.sum() == 3
    assert region_operand(atlas, [10], hemisphere="right")[0].sum() == 2
    assert region_overlap(np.zeros_like(data), atlas) == []


def test_grid_checks_frame_full_transform_and_physical_spacing(atlas):
    grid = native_atlas_grid(atlas)
    np.testing.assert_array_equal(grid.spacing, (10, 20, 30))
    assert grid.voxel_volume_um3 == pytest.approx(6000)
    changed = np.eye(4)
    changed[0, 1] = 0.2
    shear = MaskGrid.create(grid.shape, grid.frame, changed)
    with pytest.raises(ValueError, match="spatial transforms"):
        grid.assert_compatible(shear)
    with pytest.raises(ValueError, match="orthogonal"):
        _ = shear.spacing


def test_derived_provenance_uses_file_ids_and_retains_partial_exclusions():
    from napari_neuron_navigator.mask_layers import derived_metadata

    records = [
        {"metadata": {"source_file_ids": np.array(["a/shared", "b/shared"])}},
        {"metadata": {"mask_imported": True}},
    ]
    metadata = derived_metadata(records, "union", {})
    assert metadata["source_file_ids"] == ["a/shared", "b/shared"]
    assert not metadata["source_provenance_complete"]


def test_editable_copy_preserves_integer_ids_and_excludes_negative_background():
    source = np.array([-1, 0, 300, 2**60 + 7], dtype=np.int64).reshape(1, 2, 2)
    draft = editable_copy(source)
    np.testing.assert_array_equal(draft.ravel(), [0, 0, 300, 2**60 + 7])
    assert source.ravel()[0] == -1
    assert not np.shares_memory(draft, source)
