"""NRRD orientation/units and label-preserving resampling regression checks."""

import nrrd
import numpy as np
import pytest

from napari_neuron_navigator.mask_import import read_mask_nrrd
from tests.test_mask_operations import atlas as atlas  # noqa: PLC0414


def test_headerless_requires_explicit_native_interpretation(tmp_path, atlas):
    data = np.zeros(atlas.annotation.shape, dtype=np.uint64)
    data[1, 2, 3] = 2**60 + 7
    path = tmp_path / "mask.nrrd"
    nrrd.write(str(path), data)
    with pytest.raises(ValueError, match="directions/origin"):
        read_mask_nrrd(path, atlas=atlas)
    imported = read_mask_nrrd(path, atlas=atlas, convention="native")
    np.testing.assert_array_equal(imported.data, data)
    assert imported.data.dtype == np.uint64
    assert imported.metadata["mask_query_source"]


def test_anatomical_permutation_flip_spacing_and_large_labels(tmp_path, atlas):
    # LPS source axes are L/P/S; target native ASR axes increase P/I/L.
    data = np.zeros((7, 3, 4), dtype=np.uint64)
    data[3, 1, 1] = 2**60 + 7
    path = tmp_path / "lps.nrrd"
    nrrd.write(
        str(path),
        data,
        header={
            "space": "left-posterior-superior",
            "space units": ["mm"] * 3,
            "space directions": np.diag((0.03, 0.01, 0.02)),
            "space origin": (0, 0, 0),
        },
    )
    with pytest.raises(ValueError, match="Align to Atlas"):
        read_mask_nrrd(path, atlas=atlas)
    imported = read_mask_nrrd(path, atlas=atlas, align=True)
    assert imported.data.shape == atlas.annotation.shape
    assert imported.data[1, 2, 3] == 2**60 + 7
    assert np.count_nonzero(imported.data) == 1


def test_signed_axis_nonzero_origin_exact_nearest_sampling(tmp_path, atlas):
    data = np.zeros(atlas.annotation.shape, dtype=np.uint64)
    data[1, 1, 2] = 2**60 + 3
    path = tmp_path / "offset.nrrd"
    nrrd.write(
        str(path),
        data,
        header={
            "space": "left-posterior-superior",
            "space units": ["um"] * 3,
            "space directions": np.diag((-10, 20, 30)),
            "space origin": (20, 20, 0),
        },
    )
    imported = read_mask_nrrd(path, atlas=atlas, convention="atlas", align=True)
    assert imported.data[1, 2, 2] == 2**60 + 3
    assert np.count_nonzero(imported.data) == 1


@pytest.mark.parametrize(
    "data",
    [
        np.zeros((2, 2)),
        np.full((2, 2, 2), -1),
        np.full((2, 2, 2), 0.5),
        np.full((2, 2, 2), np.nan),
    ],
)
def test_invalid_masks_do_not_import(tmp_path, data):
    path = tmp_path / "invalid.nrrd"
    nrrd.write(str(path), data)
    with pytest.raises(ValueError):
        read_mask_nrrd(path)


def test_import_without_atlas_preserves_grid_and_is_not_queryable(tmp_path):
    path = tmp_path / "external.nrrd"
    nrrd.write(
        str(path),
        np.ones((2, 3, 4), dtype=np.uint16),
        header={
            "space": "left-posterior-superior",
            "space directions": np.diag((10, 20, 30)),
            "space origin": (0, 0, 0),
        },
    )
    with pytest.raises(ValueError, match="units"):
        read_mask_nrrd(path)
    imported = read_mask_nrrd(path, units="um")
    assert not imported.metadata["mask_query_source"]
    np.testing.assert_array_equal(imported.grid.spacing, (10, 20, 30))


def test_vector_axes_rejected_even_with_native_override(tmp_path, atlas):
    path = tmp_path / "vector.nrrd"
    nrrd.write(
        str(path),
        np.ones(atlas.annotation.shape, dtype=np.uint8),
        header={"kinds": ["vector", "domain", "domain"]},
    )
    with pytest.raises(ValueError, match="spatial"):
        read_mask_nrrd(path, atlas=atlas, convention="native")


def test_saved_import_aligns_without_original_file(tmp_path, atlas):
    from napari_neuron_navigator.mask_import import align_existing_mask

    path = tmp_path / "saved.nrrd"
    data = np.zeros((7, 3, 4), dtype=np.uint16)
    data[3, 1, 1] = 300
    nrrd.write(
        str(path),
        data,
        header={
            "space": "left-posterior-superior",
            "space directions": np.diag((30, 10, 20)),
            "space origin": (0, 0, 0),
            "space units": ["um"] * 3,
        },
    )
    imported = read_mask_nrrd(path)
    path.unlink()
    aligned, grid = align_existing_mask(imported.data, imported.grid, atlas)
    assert aligned[1, 2, 3] == 300
    assert grid.shape == atlas.annotation.shape
