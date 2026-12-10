"""Mask identity and spatial geometry, independent of Qt and napari."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import numpy as np


def layer_identity(layer):
    """Assign a persistent identity without using a mutable display name."""
    layer.metadata.setdefault("layer_uuid", uuid4().hex)
    layer.metadata.setdefault("mask_revision", 0)
    return layer.metadata["layer_uuid"]


def layer_affine(layer):
    """Return the complete array-index to viewer-world affine."""
    transform = getattr(layer, "data_to_world", None)
    if callable(transform):
        points = np.asarray([transform(p) for p in np.vstack((np.zeros(3), np.eye(3)))])
        result = np.eye(4)
        result[:3, :3] = (points[1:] - points[0]).T
        result[:3, 3] = points[0]
        return result
    result = np.eye(4)
    result[:3, :3] = np.diag(getattr(layer, "scale", (1, 1, 1)))
    result[:3, 3] = getattr(layer, "translate", (0, 0, 0))
    return result


def validate_affine(value):
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], (0, 0, 0, 1), rtol=0, atol=1e-10)
        or np.linalg.matrix_rank(matrix[:3, :3]) != 3
    ):
        raise ValueError("A mask needs a finite, invertible 3D spatial transform.")
    return matrix


@dataclass(frozen=True)
class MaskGrid:
    shape: tuple[int, int, int]
    frame: str
    physical_affine: tuple
    viewer_affine: tuple

    def __post_init__(self):
        if len(self.shape) != 3 or any(int(v) != v or v <= 0 for v in self.shape):
            raise ValueError("A mask must have a nonempty 3D grid.")
        validate_affine(self.physical_affine)
        validate_affine(self.viewer_affine)

    @classmethod
    def create(cls, shape, frame, physical, viewer=None):
        return cls(
            tuple(map(int, shape)),
            str(frame),
            tuple(map(tuple, validate_affine(physical))),
            tuple(map(tuple, validate_affine(np.eye(4) if viewer is None else viewer))),
        )

    @classmethod
    def from_layer(cls, layer, atlas=None):
        viewer = layer_affine(layer)
        metadata = getattr(layer, "metadata", {})
        saved = metadata.get("mask_grid")
        if saved:
            original = validate_affine(saved["viewer_affine"])
            physical = (
                validate_affine(saved["physical_affine"])
                @ np.linalg.inv(original)
                @ viewer
            )
            frame = saved["frame"]
        elif (
            atlas is not None
            and getattr(atlas, "resolution", None) is not None
            and metadata.get("atlas_name") == getattr(atlas, "atlas_name", None)
        ):
            physical = np.diag([*atlas.resolution, 1.0]) @ viewer
            frame = f"atlas:{atlas.atlas_name}:{atlas_version(atlas)}"
        else:
            # Uncalibrated native array coordinates are not physical micrometers.
            physical, frame = viewer, "uncalibrated"
        return cls.create(np.shape(layer.data), frame, physical, viewer)

    @property
    def spacing(self):
        matrix = np.asarray(self.physical_affine)[:3, :3]
        gram = matrix.T @ matrix
        if self.frame == "uncalibrated":
            raise ValueError(
                "Physical morphology needs calibrated spacing; align to an atlas first."
            )
        if not np.allclose(gram, np.diag(np.diag(gram)), rtol=1e-8, atol=1e-8):
            raise ValueError(
                "Physical morphology needs an orthogonal grid; align to the atlas first."
            )
        return np.sqrt(np.diag(gram))

    @property
    def voxel_volume_um3(self):
        if self.frame == "uncalibrated":
            return None
        return abs(float(np.linalg.det(np.asarray(self.physical_affine)[:3, :3])))

    def to_dict(self):
        return {
            "shape": list(self.shape),
            "frame": self.frame,
            "physical_affine": [list(row) for row in self.physical_affine],
            "viewer_affine": [list(row) for row in self.viewer_affine],
        }

    def assert_compatible(self, other):
        if self.shape != other.shape or self.frame != other.frame:
            raise ValueError(
                "Masks need the same shape and coordinate frame; align them first."
            )
        for first, second in (
            (self.physical_affine, other.physical_affine),
            (self.viewer_affine, other.viewer_affine),
        ):
            if not np.allclose(first, second, rtol=0, atol=1e-8):
                raise ValueError(
                    "Masks have different spatial transforms; align them first."
                )


def atlas_version(atlas):
    return str(getattr(atlas, "local_version", None) or getattr(atlas, "version", ""))


def native_atlas_grid(atlas):
    return MaskGrid.create(
        np.shape(atlas.annotation),
        f"atlas:{atlas.atlas_name}:{atlas_version(atlas)}",
        np.diag([*atlas.resolution, 1.0]),
    )


def validate_native_mask(layer, atlas):
    """Recheck the live transform, not just the registration-time metadata."""
    if getattr(layer, "metadata", {}).get("atlas_name") not in (
        None,
        getattr(atlas, "atlas_name", None),
    ):
        raise ValueError("Mask belongs to a different atlas.")
    # The legacy viewer convention uses native array indices, not micrometers.
    from .analysis.set_overlap import validate_spatial_grids

    validate_spatial_grids([layer, SimpleNamespace(data=atlas.annotation)])
    if getattr(layer, "metadata", {}).get("mask_grid"):
        native_atlas_grid(atlas).assert_compatible(MaskGrid.from_layer(layer, atlas))
