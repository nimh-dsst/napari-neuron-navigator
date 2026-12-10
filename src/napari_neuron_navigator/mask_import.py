"""Explicit NRRD mask interpretation and nearest-neighbor grid alignment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .analysis.mask_operations import check_cancelled
from .flatmap_loader import _read_nrrd, spatial_transform_from_header
from .mask_models import MaskGrid, native_atlas_grid, validate_affine
from .neuron_provenance import file_identity


@dataclass
class ImportedMask:
    data: np.ndarray
    grid: MaskGrid
    metadata: dict


_SPACES = {
    "left-posterior-superior": "lps",
    "right-anterior-superior": "ras",
    "left-anterior-superior": "las",
    "right-posterior-superior": "rps",
    "lps": "lps",
    "ras": "ras",
    "las": "las",
    "rps": "rps",
}
_UNITS = {
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometers": 1.0,
    "mm": 1000.0,
    "millimeter": 1000.0,
    "millimeters": 1000.0,
}
_PAIRS = {"l": "lr", "r": "lr", "a": "ap", "p": "ap", "s": "si", "i": "si"}
_OPPOSITE = dict(zip("lrapsi", "rlpais", strict=True))


def _unit_factors(header, override):
    units = [override] * 3 if override else header.get("space units")
    if units is None or len(units) != 3:
        raise ValueError("NRRD spatial units are missing; select µm or mm explicitly.")
    try:
        return np.asarray([_UNITS[str(v).strip('"').lower()] for v in units])
    except KeyError as exc:
        raise ValueError("Unsupported NRRD units; select µm or mm explicitly.") from exc


def _header_affine(header, *, units=None):
    directions, origin = spatial_transform_from_header(header, ndim=3)
    if directions is None or origin is None:
        raise ValueError(
            "NRRD directions/origin are missing. Supply an already aligned native grid explicitly."
        )
    factors = _unit_factors(header, units)
    affine = np.eye(4)
    affine[:3, :3] = directions.T * factors[:, None]
    affine[:3, 3] = origin * factors
    return validate_affine(affine)


def _atlas_orientation(atlas):
    origin = getattr(getattr(atlas, "space", None), "origin", None)
    if (
        origin is None
        or len(origin) != 3
        or {_PAIRS.get(v) for v in origin} != {"lr", "ap", "si"}
    ):
        raise ValueError(
            "Atlas orientation is unavailable; choose Atlas axes explicitly."
        )
    return origin


def header_to_atlas_affine(header, atlas, *, units=None, convention="header"):
    source = _header_affine(header, units=units)
    if convention == "atlas":
        return source
    space = _SPACES.get(str(header.get("space", "")).lower())
    if space is None:
        raise ValueError(
            "Unsupported or missing anatomical NRRD space; choose Atlas axes explicitly if appropriate."
        )
    origin = _atlas_orientation(atlas)
    reorient = np.zeros((4, 4))
    reorient[3, 3] = 1
    for target_axis, target_origin in enumerate(origin):
        source_axis = next(
            i for i, value in enumerate(space) if _PAIRS[value] == _PAIRS[target_origin]
        )
        positive = _OPPOSITE[target_origin]
        sign = 1 if space[source_axis] == positive else -1
        reorient[target_axis, source_axis] = sign
        if sign < 0:
            reorient[target_axis, 3] = (
                atlas.annotation.shape[target_axis] - 1
            ) * atlas.resolution[target_axis]
    return reorient @ source


def resample_labels(data, source_affine, target_grid, *, cancel=None, progress=None):
    """Sample indices, never floating-point label values (including uint64)."""
    mapping = np.linalg.inv(validate_affine(source_affine)) @ np.asarray(
        target_grid.physical_affine
    )
    output = np.zeros(target_grid.shape, dtype=data.dtype)
    for start in range(0, output.shape[0], 4):
        check_cancelled(cancel)
        stop = min(start + 4, output.shape[0])
        coordinates = np.indices((stop - start, *output.shape[1:]), dtype=float)
        coordinates[0] += start
        coordinates = coordinates.reshape(3, -1)
        indices = np.floor(
            mapping[:3, :3] @ coordinates + mapping[:3, 3, None] + 0.5
        ).astype(np.int64)
        valid = np.all(
            (indices >= 0) & (indices < np.asarray(data.shape)[:, None]), axis=0
        )
        slab = output[start:stop].reshape(-1)
        slab[valid] = data[tuple(indices[:, valid])]
        if progress:
            progress("Aligning NRRD labels", stop, output.shape[0])
    return output


def align_existing_mask(data, grid, atlas, *, cancel=None, progress=None):
    """Align saved voxels without requiring the original import file."""
    target = native_atlas_grid(atlas)
    source = np.asarray(grid.physical_affine)
    if grid.frame.startswith("nrrd:"):
        header = {
            "space": grid.frame.removeprefix("nrrd:"),
            "space directions": source[:3, :3].T,
            "space origin": source[:3, 3],
            "space units": ["um"] * 3,
        }
        source = header_to_atlas_affine(header, atlas)
    elif grid.frame != target.frame:
        raise ValueError(
            "Mask coordinate frame does not match the atlas; import with an explicit anatomical convention."
        )
    return resample_labels(
        data, source, target, cancel=cancel, progress=progress
    ), target


def read_mask_nrrd(
    path,
    *,
    atlas=None,
    align=False,
    convention="header",
    units=None,
    cancel=None,
    progress=None,
):
    """Read a mask; native interpretation and resampling require explicit intent.

    Anatomical header coordinates use the selected atlas's anatomical corner
    convention. The caller must confirm the volume is already anatomically
    registered; header orientation cannot establish biological registration.
    """
    identity = file_identity(path, cancel_check=cancel)
    data, header = _read_nrrd(path)
    after = Path(path).stat()
    if (after.st_size, after.st_mtime_ns) != (
        identity["size_bytes"],
        identity["mtime_ns"],
    ):
        raise ValueError("NRRD changed while it was being imported; import it again.")
    check_cancelled(cancel)
    if data.ndim != 3 or data.dtype.kind not in "buif":
        raise ValueError(
            "Import a single 3D binary or integer-label NRRD, without channel/time axes."
        )
    kinds = header.get("kinds")
    if kinds is not None and any(
        str(kind).lower() not in {"domain", "space", "none"} for kind in kinds
    ):
        raise ValueError(
            "NRRD mask axes must be spatial; vector, color, and time axes are unsupported."
        )
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("NRRD labels must be finite and nonnegative.")
    if data.dtype.kind == "f":
        if not np.isin(data, (0, 1)).all():
            raise ValueError(
                "Scalar NRRDs need explicit thresholding; import binary or integer labels."
            )
        data = data.astype(np.uint8)
    metadata = {
        "mask_source": True,
        "mask_imported": True,
        "source_path": str(Path(path).resolve()),
        "source_file_identity": identity,
        "nrrd_role": "mask",
        "mask_operation": "import_nrrd",
        "mask_parameters": {
            "convention": convention,
            "units_override": units,
            "aligned": bool(align),
            "header_space": str(header.get("space", "")),
        },
    }
    if convention == "native":
        if atlas is None or data.shape != atlas.annotation.shape:
            raise ValueError(
                "Already on atlas grid requires a loaded atlas and matching 3D shape."
            )
        grid = native_atlas_grid(atlas)
        metadata.update(atlas_name=atlas.atlas_name, mask_query_source=True)
    elif atlas is not None:
        source = header_to_atlas_affine(
            header, atlas, units=units, convention=convention
        )
        target = native_atlas_grid(atlas)
        metadata["mask_parameters"]["source_affine_um"] = source.tolist()
        same = data.shape == target.shape and np.allclose(
            source, target.physical_affine, rtol=0, atol=1e-8
        )
        if not same and not align:
            raise ValueError(
                "NRRD grid differs from the atlas; explicitly enable Align to Atlas Grid."
            )
        if not same:
            data = resample_labels(
                data, source, target, cancel=cancel, progress=progress
            )
        grid = target
        metadata.update(atlas_name=atlas.atlas_name, mask_query_source=True)
    else:
        source = _header_affine(header, units=units)
        space = _SPACES.get(str(header.get("space", "")).lower())
        if space is None:
            raise ValueError(
                "Import without an atlas requires a supported anatomical header space."
            )
        grid = MaskGrid.create(data.shape, f"nrrd:{space}", source, source)
        metadata["mask_query_source"] = False
    metadata["mask_grid"] = grid.to_dict()
    check_cancelled(cancel)
    return ImportedMask(data, grid, metadata)
