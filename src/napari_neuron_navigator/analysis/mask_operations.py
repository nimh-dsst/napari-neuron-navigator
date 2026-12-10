"""Exact 3D mask operations. No UI, atlas downloads, or neuron-table access."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


class MaskOperationCancelled(RuntimeError):
    pass


def check_cancelled(cancel=None):
    if cancel and cancel():
        raise MaskOperationCancelled("Mask operation cancelled; no masks were created.")


def foreground(data, labels=None):
    array = np.asarray(data)
    if array.ndim != 3 or array.dtype.kind not in "buif":
        raise ValueError("Choose a real numeric or Boolean 3D mask.")
    if not np.isfinite(array).all():
        raise ValueError(
            "Mask contains NaN or infinite values; correct them before continuing."
        )
    if labels is not None:
        if array.dtype.kind not in "bui" or any(int(v) <= 0 for v in labels):
            raise ValueError("Label selection needs positive integer label IDs.")
        return np.isin(array, list(labels))
    return array > 0


def editable_copy(data, labels=None):
    """Keep integer IDs in a draft, with excluded nonpositive voxels as zero."""
    array = np.asarray(data)
    selected = foreground(array, labels)
    if labels is not None or array.dtype.kind not in "bui":
        return selected.astype(np.uint8)
    result = array.copy()
    result[~selected] = 0
    return result


def combine_masks(volumes, operation, *, labels=None, cancel=None, progress=None):
    if not volumes or operation not in {"intersection", "union"}:
        raise ValueError("Choose masks and an intersection or union operation.")
    shape = np.shape(volumes[0])
    if len(shape) != 3 or any(np.shape(v) != shape for v in volumes):
        raise ValueError("Masks must have the same 3D shape.")
    result = np.empty(shape, dtype=np.uint8)
    for start in range(0, shape[0], 8):
        check_cancelled(cancel)
        slab = slice(start, start + 8)
        selected = foreground(np.asarray(volumes[0])[slab], labels)
        for volume in volumes[1:]:
            other = foreground(np.asarray(volume)[slab], labels)
            if operation == "intersection":
                selected &= other
            else:
                selected |= other
        result[slab] = selected
        if progress:
            progress("Combining masks", min(start + 8, shape[0]), shape[0])
    return result


@dataclass(frozen=True)
class MaskObject:
    component_id: int
    source_label: int | None
    voxels: int
    bounds: tuple


def detect_objects(
    data, connectivity=6, *, labels=None, merge_labels=False, cancel=None, progress=None
):
    if connectivity not in (6, 18, 26):
        raise ValueError("3D connectivity must be 6, 18, or 26.")
    array = np.asarray(data)
    selected = foreground(array, labels)
    values = [None]
    if not merge_labels and array.dtype.kind in "bui":
        values = [int(v) for v in np.unique(array[selected])]
    components = np.zeros(array.shape, dtype=np.int32)
    objects, offset = [], 0
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    for index, value in enumerate(values):
        check_cancelled(cancel)
        local, count = ndimage.label(
            selected if value is None else array == value, structure
        )
        check_cancelled(cancel)
        if offset + count > 10_000:
            raise ValueError(
                "More than 10,000 objects were detected. Select fewer source labels or refine the mask with morphology; no objects were discarded."
            )
        sizes = np.bincount(local.ravel())
        bounds = ndimage.find_objects(local)
        for component, box in enumerate(bounds, 1):
            if box is not None:
                objects.append(
                    MaskObject(
                        offset + component,
                        value,
                        int(sizes[component]),
                        tuple((s.start, s.stop) for s in box),
                    )
                )
        occupied = local > 0
        components[occupied] = local[occupied] + offset
        offset += count
        if progress:
            progress("Detecting 3D objects", index + 1, len(values))
    return components, objects


def morphology(
    data,
    operation,
    *,
    iterations=1,
    connectivity=6,
    radius_um=None,
    spacing=None,
    labels=None,
    cancel=None,
    progress=None,
):
    if operation not in ("dilate", "erode"):
        raise ValueError("Choose Dilate or Erode.")
    result = foreground(data, labels)
    check_cancelled(cancel)
    if radius_um is not None:
        radius = float(radius_um)
        sampling = np.asarray(spacing, dtype=float)
        if (
            not np.isfinite(radius)
            or radius < 0
            or sampling.shape != (3,)
            or not np.isfinite(sampling).all()
            or (sampling <= 0).any()
        ):
            raise ValueError(
                "Radius must be nonnegative and spacing must contain three positive values."
            )
        if radius and result.any():
            if operation == "dilate":
                result = (
                    ndimage.distance_transform_edt(~result, sampling=sampling) <= radius
                )
            else:
                padded = np.pad(result, 1, constant_values=False)
                result = (
                    ndimage.distance_transform_edt(padded, sampling=sampling)[
                        1:-1, 1:-1, 1:-1
                    ]
                    > radius
                )
    else:
        if (
            connectivity not in (6, 18, 26)
            or int(iterations) != iterations
            or iterations < 1
        ):
            raise ValueError("Use positive iterations and 6/18/26 connectivity.")
        structure = ndimage.generate_binary_structure(
            3, {6: 1, 18: 2, 26: 3}[connectivity]
        )
        method = (
            ndimage.binary_dilation if operation == "dilate" else ndimage.binary_erosion
        )
        for index in range(int(iterations)):
            check_cancelled(cancel)
            result = method(result, structure=structure, border_value=0)
            if progress:
                progress(operation.capitalize(), index + 1, int(iterations))
    check_cancelled(cancel)
    return result.astype(np.uint8)


def split_hemispheres(data, atlas, *, reference=None, labels=None, cancel=None):
    from .region_profile import RegionalProfileAtlas

    if reference not in (None, "left", "right"):
        raise ValueError("Reference hemisphere must be left or right.")
    axes = getattr(getattr(atlas, "space", None), "axes_description", None)
    axis = next((i for i, value in enumerate(axes or ()) if value in ("lr", "rl")), 2)
    geometry = RegionalProfileAtlas.from_atlas(atlas, left_right_axis=axis)
    mask = foreground(data, labels)
    if mask.shape != geometry.shape:
        raise ValueError("Hemisphere splitting requires the native atlas grid.")
    boundary = int(np.floor(geometry.midline_um / geometry.resolution_um[axis] + 0.5))
    selector = [slice(None)] * 3
    selector[axis] = slice(0, boundary)
    lower = np.zeros(mask.shape, dtype=np.uint8)
    lower[tuple(selector)] = mask[tuple(selector)]
    upper = mask.astype(np.uint8) - lower
    left_code = int(getattr(atlas, "left_hemisphere_value", 1))
    sides = (
        {"left": lower, "right": upper}
        if geometry.lower_hemisphere_code == left_code
        else {"right": lower, "left": upper}
    )
    check_cancelled(cancel)
    if reference:
        return {
            "ipsilateral": sides[reference],
            "contralateral": sides["right" if reference == "left" else "left"],
        }
    return sides
