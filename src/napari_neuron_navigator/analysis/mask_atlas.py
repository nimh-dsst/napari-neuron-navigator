"""Atlas-region counts and Boolean operands for native-grid masks."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .mask_operations import check_cancelled, foreground, split_hemispheres
from .region_profile import build_hierarchy_closure


def resolved_region_ids(atlas, region_ids, include_descendants=True):
    selected = set(map(int, region_ids))
    catalog = {int(k): v for k, v in atlas.structures.items()}
    if not selected or not selected <= catalog.keys():
        raise ValueError("Select known Allen region IDs.")
    if include_descendants:
        closure = build_hierarchy_closure(catalog)
        selected |= {
            link.direct_region_id
            for link in closure.links
            if link.ancestor_region_id in selected
        }
    return sorted(selected)


def region_operand(
    atlas, region_ids, *, include_descendants=True, hemisphere=None, cancel=None
):
    ids = resolved_region_ids(atlas, region_ids, include_descendants)
    output = np.empty(atlas.annotation.shape, dtype=np.uint8)
    for start in range(0, output.shape[0], 8):
        check_cancelled(cancel)
        output[start : start + 8] = np.isin(atlas.annotation[start : start + 8], ids)
    if hemisphere:
        output = split_hemispheres(output, atlas, cancel=cancel)[hemisphere]
    return output, ids


def region_overlap(
    data,
    atlas,
    *,
    labels=None,
    rollup=False,
    hemisphere=None,
    cancel=None,
    progress=None,
):
    if np.shape(data) != atlas.annotation.shape:
        raise ValueError("Allen overlap requires the native atlas grid.")
    source = foreground(data, labels)
    if hemisphere:
        source = split_hemispheres(source, atlas, cancel=cancel)[hemisphere].astype(
            bool
        )
    counts = Counter()
    for start in range(0, source.shape[0], 8):
        check_cancelled(cancel)
        slab = slice(start, start + 8)
        ids, sizes = np.unique(
            np.asarray(atlas.annotation)[slab][source[slab]], return_counts=True
        )
        counts.update({int(k): int(v) for k, v in zip(ids, sizes, strict=True)})
        if progress:
            progress(
                "Counting Allen overlap",
                min(start + 8, source.shape[0]),
                source.shape[0],
            )
    total = sum(counts.values())
    if rollup:
        direct = counts.copy()
        counts = Counter()
        catalog_ids = set(map(int, atlas.structures))
        for link in build_hierarchy_closure(atlas.structures).links:
            counts[link.ancestor_region_id] += direct[link.direct_region_id]
        counts.update(
            {key: count for key, count in direct.items() if key not in catalog_ids}
        )
    voxel_volume = float(np.prod(atlas.resolution))
    catalog = {int(k): v for k, v in atlas.structures.items()}
    return [
        {
            "region_id": key,
            "acronym": catalog.get(key, {}).get(
                "acronym", "Background" if key == 0 else "Unknown"
            ),
            "name": catalog.get(key, {}).get(
                "name",
                "Outside named atlas regions" if key == 0 else f"Unknown region {key}",
            ),
            "voxels": count,
            "volume_um3": count * voxel_volume,
            "mask_percent": 100 * count / total if total else None,
            "mask_voxels": total,
        }
        for key, count in sorted(counts.items())
        if count
    ]
