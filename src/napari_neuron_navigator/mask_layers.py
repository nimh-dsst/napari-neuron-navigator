"""Mask layer adoption, event revisions, provenance, and atomic publication."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

import numpy as np

from .mask_models import MaskGrid, layer_identity


def is_mask(layer):
    metadata = getattr(layer, "metadata", {})
    return bool(metadata.get("mask_source") or metadata.get("mask_query_source"))


class MaskRegistry:
    """Track in-place edits as well as buffer replacements, without name keys."""

    def __init__(self, changed=None):
        self.connections = {}
        self.changed = changed or (lambda: None)

    def sync(self, layers):
        eligible = [
            layer
            for layer in layers
            if is_mask(layer) or getattr(layer, "metadata", {}).get("heatmap_source")
        ]
        live = {id(layer) for layer in eligible}
        for key in set(self.connections) - live:
            for signal, callback in self.connections.pop(key):
                signal.disconnect(callback)
        seen = set()
        owners = {
            layer.metadata.get("layer_uuid"): id(layer)
            for layer in eligible
            if id(layer) in self.connections
        }
        for layer in eligible:
            identity = layer_identity(layer)
            if identity in seen or (
                identity in owners and owners[identity] != id(layer)
            ):
                layer.metadata["layer_uuid"] = uuid4().hex
            seen.add(layer.metadata["layer_uuid"])
            if id(layer) in self.connections:
                continue
            connections = []
            for name in (
                "data",
                "paint",
                "scale",
                "translate",
                "rotate",
                "shear",
                "affine",
            ):
                signal = getattr(getattr(layer, "events", None), name, None)
                if signal is not None:

                    def callback(_event=None, source=layer):
                        source.metadata["mask_revision"] = (
                            source.metadata.get("mask_revision", 0) + 1
                        )
                        self.changed()

                    signal.connect(callback)
                    connections.append((signal, callback))
            self.connections[id(layer)] = connections

    def close(self):
        self.sync([])


def source_records(layers, atlas=None):
    return [
        {
            "layer_uuid": layer_identity(layer),
            "revision": layer.metadata.get("mask_revision", 0),
            "name": layer.name,
            "grid": MaskGrid.from_layer(layer, atlas).to_dict(),
            "metadata": deepcopy(
                {
                    key: value
                    for key, value in layer.metadata.items()
                    if key not in {"mask_sources", "source_masks"}
                }
            ),
        }
        for layer in layers
    ]


def derived_metadata(records, operation, parameters):
    identifiers = []
    seen = set()
    complete = bool(records)
    for record in records:
        metadata = record["metadata"]
        values = []
        for key in ("query_excluded_file_ids", "source_file_ids", "file_ids"):
            candidate = metadata.get(key)
            if candidate is not None and len(candidate):
                values = candidate
                break
        if not len(values) or metadata.get("source_provenance_complete") is False:
            complete = False
        for value in values:
            if str(value) not in seen:
                seen.add(str(value))
                identifiers.append(str(value))
    result = {
        "mask_source": True,
        "mask_schema_version": 1,
        "layer_uuid": uuid4().hex,
        "mask_revision": 0,
        "mask_operation": operation,
        "mask_parameters": deepcopy(parameters),
        "mask_sources": deepcopy(records),
        "source_provenance_complete": complete,
        "source_file_ids": identifiers or None,
        "file_ids": identifiers or None,
        "query_excluded_file_ids": identifiers or None,
    }
    snapshots = [record["metadata"].get("neuron_set") for record in records]
    if (
        snapshots
        and snapshots[0]
        and all(snapshot == snapshots[0] for snapshot in snapshots)
    ):
        result["neuron_set"] = deepcopy(snapshots[0])
    return result


@dataclass
class PreparedMask:
    name: str
    data: np.ndarray
    grid: MaskGrid
    metadata: dict = field(default_factory=dict)
    artifact: str | None = None
    colormap: object | None = None


def mask_colormap(color):
    """Keep the result's label-1 color while supporting newly painted labels."""
    from napari.utils.colormaps import CyclicLabelColormap, label_colormap

    colors = label_colormap().colors.copy()
    colors[1] = color
    # The default cycle's second color is very dark on napari's background.
    # Make the first newly painted ID easy to see beside a binary result.
    accent = (1.0, 0.35, 0.65, 1.0)
    colors[2] = (0.9, 0.85, 0.15, 1.0) if np.allclose(color, accent) else accent
    return CyclicLabelColormap(colors=colors)


def publish_masks(owner, outputs):
    """Publish all layers with one saved interface commit; roll back on failure.

    Output arrays/artifacts are prepared by a worker before entering the GUI.
    Existing project layer caches are flushed before launching that worker.
    """
    flow = owner._workflow
    flow.require_project(source=True)
    store = flow.store
    added = []
    try:
        with flow.restoring():
            for output in outputs:
                metadata = deepcopy(output.metadata)
                metadata.update(mask_source=True, mask_grid=output.grid.to_dict())
                metadata.setdefault("layer_uuid", uuid4().hex)
                metadata.setdefault("mask_revision", 0)
                metadata.setdefault("mask_schema_version", 1)
                options = {}
                if output.colormap is not None:
                    options["colormap"] = deepcopy(output.colormap)
                elif metadata.get("color"):
                    options["colormap"] = mask_colormap(metadata["color"])
                layer = owner.viewer.add_labels(
                    output.data,
                    name=owner._unique_layer_name(output.name),
                    metadata=metadata,
                    affine=np.asarray(output.grid.viewer_affine),
                    **options,
                )
                added.append(layer)
                if output.artifact is None:
                    raise ValueError("Mask output was not saved by its worker.")
                owner._recipe_layer_array_cache[id(layer)] = (
                    (str(store.folder), store.data["active_source"]),
                    layer.data,
                    output.artifact,
                )
            owner._save_recipe_interface()
    except Exception:
        with flow.restoring():
            for layer in added:
                owner.viewer.layers.remove(layer)
                owner._recipe_layer_array_cache.pop(id(layer), None)
        raise
    owner._refresh_mask_layer_options()
    return added
