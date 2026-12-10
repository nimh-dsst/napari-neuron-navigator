"""Background histogram mask creation with pinned heatmap inputs."""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import Qt, QThread

from ..analysis.mask import (
    build_binary_mask_from_threshold_range,
    merge_heatmap_volumes,
)
from ..analysis.mask_operations import check_cancelled
from ..analysis.set_overlap import source_set_metadata, validate_spatial_grids
from ..mask_layers import PreparedMask, derived_metadata, publish_masks, source_records
from ..mask_models import MaskGrid, layer_affine
from .mask_editor import MaskOperationWorker, snapshot_volume


def start_histogram_masks(owner, layers, lower, upper, mode, bounds_source):
    """Keep numerical work, input pinning, and array compression off the GUI."""
    from .neuron_viewer import _shared_blur_sigma, _source_heatmap_filter_metadata

    if getattr(owner, "_histogram_mask_thread", None) is not None:
        raise ValueError("Wait for mask creation or cancel it first.")
    owner._workflow.require_project(source=True)
    if owner._project_task is not None:
        raise ValueError("Wait for the current project operation.")
    validate_spatial_grids(layers)
    required = sum(np.asarray(layer.data).nbytes for layer in layers)
    required += np.asarray(layers[0].data).size * (16 + len(layers))
    if required > 2 * 1024**3:
        raise ValueError(
            "Mask creation exceeds the 2048 MiB working budget; select fewer heatmaps."
        )
    owner._flush_recipe_layer_save()
    store, atlas = owner._workflow.store, owner._atlas
    source_id = store.data["active_source"]
    records = source_records(layers, atlas)
    arrays = tuple(layer.data for layer in layers)
    tokens = [
        (
            layer,
            layer.metadata.get("mask_revision", 0),
            id(layer.data),
            layer_affine(layer).tobytes(),
        )
        for layer in layers
    ]
    grid = MaskGrid.from_layer(layers[0], atlas)
    extras = {**source_set_metadata(layers), **_source_heatmap_filter_metadata(layers)}
    sigma = _shared_blur_sigma(layers)
    params = {
        "lower_threshold": lower,
        "upper_threshold": upper,
        "bounds_source": bounds_source,
        "merge_mode": mode,
    }

    def task(cancel, progress):
        snapshots = []
        for array, record in zip(arrays, records, strict=True):
            snapshot = snapshot_volume(array, cancel, progress)
            record["array_artifact"] = store.put_array(snapshot)
            snapshots.append(snapshot)
        groups = (
            [
                (
                    f"Mask: merged {len(layers)} heatmaps",
                    merge_heatmap_volumes(snapshots),
                    records,
                )
            ]
            if mode == "merged"
            else [
                (f"Mask: {record['name']}", volume, [record])
                for record, volume in zip(records, snapshots, strict=True)
            ]
        )
        results = []
        for index, (name, volume, inputs) in enumerate(groups):
            check_cancelled(cancel)
            data = build_binary_mask_from_threshold_range(volume, lower, upper)
            metadata = derived_metadata(inputs, "histogram_threshold", params)
            metadata.update(
                {
                    "mask_query_source": True,
                    "atlas_name": atlas.atlas_name,
                    "source_heatmap_layers": [record["name"] for record in inputs],
                    "sigma": sigma,
                    "threshold_mode": "range",
                    "threshold_value": float(lower),
                    **params,
                    **extras,
                }
            )
            metadata["mask_provenance_ref"] = store.put_artifact(metadata)
            artifact = store.put_array(data)
            results.append(PreparedMask(name, data, grid, metadata, artifact))
            progress("Creating histogram masks", index + 1, len(groups))
        return results

    thread, worker = QThread(owner), MaskOperationWorker(task)
    worker.moveToThread(thread)
    owner._histogram_mask_thread, owner._histogram_mask_worker = thread, worker
    owner._create_mask_btn.setEnabled(False)
    owner._histogram_mask_cancel.setEnabled(True)

    def finished(outputs):
        current = (
            not worker.cancelled.is_set()
            and owner._workflow.store is store
            and store._lock_stream is not None
            and store.data["active_source"] == source_id
            and owner._atlas is atlas
            and all(
                any(candidate is layer for candidate in owner._iter_viewer_layers())
                and layer.metadata.get("mask_revision", 0) == revision
                and id(layer.data) == data_id
                and layer_affine(layer).tobytes() == transform
                for layer, revision, data_id, transform in tokens
            )
        )
        if not current:
            owner._histogram_status_label.setText(
                "Mask creation discarded because inputs or project changed."
            )
            return
        try:
            created = publish_masks(owner, outputs)
            owner._histogram_status_label.setText(
                f"Created and saved {len(created)} independent mask layer(s)."
            )
        except (ValueError, RuntimeError, OSError) as exc:
            owner._histogram_status_label.setText(f"Could not save masks: {exc}")

    def cleanup():
        owner._histogram_mask_thread = owner._histogram_mask_worker = None
        owner._histogram_mask_cancel.setEnabled(False)
        owner._update_histogram_controls()

    worker.finished.connect(finished)
    worker.error.connect(owner._histogram_status_label.setText)
    worker.progress.connect(
        lambda message, _completed, _total: owner._histogram_status_label.setText(
            message
        )
    )
    worker.done.connect(thread.quit, Qt.DirectConnection)
    worker.done.connect(worker.deleteLater)
    thread.finished.connect(cleanup)
    thread.finished.connect(thread.deleteLater)
    thread.started.connect(worker.run)
    owner._histogram_status_label.setText("Preparing masks in the background...")
    thread.start()
