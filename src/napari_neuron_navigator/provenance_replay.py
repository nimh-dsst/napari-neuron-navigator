"""Replay recorded backend requests without driving widget controls."""

from __future__ import annotations

import importlib
import inspect
from dataclasses import fields, is_dataclass
from enum import Enum

import numpy as np

from .neuron_provenance import (
    ProvenanceError,
    ReplayCancelled,
    atlas_description,
    file_identity,
    json_value,
)

WORKERS = {
    "CompoundQueryWorker",
    "SearchWorker",
    "CorrelationWorker",
    "SomaClusterWorker",
    "FlatmapSomaClusterWorker",
    "FlatmapParquetCorrelationWorker",
    "RegionalClusteringWorker",
    "RegionalQueryWorker",
    "MaskQueryWorker",
}
VALUE_MODULES = {
    "napari_neuron_navigator.analysis.compound_query",
    "napari_neuron_navigator.neuron_query",
    "napari_neuron_navigator.analysis.search",
    "napari_neuron_navigator.analysis.clustering",
    "napari_neuron_navigator.analysis.regional_clustering",
    "napari_neuron_navigator.analysis.region_query",
    "napari_neuron_navigator.analysis.voxel_filter",
    "napari_neuron_navigator.voxel_filter",
}


def encode_input(value, store):
    if isinstance(value, np.ndarray):
        return {"$array": store.put_array(value)}
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        module = type(value).__module__
        if module not in VALUE_MODULES:
            raise ProvenanceError(
                f"Unsupported recipe input: {module}.{type(value).__name__}"
            )
        return {
            "$type": f"{module}:{type(value).__name__}",
            "fields": {
                field.name: encode_input(getattr(value, field.name), store)
                for field in fields(value)
                if field.init
            },
        }
    if isinstance(value, dict):
        return {str(key): encode_input(item, store) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode_input(item, store) for item in value]
    return json_value(value)


def decode_input(value, store):
    if isinstance(value, list):
        return [decode_input(item, store) for item in value]
    if isinstance(value, dict):
        if "$array" in value:
            return store.get_array(value["$array"])
        if "$type" in value:
            module, name = value["$type"].split(":", 1)
            if module not in VALUE_MODULES or name.startswith("_"):
                raise ProvenanceError("Unsupported recipe value type.")
            cls = getattr(importlib.import_module(module), name)
            if not is_dataclass(cls):
                raise ProvenanceError("Recipe value is not a supported dataclass.")
            return cls(
                **{
                    key: decode_input(item, store)
                    for key, item in value["fields"].items()
                }
            )
        return {key: decode_input(item, store) for key, item in value.items()}
    return value


def worker_specification(worker, store):
    """Capture every resolved constructor input, including exact file_id order."""
    name = type(worker).__name__
    if name not in WORKERS:
        raise ProvenanceError(f"This computation has no recipe adapter: {name}")
    whole_source = hasattr(worker, "_file_ids") and worker._file_ids is None
    if name == "SearchWorker" and worker._request.candidate_file_ids is None:
        from dataclasses import replace

        from .db import NeuronDatabase

        with NeuronDatabase(worker._parquet_path) as database:
            identifiers = tuple(
                str(row[0])
                for row in database.conn.execute(
                    "SELECT DISTINCT CAST(file_id AS VARCHAR) FROM neurons WHERE file_id IS NOT NULL ORDER BY 1"
                ).fetchall()
            )
        worker._request = replace(worker._request, candidate_file_ids=identifiers)
        whole_source = True
    if whole_source and ("Cluster" in name or "Correlation" in name):
        from .db import NeuronDatabase

        with NeuronDatabase(
            store.data["sources"][store.data["active_source"]]["path"]
        ) as database:
            worker._file_ids = [
                str(row[0])
                for row in database.conn.execute(
                    "SELECT DISTINCT CAST(file_id AS VARCHAR) FROM neurons WHERE file_id IS NOT NULL ORDER BY 1"
                ).fetchall()
            ]
    if name == "FlatmapParquetCorrelationWorker" and worker._x_bins is None:
        from .analysis.flatmap_correlation import _resolve_flatmap_render_bounds
        from .flatmap_heatmap import (
            _nondegenerate_bounds,
            _resolve_axis_bin_counts,
            _style_suffix,
        )

        x, y, _depth = _resolve_flatmap_render_bounds(
            worker._parquet_path, worker._style, _style_suffix(worker._style)
        )
        _ybins, worker._x_bins, _bin_depth = _resolve_axis_bin_counts(
            x_bounds=_nondegenerate_bounds(*x),
            y_bounds=_nondegenerate_bounds(*y),
            y_bins=worker._y_bins,
            x_bins=None,
        )
    inputs = {}
    settings = getattr(worker, "settings", {})
    for key, parameter in inspect.signature(type(worker).__init__).parameters.items():
        if key == "self" or key.startswith("prepared_"):
            continue
        if key in {"parquet_path", "source_path"}:
            inputs[key] = {"$source": store.data["active_source"]}
            continue
        value = getattr(worker, f"_{key}", getattr(worker, key, parameter.default))
        if isinstance(settings, dict):
            value = settings.get("parquet_path" if key == "source_path" else key, value)
        if value is inspect.Parameter.empty:
            raise ProvenanceError(f"Missing recipe input: {name}.{key}")
        if key == "atlas":
            inputs[key] = {"$atlas": atlas_description(value)}
        elif key == "sidecar_path" and value is not None:
            inputs[key] = {"$external": file_identity(value)}
        else:
            inputs[key] = encode_input(value, store)
    return {
        "version": 1,
        "class": name,
        "inputs": inputs,
        "input_scope": "whole_source" if whole_source else "explicit",
        "input_order": json_value(getattr(worker, "_file_ids", None)),
    }


def assignment_map(result):
    identifiers = getattr(result, "file_ids", getattr(result, "neuron_ids", ()))
    labels = getattr(result, "labels", getattr(result, "cluster_labels", ()))
    return {
        str(fid): int(label) for fid, label in zip(identifiers, labels, strict=True)
    }


def unassigned_ids(result):
    values = getattr(result, "unassigned_neuron_ids", None)
    if values is None:
        values = getattr(getattr(result, "features", None), "zero_feature_file_ids", ())
    return list(map(str, values))


def partitions(mapping):
    groups = {}
    for fid, label in mapping.items():
        groups.setdefault(label, set()).add(fid)
    return {frozenset(group) for group in groups.values()}


class ReplayBackend:
    def __init__(self, store, *, atlas=None, cancel_check=None, progress=None):
        self.store = store
        self.atlas = atlas
        self.cancel_check = cancel_check or (lambda: False)
        self.progress = progress or (lambda _message: None)
        self._atlas_identity = None
        self._sources = {}

    def check_cancelled(self):
        if self.cancel_check():
            raise ReplayCancelled(
                "Recipe replay cancelled; the working table was preserved."
            )

    def source(self, identity):
        if identity not in self._sources:
            self._sources[identity] = self.store.resolve_source(
                identity, cancel_check=self.cancel_check, progress=self.progress
            )
        return self._sources[identity]

    def worker_inputs(self, spec):
        if spec.get("version") != 1 or spec.get("class") not in WORKERS:
            raise ProvenanceError("Unsupported computation recipe.")
        inputs = {}
        for key, value in spec["inputs"].items():
            if isinstance(value, dict) and "$source" in value:
                inputs[key] = str(self.source(value["$source"]))
            elif isinstance(value, dict) and "$atlas" in value:
                expected = value["$atlas"]
                if expected is not None:
                    if self._atlas_identity is None:
                        self._atlas_identity = atlas_description(self.atlas)
                    if self._atlas_identity != expected:
                        raise ProvenanceError(
                            "Load the recipe's original atlas/version before rebuilding."
                        )
                inputs[key] = self.atlas
            elif isinstance(value, dict) and "$external" in value:
                expected = value["$external"]
                actual = file_identity(expected["path"], cancel_check=self.cancel_check)
                if actual["sha256"] != expected["sha256"]:
                    raise ProvenanceError(
                        "A required regional profile changed. Restore its recorded version."
                    )
                inputs[key] = expected["path"]
            else:
                inputs[key] = decode_input(value, self.store)
        return inputs

    def worker(self, spec):
        from . import workers

        inputs = getattr(self, "_prepared_inputs", {}).get(id(spec))
        if inputs is None:
            inputs = self.worker_inputs(spec)

        if spec["class"] == "CompoundQueryWorker":
            from .analysis.compound_query import CompoundQueryRequest

            request = self.reconstructed_query_request(
                CompoundQueryRequest.from_state(inputs["request"])
            )
            inputs = {
                **inputs,
                "request": request.to_state(),
                "set_state": request.bindings.get("sets"),
                "assignment_state": request.bindings.get("assignments"),
            }

        worker = getattr(workers, spec["class"])(**inputs)
        results, errors = [], []
        worker.finished.connect(lambda *args: results.append(args[-1]))
        worker.error.connect(lambda *args: errors.append(str(args[-1])))
        if hasattr(worker, "cancelled"):
            worker.cancelled.connect(lambda *args: errors.append(str(args[-1])))
        if hasattr(worker, "progress"):

            def on_progress(*args):
                self.progress(str(args[0]))
                if self.cancel_check() and hasattr(worker, "cancel"):
                    worker.cancel()

            worker.progress.connect(on_progress)
        self.check_cancelled()
        worker.run()
        self.check_cancelled()
        if errors or not results:
            raise ProvenanceError(
                errors[-1] if errors else "The computation did not return a result."
            )
        self._last_worker_result = results[-1]
        return results[-1]

    def _check_input_artifacts(self, value):
        self.check_cancelled()
        if isinstance(value, dict):
            if "$array" in value:
                self.store.get_array(value["$array"])
            elif "input_state" in value:
                self.store.get_artifact(value["input_state"])
            for item in value.values():
                self._check_input_artifacts(item)
        elif isinstance(value, list):
            for item in value:
                self._check_input_artifacts(item)

    def verify_worker_result(self, operation, result):
        if operation["kind"] == "clustering.run":
            expected = operation.get("result_assignments")
            if expected is None or partitions(assignment_map(result)) != partitions(
                expected
            ):
                raise ProvenanceError(
                    "Clustering membership changed during rebuild; the saved revision was preserved."
                )
            if "result_unassigned" in operation and set(
                operation["result_unassigned"]
            ) != set(unassigned_ids(result)):
                raise ProvenanceError(
                    "Unassigned neuron membership changed during rebuild."
                )
            expected_metadata = operation.get("result_metadata") or {}
            actual_metadata = json_value(getattr(result, "metadata", None)) or {}
            if expected_metadata and expected_metadata.get(
                "distance_metric"
            ) != actual_metadata.get("distance_metric"):
                raise ProvenanceError(
                    "The clustering distance metric changed during rebuild."
                )
            return None
        rows = (
            result.hits
            if operation["kind"] == "search.run"
            else getattr(result, "rows", result)
        )
        actual = list(map(str, rows["file_id"]))
        if operation["kind"] == "search.run" and actual != operation.get(
            "result_ranked_file_ids", operation.get("result_file_ids")
        ):
            raise ProvenanceError("Search ranking membership changed during rebuild.")
        if (
            operation["kind"] == "search.run"
            and "search_reference_file_ids" in operation
        ):
            if tuple(map(str, result.reference_file_ids)) != tuple(
                operation["search_reference_file_ids"]
            ):
                raise ProvenanceError(
                    "Search reference membership changed during rebuild."
                )
            actual = sorted(set(actual) | set(operation["search_reference_file_ids"]))
        if operation.get("result_file_ids") is None or set(actual) != set(
            operation["result_file_ids"]
        ):
            raise ProvenanceError("Regional query membership changed during rebuild.")
        return actual


def step_title(operation):
    titles = {
        "search.run": "Search for similar neurons",
        "source.open": "Open source Parquet",
        "region.atlas": "Query atlas regions",
        "region.custom": "Query custom regions",
        "region.worker": "Run regional query",
        "data.query": "Apply Data query",
        "clustering.run": "Run clustering",
        "set.capture": "Save set revision",
        "project.recall": "Recall saved set",
        "project.return": "Return to working table",
        "annotations.cluster_tags": "Convert clusters to tags",
        "annotations.search": "Annotate Search results",
    }
    name = operation.get("parameters", {}).get("name")
    return titles.get(
        operation["kind"], operation["kind"].replace(".", " · ").replace("_", " ")
    ) + (f": {name}" if name else "")


def describe_recipe(store, binding=None):
    operations = store.history(binding["operation_id"] if binding else None)
    lines = []
    for operation in operations:
        params = operation["parameters"]
        source = store.data["sources"].get(operation["source_id"], {})
        lines.append(
            f"{step_title(operation)} · {operation['started_at']} · {operation['status']}\n"
            f"  Source: {source.get('path', 'unknown')}\n"
            f"  Neurons: {len(store.get_artifact(operation['state_ref']).get('entries', ()))}\n"
            f"  Inputs: {json_value({key: value for key, value in params.items() if key != 'input_state'})}\n"
        )
    return "\n".join(lines) or "No completed project operations yet."


from .provenance_reconstruction import ReconstructionMixin


class RecipeReplay(ReconstructionMixin, ReplayBackend):
    """Reconstruct and verify recipe states with durable execution reports."""
