"""Versioned, storage-independent records for reproducible Data workflows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


class ProvenanceError(ValueError):
    """A project operation cannot be recorded or reproduced faithfully."""


class ReplayCancelled(ProvenanceError):
    """A replay or source verification was cancelled."""


def json_value(value):
    """Normalize public value objects, rejecting process-local objects."""
    if isinstance(value, Enum):
        return json_value(value.value)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    for method in ("to_dict", "to_state"):
        serializer = getattr(value, method, None)
        if callable(serializer):
            return json_value(serializer())
    if is_dataclass(value):
        return json_value(asdict(value))
    as_list = getattr(value, "tolist", None)
    if callable(as_list):
        return json_value(as_list())
    scalar = getattr(value, "item", None)
    if callable(scalar):
        return json_value(scalar())
    raise ProvenanceError(f"Cannot record an input of type {type(value).__name__}.")


def canonical_json(value):
    return json.dumps(
        json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def timestamp():
    return datetime.now(UTC).isoformat()


def software_versions():
    versions = {}
    for package in (
        "napari-neuron-navigator",
        "numpy",
        "scipy",
        "scikit-learn",
        "duckdb",
        "pyarrow",
        "brainglobe-atlasapi",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def file_identity(path, *, cancel_check=None, progress=None):
    """Hash a stable file incrementally; never identify data by its path alone."""
    path = Path(path).expanduser().resolve()
    before = path.stat()
    hasher = hashlib.sha256()
    completed = 0
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            if cancel_check is not None and cancel_check():
                raise ReplayCancelled("Source verification cancelled.")
            hasher.update(chunk)
            completed += len(chunk)
            if progress is not None:
                progress(
                    f"Verifying {path.name}: {completed / max(before.st_size, 1):.0%}"
                )
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise ProvenanceError("The source changed during verification. Load it again.")
    return {
        "path": str(path),
        "sha256": hasher.hexdigest(),
        "size_bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
    }


def atlas_description(atlas):
    if atlas is None:
        return None
    structures = getattr(atlas, "structures", {})
    # BrainGlobe lazily adds Mesh objects to structure dictionaries. Identity
    # describes anatomy, never whether a region happened to be rendered.
    structures = {
        str(key): {
            field: value[field]
            for field in (
                "id",
                "acronym",
                "name",
                "structure_id_path",
                "parent_structure_id",
                "rgb_triplet",
            )
            if field in value
        }
        for key, value in structures.items()
    }
    description = {
        "name": str(getattr(atlas, "atlas_name", "")),
        "version": str(
            getattr(atlas, "local_version", None)
            or getattr(atlas, "atlas_version", None)
            or getattr(atlas, "version", "")
        ),
        "resolution": list(
            getattr(atlas, "resolution", getattr(atlas, "resolution_um", ()))
        ),
        "structures_sha256": digest(structures),
    }
    annotation = getattr(atlas, "annotation", None)
    if annotation is not None:
        import numpy as np

        description["shape"] = list(annotation.shape)
        contiguous = np.ascontiguousarray(annotation)
        description["annotation_dtype"] = contiguous.dtype.str
        description["annotation_sha256"] = hashlib.sha256(
            memoryview(contiguous).cast("B")
        ).hexdigest()
    return json_value(description)


def state_members(state):
    """Evaluate a frozen Data context without Qt or an open database."""
    from .cluster_assignments import ClusterAssignmentStore
    from .neuron_query import QueryContext, QueryEvaluator
    from .neuron_sets import NeuronSetStore
    from .neuron_state import decode_data_state

    entries, query, _columns = decode_data_state(state)
    assignments = ClusterAssignmentStore()
    assignments.load_state(state.get("cluster_assignments", {}))
    sets = NeuronSetStore()
    sets.load_state(state.get("neuron_sets", {}))
    return tuple(
        sorted(
            QueryEvaluator(
                QueryContext(
                    {str(entry.file_id): entry for entry in entries},
                    assignments,
                    sets,
                    state.get("neuron_metadata", {}),
                    state.get("provenance", {}).get("source_id"),
                )
            ).evaluate(query)
        )
    )


def annotation_delta(before, after):
    previous = {str(row["file_id"]): row for row in before.get("entries", ())}
    changes = {}
    for row in after.get("entries", ()):
        fid = str(row["file_id"])
        old = previous.get(fid, {})
        edit = {
            key: row.get(key, [] if key == "tags" else "")
            for key in ("tags", "notes")
            if row.get(key, [] if key == "tags" else "")
            != old.get(key, [] if key == "tags" else "")
        }
        if edit:
            changes[fid] = edit
    return changes


def validate_graph(operations, head):
    visiting, visited, ordered = set(), set(), []
    stack = [(head, False)] if head else []
    while stack:
        identity, expanded = stack.pop()
        if expanded:
            visiting.remove(identity)
            visited.add(identity)
            ordered.append(operations[identity])
            continue
        if identity in visiting:
            raise ProvenanceError("The recipe contains a dependency cycle.")
        if identity in visited:
            continue
        operation = operations.get(identity)
        if operation is None:
            raise ProvenanceError(f"Missing recipe operation: {identity}")
        if operation.get("version") not in (1, 2):
            raise ProvenanceError("Unsupported operation version.")
        if operation.get("status") != "completed":
            raise ProvenanceError("The recipe depends on an unfinished operation.")
        visiting.add(identity)
        stack.append((identity, True))
        stack.extend(
            (parent, False) for parent in reversed(operation.get("parents", ()))
        )
    return ordered
