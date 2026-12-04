"""Durable heatmap recipes and background preparation of project layers."""

from __future__ import annotations

import copy
import hashlib
from types import SimpleNamespace

import duckdb
import numpy as np

from .neuron_provenance import (
    ProvenanceError,
    ReplayCancelled,
    atlas_description,
    digest,
)

NODE_COUNT_INPUTS = {
    "region_ids": None,
    "node_types": None,
    "soma_radius_um": None,
    "depth_bin_factor": 1,
    "depth_axis": 0,
}
GREEK_NAMES = {
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "omicron",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
}


def volume_digest(volume):
    array = np.ascontiguousarray(volume)
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def node_heatmap_recipe(source_id, atlas_identity, file_ids, volume):
    return {
        "version": 1,
        "kind": "node_counts",
        "source_id": source_id,
        "atlas": atlas_identity,
        "file_ids": list(map(str, file_ids)),
        "inputs": dict(NODE_COUNT_INPUTS),
        "shape": list(volume.shape),
        "sha256": volume_digest(volume),
    }


def _recorded_atlas(store):
    for operation in reversed(store.history()):
        params = operation["parameters"]
        identity = params.get("atlas") or (
            params.get("worker", {}).get("inputs", {}).get("atlas", {}).get("$atlas")
        )
        if identity:
            return identity
    return None


def project_layer_records(store, data_state):
    reference = store.data.get("interface_state")
    interface = store.get_artifact(reference) if reference else {}
    if interface.get("source_id") != store.data["active_source"]:
        interface = {"source_id": store.data["active_source"], "layers": []}
    interface = copy.deepcopy(interface)
    records = interface.setdefault("layers", [])
    known = {item["metadata"]["name"] for item in records}
    by_name = {}
    for entry in (data_state or {}).get("entries", ()):
        for name in entry.get("heatmap_layer_names", ()):
            by_name.setdefault(name, []).append(str(entry["file_id"]))
    for name, identifiers in by_name.items():
        if name in known:
            continue
        # Only the Data tab's native node-count naming scheme identifies a
        # recoverable legacy operation. Search/derived names may imply filters
        # that cannot be inferred from a table cell.
        words = name.removesuffix(" Heatmap").split()
        native_name = name.endswith(" Heatmap") and words and set(words) <= GREEK_NAMES
        records.append(
            {
                "legacy_members_only": True,
                "metadata": {
                    "name": name,
                    "layer_type": "image",
                    "display": {"blending": "additive", "rendering": "mip"},
                    "metadata": {
                        "heatmap_source": True,
                        "heatmap_native_grid": True,
                        "heatmap_kind": "selected_neurons",
                        "manual_heatmap_id": name.removesuffix(" Heatmap"),
                        "file_ids": identifiers,
                        "selection_count": len(identifiers),
                        "heatmap_creation_mode": "single",
                    },
                },
                **({} if native_name else {"unavailable_recipe": True}),
            }
        )
    return interface


def prepare_project_layers(
    store, data_state, *, atlas=None, progress=None, cancelled=None
):
    """Read caches or rebuild volumes off the GUI thread, before publication."""
    from .analysis.heatmap import build_node_counts_volume
    from .workers import cached_brainglobe_atlas_dir, load_cached_brainglobe_atlas

    progress = progress or (lambda _message: None)
    cancelled = cancelled or (lambda: False)
    interface = project_layer_records(store, data_state)
    layers, pending, notes = [], [], []
    identities, atlases = {}, {}

    def check_cancelled():
        if cancelled():
            raise ReplayCancelled(
                "Layer rebuilding cancelled; the working project was preserved."
            )

    def resolve_atlas(expected):
        key = digest(expected)
        if key in atlases:
            return atlases[key]
        candidate = atlas
        if candidate is not None and id(candidate) not in identities:
            identities[id(candidate)] = atlas_description(candidate)
        if expected and (candidate is None or identities[id(candidate)] != expected):
            directory = cached_brainglobe_atlas_dir(expected["name"])
            if directory is None:
                raise ProvenanceError(
                    f"Load atlas {expected['name']} version {expected['version']} and click Rebuild Layers."
                )
            candidate = load_cached_brainglobe_atlas(expected["name"], directory)
            identities[id(candidate)] = atlas_description(candidate)
            if identities[id(candidate)] != expected:
                raise ProvenanceError(
                    "The heatmap's saved atlas/version is unavailable. Load its original atlas and click Rebuild Layers."
                )
        if candidate is None:
            raise ProvenanceError("Load the project's atlas and click Rebuild Layers.")
        atlases[key] = candidate
        return candidate

    rebuilt = 0
    for index, record in enumerate(interface["layers"], 1):
        check_cancelled()
        name = record["metadata"]["name"]
        progress(f"Restoring layer {index}/{len(interface['layers'])}: {name}")
        try:
            volume = None
            if record.get("array"):
                try:
                    volume = store.get_array(record["array"])
                except ProvenanceError:
                    if not record.get("recipe"):
                        raise
            if volume is None:
                recipe = record.get("recipe")
                if recipe is None:
                    if not record.get("legacy_members_only") or record.get(
                        "unavailable_recipe"
                    ):
                        raise ProvenanceError(
                            "No saved layer data or rebuild instructions are available."
                        )
                    recipe = {
                        "version": 1,
                        "kind": "node_counts",
                        "source_id": store.data["active_source"],
                        "atlas": _recorded_atlas(store),
                        "file_ids": record["metadata"]["metadata"]["file_ids"],
                        "inputs": dict(NODE_COUNT_INPUTS),
                    }
                if recipe.get("version") != 1 or recipe.get("kind") != "node_counts":
                    raise ProvenanceError("Unsupported layer rebuild instructions.")
                if recipe["source_id"] != store.data["active_source"]:
                    raise ProvenanceError(
                        "The heatmap belongs to a different source revision."
                    )
                if (
                    set(recipe["inputs"]) != set(NODE_COUNT_INPUTS)
                    or not recipe["file_ids"]
                ):
                    raise ProvenanceError("Incomplete node-count heatmap inputs.")
                layer_atlas = resolve_atlas(recipe["atlas"])
                with duckdb.connect() as connection:
                    volume = build_node_counts_volume(
                        connection,
                        store.data["sources"][recipe["source_id"]]["path"],
                        layer_atlas,
                        file_ids=list(recipe["file_ids"]),
                        **recipe["inputs"],
                    )
                check_cancelled()
                if recipe.get("sha256") and (
                    list(volume.shape) != recipe["shape"]
                    or volume_digest(volume) != recipe["sha256"]
                ):
                    raise ProvenanceError(
                        "Rebuilt heatmap differs from the saved result."
                    )
                if record.get("legacy_members_only"):
                    notes.append(
                        f"{name}: recovered from recorded table members using default node-count settings; original display settings were unavailable."
                    )
                    record["metadata"]["metadata"]["layer_recovery"] = (
                        "legacy_table_members"
                    )
                    record["metadata"]["metadata"]["atlas_name"] = getattr(
                        layer_atlas, "atlas_name", ""
                    )
                    record["metadata"]["metadata"]["source_path"] = store.data[
                        "sources"
                    ][recipe["source_id"]]["path"]
                record["recipe"] = node_heatmap_recipe(
                    recipe["source_id"],
                    identities[id(layer_atlas)],
                    recipe["file_ids"],
                    volume,
                )
                record.pop("legacy_members_only", None)
                rebuilt += 1
            record["metadata"]["metadata"]["rebuild_recipe"] = record.get("recipe")
            layers.append(
                SimpleNamespace(
                    data=volume, metadata=record["metadata"], layer_id=f"recipe_{index}"
                )
            )
        except ReplayCancelled:
            raise
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            duckdb.Error,
        ) as exc:
            pending.append(record)
            notes.append(f"{name}: {exc}")
    check_cancelled()
    return SimpleNamespace(
        interface=interface,
        layers=layers,
        pending=pending,
        notes=notes,
        rebuilt=rebuilt,
    )
