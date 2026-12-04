"""Neuron metadata and project state without Qt or neuron-database I/O."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from .neuron_table_ops import GRAY_RGBA


def annotation_tags(state: Mapping[str, object]) -> tuple[str, ...]:
    """Read tags, preserving a retired Group annotation as an ordinary tag."""
    tags = state.get("tags", ())
    if "neuron_tags_json" in state and state["neuron_tags_json"] not in (None, ""):
        raw = str(state["neuron_tags_json"])
        try:
            tags = json.loads(raw)
        except json.JSONDecodeError:
            tags = (raw,)
    if isinstance(tags, str):
        values = [part.strip() for part in tags.split(",") if part.strip()]
    else:
        try:
            values = [str(part).strip() for part in tags if str(part).strip()]
        except TypeError:
            values = []
    for key in ("group", "neuron_group"):
        value = state.get(key)
        if value is not None and str(value).strip():
            values.append(str(value).strip())
    return tuple(dict.fromkeys(values))


@dataclass
class NeuronEntry:
    """Per-neuron state tracked by the neuron selection table."""

    file_id: object
    color: list[float] = field(default_factory=lambda: list(GRAY_RGBA))
    cluster_id: int | None = None
    visible: bool = True
    added_to_scene: bool = False
    heatmap_layer_names: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    notes: str = ""

    def to_state(self) -> dict[str, object]:
        """Return a JSON-safe representation of this row."""
        return {
            "file_id": self.file_id,
            "color": list(self.color),
            "cluster_id": self.cluster_id,
            "visible": self.visible,
            "added_to_scene": self.added_to_scene,
            "heatmap_layer_names": list(self.heatmap_layer_names),
            "tags": list(self.tags),
            "notes": self.notes,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, object]) -> NeuronEntry:
        """Create an entry from a previously exported table-state row."""
        file_id = state.get("file_id")
        cluster_value = state.get("cluster_id", state.get("cluster_assignment"))
        cluster_id: int | None
        if cluster_value in (None, ""):
            cluster_id = None
        else:
            try:
                cluster_id = int(cluster_value)
            except (TypeError, ValueError):
                cluster_id = None
        color = state.get("color", GRAY_RGBA)
        if isinstance(color, (str, bytes)):
            color_values = list(GRAY_RGBA)
        else:
            try:
                color_values = [float(value) for value in color]  # type: ignore[union-attr]
            except TypeError:
                color_values = list(GRAY_RGBA)
        while len(color_values) < 4:
            color_values.append(1.0)
        heatmap_names = state.get("heatmap_layer_names", ())
        if isinstance(heatmap_names, str):
            normalized_heatmaps = (heatmap_names,) if heatmap_names else ()
        else:
            try:
                normalized_heatmaps = tuple(str(name) for name in heatmap_names)
            except TypeError:
                normalized_heatmaps = ()
        return cls(
            file_id="" if file_id is None else file_id,
            color=color_values[:4],
            cluster_id=cluster_id,
            visible=bool(state.get("visible", True)),
            added_to_scene=bool(state.get("added_to_scene", False)),
            heatmap_layer_names=normalized_heatmaps,
            tags=annotation_tags(state),
            notes=str(state.get("notes", state.get("neuron_notes", "")) or ""),
        )


@dataclass(frozen=True)
class NeuronMetadataUpdate:
    """Optional metadata fields applied to one existing neuron row."""

    tags: tuple[str, ...] = ()
    replace_tag_prefix: str | None = None
    remove_tags: tuple[str, ...] = ()


def encode_data_state(
    entries,
    assignments,
    sets,
    query,
    visible_columns,
    *,
    selected=(),
    known_columns=(),
    metadata=None,
):
    """Encode project-owned state without touching the source dataset."""
    rows = list(entries)
    if len({str(row.file_id) for row in rows}) != len(rows):
        raise ValueError("Duplicate file_id values in table state.")
    return {
        "version": 5,
        "entries": [entry.to_state() for entry in rows],
        "selected_file_ids": list(selected),
        "cluster_assignments": assignments,
        "neuron_sets": sets,
        "data_query": query.to_state(),
        "neuron_metadata": dict(metadata or {}),
        "column_visibility": {
            "version": 1,
            "visible": list(visible_columns),
            "known": list(known_columns),
        },
    }


def decode_data_state(state):
    """Validate a saved cohort before changing the running application."""
    from .neuron_query import NeuronQuery

    if not isinstance(state, Mapping):
        # Import adapters consistently report malformed state as ValueError.
        raise ValueError("Data table state must be an object.")  # noqa: TRY004
    if state.get("version", 1) not in (1, 2, 3, 4, 5, "1", "2", "3", "4", "5"):
        raise ValueError("Unsupported Data table state version.")
    provenance = state.get("provenance")
    if provenance is not None and (not isinstance(provenance, Mapping) or provenance.get("version") != 1):
        raise ValueError("Unsupported Data provenance binding.")
    raw = state.get("entries", ())
    rows = tuple(
        NeuronEntry.from_state(entry)
        for entry in (raw.values() if isinstance(raw, Mapping) else raw)
        if isinstance(entry, Mapping)
    )
    if len({str(row.file_id) for row in rows}) != len(rows):
        raise ValueError("Duplicate or ambiguous file_id values in table state.")
    metadata = state.get("neuron_metadata", {})
    if not isinstance(metadata, Mapping) or any(
        not isinstance(fields, Mapping) for fields in metadata.values()
    ):
        raise ValueError("Neuron search metadata must map file_id values to fields.")
    columns = state.get("column_visibility")
    if columns is not None:
        if not isinstance(columns, Mapping) or columns.get("version") != 1:
            raise ValueError("Unsupported column visibility version.")
        if any(
            not isinstance(columns.get(key, ()), (list, tuple))
            or any(not isinstance(value, str) for value in columns.get(key, ()))
            for key in ("known", "visible")
        ):
            raise ValueError("Column visibility keys must be lists of strings.")
        columns = dict(columns)
        for key in ("known", "visible"):
            if key in columns:
                columns[key] = list(
                    dict.fromkeys(
                        "tags" if value == "group" else value for value in columns[key]
                    )
                )
    return rows, NeuronQuery.from_state(state.get("data_query")), columns
