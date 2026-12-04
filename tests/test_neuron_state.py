"""Project-owned overlays round-trip without a source file or Qt application."""

import json

import pytest

from napari_neuron_navigator.neuron_query import NeuronQuery, QueryCondition, QueryGroup
from napari_neuron_navigator.neuron_state import (
    NeuronEntry,
    decode_data_state,
    encode_data_state,
)


def test_complete_overlay_roundtrip_without_a_source_database():
    entries = [
        NeuronEntry("a/shared", tags=("reviewed",)),
        NeuronEntry("b/shared", notes="Hidden row"),
    ]
    query = NeuronQuery(
        QueryGroup("all", (QueryCondition("files", "in", ("a/shared",)),)), "reviewed"
    )
    state = encode_data_state(
        entries,
        {"version": 2, "sets": []},
        {"version": 2, "sets": []},
        query,
        ["tags"],
        known_columns=["tags", "notes"],
    )
    restored, restored_query, columns = decode_data_state(json.loads(json.dumps(state)))
    assert restored == tuple(entries)
    assert restored_query == query
    assert columns["visible"] == ["tags"]
    assert "label" not in state["entries"][0]


def test_import_rejects_duplicate_identity_before_applying_any_state():
    with pytest.raises(ValueError, match="ambiguous"):
        decode_data_state({"entries": [{"file_id": 1}, {"file_id": "1"}]})


@pytest.mark.parametrize(
    "state", [{"version": 99}, {"column_visibility": {"version": 99}}]
)
def test_unsupported_state_versions_are_explicit(state):
    with pytest.raises(ValueError, match="Unsupported"):
        decode_data_state(state)


@pytest.mark.parametrize("metadata", [None, [], {"a/shared": "bad fields"}])
def test_invalid_search_metadata_is_rejected_before_restoring_the_query(metadata):
    with pytest.raises(ValueError, match="search metadata"):
        decode_data_state({"neuron_metadata": metadata})


@pytest.mark.parametrize("columns", [None, "tags", [1]])
def test_invalid_column_keys_are_rejected_before_restoring_state(columns):
    with pytest.raises(ValueError, match="keys must be lists"):
        decode_data_state({"column_visibility": {"version": 1, "visible": columns}})


@pytest.mark.parametrize("key", ["group", "neuron_group"])
def test_legacy_group_annotations_become_tags_without_losing_metadata(key):
    state = {
        "version": 3,
        "entries": [
            {
                "file_id": "subject-a/shared",
                key: " Reference ",
                "tags": ["reviewed"],
                "notes": "Keep",
            },
            {"file_id": "subject-b/shared", key: "Reference", "tags": ["Reference"]},
        ],
    }
    entries, query, _columns = decode_data_state(state)
    assert entries[0].tags == ("reviewed", "Reference")
    assert entries[0].notes == "Keep"
    assert entries[1].tags == ("Reference",)
    assert all(not hasattr(entry, "group") for entry in entries)
    exported = encode_data_state(entries, {}, {}, query, ["tags"])
    assert exported["version"] == 5
    assert all(
        "group" not in row and "neuron_group" not in row for row in exported["entries"]
    )
    assert decode_data_state(json.loads(json.dumps(exported)))[0] == entries
