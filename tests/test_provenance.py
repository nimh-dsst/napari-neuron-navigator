"""Durability, identity and immutable recipe semantics without widget controls."""

import copy
import os

import numpy as np
import pandas as pd
import pytest

from napari_neuron_navigator.neuron_provenance import (
    ProvenanceError,
    ReplayCancelled,
    file_identity,
    state_members,
    validate_graph,
)
from napari_neuron_navigator.neuron_query import (
    NeuronQuery,
    QueryCondition,
    QueryContext,
    QueryEvaluator,
    QueryGroup,
)
from napari_neuron_navigator.neuron_sets import NeuronSetStore
from napari_neuron_navigator.neuron_state import NeuronEntry, encode_data_state
from napari_neuron_navigator.provenance_replay import (
    RecipeReplay,
    decode_input,
    encode_input,
    partitions,
    worker_specification,
)
from napari_neuron_navigator.provenance_store import ProvenanceStore
from napari_neuron_navigator.provenance_workflow import ProjectWorkflow


@pytest.fixture
def workflow(tmp_path):
    source = tmp_path / "source.parquet"
    pd.DataFrame(
        {
            "file_id": ["subject-a/shared", "subject-b/shared"],
            "subject": ["subject-a", "subject-b"],
            "neuron_id": ["shared", "shared"],
            "type": [1, 1],
            "x": [1.0, 2.0],
            "y": [0.0, 0.0],
            "z": [0.0, 0.0],
            "region_acronym": ["MOs", "MOp"],
        }
    ).to_parquet(source)
    state = encode_data_state([], {}, {}, NeuronQuery(), [])

    def restore(value):
        state.clear()
        state.update(copy.deepcopy(value))

    flow = ProjectWorkflow(lambda: copy.deepcopy(state), restore)
    flow.attach(ProvenanceStore.create(tmp_path / "project"))
    flow.activate_source(file_identity(source), state)
    yield flow, state, source
    flow.store.close()


def test_required_folder_and_exclusive_writer(tmp_path):
    flow = ProjectWorkflow(dict, lambda _: None)
    with pytest.raises(ProvenanceError, match="Choose a project folder"):
        flow.begin("data.query", {})
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep")
    with pytest.raises(ProvenanceError, match="empty"):
        ProvenanceStore.create(unrelated)
    store = ProvenanceStore.create(tmp_path / "project")
    try:
        with pytest.raises(ProvenanceError, match="another session"):
            ProvenanceStore.open(store.folder)
    finally:
        store.close()
    reopened = ProvenanceStore.open(store.folder)
    reopened.close()
    assert (unrelated / "keep.txt").read_text() == "keep"


def test_interrupted_job_recovers_last_completed_state(workflow):
    flow, state, _ = workflow
    head = flow.store.head
    pending = flow.begin("clustering.run", {"name": "unfinished"})
    folder = flow.store.folder
    flow.store.close()
    reopened = ProvenanceStore.open(folder)
    try:
        assert reopened.head == head
        assert reopened.data["operations"][pending]["status"] == "interrupted"
        assert reopened.state() == state
    finally:
        reopened.close()


def test_failed_atomic_save_rolls_back_and_retry_unblocks(workflow, monkeypatch):
    flow, state, _ = workflow
    before = copy.deepcopy(state)
    original = flow.store._write_manifest
    calls = 0

    def write(value):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise OSError("disk full")
        original(value)

    monkeypatch.setattr(flow.store, "_write_manifest", write)
    with (
        pytest.raises(ProvenanceError, match="disk full"),
        flow.change("cohort.replace", {}),
    ):
        state["entries"] = [NeuronEntry("a").to_state()]
    assert state == before
    with pytest.raises(ProvenanceError, match="Retry"):
        flow.begin("data.query", {})
    monkeypatch.setattr(flow.store, "_write_manifest", original)
    flow.flush()
    with flow.change("data.query", {}):
        pass


def test_annotations_survive_replacing_cohort_and_saved_set_is_pinned(workflow):
    flow, state, _ = workflow
    a, b = "subject-a/shared", "subject-b/shared"
    with flow.change("cohort.replace", {}):
        state["entries"] = [NeuronEntry(a).to_state(), NeuronEntry(b).to_state()]
    with flow.change("annotations.update", {}):
        state["entries"][0]["tags"] = ["keep"]
    saved_annotations = flow.annotation_ref
    sets = NeuronSetStore()
    query = NeuronQuery(QueryGroup("all", (QueryCondition("tags", "all", ("keep",)),)))
    state["data_query"] = query.to_state()

    def save_snapshot():
        value = copy.deepcopy(state)
        value["neuron_sets"] = sets.to_state()
        return value

    flow.snapshot = save_snapshot
    item = flow.save_set(sets, "Pinned", query, context=QueryContext({}))
    binding = {**item.recipe, "members": list(item.members)}
    assert item.members == (a,)
    with flow.change("annotations.update", {}):
        state["entries"][0]["tags"] = []
        state["entries"][1]["tags"] = ["keep"]
    assert flow.annotation_ref != saved_annotations
    recalled = RecipeReplay(flow.store).recall(binding)
    assert state_members(recalled) == (a,)
    with flow.change("cohort.replace", {}):
        state["entries"] = [NeuronEntry(a).to_state()]
    with flow.change("cohort.replace", {}):
        state["entries"] = [NeuronEntry(b).to_state()]
    assert state["entries"][0]["tags"] == ["keep"]
    updated = flow.save_set(
        sets, "Pinned", query, set_id=item.set_id, context=QueryContext({})
    )
    assert updated.members == (b,)
    assert updated.revisions[0]["recipe"] == item.recipe
    assert RecipeReplay(flow.store).recall(binding) == recalled


def test_source_relocation_verifies_contents_and_never_copies_database(
    workflow, tmp_path
):
    flow, _, source = workflow
    identity = flow.store.data["active_source"]
    moved = tmp_path / "moved.parquet"
    source.rename(moved)
    with pytest.raises(ProvenanceError, match="Locate"):
        flow.store.resolve_source(identity)
    flow.store.relocate_source(identity, moved)
    assert flow.store.resolve_source(identity) == moved
    stat = moved.stat()
    os.utime(moved, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert flow.store.resolve_source(identity) == moved
    flow.require_project(source=True)  # verified copies may have different mtimes
    moved.write_bytes(b"different")
    with pytest.raises(ProvenanceError, match="changed"):
        flow.store.resolve_source(identity)
    assert not list(flow.store.folder.rglob("*.parquet"))


def test_rebuild_reexecutes_region_query(workflow):
    flow, state, _ = workflow
    with flow.change(
        "region.atlas",
        {"regions": ["MOs"], "soma_only": True, "file_ids": None, "node_types": [1]},
    ):
        state["entries"] = [NeuronEntry("subject-a/shared").to_state()]
    binding = {
        "version": 1,
        "project_id": flow.store.project_id,
        "source_id": flow.store.data["active_source"],
        "operation_id": flow.store.head,
    }
    assert state_members(RecipeReplay(flow.store).recall(binding, rebuild=True)) == (
        "subject-a/shared",
    )
    # A wrong Data cache does not override recomputation from the recipe.
    state["entries"] = [NeuronEntry("subject-b/shared").to_state()]
    flow.store.data["operations"][flow.store.head]["state_ref"] = (
        flow.store.put_artifact(state)
    )
    assert state_members(RecipeReplay(flow.store).recall(binding, rebuild=True)) == ("subject-a/shared",)
    # The verification record is still enforced at every rebuilt boundary.
    flow.store.data["operations"][flow.store.head]["transition"]["cohort_digest"] = "wrong"
    with pytest.raises(ProvenanceError, match="membership changed"):
        RecipeReplay(flow.store).recall(binding, rebuild=True)


def test_pinned_sets_use_full_file_ids_and_reject_other_sources():
    store = NeuronSetStore()
    item = store.save(
        "Frozen",
        NeuronQuery(),
        members=("s1/shared",),
        recipe={"source_id": "original"},
    )
    entries = {key: NeuronEntry(key) for key in ("s1/shared", "s2/shared")}
    assert QueryEvaluator(
        QueryContext(entries, sets=store, source_id="original")
    ).set_members(item.set_id) == {"s1/shared"}
    with pytest.raises(ValueError, match="another Parquet"):
        QueryEvaluator(
            QueryContext(entries, sets=store, source_id="different")
        ).set_members(item.set_id)


def test_artifact_checks_array_inputs_and_cancellation(workflow):
    flow, _, source = workflow
    encoded = encode_input(np.arange(30).reshape(5, 6), flow.store)
    np.testing.assert_array_equal(
        decode_input(encoded, flow.store), np.arange(30).reshape(5, 6)
    )
    path = (
        flow.store.folder / "provenance" / "artifacts" / f"{encoded['$array']}.npy.gz"
    )
    path.write_bytes(b"corrupt")
    with pytest.raises(ProvenanceError, match="corrupt"):
        decode_input(encoded, flow.store)
    with pytest.raises(ReplayCancelled):
        file_identity(source, cancel_check=lambda: True)


def test_worker_capture_preserves_order_filters_and_partition_equivalence(workflow):
    from napari_neuron_navigator.analysis.voxel_filter import VoxelNodeFilter
    from napari_neuron_navigator.workers import CorrelationWorker

    flow, _, source = workflow
    worker = CorrelationWorker(
        str(source),
        None,
        None,
        file_ids=["b", "a"],
        voxel_node_filter=VoxelNodeFilter(),
        use_corrected_pearson=False,
    )
    spec = worker_specification(worker, flow.store)
    assert spec["inputs"]["file_ids"] == ["b", "a"]
    assert spec["inputs"]["use_corrected_pearson"] is False
    assert (
        decode_input(spec["inputs"]["voxel_node_filter"], flow.store)
        == VoxelNodeFilter()
    )
    assert partitions({"a": 1, "b": 2}) == partitions({"b": 1, "a": 2})
    assert partitions({"a": 1, "b": 1}) != partitions({"b": 1, "a": 2})


def test_long_history_and_invalid_dependencies():
    operations = {
        str(index): {
            "id": str(index),
            "version": 1,
            "status": "completed",
            "parents": [str(index - 1)] if index else [],
        }
        for index in range(2500)
    }
    assert len(validate_graph(operations, "2499")) == 2500
    operations["0"]["parents"] = ["2499"]
    with pytest.raises(ProvenanceError, match="cycle"):
        validate_graph(operations, "2499")
    operations["0"]["parents"] = ["missing"]
    with pytest.raises(ProvenanceError, match="Missing"):
        validate_graph(operations, "2499")


def test_recall_switches_source_without_depends_on_unrelated_work(workflow, tmp_path):
    flow, state, source = workflow
    first_source = flow.store.data["active_source"]
    first_head = flow.store.head
    frozen = flow.store.state()
    other = tmp_path / "second.parquet"
    other.write_bytes(source.read_bytes() + b"different revision")
    next_state = encode_data_state([], {}, {}, NeuronQuery(), [])
    flow.restore(next_state)
    flow.activate_source(file_identity(other), state)
    assert flow.store.data["active_source"] != first_source
    flow.restore_verified(
        frozen,
        {
            "version": 1,
            "project_id": flow.store.project_id,
            "source_id": first_source,
            "operation_id": first_head,
        },
    )
    assert flow.store.data["active_source"] == first_source
    assert [op["kind"] for op in flow.store.history()] == [
        "source.open",
        "project.recall",
    ]
