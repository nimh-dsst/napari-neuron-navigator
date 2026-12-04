"""Recipes rebuild transitions independently of optional Data snapshot caches."""

import copy
from types import SimpleNamespace

import pytest

from napari_neuron_navigator.cluster_assignments import ClusterAssignmentStore
from napari_neuron_navigator.neuron_provenance import (
    ProvenanceError,
    ReplayCancelled,
    state_members,
)
from napari_neuron_navigator.neuron_query import (
    NeuronQuery,
    QueryCondition,
    QueryContext,
    QueryGroup,
)
from napari_neuron_navigator.neuron_sets import NeuronSetStore
from napari_neuron_navigator.neuron_state import (
    NeuronEntry,
    decode_data_state,
    encode_data_state,
)
from napari_neuron_navigator.provenance_replay import RecipeReplay
from napari_neuron_navigator.provenance_store import ProvenanceStore
from tests.test_provenance import workflow as workflow  # noqa: PLC0414


def binding(flow, head=None):
    return {
        "version": 1,
        "project_id": flow.store.project_id,
        "source_id": flow.store.data["active_source"],
        "operation_id": head or flow.store.head,
    }


def cohort(flow, state, ids):
    with flow.change("cohort.replace", {"file_ids": ids}):
        state["entries"] = [NeuronEntry(fid).to_state() for fid in ids]


def attach_sets(flow, state):
    sets = NeuronSetStore()

    def snapshot():
        value = copy.deepcopy(state)
        value["neuron_sets"] = sets.to_state()
        return value

    flow.snapshot = snapshot
    return sets


def test_fresh_session_reconstructs_all_transitions_without_data_caches(workflow):
    flow, state, _ = workflow
    a, b = "subject-a/shared", "subject-b/shared"
    cohort(flow, state, [a, b])
    with flow.change("annotations.edit", {"file_id": a}):
        state["entries"][0].update(tags=["keep"], notes="Pinned manual decision")
    query = NeuronQuery(
        QueryGroup("all", (QueryCondition("tags", "all", ("keep",)),)),
        text="^subject-a/",
        search_regex=True,
    )
    with flow.change("data.query", {"query": query.to_state()}):
        state["data_query"] = query.to_state()
    sets = attach_sets(flow, state)
    item = flow.save_set(sets, "Rebuilt", query, context=QueryContext({}))
    recipe = {**item.recipe, "members": list(item.members)}
    expected = flow.store.state()
    caches = set()
    for operation in flow.store.history():
        caches.add(operation["state_ref"])
        if operation["parameters"].get("input_state"):
            caches.add(operation["parameters"]["input_state"])
    for identity in caches:
        (flow.store.folder / "provenance" / "artifacts" / f"{identity}.json.gz").unlink(
            missing_ok=True
        )
    folder = flow.store.folder
    flow.store.close()
    reopened = ProvenanceStore.open(folder)
    try:
        result = RecipeReplay(reopened).recall(recipe, rebuild=True)
        assert result == expected
        assert state_members(result) == (a,)
        report = list(reopened.data["replays"].values())[-1]
        assert report["status"] == "verified"
        assert {step["action"] for step in report["steps"]} == {"recomputed"}
        assert RecipeReplay(reopened).recall(recipe) == result
        assert {
            step["action"]
            for step in list(reopened.data["replays"].values())[-1]["steps"]
        } == {"reused"}
    finally:
        reopened.close()


def test_unused_clustering_is_not_a_recipe_dependency(workflow):
    flow, state, _ = workflow
    a, b = "subject-a/shared", "subject-b/shared"
    cohort(flow, state, [a, b])
    assignments = ClusterAssignmentStore()
    with flow.change("clustering.run", {"name": "Unrelated"}):
        assignments.add(
            name="Unrelated", assignments={a: 1, b: 2}, input_file_ids=[a, b]
        )
        state["cluster_assignments"] = assignments.to_state()
    unrelated = flow.store.head
    query = NeuronQuery(text="subject-a")
    with flow.change("data.query", {"query": query.to_state()}):
        state["data_query"] = query.to_state()
    sets = attach_sets(flow, state)
    item = flow.save_set(sets, "Independent", query, context=QueryContext({}))
    assert unrelated not in {operation["id"] for operation in flow.store.history()}
    assert state_members(
        RecipeReplay(flow.store).recall(item.recipe, rebuild=True)
    ) == (a,)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("union", ("subject-a/shared", "subject-b/shared")),
        ("intersection", ()),
        ("difference", ("subject-a/shared",)),
    ],
)
def test_explicit_cohort_branches_and_merges(workflow, mode, expected):
    flow, state, _ = workflow
    cohort(flow, state, ["subject-a/shared"])
    left = binding(flow)
    cohort(flow, state, ["subject-b/shared"])
    right = binding(flow)
    flow.combine_cohorts([left, right], mode)
    merged = binding(flow)
    assert set(flow.store.data["operations"][flow.store.head]["parents"]) == {
        left["operation_id"],
        right["operation_id"],
    }
    assert (
        state_members(RecipeReplay(flow.store).recall(merged, rebuild=True)) == expected
    )
    wrong = {**left, "source_id": "another dataset"}
    with pytest.raises(ProvenanceError, match="same project and source"):
        flow.combine_cohorts([wrong, right])


def test_unsupported_transition_is_rejected_before_any_computation(
    workflow, monkeypatch
):
    flow, state, _ = workflow
    cohort(flow, state, ["subject-a/shared"])
    flow.store.data["operations"][flow.store.head]["transition"]["version"] = 999
    engine = RecipeReplay(flow.store)
    executed = []
    monkeypatch.setattr(engine, "compute", lambda operation: executed.append(operation))
    with pytest.raises(ProvenanceError, match="Unsupported"):
        engine.recall(binding(flow), rebuild=True)
    assert executed == []
    assert list(flow.store.data["replays"].values())[-1]["status"] == "unsupported"


def test_cancelled_replay_is_durable_and_does_not_advance_working_head(workflow):
    flow, state, _ = workflow
    cohort(flow, state, ["subject-a/shared"])
    head = flow.store.head
    with pytest.raises(ReplayCancelled):
        RecipeReplay(flow.store, cancel_check=lambda: True).recall(
            binding(flow), rebuild=True
        )
    assert flow.store.head == head
    assert list(flow.store.data["replays"].values())[-1]["status"] == "cancelled"
    assert flow.store.data["journal"][-1]["status"] == "cancelled"


def test_missing_late_input_is_reported_before_expensive_earlier_step(
    workflow, monkeypatch
):
    flow, state, _ = workflow
    cohort(flow, state, ["subject-a/shared"])
    query = NeuronQuery(text="subject")
    with flow.change("data.query", {"query": query.to_state()}):
        state["data_query"] = query.to_state()
    operation = flow.store.data["operations"][flow.store.head]
    identity = operation["transition"]["context_ref"]
    (flow.store.folder / "provenance" / "artifacts" / f"{identity}.json.gz").unlink()
    engine = RecipeReplay(flow.store)
    executed = []
    monkeypatch.setattr(engine, "compute", lambda operation: executed.append(operation))
    with pytest.raises(ProvenanceError, match="Missing or corrupt"):
        engine.recall(binding(flow), rebuild=True)
    assert executed == []
    assert list(flow.store.data["replays"].values())[-1]["status"] == "missing_input"


def test_v4_state_migrates_to_v5_without_inventing_history():
    old = {
        "version": 4,
        "entries": [NeuronEntry("source/shared", tags=("old",)).to_state()],
    }
    entries, query, _columns = decode_data_state(old)
    migrated = encode_data_state(entries, {}, {}, query, [])
    assert migrated["version"] == 5 and "provenance" not in migrated
    assert migrated["entries"][0]["tags"] == ["old"]
    with pytest.raises(ValueError, match="Unsupported Data provenance"):
        decode_data_state({**migrated, "provenance": {"version": 999}})


def test_retain_append_remove_reconstruct_as_operations(workflow):
    flow, state, _ = workflow
    a, b = "subject-a/shared", "subject-b/shared"
    cohort(flow, state, [a])
    for kind, requested, output in (
        ("append", [b], [a, b]),
        ("retain", [b], [b]),
        ("append", [a], [b, a]),
        ("remove", [b], [a]),
    ):
        with flow.change(f"cohort.{kind}", {"file_ids": requested}):
            state["entries"] = [NeuronEntry(fid).to_state() for fid in output]
    assert state_members(
        RecipeReplay(flow.store).recall(binding(flow), rebuild=True)
    ) == (a,)


def test_capture_materializes_whole_input_order_seed_and_resolved_x_bins(
    workflow, monkeypatch
):
    from napari_neuron_navigator.provenance_replay import worker_specification
    from napari_neuron_navigator.workers import (
        FlatmapParquetCorrelationWorker,
        SomaClusterWorker,
    )

    flow, _state, source = workflow
    worker = SomaClusterWorker(
        str(source), None, None, algorithm="kmeans", random_seed=17, kmeans_n_init=4
    )
    spec = worker_specification(worker, flow.store)
    assert spec["input_scope"] == "whole_source"
    assert spec["input_order"] == ["subject-a/shared", "subject-b/shared"]
    assert spec["inputs"]["random_seed"] == 17 and spec["inputs"]["kmeans_n_init"] == 4
    monkeypatch.setattr(
        "napari_neuron_navigator.analysis.flatmap_correlation._resolve_flatmap_render_bounds",
        lambda *_args: ((0.0, 1.8085), (0.0, 0.9434), (0.0, 100.0)),
    )
    flat = FlatmapParquetCorrelationWorker(
        parquet_path=str(source),
        atlas=None,
        style="both_shaped",
        y_bins=256,
        depth_bin_um=25.0,
    )
    flat_spec = worker_specification(flat, flow.store)
    assert flat_spec["inputs"]["x_bins"] == 491
    monkeypatch.setattr(
        "napari_neuron_navigator.analysis.flatmap_correlation._resolve_flatmap_render_bounds",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("stored x_bins must not be derived again")
        ),
    )
    assert worker_specification(flat, flow.store)["inputs"]["x_bins"] == 491


def test_atlas_identity_is_independent_of_materialized_mesh_objects():
    import numpy as np

    from napari_neuron_navigator.neuron_provenance import atlas_description

    atlas = SimpleNamespace(
        atlas_name="fixture",
        version="1",
        resolution=(25, 25, 25),
        annotation=np.ones((2, 2, 2), dtype=np.uint16),
        structures={11: {"id": 11, "acronym": "MOs", "structure_id_path": [1, 11]}},
    )
    original = atlas_description(atlas)
    atlas.structures[11]["mesh"] = object()
    assert atlas_description(atlas) == original
    atlas.structures[11]["structure_id_path"] = [2, 11]
    assert atlas_description(atlas) != original


def test_artifact_write_failure_retains_completed_result_for_retry(
    workflow, monkeypatch
):
    flow, state, _ = workflow
    cohort(flow, state, ["subject-a/shared"])
    before = copy.deepcopy(state)
    original = flow.store._atomic

    def fail_artifact(path, data):
        if path.name.endswith(".json.gz") and any(
            item["status"] == "running"
            for item in flow.store.data["operations"].values()
        ):
            raise OSError("injected artifact write failure")
        original(path, data)

    monkeypatch.setattr(flow.store, "_atomic", fail_artifact)
    with (
        pytest.raises(ProvenanceError, match="artifact write failure"),
        flow.change("annotations.edit", {}),
    ):
        state["entries"][0]["notes"] = "completed result retained"
    assert state == before
    assert flow._recoverable
    monkeypatch.setattr(flow.store, "_atomic", original)
    flow.flush()
    assert state["entries"][0]["notes"] == "completed result retained"
    assert not flow._recoverable
    assert flow.store.data["operations"][flow.store.head]["status"] == "completed"
