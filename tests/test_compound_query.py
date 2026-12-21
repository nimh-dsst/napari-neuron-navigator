"""Independent membership fixtures for mixed queries and fixed-scope logic."""

import copy

import numpy as np
import pandas as pd
import pytest

from napari_neuron_navigator.analysis.compound_query import (
    CompoundQueryCancelled,
    CompoundQueryRequest,
    MaskQueryInput,
    execute_compound_query,
)
from napari_neuron_navigator.db import NeuronDatabase
from napari_neuron_navigator.neuron_query import (
    MaskMembershipCondition,
    NeuronQuery,
    NeuronQueryError,
    QueryCondition,
    QueryGroup,
    RegionNodeCondition,
)


@pytest.fixture
def source(tmp_path):
    # Repeated display neuron IDs and noncontiguous, unordered node IDs.
    rows = [
        ("a/shared", 10, -1, 1, 11, 0.0, 0.0, 0.0),
        ("a/shared", 90, 10, 2, 22, 1.0, 0.0, 0.0),
        ("b/shared", 80, 13, 0, 22, 0.0, 0.0, 0.0),
        ("b/shared", 13, -1, 1, 22, 2.0, 0.0, 0.0),
        ("c/shared", 7, -1, 1, 33, 2.0, 0.0, 0.0),
    ]
    frame = pd.DataFrame(
        rows,
        columns=["file_id", "node_id", "parent_id", "type", "region_id", "x", "y", "z"],
    )
    frame["neuron_id"] = "shared"
    frame["subject"] = frame.file_id.str[0]
    path = tmp_path / "source.parquet"
    frame.to_parquet(path)
    return path


def run(source, root, **kwargs):
    request = CompoundQueryRequest(NeuronQuery(root), "source")
    with NeuronDatabase(source) as db:
        return execute_compound_query(db, request, **kwargs)


def test_mixed_or_and_not_see_the_original_universe(source):
    root = QueryGroup(
        "all",
        (
            QueryGroup(
                "any",
                (
                    RegionNodeCondition((11,)),
                    QueryCondition("tags", "all", ("reviewed",)),
                ),
            ),
            QueryGroup("all", (RegionNodeCondition((33,)),), negated=True),
        ),
    )
    result = run(source, root, annotations={"b/shared": {"tags": ["reviewed"]}})
    assert result.file_ids == ("a/shared", "b/shared")
    assert tuple(result.rows.neuron_id) == ("shared", "shared")
    assert NeuronQuery.from_state(result.request["query"]).root == root


def test_separate_region_conditions_can_match_different_nodes(source):
    result = run(
        source,
        QueryGroup(
            "all", (RegionNodeCondition((11,), None), RegionNodeCondition((22,), None))
        ),
    )
    assert result.file_ids == ("a/shared",)


def test_mask_exclusion_happens_before_boolean_complement_and_union(source):
    volume = np.zeros((3, 1, 1), dtype=np.uint8)
    volume[0] = 1
    mask = MaskMembershipCondition(("mask",), ("4",), node_types=None)
    inputs = {
        "mask": MaskQueryInput(
            "mask", "4", volume, volume.shape, (1.0, 1.0, 1.0), ("a/shared",)
        )
    }
    assert run(source, QueryGroup("all", (mask,)), masks=inputs).file_ids == (
        "b/shared",
    )
    assert run(
        source, QueryGroup("all", (mask,), negated=True), masks=inputs
    ).file_ids == ("a/shared", "c/shared")
    assert run(
        source, QueryGroup("any", (mask, RegionNodeCondition((11,)))), masks=inputs
    ).file_ids == ("a/shared", "b/shared")


def test_mask_revision_and_hidden_invalid_branches_preflight(source):
    with pytest.raises(NeuronQueryError, match="Missing neuron set"):
        run(
            source,
            QueryGroup(
                "any",
                (RegionNodeCondition((11,)), QueryCondition("set", "in", ("missing",))),
            ),
        )
    with pytest.raises(NeuronQueryError, match="mask revision"):
        run(
            source,
            QueryGroup(
                "any",
                (
                    RegionNodeCondition((11,)),
                    MaskMembershipCondition(("missing",), ("1",)),
                ),
            ),
        )


def test_selected_set_scope_including_empty_and_scope_relative_not(source):
    query = NeuronQuery(QueryGroup("all", (RegionNodeCondition((11,)),), negated=True))
    for scope, expected in [(("a/shared", "b/shared"), ("b/shared",)), ((), ())]:
        request = CompoundQueryRequest(
            query,
            "source",
            scope_file_ids=scope,
            scope_set_id="parent",
            scope_revision="r1",
        )
        assert CompoundQueryRequest.from_state(request.to_state()) == request
        with NeuronDatabase(source) as db:
            assert execute_compound_query(db, request).file_ids == expected


def test_condition_deduplication_and_node_type_coverage(source):
    condition = RegionNodeCondition((22,), (2,))
    result = run(source, QueryGroup("all", (condition, condition)))
    assert result.file_ids == ("a/shared",)
    assert len(result.diagnostics) == 1
    (detail,) = result.diagnostics.values()
    assert detail["neurons_missing_requested_types"] == 2
    assert detail["evaluations"] == 1
    assert detail["node_type_labels"] == ["axon-typed"]


def test_unfinished_nested_groups_block_but_cleared_root_means_all(source):
    assert run(source, QueryGroup()).file_ids == ("a/shared", "b/shared", "c/shared")
    with pytest.raises(NeuronQueryError, match="empty nested"):
        run(source, QueryGroup("all", (QueryGroup(),)))
    assert (
        run(source, QueryGroup("all", (QueryCondition("tags", "all", ()),))).file_ids
        == ()
    )


def test_cancellation_has_no_partial_result(source):
    with pytest.raises(CompoundQueryCancelled):
        run(source, QueryGroup(), cancel_check=lambda: True)


@pytest.fixture
def population_workflow(source, tmp_path):
    from napari_neuron_navigator.neuron_provenance import file_identity
    from napari_neuron_navigator.provenance_store import ProvenanceStore
    from napari_neuron_navigator.provenance_workflow import ProjectWorkflow

    state = {
        "version": 5,
        "entries": [],
        "data_query": NeuronQuery().to_state(),
        "neuron_sets": {"version": 3, "sets": []},
        "cluster_assignments": {},
    }

    def restore(value):
        state.clear()
        state.update(copy.deepcopy(value))

    workflow = ProjectWorkflow(lambda: copy.deepcopy(state), restore)
    workflow.attach(ProvenanceStore.create(tmp_path / "project"))
    workflow.activate_source(file_identity(source), state)
    yield workflow, state
    workflow.store.close()


def publish(workflow, source, query=None):
    request = workflow.capture_query_request(
        query or NeuronQuery(),
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    operation = workflow.begin_query_set(request)
    with NeuronDatabase(source) as db:
        result = execute_compound_query(db, request)
    item = workflow.publish_query_set(request, result, operation_id=operation)
    return item, request, result


def test_atomic_publication_idempotency_and_repeated_runs(population_workflow, source):
    workflow, state = population_workflow
    item, request, result = publish(workflow, source)
    assert state["entries"] == []  # Publication precedes display.
    assert workflow.publish_query_set(request, result).set_id == item.set_id
    second, _, _ = publish(workflow, source)
    assert second.set_id != item.set_id
    assert len(workflow.saved_sets().sets()) == 2
    workflow.select_saved_set(item)
    assert {r["file_id"] for r in state["entries"]} == set(item.members)


@pytest.mark.parametrize("use_color", [True, False])
def test_query_colors_match_publication_selection_and_replay(
    population_workflow, source, use_color
):
    from napari_neuron_navigator.neuron_palette import neuron_palette
    from napari_neuron_navigator.neuron_table_ops import GRAY_RGBA
    from napari_neuron_navigator.provenance_replay import RecipeReplay

    workflow, state = population_workflow
    workflow.query_color_preference = lambda: use_color
    result, _, _ = publish(workflow, source)
    expected = neuron_palette(3) if use_color else [GRAY_RGBA] * 3
    workflow.query_color_preference = lambda: not use_color
    workflow.select_saved_set(result)
    assert [row["color"] for row in state["entries"]] == expected
    rebuilt = RecipeReplay(workflow.store).recall(result.recipe, rebuild=True)
    assert [row["color"] for row in rebuilt["entries"]] == expected


@pytest.mark.parametrize("name", ["", "   ", "\t\n", None])
def test_all_population_entry_points_require_names_before_work(
    population_workflow, source, name
):
    workflow, state = population_workflow
    parent, _, _ = publish(workflow, source)
    before = copy.deepcopy(state)
    operations = len(workflow.store.data["operations"])
    catalog = workflow.saved_sets().to_state()
    for action in (
        lambda: workflow.capture_query_request(NeuronQuery(), name=name),
        lambda: workflow.edit_set_members(parent, ["a/shared"], name=name),
        lambda: workflow.combine_saved_sets([parent, parent], name=name),
        lambda: workflow.capture_worker(type("SearchWorker", (), {})(), name=name),
    ):
        with pytest.raises(ValueError, match="Enter a set name"):
            action()
        assert len(workflow.store.data["operations"]) == operations
        assert workflow.saved_sets().to_state() == catalog
        assert state == before


def test_set_names_are_trimmed_reserved_and_never_silently_replaced(
    population_workflow, source
):
    workflow, _ = population_workflow
    request = workflow.capture_query_request(
        NeuronQuery(), name="  Chosen population  "
    )
    assert request.output_name == "Chosen population"
    operation = workflow.begin_query_set(request)
    with pytest.raises(ValueError, match="already being generated"):
        workflow.capture_query_request(NeuronQuery(), name="chosen POPULATION")
    workflow.store.fail(operation, "Cancelled", status="cancelled")
    request = workflow.capture_query_request(NeuronQuery(), name="Chosen population")
    operation = workflow.begin_query_set(request)
    with NeuronDatabase(source) as db:
        result = execute_compound_query(db, request)
    item = workflow.publish_query_set(request, result, operation_id=operation)
    assert item.name == "Chosen population"
    assert workflow.publish_query_set(request, result).set_id == item.set_id
    with pytest.raises(ValueError, match="already exists"):
        workflow.capture_query_request(NeuronQuery(), name="CHOSEN POPULATION")
    child = workflow.edit_set_members(
        parent=item, file_ids=(), name="  Explicit child  "
    )
    assert child.name == "Explicit child"


def test_recall_preserves_annotations_and_manual_children_replay(
    population_workflow, source
):
    from napari_neuron_navigator.neuron_provenance import state_members
    from napari_neuron_navigator.provenance_replay import RecipeReplay

    workflow, state = population_workflow
    parent, _, _ = publish(workflow, source)
    workflow.select_saved_set(parent)
    with workflow.change("annotations.edit", {}):
        state["entries"][0]["tags"] = ["current"]
        state["entries"][0]["notes"] = "Keep this note"
    child = workflow.edit_set_members(
        parent,
        ["a/shared"],
        operation="remove",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    assert child.members == ("b/shared", "c/shared")
    assert parent.members == ("a/shared", "b/shared", "c/shared")
    workflow.select_saved_set(child)
    workflow.select_saved_set(parent)
    (first,) = [r for r in state["entries"] if r["file_id"] == "a/shared"]
    assert first["tags"] == ["current"]
    assert first["notes"] == "Keep this note"
    # Final Data state caches are disposable; recipes remain sufficient.
    for operation in workflow.store.data["operations"].values():
        path = (
            workflow.store.folder
            / "provenance"
            / "artifacts"
            / (operation["state_ref"] + ".json.gz")
        )
        path.unlink(missing_ok=True)
    rebuilt = RecipeReplay(workflow.store).recall(child.recipe, rebuild=True)
    assert state_members(rebuilt) == child.members


def test_union_intersection_and_manual_addition(population_workflow, source):
    workflow, _ = population_workflow
    parent, _, _ = publish(workflow, source)
    left = workflow.edit_set_members(
        parent,
        ["a/shared"],
        operation="retain",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    right = workflow.edit_set_members(
        parent,
        ["b/shared"],
        operation="retain",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    assert workflow.combine_saved_sets(
        [left, right], name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}"
    ).members == (
        "a/shared",
        "b/shared",
    )
    assert (
        workflow.combine_saved_sets(
            [left, right],
            operation="intersection",
            name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
        ).members
        == ()
    )
    added = workflow.edit_set_members(
        left,
        ["b/shared", "b/shared"],
        operation="add",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    assert added.members == ("a/shared", "b/shared")
    with pytest.raises(ValueError, match="Unknown file_id"):
        workflow.edit_set_members(
            left,
            ["shared"],
            operation="add",
            name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
        )


@pytest.mark.parametrize(
    "left_ids,right_ids,expected,reverse_expected",
    [
        (("a/shared", "b/shared"), ("a/shared", "c/shared"), ("b/shared",), ("c/shared",)),
        (("a/shared",), ("b/shared",), ("a/shared",), ("b/shared",)),
        (("a/shared", "b/shared"), ("a/shared", "b/shared"), (), ()),
        (("a/shared",), ("a/shared", "b/shared"), (), ("b/shared",)),
        ((), ("a/shared",), (), ("a/shared",)),
        ((), (), (), ()),
    ],
    ids=["overlapping", "disjoint", "identical", "subset", "empty-input", "both-empty"],
)
def test_set_difference_uses_file_ids_and_preserves_inputs(
    population_workflow, source, left_ids, right_ids, expected, reverse_expected
):
    from napari_neuron_navigator.neuron_query import QueryContext, QueryEvaluator
    from napari_neuron_navigator.neuron_state import NeuronEntry

    workflow, state = population_workflow
    parent, _, _ = publish(workflow, source)
    left = workflow.edit_set_members(
        parent,
        left_ids,
        operation="retain",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    right = workflow.edit_set_members(
        parent,
        right_ids,
        operation="retain",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    before = copy.deepcopy(state)
    for inputs, wanted in [([left, right], expected), ([right, left], reverse_expected)]:
        result = workflow.combine_saved_sets(
            inputs,
            operation="difference",
            name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
        )
        assert result.members == wanted
        assert result.set_id not in {parent.set_id, left.set_id, right.set_id}
        operation = workflow.store.data["operations"][result.recipe["operation_id"]]
        assert operation["parameters"]["inputs"] == [item.recipe for item in inputs]
        assert set(operation["parents"]) >= {
            item.recipe["operation_id"] for item in inputs
        }
        context = QueryContext(
            {fid: NeuronEntry(fid) for fid in parent.members},
            sets=workflow.saved_sets(),
        )
        assert tuple(sorted(QueryEvaluator(context).evaluate(result.query))) == wanted
    assert workflow.saved_sets().get(left.set_id).members == tuple(sorted(left_ids))
    assert workflow.saved_sets().get(right.set_id).members == tuple(sorted(right_ids))
    assert state == before  # Publishing does not change the displayed set or annotations.


def test_set_difference_survives_restart_and_rebuild_without_cached_states(
    population_workflow, source
):
    from napari_neuron_navigator.neuron_provenance import state_members
    from napari_neuron_navigator.provenance_replay import RecipeReplay
    from napari_neuron_navigator.provenance_store import ProvenanceStore

    workflow, state = population_workflow
    parent, _, _ = publish(workflow, source)
    workflow.select_saved_set(parent)
    with workflow.change("annotations.edit", {}):
        state["entries"][1]["tags"] = ["keep this tag"]
        state["entries"][1]["notes"] = "keep this note"
    left = workflow.edit_set_members(
        parent,
        ["a/shared", "b/shared"],
        operation="retain",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    right = workflow.edit_set_members(
        parent,
        ["a/shared", "c/shared"],
        operation="retain",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    result = workflow.combine_saved_sets(
        [left, right],
        operation="difference",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    empty = workflow.combine_saved_sets(
        [left, left],
        operation="difference",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    workflow.select_saved_set(result)
    assert state["entries"][0]["file_id"] == "b/shared"
    assert state["entries"][0]["tags"] == ["keep this tag"]
    assert state["entries"][0]["notes"] == "keep this note"
    folder = workflow.store.folder
    workflow.store.close()
    workflow.attach(ProvenanceStore.open(folder))
    assert workflow.saved_sets().get(result.set_id) == result
    for operation in workflow.store.data["operations"].values():
        path = folder / "provenance" / "artifacts" / (operation["state_ref"] + ".json.gz")
        path.unlink(missing_ok=True)
    for item in (result, empty):
        replay = RecipeReplay(workflow.store)
        assert state_members(replay.recall(item.recipe, rebuild=True)) == item.members


@pytest.mark.parametrize("case", ["zero", "one", "three", "missing", "legacy", "foreign"])
def test_set_difference_rejects_invalid_inputs_without_publishing(
    population_workflow, source, case
):
    from dataclasses import replace

    from napari_neuron_navigator.neuron_sets import NeuronSet

    workflow, state = population_workflow
    parent, _, _ = publish(workflow, source)
    items, message = {
        "zero": ([], "exactly two"),
        "one": ([parent], "exactly two"),
        "three": ([parent] * 3, "exactly two"),
        "missing": ([parent, None], "unavailable"),
        "legacy": ([parent, NeuronSet("legacy", NeuronQuery())], "recorded membership"),
        "foreign": (
            [parent, replace(parent, recipe={**parent.recipe, "source_id": "other"})],
            "same source revision",
        ),
    }[case]
    before, catalog = copy.deepcopy(state), workflow.saved_sets().to_state()
    operation_count = len(workflow.store.data["operations"])
    with pytest.raises(ValueError, match=message):
        workflow.combine_saved_sets(
            items,
            operation="difference",
            name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
        )
    assert state == before
    assert workflow.saved_sets().to_state() == catalog
    assert len(workflow.store.data["operations"]) == operation_count


def test_deleted_set_history_survives_restart_but_is_hidden_from_current_lineage(
    population_workflow, source
):
    from napari_neuron_navigator.neuron_provenance import state_members
    from napari_neuron_navigator.provenance_replay import RecipeReplay
    from napari_neuron_navigator.provenance_store import ProvenanceStore
    from napari_neuron_navigator.set_lineage import build_set_lineage, set_node_id

    workflow, state = population_workflow
    parent, _, _ = publish(workflow, source)
    child = workflow.edit_set_members(
        parent,
        ["a/shared"],
        operation="retain",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    workflow.select_saved_set(parent)
    with workflow.change("set.delete", {"set_id": child.set_id}):
        state["neuron_sets"]["sets"] = [
            s for s in state["neuron_sets"]["sets"] if s["set_id"] != child.set_id
        ]
    folder = workflow.store.folder
    workflow.store.close()
    workflow.attach(ProvenanceStore.open(folder))
    assert workflow.saved_sets().get(child.set_id) is None
    history = build_set_lineage(workflow.store.data)
    identity = set_node_id(child.set_id, child.recipe["revision"])
    assert next(n for n in history.nodes if n.id == identity).details["deleted"]
    assert identity not in {n.id for n in history.without_deleted_sets().nodes}
    rebuilt = RecipeReplay(workflow.store).recall(child.recipe, rebuild=True)
    assert state_members(rebuilt) == child.members
    assert workflow.saved_sets().get(child.set_id) is None


def test_publication_failure_preserves_selection_and_catalog(
    population_workflow, source, monkeypatch
):
    workflow, state = population_workflow
    parent, _, _ = publish(workflow, source)
    workflow.select_saved_set(parent)
    before, catalog = copy.deepcopy(state), workflow.saved_sets().to_state()

    def fail(_):
        raise OSError("disk full")

    monkeypatch.setattr(workflow.store, "_write_manifest", fail)
    with pytest.raises(ValueError, match="disk full"):
        workflow.edit_set_members(
            parent,
            ["a/shared"],
            operation="remove",
            name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
        )
    assert state == before
    assert workflow.saved_sets().to_state() == catalog


def test_search_populates_references_hits_and_retains_every_runs_tags(
    population_workflow,
):
    from types import SimpleNamespace

    from napari_neuron_navigator.annotation_store import AnnotationStore

    workflow, state = population_workflow
    for rank in [2, 7]:
        operation = workflow.store.begin(
            "search.run",
            {"population": {"set_id": f"search-{rank}", "name": f"Search rank {rank}"}},
            parents=[workflow.store.head],
        )
        result = SimpleNamespace(
            reference_file_ids=("a/shared",),
            reference_rows=pd.DataFrame(
                {"file_id": ["a/shared"], "neuron_id": ["shared"]}
            ),
            hits=pd.DataFrame({"file_id": ["b/shared"], "rank": [rank]}),
            metadata={},
        )
        item = workflow.publish_search_set(operation, result)
        assert item.members == ("a/shared", "b/shared")
    annotations = AnnotationStore(workflow.store).entries(workflow.annotation_ref)
    assert len(annotations["a/shared"]["tags"]) == 2
    assert {tag.rsplit(": ", 1)[-1] for tag in annotations["b/shared"]["tags"]} == {
        "rank 2",
        "rank 7",
    }
    assert state["entries"] == []


def test_historical_regeneration_replaces_source_wide_annotations_and_survives_restart(
    population_workflow, source
):
    from napari_neuron_navigator.annotation_store import AnnotationStore
    from napari_neuron_navigator.provenance_replay import RecipeReplay
    from napari_neuron_navigator.provenance_store import ProvenanceStore

    workflow, state = population_workflow
    parent, _, _ = publish(workflow, source)
    workflow.select_saved_set(parent)
    with workflow.change("annotations.edit", {}):
        state["entries"][0]["tags"] = ["later"]
        state["entries"][1]["notes"] = "Later note outside the child set"
    child = workflow.edit_set_members(
        parent,
        ["a/shared"],
        operation="retain",
        name=f"Fixture set {len(workflow.saved_sets().sets()) + 1}",
    )
    workflow.select_saved_set(child)
    assert "b/shared" not in {r["file_id"] for r in state["entries"]}
    rebuilt = RecipeReplay(workflow.store).recall(parent.recipe, rebuild=True)
    workflow.restore_verified(rebuilt, parent.recipe, kind="project.regenerate")
    assert AnnotationStore(workflow.store).entries(workflow.annotation_ref) == {}
    folder = workflow.store.folder
    workflow.store.close()
    workflow.attach(ProvenanceStore.open(folder))
    assert AnnotationStore(workflow.store).entries(workflow.annotation_ref) == {}
    assert len(workflow.saved_sets().sets()) == 2


def test_source_reactivation_keeps_neuron_annotations_and_assignment_registry(
    population_workflow, source
):
    from napari_neuron_navigator.neuron_provenance import file_identity

    flow, state = population_workflow
    parent, _, _ = publish(flow, source)
    flow.select_saved_set(parent)
    with flow.change("annotations.edit", {}):
        state["entries"][0].update(tags=["current"], notes="source annotation")
        state["cluster_assignments"] = {
            "version": 1,
            "active_assignment_id": "run",
            "sets": [
                {
                    "assignment_id": "run",
                    "name": "Current",
                    "assignments": {"a/shared": 7},
                }
            ],
        }
    original = copy.deepcopy(state["cluster_assignments"])
    incoming = {**copy.deepcopy(state), "entries": [], "cluster_assignments": {}}
    flow.activate_source(file_identity(source), incoming)
    assert state["cluster_assignments"] == original
    flow.select_saved_set(parent)
    assert state["entries"][0]["tags"] == ["current"]
    assert state["entries"][0]["notes"] == "source annotation"


def test_search_atomic_failure_preserves_tags_sets_and_duplicate_delivery(
    population_workflow, monkeypatch
):
    from types import SimpleNamespace

    from napari_neuron_navigator.annotation_store import AnnotationStore

    flow, state = population_workflow

    def result():
        return SimpleNamespace(
            reference_file_ids=("a/shared",),
            reference_rows=pd.DataFrame({"file_id": ["a/shared"]}),
            hits=pd.DataFrame({"file_id": ["b/shared"], "rank": [1]}),
            metadata={},
        )

    operation = flow.store.begin(
        "search.run",
        {"population": {"set_id": "search-one", "name": "First search"}},
        parents=[flow.store.head],
    )
    saved = flow.publish_search_set(operation, result())
    assert flow.publish_search_set(operation, result()).set_id == saved.set_id
    assert len(flow.saved_sets().sets()) == 1
    annotations = AnnotationStore(flow.store).entries(flow.annotation_ref)
    next_operation = flow.store.begin(
        "search.run",
        {"population": {"set_id": "search-two", "name": "Second search"}},
        parents=[flow.store.head],
    )

    def fail(_):
        raise OSError("disk full")

    monkeypatch.setattr(flow.store, "_write_manifest", fail)
    with pytest.raises(ValueError, match="disk full"):
        flow.publish_search_set(next_operation, result())
    assert AnnotationStore(flow.store).entries(flow.annotation_ref) == annotations
    assert len(flow.saved_sets().sets()) == 1
    assert state["entries"] == []


def test_profile_mask_and_metadata_combine_with_independent_expected_members(tmp_path):
    from napari_neuron_navigator.analysis.region_profile import build_region_profile
    from napari_neuron_navigator.analysis.region_query import (
        NeuriteIntersects,
        RegionQueryEngine,
        RegionSelection,
        serialize_query,
    )
    from napari_neuron_navigator.neuron_query import RegionalProfileCondition
    from tests.test_region_query_stage2 import _query_atlas, _query_source

    path = tmp_path / "source.parquet"
    _query_source().to_parquet(path)
    atlas = _query_atlas()
    sidecar = tmp_path / "profile.parquet"
    build_region_profile(path, atlas, output_path=sidecar)
    profile = RegionalProfileCondition(
        serialize_query(
            NeuriteIntersects(
                RegionSelection.from_ids(
                    [30], structures=atlas.structures, include_descendants=True
                )
            )
        )
    )
    volume = np.zeros(atlas.annotation.shape, dtype=bool)
    volume[0, :, :2] = True
    mask = MaskMembershipCondition(("lower-motor",), ("1",), (1,), False)
    query = NeuronQuery(
        QueryGroup(
            "all",
            (
                profile,
                QueryGroup(
                    "any", (mask, QueryCondition("tags", "all", ("controlled",)))
                ),
            ),
        )
    )
    request = CompoundQueryRequest(query, "source")
    with NeuronDatabase(path) as db:
        engine = RegionQueryEngine(
            db.conn,
            sidecar_path=sidecar,
            source_path=path,
            atlas=atlas,
            catalog=db.get_neuron_catalog(),
        )
        result = execute_compound_query(
            db,
            request,
            profile_engine=engine,
            masks={
                "lower-motor": MaskQueryInput(
                    "lower-motor", "1", volume, volume.shape, atlas.resolution_um
                )
            },
            annotations={"contra-upper.swc": {"tags": ["controlled"]}},
        )
    assert result.file_ids == (
        "contra-lower.swc",
        "contra-upper.swc",
        "ipsi-cp.swc",
        "pons-lower.swc",
    )


def test_source_annotations_are_queryable_without_loading_neurons_into_data(
    population_workflow, source
):
    from napari_neuron_navigator.annotation_store import AnnotationStore
    from napari_neuron_navigator.neuron_provenance import file_identity

    flow, state = population_workflow
    identity = file_identity(source)
    # A new source has no annotation head: enhanced source metadata is bootstrap input.
    flow.activate_source(
        identity,
        copy.deepcopy(state),
        source_annotations=[
            {"file_id": "c/shared", "tags": ["imported"], "notes": "Outside Data"}
        ],
    )
    query = NeuronQuery(
        QueryGroup("all", (QueryCondition("tags", "all", ("imported",)),))
    )
    request = flow.capture_query_request(
        query, name=f"Fixture set {len(flow.saved_sets().sets()) + 1}"
    )
    with NeuronDatabase(source) as db:
        result = execute_compound_query(
            db,
            request,
            annotations=AnnotationStore(flow.store).entries(request.annotation_ref),
        )
    assert result.file_ids == ("c/shared",)
    assert state["entries"] == []
