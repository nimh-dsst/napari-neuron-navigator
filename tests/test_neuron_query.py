"""Data queries preserve full identity, named sources, and live-set meaning."""

import json

import pytest

from napari_neuron_navigator.cluster_assignments import ClusterAssignmentStore
from napari_neuron_navigator.neuron_query import (
    NeuronQuery,
    NeuronQueryController,
    NeuronQueryError,
    QueryCondition,
    QueryContext,
    QueryEvaluator,
    QueryGroup,
    RegionNodeCondition,
    condition_identity,
)
from napari_neuron_navigator.neuron_sets import NeuronSetStore
from napari_neuron_navigator.neuron_state import NeuronEntry


@pytest.fixture
def context():
    entries = {
        "a/shared": NeuronEntry(
            "a/shared", tags=("reviewed", "cortical"), notes="Good trace"
        ),
        "b/shared": NeuronEntry("b/shared", tags=("cortical",)),
        "c/other": NeuronEntry("c/other", tags=("artifact", "reviewed")),
        "d/other": NeuronEntry("d/other"),
    }
    assignments = ClusterAssignmentStore()
    assignments.add(
        name="Soma",
        assignments={"a/shared": 0, "b/shared": 1},
        input_file_ids=entries,
        assignment_id="soma",
    )
    assignments.add(
        name="Voxel",
        assignments={"b/shared": 0, "c/other": 1},
        input_file_ids=entries,
        assignment_id="voxel",
    )
    return QueryContext(entries, assignments, NeuronSetStore())


def query(*children, text="", mode="all", search_field="file_id", search_regex=False):
    return NeuronQuery(QueryGroup(mode, children), text, search_field, search_regex)


def test_region_query_description_uses_direct_acronyms_and_compact_descendants():
    from dataclasses import replace

    condition = RegionNodeCondition(
        (656, 767, 962, 993, 1021, 1085),
        (1,),
        selected_region_ids=(993,),
        region_acronyms=("MOs", "MOs1", "MOs2/3", "MOs5", "MOs6a", "MOs6b"),
        selected_region_acronyms=("MOs",),
    )
    restored = NeuronQuery.from_state(
        json.loads(json.dumps(query(condition).to_state()))
    )
    assert restored.description() == "(Atlas regions MOs + descendants (soma))"
    assert restored.root.children[0].region_ids == condition.region_ids
    assert (
        "descendants"
        not in query(replace(condition, include_descendants=False)).description()
    )
    # Display metadata cannot change repeated-condition resolution or membership.
    assert condition_identity(condition) == condition_identity(
        replace(condition, selected_region_acronyms=("Renamed",))
    )


def test_region_description_resolves_existing_numeric_selection_from_atlas(context):
    condition = RegionNodeCondition(
        (10, 11, 12), selected_region_ids=(10,), region_acronyms=("MO", "MOp5", "MOs5")
    )
    context.region_structures = {
        10: {"acronym": "MO"},
        11: {"acronym": "MOp5"},
        12: {"acronym": "MOs5"},
    }
    assert (
        query(condition).description(context)
        == "(Atlas regions MO + descendants (soma))"
    )


def test_named_sources_and_nested_groups_keep_duplicate_names_separate(context):
    q = query(
        QueryCondition("tags", "any", ("reviewed",)),
        QueryGroup(
            "any",
            (
                QueryCondition("cluster", "in", ("0",), "soma"),
                QueryCondition("cluster", "in", ("1",), "voxel"),
            ),
        ),
    )
    assert QueryEvaluator(context).evaluate(q) == {"a/shared", "c/other"}
    restored = NeuronQuery.from_state(json.loads(json.dumps(q.to_state())))
    context.assignments.rename("soma", "Renamed Soma")
    context.assignments.set_active("voxel")
    assert QueryEvaluator(context).evaluate(restored) == {"a/shared", "c/other"}


@pytest.mark.parametrize(
    "field,operator,values,expected",
    [
        ("tags", "all", ("reviewed", "cortical"), {"a/shared"}),
        ("tags", "exact", ("cortical",), {"b/shared"}),
        ("tags", "none", ("reviewed",), {"b/shared", "d/other"}),
        ("tags", "empty", (), {"d/other"}),
        ("tags", "all", (), set()),
        ("tag_count", "ge", ("2",), {"a/shared", "c/other"}),
        ("cluster", "in", (), set()),
        ("cluster", "in", ("unclustered",), {"c/other", "d/other"}),
        ("cluster", "assigned", (), {"a/shared", "b/shared"}),
        ("files", "in", ("b/shared",), {"b/shared"}),
    ],
)
def test_predicates(context, field, operator, values, expected):
    condition = QueryCondition(
        field, operator, values, "soma" if field == "cluster" else ""
    )
    assert QueryEvaluator(context).evaluate(query(condition)) == expected


def test_search_is_restricted_to_the_chosen_field(context):
    context.metadata = {
        "a/shared": {"neuron_id": "Display 1", "subject": "Mouse Alpha"},
        "b/shared": {"neuron_id": "Display 1", "subject": "Mouse Beta"},
    }
    evaluator = QueryEvaluator(context)
    assert evaluator.evaluate(query(text="GOOD trace", search_field="notes")) == {
        "a/shared"
    }
    assert evaluator.evaluate(query(text="Display 1", search_field="neuron_id")) == {
        "a/shared",
        "b/shared",
    }
    assert evaluator.evaluate(query(text="shared")) == {"a/shared", "b/shared"}
    assert evaluator.evaluate(query(text="cortical", search_field="notes")) == set()
    assert evaluator.evaluate(query(text="reviewed cortical", search_field="tags")) == {
        "a/shared"
    }


@pytest.mark.parametrize("regex", [False, True])
@pytest.mark.parametrize("text", ["1", "Voxel", "Cluster", "Unclustered"])
def test_cluster_names_and_numbers_are_never_added_to_search(context, text, regex):
    context.assignments.rename("soma", "Soma 10")
    context.metadata["a/shared"] = {"clustering_name": "Voxel Cluster 1"}
    assert (
        QueryEvaluator(context).evaluate(
            query(text=text, search_field="annotations", search_regex=regex)
        )
        == set()
    )


@pytest.mark.parametrize(
    "field,text,expected",
    [
        ("file_id", r"^[ab]/shared$", {"a/shared", "b/shared"}),
        ("notes", r"^good\s+trace$", {"a/shared"}),
        ("tags", r"^(cortical|artifact)$", {"a/shared", "b/shared", "c/other"}),
        ("tags", r"^reviewed cortical$", set()),
        ("tags", r"^$", {"d/other"}),
    ],
)
def test_regex_matches_the_selected_field_or_each_individual_tag(
    context, field, text, expected
):
    assert (
        QueryEvaluator(context).evaluate(
            query(text=text, search_field=field, search_regex=True)
        )
        == expected
    )


def test_regex_is_opt_in_and_intersects_cluster_rules(context):
    rule = QueryCondition("cluster", "in", ("0",), "voxel")
    evaluator = QueryEvaluator(context)
    assert evaluator.evaluate(query(text=r"shared$")) == set()
    assert evaluator.evaluate(query(rule, text=r"shared$", search_regex=True)) == {
        "b/shared"
    }


def test_invalid_regex_remains_repairable_after_state_roundtrip(context):
    invalid = query(text="[", search_field="tags", search_regex=True)
    restored = NeuronQuery.from_state(json.loads(json.dumps(invalid.to_state())))
    controller = NeuronQueryController(restored)
    assert controller.evaluate(context) == set()
    assert "Invalid regular expression" in controller.error
    assert controller.query == invalid
    controller.query = query(text="reviewed", search_field="tags", search_regex=True)
    assert controller.evaluate(context) == {"a/shared", "c/other"}
    assert controller.error == ""


def test_saved_search_options_survive_integration_rules_and_live_sets(context):
    original = query(text="^reviewed$", search_field="tags", search_regex=True)
    restricted = original.with_condition(
        "test", QueryCondition("cluster", "in", ("0",), "soma", key="test")
    )
    assert restricted.search_field == "tags"
    assert restricted.search_regex
    assert restricted.with_condition("test").text == original.text
    saved = context.sets.save("Reviewed", restricted, context=context)
    state = json.loads(json.dumps(context.sets.to_state()))
    context.sets.load_state(state)
    assert context.sets.get(saved.set_id).query == restricted
    assert QueryEvaluator(context).set_members(saved.set_id) == {"a/shared"}
    context.entries["a/shared"].tags = ()
    assert QueryEvaluator(context).set_members(saved.set_id) == set()


def test_legacy_broad_search_preserves_only_identifier_and_annotation_fields(context):
    state = {"version": 1, "root": QueryGroup().to_state(), "text": "GOOD trace"}
    restored = NeuronQuery.from_state(state)
    assert restored.search_field == "annotations"
    assert not restored.search_regex
    assert QueryEvaluator(context).evaluate(restored) == {"a/shared"}
    assert restored.to_state()["version"] == 3


def test_unsupported_search_fields_are_retained_as_invalid(context):
    original = query(text="1", search_field="cluster")
    restored = NeuronQuery.from_state(original.to_state())
    controller = NeuronQueryController(restored)
    assert controller.evaluate(context) == set()
    assert "Unsupported search field" in controller.error
    assert restored == original


def test_removed_group_search_requires_an_explicit_replacement(context):
    saved = query(text="reference", search_field="group")
    controller = NeuronQueryController(NeuronQuery.from_state(saved.to_state()))
    assert controller.evaluate(context) == set()
    assert "Unsupported search field: group" in controller.error
    assert controller.query == saved


@pytest.mark.parametrize("regex", [False, True])
def test_subject_is_excluded_from_combined_identifier_and_annotation_search(
    context, regex
):
    context.metadata["a/shared"] = {"subject": "Subject-only marker"}
    assert (
        QueryEvaluator(context).evaluate(
            query(
                text="Subject-only marker",
                search_field="annotations",
                search_regex=regex,
            )
        )
        == set()
    )


def test_saved_subject_search_requires_an_explicit_replacement(context):
    saved = query(text="Mouse Alpha", search_field="subject")
    controller = NeuronQueryController(NeuronQuery.from_state(saved.to_state()))
    assert controller.evaluate(context) == set()
    assert "Unsupported search field: subject" in controller.error
    assert controller.query == saved


def test_live_sets_capture_whole_query_and_reject_indirect_cycles(context):
    first = context.sets.save(
        "Reviewed", query(QueryCondition("tags", "any", ("reviewed",))), context=context
    )
    second = context.sets.save(
        "Soma reviewed",
        query(
            QueryCondition("set", "in", (first.set_id,)),
            QueryCondition("cluster", "in", ("0",), "soma"),
        ),
        context=context,
    )
    assert QueryEvaluator(context).set_members(second.set_id) == {"a/shared"}
    with pytest.raises(NeuronQueryError, match="cycle"):
        context.sets.save(
            first.name,
            query(QueryCondition("set", "in", (second.set_id,))),
            set_id=first.set_id,
            context=context,
        )
    assert context.sets.get(first.set_id) == first
    context.entries["a/shared"].tags = ()
    assert QueryEvaluator(context).set_members(second.set_id) == set()
    context.sets.remove(first.set_id)
    with pytest.raises(NeuronQueryError, match="Missing neuron set"):
        QueryEvaluator(context).set_members(second.set_id)


def test_invalid_or_branch_never_becomes_an_unrestricted_filter(context):
    q = query(
        QueryCondition("tags", "none", ()),
        QueryCondition("cluster", "in", ("1",), "missing"),
        mode="any",
    )
    controller = NeuronQueryController(q)
    assert controller.evaluate(context) == set()
    assert "Missing clustering" in controller.error
    assert controller.query == q


def test_removed_label_predicate_is_preserved_as_invalid(context):
    q = query(QueryCondition("label", "is", ("old",)))
    restored = NeuronQuery.from_state(q.to_state())
    with pytest.raises(NeuronQueryError, match="Unsupported query condition"):
        QueryEvaluator(context).evaluate(restored)
    assert restored.to_state() == q.to_state()


def test_canonical_id_collisions_are_rejected():
    with pytest.raises(NeuronQueryError, match="Ambiguous"):
        QueryEvaluator(QueryContext({1: NeuronEntry(1), "1": NeuronEntry("1")}))


@pytest.mark.parametrize("value", [None, 1, "reviewed", {"reviewed": True}])
def test_malformed_saved_condition_values_are_rejected(value):
    state = query(QueryCondition("tags", "all", ("reviewed",))).to_state()
    state["root"]["children"][0]["values"] = value
    with pytest.raises(NeuronQueryError, match="values must be a list"):
        NeuronQuery.from_state(state)


@pytest.mark.parametrize("value", [None, 1, "rules", {"kind": "condition"}])
def test_malformed_saved_group_children_are_rejected(value):
    state = query().to_state()
    state["root"]["children"] = value
    with pytest.raises(NeuronQueryError, match="children must be a list"):
        NeuronQuery.from_state(state)


@pytest.mark.parametrize("value", [False, 0, [], {}])
def test_malformed_saved_query_cannot_become_all_neurons(value):
    with pytest.raises(NeuronQueryError, match="Unsupported"):
        NeuronQuery.from_state(value)
