"""Truthful graph structure and safe, standalone offline HTML."""

import re

import pytest

from napari_neuron_navigator.neuron_query import NeuronQuery, QueryCondition, QueryGroup
from napari_neuron_navigator.set_lineage import build_set_lineage, set_node_id
from napari_neuron_navigator.set_lineage_html import render_set_lineage


def branching_project():
    project = {
        "sources": {
            "source": {"path": "/unavailable/source.parquet", "neuron_count": 20}
        },
        "operations": {},
        "saved_sets": {"sets": []},
    }

    def add(identity, parent=None):
        recipe = {"operation_id": identity, "source_id": "source", "revision": identity}
        item = {
            "name": "Set A" if parent is None else "Repeated child name",
            "set_id": identity,
            "members": ["a", "b"] if parent is None else ["a"],
            "recipe": recipe,
            "query": NeuronQuery().to_state(),
        }
        params = (
            {"request": {"query": NeuronQuery().to_state()}}
            if parent is None
            else {
                "operation": "remove",
                "file_ids": ["b"],
                "parent": {"operation_id": parent},
            }
        )
        project["operations"][identity] = {
            "id": identity,
            "kind": "query.run" if parent is None else "set.membership",
            "source_id": "source",
            "status": "completed",
            "parameters": params,
            "published_set": item,
        }
        project["saved_sets"]["sets"].append(item)

    add("A")
    for i in range(5):
        add(f"child-{i}", "A")
    return project


def test_five_sibling_operations_and_outputs_have_exact_edges():
    graph = build_set_lineage(branching_project())
    assert len(graph.nodes) == 13
    parent = set_node_id("A", "A")
    assert {e.target for e in graph.edges if e.source == parent} == {
        f"operation:child-{i}" for i in range(5)
    }
    for i in range(5):
        assert any(
            e.source == f"operation:child-{i}"
            and e.target == set_node_id(f"child-{i}", f"child-{i}")
            for e in graph.edges
        )
    assert (
        len(
            [
                n
                for n in graph.nodes
                if n.kind == "set" and n.label == "Repeated child name"
            ]
        )
        == 5
    )
    focused = graph.neighborhood(set_node_id("child-0", "child-0"))
    assert len(focused.nodes) == 5


def test_criterion_edges_are_distinct_from_scope_edges():
    project = branching_project()
    query = NeuronQuery(
        QueryGroup("all", (QueryCondition("set", "not_in", ("child-0",)),))
    )
    operation = project["operations"]["child-1"]
    operation["parameters"] = {
        "request": {
            "query": query.to_state(),
            "scope_set_id": "A",
            "scope_revision": "A",
            "bindings": {"sets": {"sets": [project["saved_sets"]["sets"][1]]}},
        }
    }
    graph = build_set_lineage(project)
    criteria = [
        e
        for e in graph.edges
        if e.target == "operation:child-1" and e.role == "criterion"
    ]
    assert len(criteria) == 1 and criteria[0].negated
    assert criteria[0].source == set_node_id("child-0", "child-0")
    assert any(
        e.source == set_node_id("A", "A")
        and e.target == "operation:child-1"
        and e.role == "scope"
        for e in graph.edges
    )


def test_deleted_sets_are_retained_in_history_and_pruned_from_current_view():
    project = branching_project()
    expected = build_set_lineage(project)
    project["head"] = "unrelated"
    project["saved_sets"]["sets"].pop()
    project["replays"] = {"attempt": {"kind": "rebuild", "status": "verified"}}
    history = build_set_lineage(project)
    assert history.edges == expected.edges
    assert {n.id for n in history.nodes} == {n.id for n in expected.nodes}
    deleted = next(n for n in history.nodes if n.id == set_node_id("child-4", "child-4"))
    assert deleted.details["deleted"] is True
    assert deleted.details["recipe"] == project["operations"]["child-4"]["published_set"]["recipe"]
    current = history.without_deleted_sets()
    assert len(current.nodes) == 11
    assert len(current.edges) == 10
    assert deleted.id not in {n.id for n in current.nodes}
    assert "operation:child-4" not in {n.id for n in current.nodes}


def test_deleted_parent_does_not_hide_current_descendants_or_invent_edges():
    project = branching_project()
    project["saved_sets"]["sets"].pop(0)
    history = build_set_lineage(project)
    current = history.without_deleted_sets()
    assert {n.id for n in current.nodes} == {
        identity for i in range(5)
        for identity in (set_node_id(f"child-{i}", f"child-{i}"), f"operation:child-{i}")
    }
    assert len(current.edges) == 5
    assert set(current.edges) <= set(history.edges)
    assert all(e.source.startswith("operation:") for e in current.edges)


def test_all_sets_deleted_yields_empty_current_graph_with_recoverable_history():
    project = branching_project()
    project["saved_sets"]["sets"].clear()
    history = build_set_lineage(project)
    assert len(history.nodes) == 13
    assert history.without_deleted_sets().nodes == ()
    assert history.without_deleted_sets().edges == ()


def test_deletion_visibility_uses_identity_instead_of_reused_names():
    project = branching_project()
    project["saved_sets"]["sets"].pop()
    graph = build_set_lineage(project)
    assert {
        n.details["set_id"] for n in graph.nodes if n.details.get("deleted")
    } == {"child-4"}
    assert len([n for n in graph.without_deleted_sets().nodes if n.kind == "set"]) == 5


def test_clustering_remains_visible_when_its_input_set_is_deleted():
    project = branching_project()
    project["saved_sets"]["sets"].clear()
    project["operations"]["cluster"] = {
        "id": "cluster",
        "source_id": "source",
        "input_set": {"set_id": "A", "operation_id": "A"},
        "assignment_bindings": [{"assignment_id": "run", "name": "Retained clustering"}],
    }
    graph = build_set_lineage(project).without_deleted_sets()
    assert [n.id for n in graph.nodes] == ["assignment:run:cluster"]


def test_missing_origins_are_visible():
    project = branching_project()
    del project["operations"]["A"]
    graph = build_set_lineage(project)
    assert (
        next(n for n in graph.nodes if n.id == set_node_id("A", "A")).status
        == "missing_origin"
    )


def test_offline_html_escapes_user_text_and_has_no_remote_resources():
    project = branching_project()
    project["saved_sets"]["sets"][0]["name"] = '</script><img src=x onerror="alert(1)">'
    graph = build_set_lineage(project)
    html = render_set_lineage(graph, focus_id=set_node_id("A", "A"))
    assert not re.search(r'<(?:script|link)[^>]+(?:src|href)=["\']https?://', html)
    assert "</script><img src=x" not in html
    assert '"direction": "LR"' in html
    assert '"physics": {"enabled": false}' in html
    for text in [
        "Fit Graph",
        "Show Ancestors",
        "Show Descendants",
        "Collapse Branch",
        "Show deleted sets",
        "window.lineageReady=true",
    ]:
        assert text in html


def test_html_default_scope_excludes_deletions_and_full_history_is_available():
    project = branching_project()
    project["saved_sets"]["sets"].pop()
    graph = build_set_lineage(project)
    html = render_set_lineage(graph)
    assert "showDeleted=false" in html
    assert "[deleted]" in html
    current_ids = re.search(r"const currentNodeIds=new Set\((.*)\);", html).group(1)
    assert "set:child-4:child-4" not in current_ids
    assert "operation:child-4" not in current_ids
    assert "set:child-3:child-3" in current_ids
    assert '"deleted": true' in html
    assert "showDeleted=true" in render_set_lineage(graph, show_deleted=True)


def test_multiple_parents_and_clustering_criteria_have_exact_revision_edges():
    project = branching_project()
    project["operations"]["child-2"]["parameters"] = {
        "operation": "union",
        "inputs": [
            project["saved_sets"]["sets"][1]["recipe"],
            project["saved_sets"]["sets"][2]["recipe"],
        ],
    }
    project["operations"]["cluster"] = {
        "id": "cluster",
        "kind": "clustering.run",
        "source_id": "source",
        "assignment_bindings": [
            {
                "assignment_id": "run",
                "name": "Soma assignment",
                "input_file_ids": ["a", "b"],
            }
        ],
        "input_set": {"set_id": "A", "operation_id": "A"},
    }
    query = NeuronQuery(
        QueryGroup("all", (QueryCondition("cluster", "in", ("2",), "run"),))
    )
    project["operations"]["child-3"]["parameters"] = {
        "request": {
            "query": query.to_state(),
            "scope_set_id": "A",
            "scope_revision": "A",
            "bindings": {"assignment_dependencies": {"run": "cluster"}},
        }
    }
    graph = build_set_lineage(project)
    assert {e.source for e in graph.edges if e.target == "operation:child-2"} == {
        set_node_id("child-0", "child-0"),
        set_node_id("child-1", "child-1"),
    }
    assert any(
        e.source == "assignment:run:cluster"
        and e.target == "operation:child-3"
        and e.role == "criterion"
        for e in graph.edges
    )
    assert any(
        e.source == set_node_id("A", "A") and e.target == "assignment:run:cluster"
        for e in graph.edges
    )


def test_dependency_cycle_is_reported_instead_of_rendered():
    project = branching_project()
    project["operations"]["A"]["parameters"] = {
        "operation": "remove",
        "parent": {"operation_id": "child-0"},
    }
    with pytest.raises(ValueError, match="cycle"):
        build_set_lineage(project)


def test_difference_edges_identify_kept_and_subtracted_revisions():
    project = branching_project()
    project["operations"]["child-2"]["parameters"] = {
        "operation": "difference",
        "inputs": [
            project["saved_sets"]["sets"][1]["recipe"],
            project["saved_sets"]["sets"][2]["recipe"],
        ],
    }
    graph = build_set_lineage(project)
    inputs = [e for e in graph.edges if e.target == "operation:child-2"]
    assert {(e.source, e.label, e.negated) for e in inputs} == {
        (set_node_id("child-0", "child-0"), "keep (A)", False),
        (set_node_id("child-1", "child-1"), "subtract (B)", True),
    }


def test_region_lineage_uses_selected_acronyms_without_expanding_descendants():
    from napari_neuron_navigator.neuron_query import RegionNodeCondition

    project = branching_project()
    query = NeuronQuery(
        QueryGroup(
            "all",
            (
                RegionNodeCondition(
                    (10, 11, 12),
                    selected_region_ids=(10,),
                    region_acronyms=("MO", "MOp5", "MOs5"),
                    selected_region_acronyms=("MO",),
                ),
            ),
        )
    )
    project["saved_sets"]["sets"][0]["query"] = query.to_state()
    project["operations"]["A"]["parameters"]["request"]["query"] = query.to_state()
    graph = build_set_lineage(project)
    nodes = {node.id: node for node in graph.nodes}
    expected = "(Atlas regions MO + descendants (soma))"
    assert nodes["operation:A"].label == expected
    assert nodes["set:A:A"].details["expression"] == expected
    # Existing saved queries can resolve their direct selection from the loaded atlas.
    for raw in (
        project["saved_sets"]["sets"][0]["query"],
        project["operations"]["A"]["parameters"]["request"]["query"],
    ):
        raw["root"]["children"][0].pop("selected_region_acronyms", None)
    restored = build_set_lineage(project, region_structures={10: {"acronym": "MO"}})
    assert (
        next(node for node in restored.nodes if node.id == "operation:A").label
        == expected
    )
