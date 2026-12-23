"""Analysis scope, revision and annotation regressions with real project records."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from napari_neuron_navigator.neuron_provenance import ProvenanceError, state_members
from napari_neuron_navigator.neuron_query import (
    MaskMembershipCondition,
    NeuronQuery,
    QueryCondition,
    QueryGroup,
)
from napari_neuron_navigator.provenance_history import describe_step
from napari_neuron_navigator.provenance_replay import RecipeReplay
from napari_neuron_navigator.provenance_store import ProvenanceStore
from napari_neuron_navigator.set_lineage import build_set_lineage, set_node_id
from tests.test_compound_query import population_workflow as population_workflow  # noqa: PLC0414
from tests.test_compound_query import publish
from tests.test_compound_query import source as source  # noqa: PLC0414
from tests.test_compound_query_widget import start, wait_query
from tests.test_provenance_widget import create_population, wait_task
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414


def scopes(project):
    return {
        (edge.source, edge.target)
        for edge in build_set_lineage(project).edges
        if edge.role == "scope"
    }


def set_key(item):
    return set_node_id(item.set_id, item.recipe["revision"])


def test_select_all_is_a_new_pinned_revision_even_when_members_match(
    population_workflow, source
):
    flow, state = population_workflow
    original, _, _ = publish(flow, source)
    other, _, _ = publish(flow, source)
    flow.select_saved_set(original)
    before = copy.deepcopy(state)
    flow.name_selection = lambda: "All three selected"
    ids = list(reversed(original.members))
    bound = flow.capture_analysis_input("selected", ids)
    selection = flow.saved_sets().get(bound["input_set"]["set_id"])
    assert selection.members == original.members == other.members
    assert bound["included_file_ids"] == ids
    assert state == before
    revision = selection.recipe["revision"]
    op = flow.store.data["operations"][revision]
    assert op["parameters"]["file_ids"] == ids
    assert op["parameters"]["operation"] == "retain"
    assert op["parameters"]["parent"]["set_id"] == original.set_id
    assert op["transition"]["input_cohort"] == original.recipe["revision"]
    assert op["parents"] == [original.recipe["revision"]]
    assert (set_key(original), f"operation:{revision}") in scopes(flow.store.data)
    assert (set_key(other), f"operation:{revision}") not in scopes(flow.store.data)
    flow.select_saved_set(other)
    with flow.change("set.delete", {"set_id": original.set_id}):
        state["neuron_sets"]["sets"] = [
            s for s in state["neuron_sets"]["sets"] if s["set_id"] != original.set_id
        ]
    folder = flow.store.folder
    flow.store.close()
    for operation in flow.store.data["operations"].values():
        (
            folder / "provenance" / "artifacts" / (operation["state_ref"] + ".json.gz")
        ).unlink(missing_ok=True)
    flow.attach(ProvenanceStore.open(folder))
    assert flow.saved_sets().get(original.set_id) is None
    assert (set_key(original), f"operation:{revision}") in scopes(flow.store.data)
    restored = RecipeReplay(flow.store).recall(selection.recipe, rebuild=True)
    assert state_members(restored) == original.members


def test_small_selection_persists_ids_and_preview_not_the_complement(
    population_workflow, source
):
    import pandas as pd

    from napari_neuron_navigator.neuron_provenance import file_identity

    flow, state = population_workflow
    frame = pd.read_parquet(source).iloc[[0]]
    large = source.with_name("many.parquet")
    frame = pd.concat([frame] * 1000, ignore_index=True)
    frame["file_id"] = [f"{i}/shared" for i in range(len(frame))]
    frame.to_parquet(large)
    flow.activate_source(file_identity(large), state)
    parent, _, _ = publish(flow, large)
    flow.select_saved_set(parent)
    ids = ["900/shared", "12/shared"]
    preview = NeuronQuery(
        QueryGroup("all", (QueryCondition("files", "in", (*ids, "4/shared")),))
    )
    with flow.change("data.query", {"query": preview.to_state()}):
        state["data_query"] = preview.to_state()
    flow.name_selection = lambda: "Two rows"
    bound = flow.capture_analysis_input("selected", ids)
    item = flow.saved_sets().get(bound["input_set"]["set_id"])
    op = flow.store.data["operations"][item.recipe["operation_id"]]
    params = op["parameters"]
    assert params["preview"]["query"] == preview.to_state()
    assert params["file_ids"] == ids
    assert "500/shared" not in json.dumps(params)
    assert item.query.root.children[0].values == tuple(ids)
    assert item.query.root.children[0].operator == "in"
    assert state_members(
        RecipeReplay(flow.store).recall(item.recipe, rebuild=True)
    ) == tuple(sorted(ids))
    with pytest.raises(ProvenanceError, match="distinct members"):
        flow.capture_analysis_input("selected", ["other/shared"])


def test_unknown_historical_input_and_whole_source_are_distinct(
    population_workflow, source
):
    flow, _ = population_workflow
    parent, _, _ = publish(flow, source)
    project = copy.deepcopy(flow.store.data)
    for name, params in [
        ("legacy", {}),
        ("whole", {"worker": {"input_scope": "whole_source"}}),
        (
            "named",
            {
                "input_set": {
                    "set_id": parent.set_id,
                    "revision": parent.recipe["revision"],
                }
            },
        ),
    ]:
        project["operations"][name] = {
            "id": name,
            "kind": "clustering.run",
            "source_id": parent.recipe["source_id"],
            "status": "completed",
            "parameters": params,
            "assignment_bindings": [
                {
                    "assignment_id": name,
                    "name": name,
                    "input_file_ids": list(parent.members),
                    "input_scope": "whole",
                }
            ],
        }
    before = copy.deepcopy(project)
    edges = scopes(project)
    root = f"source:{parent.recipe['source_id']}"
    assert (root, "assignment:whole:whole") in edges
    assert (root, "assignment:named:named") not in edges
    assert (set_key(parent), "assignment:named:named") in edges
    assert ("missing:input:legacy", "assignment:legacy:legacy") in edges
    assert "Historical input unavailable" in describe_step(
        project["operations"]["legacy"], project
    )
    assert project == before


def prepare_analysis(owner):
    analysis = owner._analysis_tab
    analysis._atlas = owner._atlas
    analysis._clustering_method_combo.setCurrentText("Soma Location")
    analysis._clustering_name_input.setText("Soma refinement")
    analysis._n_clusters_spin.setValue(2)
    analysis._cluster_region_scope_combo.setCurrentText("Selected Rows")
    return analysis


@pytest.mark.parametrize("save_matches", [False, True])
def test_preview_choice_is_resolved_once_before_preflight(
    owner, tmp_path, monkeypatch, save_matches
):
    from qtpy.QtWidgets import QMessageBox

    start(owner, tmp_path)
    flow, table = owner._workflow, owner._neuron_table
    parent = create_population(owner)
    matches = parent.members[:2]
    table.set_query(
        NeuronQuery(QueryGroup("all", (QueryCondition("files", "in", matches),)))
    )
    owner._atlas = SimpleNamespace(resolution=(1, 1, 1), structures={})
    analysis = prepare_analysis(owner)
    combo = analysis._cluster_region_scope_combo
    combo.setCurrentIndex(combo.findData("current"))
    prompts, preflight, workers = [], [], []

    def choose(dialog):
        prompts.append(dialog.text())
        label = "Displayed Matches" if save_matches else "All Set Members"
        next(b for b in dialog.buttons() if b.text().startswith(label)).click()

    monkeypatch.setattr(QMessageBox, "exec", choose)
    monkeypatch.setattr(analysis, "_start_clustering_preflight", preflight.append)
    monkeypatch.setattr(
        analysis, "_start_background_worker", lambda worker, _: workers.append(worker)
    )
    analysis._run_clustering_pipeline()
    assert preflight, analysis._progress_label.text()
    item = flow.active_set()
    expected = matches if save_matches else parent.members
    assert item.members == expected
    assert (item.set_id != parent.set_id) == save_matches
    assert tuple(preflight[0].file_ids) == expected
    analysis._launch_clustering_request(preflight[0], None)
    assert len(prompts) == 1 and "2 displayed matches" in prompts[0]
    assert workers[0]._file_ids == list(expected)
    op = flow.store.data["operations"][analysis._recipe_operation_id]
    assert op["parameters"]["input_set"]["revision"] == item.recipe["revision"]
    assert op["parameters"]["included_file_ids"] == list(expected)
    analysis._on_error("Cancelled by test")


def test_mask_selection_preflight_report_tag_and_reopen(
    owner, tmp_path, qt_app, monkeypatch
):
    from napari_neuron_navigator.mask_models import layer_identity

    start(owner, tmp_path)
    flow, table = owner._workflow, owner._neuron_table
    shape = (100, 32, 40)
    owner._atlas = SimpleNamespace(
        atlas_name="mask-fixture",
        version="1",
        resolution=(1.0, 1.0, 1.0),
        annotation=np.zeros(shape, dtype=np.uint8),
        structures={},
    )
    layer = owner.viewer.add_labels(np.ones(shape, dtype=np.uint8), name="Test mask")
    owner.viewer.layers.selection.active = layer
    owner._use_active_layer_as_mask()
    condition = MaskMembershipCondition(
        (layer_identity(layer),),
        (str(layer.metadata.get("mask_revision", 0)),),
        (1,),
        False,
    )
    panel = owner._query_panel
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (condition,))))
    panel.name_edit.setText("Mask result")
    panel.run_query()
    wait_query(qt_app, panel)
    parent = flow.active_set()
    assert len(parent.members) == 4
    preview = NeuronQuery(
        QueryGroup("all", (QueryCondition("files", "in", parent.members[:3]),))
    )
    table.set_query(preview)
    table.select_file_ids(parent.members[:3])
    original = table.get_selected_file_ids()
    owner._region_report.cohort_combo.setCurrentIndex(1)
    layer.visible = False
    assert not any(
        op["kind"].startswith("annotations.")
        for op in flow.store.data["operations"].values()
    )
    assert len(flow.saved_sets().sets()) == 1
    analysis = prepare_analysis(owner)
    preflight = []
    monkeypatch.setattr(analysis, "_start_clustering_preflight", preflight.append)
    analysis._run_clustering_pipeline()
    assert preflight, analysis._progress_label.text()
    request = preflight[0]
    assert list(request.file_ids) == original
    assert table.query() == preview and flow.active_set() == parent
    assert table.get_selected_file_ids() == original
    child = flow.saved_sets().sets()[-1]
    assert child.members == tuple(sorted(original))
    assert child.set_id != parent.set_id
    run = analysis._recipe_operation_id
    assert (
        flow.store.data["operations"][run]["parameters"]["input_set"]["set_id"]
        == child.set_id
    )
    table.select_file_ids(original[:1])
    workers = []
    monkeypatch.setattr(
        analysis,
        "_start_background_worker",
        lambda worker, callback: workers.append((worker, callback)),
    )
    analysis._launch_clustering_request(request, None)
    worker, callback = workers[0]
    assert worker._file_ids == original
    results, errors = [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert results, errors
    callback(results[0])
    callback(results[0])
    assert len(flow.saved_sets().sets()) == 2
    assert len(owner._cluster_assignment_store.sets()) == 1
    assert flow.active_set() == parent and table.query() == preview
    op = flow.store.data["operations"][run]
    assert op["parameters"]["included_file_ids"] == original
    assert op["parameters"]["worker"]["inputs"]["file_ids"] == original
    assert op["input_set"]["revision"] == child.recipe["revision"]
    assert op["assignment_bindings"][0]["input_file_ids"] == original
    assert child.recipe["revision"] in op["parents"]
    assert "Requested clusters 2" in describe_step(op, flow.store.data)
    assert child.name in describe_step(op, flow.store.data)
    owner._tag_region_report_neurons({original[0]: ("Region tag",)})
    tag = flow.store.head
    edit = flow.store.data["operations"][tag]
    assert "Affected neurons — 1" in describe_step(edit, flow.store.data)
    assert len(flow.saved_sets().sets()) == 2
    owner._checkpoint_recipe_project()
    folder = flow.store.folder
    saved = json.loads((folder / "project.json").read_text())
    edges = scopes(saved)
    assert (set_key(parent), f"operation:{child.recipe['revision']}") in edges
    assignment = op["assignment_bindings"][0]["assignment_id"]
    assert (set_key(child), f"assignment:{assignment}:{run}") in edges
    assert (set_key(parent), f"operation:{tag}") in edges
    flow.store.close()
    flow.store = None
    for record in saved["operations"].values():
        if record.get("state_ref"):
            (
                folder / "provenance" / "artifacts" / (record["state_ref"] + ".json.gz")
            ).unlink(missing_ok=True)
    owner._open_recipe_project(folder)
    wait_task(qt_app, owner)
    assert flow.store, owner._recipe_status.text()
    assert scopes(flow.store.data) == edges
    assert "Region tag" in table._entries[original[0]].tags
    rebuilt = RecipeReplay(flow.store, atlas=owner._atlas).recall(
        op["assignment_bindings"][0]["run_metadata"]["recipe"], rebuild=True
    )
    assert rebuilt["active_set"]["set_id"] == parent.set_id
    assert rebuilt["cluster_assignments"]["sets"][0]["input_file_ids"] == original


def test_selection_cancel_then_failed_preflight_keeps_only_confirmed_set(
    owner, tmp_path, monkeypatch
):
    start(owner, tmp_path)
    flow, table = owner._workflow, owner._neuron_table
    parent = create_population(owner)
    table.select_file_ids(parent.members)
    owner._atlas = SimpleNamespace(resolution=(1, 1, 1), structures={})
    analysis = prepare_analysis(owner)
    before = copy.deepcopy(flow.store.data)
    with monkeypatch.context() as patch:
        patch.setattr(flow, "name_selection", lambda: None)
        analysis._run_clustering_pipeline()
    assert flow.store.data == before
    monkeypatch.setattr(analysis, "_start_clustering_preflight", lambda request: None)
    analysis._run_clustering_pipeline()
    run = analysis._recipe_operation_id
    analysis._on_clustering_preflight_error("Counting failed")
    assert len(flow.saved_sets().sets()) == 2
    assert flow.active_set() == parent
    record = flow.store.data["operations"][run]
    assert record["status"] == "failed"
    assert "Counting failed" in describe_step(record, flow.store.data)
    flow.flush()
    assert len(flow.saved_sets().sets()) == 2


@pytest.mark.parametrize("scope", ["whole_parquet", "current_table", "selected_rows"])
def test_search_preflight_pins_candidates_and_references_separately(
    owner, tmp_path, monkeypatch, scope
):
    from napari_neuron_navigator.analysis.search import VoxelSearchRequest
    from tests.test_provenance_acceptance import synthetic_source

    path = tmp_path / "search.parquet"
    atlas = synthetic_source(path)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(path)
    search = owner._search_tab
    flow, table = owner._workflow, owner._neuron_table
    search._atlas = owner._atlas = atlas
    parent = create_population(owner)
    refs = (parent.members[-1],)
    selected = tuple(reversed(parent.members[:6]))
    candidates = {
        "selected_rows": selected,
        "current_table": parent.members,
        "whole_parquet": None,
    }[scope]
    preview = NeuronQuery(QueryGroup("all", (QueryCondition("files", "in", selected),)))
    if scope == "selected_rows":
        table.set_query(preview)
    table.select_file_ids(selected)
    request = VoxelSearchRequest(
        reference_file_ids=refs,
        candidate_scope=scope,
        candidate_file_ids=candidates,
        top_n=2,
    )
    monkeypatch.setattr(search, "_build_request", lambda: request)
    threads = []
    monkeypatch.setattr(
        search, "_start_thread", lambda worker, *_: threads.append(worker)
    )
    search.name_edit.setText("Similar cells")
    search._run_search()
    identity = search._recipe_operation_id
    preflight = threads[0]._request
    assert preflight.candidate_file_ids == (candidates or parent.members)
    table.select_file_ids([selected[1]])
    search._launch_search(
        preflight,
        SimpleNamespace(prepared_region_filter=None, prepared_voxel_filter=None),
    )
    worker = threads[-1]
    assert worker._request == preflight
    errors, results = [], []
    worker.error.connect(errors.append)
    worker.finished.connect(results.append)
    worker.run()
    assert results, errors
    search._on_search_finished(results[0])
    op = flow.store.data["operations"][identity]
    params = op["parameters"]
    assert table.isEnabled()
    assert table.neuron_sets.get(op["published_set"]["set_id"]) is not None
    assert params["included_file_ids"] == list(preflight.candidate_file_ids)
    assert op["search_reference_file_ids"] == list(refs)
    assert (
        params["worker"]["inputs"]["request"]["fields"]["candidate_file_ids"]
        == params["included_file_ids"]
    )
    edges = scopes(flow.store.data)
    if scope == "whole_parquet":
        assert (f"source:{op['source_id']}", f"operation:{identity}") in edges
        assert "input_set" not in params
    else:
        item = flow.saved_sets().get(params["input_set"]["set_id"])
        assert (set_key(item), f"operation:{identity}") in edges
        if scope == "selected_rows":
            assert item.members == tuple(sorted(selected))
            assert refs[0] not in item.members
            assert flow.active_set() == parent
            assert table.get_selected_file_ids() == [selected[1]]
            assert table.query() == preview
        else:
            assert item == parent
    rebuilt = RecipeReplay(flow.store, atlas=atlas).recall(
        op["published_set"]["recipe"], rebuild=True
    )
    assert state_members(rebuilt) == tuple(op["result_file_ids"])


def test_regional_selected_rows_keep_zero_feature_inputs(
    owner, tmp_path, qt_app, profile_atlas
):
    from napari_neuron_navigator.analysis.region_profile import build_region_profile
    from tests.test_region_profile_stage1 import _write_source
    from tests.test_regional_clustering_widget import _wait

    path = tmp_path / "regional.parquet"
    _write_source(path)
    build_region_profile(path, profile_atlas)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(path)
    owner._atlas = profile_atlas
    parent = create_population(owner)
    owner._refresh_regional_profile_status()
    table, flow = owner._neuron_table, owner._workflow
    table.select_file_ids(parent.members)
    regional = owner._regional_clustering
    regional.scope.setCurrentIndex(regional.scope.findData("selected"))
    regional.cluster_count.setValue(2)
    regional.clustering_name.setText("Regional refinement")
    regional.run()
    _wait(qt_app, lambda: regional._thread is None)
    assert regional.result is not None, regional.status.text()
    assignment = owner._cluster_assignment_store.active
    binding = assignment.run_metadata["recipe"]
    child = flow.saved_sets().get(binding["input_set"]["set_id"])
    assert child.set_id != parent.set_id
    assert child.members == parent.members
    assert set(child.members) == set(assignment.assignments) | set(
        regional.result.features.zero_feature_file_ids
    )
    op = flow.store.data["operations"][binding["operation_id"]]
    assert op["parameters"]["included_file_ids"] == list(
        regional.result.features.settings.file_ids
    )
    assert (
        set_key(child),
        f"assignment:{assignment.assignment_id}:{op['id']}",
    ) in scopes(flow.store.data)
    rebuilt = RecipeReplay(flow.store, atlas=profile_atlas).recall(
        binding, rebuild=True
    )
    assert rebuilt["cluster_assignments"]["sets"][0]["input_file_ids"] == list(
        parent.members
    )


@pytest.mark.parametrize("same_members", [True, False])
def test_historical_filter_selection_and_edit_resolve_the_displayed_revision(
    owner, tmp_path, same_members
):
    start(owner, tmp_path)
    flow, table = owner._workflow, owner._neuron_table
    parent = create_population(owner)
    if not same_members:
        table.set_query(
            NeuronQuery(
                QueryGroup("all", (QueryCondition("files", "in", parent.members[2:]),))
            )
        )
    newer = flow.save_set(
        table.neuron_sets,
        "Revised",
        table.query(),
        set_id=parent.set_id,
        context=table.query_context(),
    )
    assert (parent.members == newer.members) == same_members
    flow.select_saved_set(parent)
    assert flow.active_set().recipe == parent.recipe
    ids = parent.members[:2]
    table.set_query(
        NeuronQuery(QueryGroup("all", (QueryCondition("files", "in", ids),)))
    )
    with flow.change("annotations.edit", {"file_id": ids[0], "field": "notes"}):
        table._entries[ids[0]].notes = "Checked"
    edit = flow.store.head
    selection = flow.capture_analysis_input("selected", ids)
    filtered = table.commit_filter("First two")
    links = scopes(flow.store.data)
    for target in (
        edit,
        selection["input_set"]["revision"],
        filtered.recipe["revision"],
    ):
        assert (set_key(parent), f"operation:{target}") in links
        assert (
            set_node_id(parent.set_id, newer.recipe["operation_id"]),
            f"operation:{target}",
        ) not in links
    assert (
        state_members(
            RecipeReplay(flow.store).recall(selection["input_set"], rebuild=True)
        )
        == ids
    )
    assert (
        state_members(RecipeReplay(flow.store).recall(filtered.recipe, rebuild=True))
        == ids
    )


def test_history_dialog_summarizes_filter_and_preserves_json(
    owner, tmp_path, monkeypatch
):
    import sys

    from qtpy.QtWidgets import QDialog, QTabWidget, QTextEdit, QTreeWidget, QWidget

    class Placeholder(QWidget):
        thread = None

        def __init__(self, owner, *, selected_set, parent):
            super().__init__(parent)

    start(owner, tmp_path)
    parent = create_population(owner)
    table, flow = owner._neuron_table, owner._workflow
    table.set_query(NeuronQuery(text="s3/shared"))
    filtered = table.commit_filter("Only subject three")
    target = flow.store.data["operations"][filtered.recipe["revision"]]
    monkeypatch.setitem(
        sys.modules,
        "napari_neuron_navigator.widgets.set_visualizer",
        SimpleNamespace(SetVisualizerWidget=Placeholder),
    )

    def inspect(dialog):
        tree = dialog.findChild(QTreeWidget)
        tabs = next(
            t for t in dialog.findChildren(QTabWidget) if t.tabText(0) == "Step summary"
        )
        assert tabs.currentIndex() == 0
        item = next(
            tree.topLevelItem(i)
            for i in range(tree.topLevelItemCount())
            if tree.topLevelItem(i).text(0).startswith("Apply Data filter")
        )
        tree.setCurrentItem(item)
        summary = tabs.widget(0).toPlainText()
        assert all(
            text in summary
            for text in (
                parent.name,
                filtered.name,
                "s3/shared",
                "Input neurons — 4",
                "Output neurons — 1",
            )
        )
        assert isinstance(tabs.widget(1), QTextEdit)
        assert json.loads(tabs.widget(1).toPlainText()) == target
        dialog.reject()
        return dialog.Rejected

    monkeypatch.setattr(QDialog, "exec", inspect)
    owner._show_provenance()
    owner._show_provenance(history=True)
