"""Project startup and complete source-to-set replay through real Qt widgets."""

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from napari_neuron_navigator.neuron_provenance import ProvenanceError, state_members
from napari_neuron_navigator.neuron_query import NeuronQuery, QueryCondition, QueryGroup
from napari_neuron_navigator.provenance_replay import RecipeReplay, assignment_map
from tests.test_region_profile_stage1 import (
    profile_atlas as profile_atlas,  # noqa: PLC0414
)


def wait_task(app, owner):
    deadline = time.monotonic() + 20
    while owner._project_task is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert owner._project_task is None, owner._recipe_status.text()


@pytest.fixture
def owner(qt_app, viewer_model, monkeypatch):
    from napari_neuron_navigator.widgets.neuron_viewer import NeuronViewerWidget
    from napari_neuron_navigator.widgets.set_name import SetNameDialog

    def name_child(dialog):
        dialog.name_edit.setText(
            f"Fixture child {len(dialog.workflow.saved_sets().sets()) + 1}"
        )
        return dialog.Accepted

    monkeypatch.setattr(SetNameDialog, "exec", name_child)

    monkeypatch.setattr(
        NeuronViewerWidget, "_start_cached_template_autoload", lambda *_: None
    )
    widget = NeuronViewerWidget(viewer_model)
    yield widget
    widget._on_neuron_viewer_destroyed()
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()


def write_source(path):
    frame = pd.DataFrame(
        {
            "file_id": ["s1/shared", "s2/shared", "s3/shared", "s4/shared"],
            "neuron_id": ["shared"] * 4,
            "subject": ["s1", "s2", "s3", "s4"],
            "node_id": [1] * 4,
            "parent_id": [-1] * 4,
            "type": [1] * 4,
            "x": [10.0, 11.0, 80.0, 81.0],
            "y": [20.0] * 4,
            "z": [30.0] * 4,
            "region_id": [11] * 4,
            "region_acronym": ["MOs"] * 4,
            "region_name": ["Secondary motor area"] * 4,
        }
    )
    frame.to_parquet(path, index=False)


def create_population(owner, file_ids=None):
    """Establish explicit saved inputs instead of an unbound working table."""
    from napari_neuron_navigator.analysis.compound_query import execute_compound_query
    from napari_neuron_navigator.annotation_store import AnnotationStore
    from napari_neuron_navigator.db import NeuronDatabase

    flow = owner._workflow
    query = (
        NeuronQuery()
        if file_ids is None
        else NeuronQuery(
            QueryGroup("all", (QueryCondition("files", "in", tuple(file_ids)),))
        )
    )
    request = flow.capture_query_request(
        query, name=f"Fixture set {len(flow.saved_sets().sets()) + 1}"
    )
    with NeuronDatabase(flow.store.data["sources"][request.source_id]["path"]) as db:
        result = execute_compound_query(
            db,
            request,
            annotations=AnnotationStore(flow.store).entries(request.annotation_ref),
            assignments=owner._cluster_assignment_store,
            sets=flow.saved_sets(),
        )
    item = flow.publish_query_set(request, result)
    flow.select_saved_set(item)
    return item


def test_startup_cancellation_and_programmatic_gate(owner, tmp_path, monkeypatch):
    from qtpy.QtWidgets import QFileDialog

    assert not owner._source_load_btn.isEnabled()
    assert not owner._neuron_table.isEnabled()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: "")
    owner._new_recipe_project_dialog()
    assert owner._workflow.store is None
    with pytest.raises(ProvenanceError, match="project folder"):
        owner._load_parquet_path(tmp_path / "anything.parquet")
    owner._neuron_table.populate(["unrecorded"])
    assert owner._neuron_table.file_ids() == []
    assert "project folder" in owner._recipe_status.text()


def test_set_recipe_rebuild_restore_and_reopen(
    owner, qt_app, profile_atlas, tmp_path, monkeypatch
):
    from napari_neuron_navigator.workers import SomaClusterWorker

    profile_atlas = SimpleNamespace(
        atlas_name=profile_atlas.atlas_name,
        version=profile_atlas.atlas_version,
        resolution=profile_atlas.resolution_um,
        annotation=profile_atlas.annotation,
        structures=profile_atlas.structures,
    )
    source = tmp_path / "neurons.parquet"
    write_source(source)
    folder = tmp_path / "project"
    owner._create_recipe_project(folder)
    assert owner._source_load_btn.isEnabled()
    owner._load_parquet_path(source)
    owner._atlas = profile_atlas
    owner._execute_region_query("region.atlas", ["MOs"], True, None, (1,))
    flow, table = owner._workflow, owner._neuron_table
    parent = flow.active_set()
    assert len(table.file_ids()) == 4
    worker = SomaClusterWorker(
        str(source), profile_atlas, None, file_ids=table.file_ids(), n_clusters=2
    )
    identity = flow.capture_worker(worker, name="Soma two")
    results, errors = [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert results, errors
    result = results[0]
    with flow.publish_worker(
        identity, extra={"result_assignments": assignment_map(result)}
    ):
        assignment = owner._cluster_assignment_store.add_result(
            result, name="Soma two", method_name="Soma", input_file_ids=table.file_ids()
        )
        owner._apply_active_cluster_assignment()
    first_label = str(result.labels[0])
    query = NeuronQuery(
        QueryGroup(
            "all",
            (
                QueryCondition(
                    "cluster", "in", (first_label,), assignment.assignment_id
                ),
            ),
        )
    )
    table.set_query(query)
    expected = tuple(sorted(table.displayed_file_ids()))
    assert len(expected) == 2
    panel = table._sets_panel
    panel.name_edit.setText("Soma subset")
    panel.create_set()
    item = flow.active_set()
    assert item.members == expected
    original_recipe = item.recipe.copy()
    table.clear_query()
    flow.select_saved_set(parent)
    monkeypatch.setattr(owner, "_confirm_historical_regeneration", lambda _: True)
    owner._recall_recipe_set(item, rebuild=True)
    wait_task(qt_app, owner)
    assert tuple(sorted(table.displayed_file_ids())) == expected, (
        owner._recipe_status.text()
    )
    assert len(table.file_ids()) == len(expected)
    assert table.neuron_sets.get(item.set_id).recipe == original_recipe
    owner._checkpoint_recipe_project()
    assert not list(folder.rglob("*.parquet"))
    state = owner._workflow.store.state()
    assert state_members(state) == expected
    owner._workflow.store.close()
    owner._workflow.store = None
    owner._open_recipe_project(folder)
    wait_task(qt_app, owner)
    assert tuple(sorted(table.displayed_file_ids())) == expected, (
        owner._recipe_status.text()
    )
    assert owner._workflow.store.data["active_source"] == original_recipe["source_id"]
    assert (
        RecipeReplay(owner._workflow.store, atlas=profile_atlas).recall(
            {**original_recipe, "members": list(expected)}
        )["data_query"]
        == NeuronQuery().to_state()
    )
    np.testing.assert_array_equal(result.labels, results[0].labels)


def test_create_new_set_preserves_parent_and_prior_result(owner, recipe_project):
    recipe_project(owner)
    table = owner._neuron_table
    parent = create_population(owner, ["subject-a/shared", "subject-b/shared"])
    table.set_query(NeuronQuery(text="subject-a", search_field="file_id"))
    panel = table._sets_panel
    panel.name_edit.setText("Versioned")
    panel.create_set()
    item = owner._workflow.active_set()
    owner._workflow.select_saved_set(parent)
    table.set_query(NeuronQuery(text="subject-b", search_field="file_id"))
    panel.name_edit.setText("Versioned second result")
    panel.create_set()
    updated = owner._workflow.active_set()
    assert updated.members == ("subject-b/shared",)
    assert updated.set_id != item.set_id
    assert owner._workflow.saved_sets().get(item.set_id).members == (
        "subject-a/shared",
    )
    assert not updated.revisions


def test_set_save_flushes_search_typing_and_preserves_latest_catalog(
    owner, recipe_project
):
    recipe_project(owner)
    table = owner._neuron_table
    parent = create_population(owner, ["subject-a/shared", "subject-b/shared"])
    table.query_editor.search.setText("subject-a")
    assert table.query_editor.timer.isActive()
    panel = table._sets_panel
    panel.name_edit.setText("Typed query")
    panel.create_set()
    item = owner._workflow.active_set()
    assert item.members == ("subject-a/shared",)
    old = RecipeReplay(owner._workflow.store).recall(item.recipe)
    owner._workflow.select_saved_set(parent)
    table.set_query(NeuronQuery(text="subject-b"))
    panel.name_edit.setText("Typed second query")
    panel.create_set()
    latest = owner._workflow.active_set()
    owner._workflow.select_saved_set(item)
    panel.name_edit.setText("Another set")
    panel.create_set()
    catalog = {
        item["set_id"]: item
        for item in owner._workflow.store.data["saved_sets"]["sets"]
    }
    assert catalog[latest.set_id]["members"] == ["subject-b/shared"]
    assert len(catalog) == 4
    assert old["active_set"]["set_id"] == item.set_id
