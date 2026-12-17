"""Two real dependent clustering methods, tag origins and transactional recall."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from napari_neuron_navigator.neuron_provenance import ProvenanceError, state_members
from napari_neuron_navigator.neuron_query import NeuronQuery, QueryCondition, QueryGroup
from napari_neuron_navigator.provenance_replay import RecipeReplay, assignment_map
from napari_neuron_navigator.provenance_store import ProvenanceStore
from tests.test_provenance_widget import create_population, wait_task, write_source
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414


def synthetic_source(path):
    rows = []
    for group in range(10):
        for member in range(6):
            fid = f"subject-{group:02d}-{member}/shared"
            soma = (100.0 + group * 250 + member, 300.0, 500.0)
            for index in range(8):
                position = (
                    soma
                    if index == 0
                    else (
                        soma[0] + 25 * (index % 3 + 1),
                        soma[1] + 25 * (member % 2),
                        soma[2] + 25 * ((index + member) % 2),
                    )
                )
                rows.append(
                    {
                        "file_id": fid,
                        "neuron_id": "shared",
                        "subject": f"subject-{group}-{member}",
                        "node_id": 1 if index == 0 else index * 7,
                        "parent_id": -1 if index == 0 else 1,
                        "type": 1 if index == 0 else 2,
                        "x": position[0],
                        "y": position[1],
                        "z": position[2],
                        "region_id": 11,
                        "region_acronym": "MOs",
                        "region_name": "Secondary motor area",
                    }
                )
    pd.DataFrame(rows).to_parquet(path, index=False)
    return SimpleNamespace(
        atlas_name="recipe_fixture",
        version="1",
        resolution=(25.0, 25.0, 25.0),
        annotation=np.ones((128, 128, 128), dtype=np.uint16),
        structures={},
    )


def run_assignment(owner, worker, name, *, scope="table"):
    flow = owner._workflow
    identity = flow.capture_worker(worker, name=name, metadata={"scope": scope})
    results, errors = [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert results, errors
    result = results[0]
    with flow.publish_worker(
        identity,
        extra={
            "result_assignments": assignment_map(result),
            "result_metadata": result.metadata.to_dict(),
            "result_unassigned": result.unassigned_neuron_ids,
        },
    ):
        assignment = owner._cluster_assignment_store.add_result(
            result,
            name=name,
            method_name=name,
            input_file_ids=worker._file_ids,
            run_metadata=result.metadata.to_dict(),
        )
        owner._apply_active_cluster_assignment()
    return assignment, result, identity


def test_region_soma_ten_cluster_seven_partial_selection_voxel_tags_fresh_rebuild(
    owner, qt_app, tmp_path, monkeypatch
):
    from napari_neuron_navigator.workers import CorrelationWorker, SomaClusterWorker

    source = tmp_path / "neurons.parquet"
    atlas = synthetic_source(source)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(source)
    owner._atlas = atlas
    owner._execute_region_query("region.atlas", ["MOs"], True, None, (1,))
    table, flow = owner._neuron_table, owner._workflow
    first, _result, soma_operation = run_assignment(
        owner,
        SomaClusterWorker(
            str(source), atlas, None, n_clusters=10, file_ids=table.file_ids()
        ),
        "Soma ten",
    )
    query = NeuronQuery(
        QueryGroup(
            "all", (QueryCondition("cluster", "in", ("7",), first.assignment_id),)
        )
    )
    table.set_query(query)
    cluster_seven = table.displayed_file_ids()
    assert len(cluster_seven) == 6
    selected = cluster_seven[:-1]
    table.select_file_ids(selected)
    second, result, voxel_operation = run_assignment(
        owner,
        CorrelationWorker(str(source), atlas, None, file_ids=selected, n_clusters=2),
        "Voxel refinement",
        scope="selected",
    )
    assert set(second.input_file_ids) == set(selected)
    assert soma_operation in {operation["id"] for operation in flow.store.history()}
    label = int(result.labels[0])
    table.cluster_tag_column_combo.setCurrentIndex(
        table.cluster_tag_column_combo.findData(second.assignment_id)
    )
    table.cluster_tag_selector.set_selection((f"Cluster {label}",), emit=False)
    table._tag_cluster_members()
    origin_operation = flow.store.data["operations"][flow.store.head]
    origin = origin_operation["parameters"]["origin"]
    assert origin["assignment_id"] == second.assignment_id and origin[
        "cluster_ids"
    ] == [label]
    assert voxel_operation in origin_operation["parents"]
    tag = f"Voxel refinement: Cluster {label}"
    final_query = NeuronQuery(
        QueryGroup(
            "all",
            (
                QueryCondition("cluster", "in", (str(label),), second.assignment_id),
                QueryCondition("tags", "all", (tag,)),
            ),
        )
    )
    table.set_query(final_query)
    expected = tuple(sorted(table.displayed_file_ids()))
    assert expected and set(expected) <= set(selected)
    panel = table._sets_panel
    panel.name_edit.setText("Reproducible refinement")
    panel.create_set()
    item = flow.active_set()
    recipe = {**item.recipe, "members": list(item.members)}
    expected_state = flow.store.get_artifact(
        flow.store.data["operations"][item.recipe["operation_id"]]["state_ref"]
    )
    folder = flow.store.folder
    flow.store.close()
    reopened = ProvenanceStore.open(folder)
    try:
        engine = RecipeReplay(reopened, atlas=atlas)
        rebuilt = engine.recall(recipe, rebuild=True)
        assert rebuilt == expected_state
        assert state_members(rebuilt) == expected
        steps = reopened.data["replays"][engine.last_run_id]["steps"]
        assert sum(step["kind"] == "clustering.run" for step in steps) == 2
        voxel_step = next(
            step for step in steps if step["operation_id"] == voxel_operation
        )
        assert voxel_step["input_count"] == len(selected)
        assert voxel_step["output_count"] == len(second.assignments)
        assert all(step["status"] == "verified" for step in steps)
        # Permuted numeric labels preserve downstream cluster 7 and derived tags.
        permuted = RecipeReplay(reopened, atlas=atlas)
        original_worker = permuted.worker

        def permute(spec):
            value = original_worker(spec)
            value.labels = value.labels + 100
            return value

        monkeypatch.setattr(permuted, "worker", permute)
        assert permuted.recall(recipe, rebuild=True) == rebuilt
        assert any(
            int(key) > 100
            for step in permuted.steps
            for key in step.get("label_mapping", {})
        )
        divergent = RecipeReplay(reopened, atlas=atlas)
        original_divergent = divergent.worker

        def diverge(spec):
            value = original_divergent(spec)
            value.labels[0] = max(value.labels) + 1
            return value

        monkeypatch.setattr(divergent, "worker", diverge)
        head = reopened.head
        with pytest.raises(ProvenanceError, match="membership changed"):
            divergent.recall(recipe, rebuild=True)
        assert reopened.head == head
        assert reopened.data["replays"][divergent.last_run_id]["status"] == "diverged"
    finally:
        reopened.close()
    # Restore the UI fixture's writer for orderly cleanup.
    flow.store = ProvenanceStore.open(folder)


def test_recall_keeps_current_annotations_and_regeneration_restores_history(
    owner, recipe_project, qt_app
):
    recipe_project(owner)
    table, flow = owner._neuron_table, owner._workflow
    fid = "subject-a/shared"
    create_population(owner, [fid])
    with flow.change("annotations.edit", {}):
        table._entries[fid].tags = ("original",)
    panel = table._sets_panel
    panel.name_edit.setText("Historical")
    panel.create_set()
    item = flow.active_set()
    with flow.change("annotations.edit", {}):
        table._entries[fid].tags = ("working",)
    working_annotations = flow.annotation_ref
    working_step = flow.store.head
    owner._recall_recipe_set(item)
    wait_task(qt_app, owner)
    assert table._entries[fid].tags == ("working",)
    assert (
        flow.store.data["annotation_heads"][flow.store.data["active_source"]]
        == working_annotations
    )
    historical = RecipeReplay(flow.store).recall(item.recipe, rebuild=True)
    assert table._entries[fid].tags == ("working",)
    flow.restore_verified(historical, item.recipe, kind="project.regenerate")
    assert table._entries[fid].tags == ("original",)
    # Any recorded annotation step is also a valid historical target.
    binding = {**item.recipe, "operation_id": working_step}
    working = RecipeReplay(flow.store).recall(binding, rebuild=True)
    flow.restore_verified(working, binding, kind="project.regenerate")
    assert table._entries[fid].tags == ("working",)
    assert flow.annotation_ref == working_annotations
    assert flow.store.data["return_context"] is None


def test_failed_cross_source_publication_retains_original_database_and_table(
    owner, tmp_path, monkeypatch
):
    first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
    write_source(first)
    frame = pd.read_parquet(first)
    frame["x"] += 100
    frame.to_parquet(second, index=False)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(second)
    owner._neuron_table.populate(["s1/shared", "s2/shared"])
    target_state = owner._workflow.store.state()
    target = {
        "version": 1,
        "project_id": owner._workflow.store.project_id,
        "source_id": owner._workflow.store.data["active_source"],
        "operation_id": owner._workflow.store.head,
    }
    owner._load_parquet_path(first)
    owner._neuron_table.populate(["s3/shared"])
    old_db, old_state = owner._db, owner._neuron_table.export_state()
    store = owner._workflow.store
    old_head, old_source = store.head, store.data["active_source"]
    original = store._write_manifest

    def fail_completion(data):
        if any(
            item["kind"] == "project.recall" and item["status"] == "completed"
            for item in data["operations"].values()
        ):
            raise OSError("injected commit failure")
        original(data)

    monkeypatch.setattr(store, "_write_manifest", fail_completion)
    with pytest.raises(ProvenanceError, match="injected commit failure"):
        owner._publish_recipe_state(target_state, target)
    assert owner._db is old_db
    assert owner._db.conn.execute("SELECT count(*) FROM neurons").fetchone()[0] == 4
    assert owner._neuron_table.export_state() == old_state
    assert store.head == old_head and store.data["active_source"] == old_source
    monkeypatch.setattr(store, "_write_manifest", original)
    owner._workflow.flush()


def test_failed_project_switch_does_not_release_previous_writer(
    owner, recipe_project, tmp_path, qt_app, monkeypatch
):
    current = recipe_project(owner)
    owner._neuron_table.populate(["subject-a/shared"])
    before = owner._neuron_table.export_state()
    other = ProvenanceStore.create(tmp_path / "other-project")
    other.close()
    original = owner._restore_recipe_interface
    monkeypatch.setattr(
        owner,
        "_restore_recipe_interface",
        lambda: (_ for _ in ()).throw(ValueError("injected restoration failure")),
    )
    owner._open_recipe_project(other.folder)
    wait_task(qt_app, owner)
    assert owner._workflow.store is current
    assert owner._neuron_table.export_state() == before
    with pytest.raises(ProvenanceError, match="another session"):
        ProvenanceStore.open(current.folder)
    recovered = ProvenanceStore.open(other.folder)
    recovered.close()
    monkeypatch.setattr(owner, "_restore_recipe_interface", original)


def test_complement_creates_a_new_set_and_pins_the_original_input(
    owner, recipe_project
):
    recipe_project(owner)
    table, flow = owner._neuron_table, owner._workflow
    a, b = "subject-a/shared", "subject-b/shared"
    parent = create_population(owner, [a, b])
    table.set_query(
        NeuronQuery(QueryGroup("all", (QueryCondition("files", "in", (a,)),)))
    )
    panel = table._sets_panel
    panel.name_edit.setText("Complement")
    panel.create_set()
    original = flow.active_set()
    flow.select_saved_set(parent)
    table.set_query(
        NeuronQuery(
            QueryGroup("all", (QueryCondition("set", "not_in", (original.set_id,)),))
        )
    )
    assert table.displayed_file_ids() == [b]
    panel.name_edit.setText("Complement result")
    panel.create_set()
    updated = flow.active_set()
    assert updated.members == (b,)
    assert updated.set_id != original.set_id
    assert flow.saved_sets().get(original.set_id).members == (a,)
    assert table.displayed_file_ids() == [b]
    operation = flow.store.data["operations"][updated.recipe["operation_id"]]
    assert (
        operation["parameters"]["request"]["bindings"]["sets"]["sets"][0]["recipe"]
        == original.recipe
    )
    assert original.recipe["operation_id"] in operation["parents"]
    assert state_members(
        RecipeReplay(flow.store).recall(
            {**updated.recipe, "members": [b]}, rebuild=True
        )
    ) == (b,)


def test_search_annotations_pin_their_computation_and_ranking(owner, tmp_path):
    from napari_neuron_navigator.analysis.search import VoxelSearchRequest
    from napari_neuron_navigator.workers import SearchWorker

    source = tmp_path / "search.parquet"
    atlas = synthetic_source(source)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(source)
    owner._atlas = atlas
    search = owner._search_tab
    search._atlas = atlas
    flow = owner._workflow
    request = VoxelSearchRequest(reference_file_ids=("subject-00-0/shared",), top_n=3)
    worker = SearchWorker(parquet_path=str(source), atlas=atlas, request=request)
    operation = flow.capture_worker(worker, name="Search provenance")
    search._recipe_operation_id = operation
    worker.finished.connect(search._on_search_finished)
    errors = []
    worker.error.connect(errors.append)
    worker.run()
    assert not errors
    assert search._result_document is not None
    assert search._result_document.metadata["recipe"]["operation_id"] == operation
    saved = flow.active_set()
    assert len(saved.members) == 4
    assert request.reference_file_ids[0] in saved.members
    assert saved.recipe["operation_id"] == operation
    qualifier = f"Search {operation[:10]}"
    table = owner._neuron_table
    table.set_query(
        NeuronQuery(
            QueryGroup(
                "all",
                (
                    QueryCondition(
                        "tags",
                        "any",
                        tuple(f"{qualifier}: rank {rank}" for rank in range(1, 4)),
                    ),
                ),
            )
        )
    )
    panel = table._sets_panel
    panel.name_edit.setText("Search-derived set")
    panel.create_set()
    item = flow.active_set()
    assert len(item.members) == 3
    assert (
        state_members(
            RecipeReplay(flow.store, atlas=atlas).recall(item.recipe, rebuild=True)
        )
        == item.members
    )


def test_regeneration_removes_later_assignments_and_annotations_outside_child(
    owner, qt_app, tmp_path, monkeypatch
):
    from napari_neuron_navigator.annotation_store import AnnotationStore
    from napari_neuron_navigator.widgets.neuron_table import NeuronMetadataUpdate
    from napari_neuron_navigator.workers import SomaClusterWorker

    source = tmp_path / "neurons.parquet"
    atlas = synthetic_source(source)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(source)
    owner._atlas = atlas
    parent = create_population(owner)
    first, _, _ = run_assignment(
        owner,
        SomaClusterWorker(
            str(source), atlas, None, file_ids=parent.members, n_clusters=2
        ),
        "Historical soma",
    )
    flow = owner._workflow
    child = flow.edit_set_members(
        parent,
        [parent.members[0]],
        operation="retain",
        name=f"Fixture set {len(flow.saved_sets().sets()) + 1}",
    )
    outside = parent.members[-1]
    owner._neuron_table.apply_metadata_updates(
        {outside: NeuronMetadataUpdate(tags=("later",))}
    )
    with flow.change("annotations.edit", {}):
        owner._neuron_table._entries[outside].notes = "later note"
    second, _, _ = run_assignment(
        owner,
        SomaClusterWorker(
            str(source), atlas, None, file_ids=parent.members, n_clusters=3
        ),
        "Later soma",
    )
    assert len(owner._cluster_assignment_store.sets()) == 2
    flow.select_saved_set(child)
    # Ordinary recall keeps all current assignments and outside-neuron annotations.
    assert owner._cluster_assignment_store.get(second.assignment_id)
    monkeypatch.setattr(owner, "_confirm_historical_regeneration", lambda _: True)
    owner._recall_recipe_set(child, rebuild=True)
    wait_task(qt_app, owner)
    assert owner._cluster_assignment_store.get(first.assignment_id)
    assert owner._cluster_assignment_store.get(second.assignment_id) is None
    assert outside not in AnnotationStore(flow.store).entries(flow.annotation_ref)
    assert flow.active_set().set_id == child.set_id
