"""Exercise the new query-to-set workflow through real Qt controls."""

import time

from qtpy.QtWidgets import QPushButton

from napari_neuron_navigator.neuron_query import (
    NeuronQuery,
    QueryCondition,
    QueryGroup,
    RegionNodeCondition,
)
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414
from tests.test_provenance_widget import write_source
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414


def wait_query(app, panel):
    deadline = time.monotonic() + 20
    while panel.thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert panel.thread is None, panel.status.text()
    assert panel.status.text().startswith("Saved"), panel.status.text()


def start(owner, tmp_path):
    source = tmp_path / "source.parquet"
    write_source(source)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(source)


def test_query_creates_set_before_display_and_filter_creates_child(
    owner, qt_app, tmp_path
):
    start(owner, tmp_path)
    panel, table = owner._query_panel, owner._neuron_table
    assert table.active_set_reference is None
    assert owner._tabs.tabText(1) == "Query"
    assert not any(
        button.text() == "Clear Table" for button in owner.findChildren(QPushButton)
    )
    panel.run_button.click()
    wait_query(qt_app, panel)
    parent = owner._workflow.active_set()
    assert len(parent.members) == 4
    assert len(table.file_ids()) == 4
    assert table.active_set_reference["set_id"] == parent.set_id
    table.set_query(NeuronQuery(text="s1/"))
    assert table.displayed_file_ids() == ["s1/shared"]
    assert owner._workflow.active_set().members == parent.members
    table.apply_filter_button.click()
    child = owner._workflow.active_set()
    assert child.members == ("s1/shared",)
    assert child.set_id != parent.set_id
    assert owner._workflow.saved_sets().get(parent.set_id).members == parent.members


def test_manual_removal_and_recall_keep_current_annotations(owner, qt_app, tmp_path):
    start(owner, tmp_path)
    panel, table, flow = owner._query_panel, owner._neuron_table, owner._workflow
    panel.run_button.click()
    wait_query(qt_app, panel)
    parent = flow.active_set()
    with flow.change("annotations.edit", {}):
        table._entries["s1/shared"].tags = ("current",)
        table._entries["s1/shared"].notes = "Current note"
    table.select_file_ids(["s1/shared"])
    owner._remove_selected_from_table_btn.click()
    assert len(flow.active_set().members) == 3
    owner._recall_recipe_set(parent)
    assert table._entries["s1/shared"].tags == ("current",)
    assert table._entries["s1/shared"].notes == "Current note"


def test_spatial_leaf_controls_group_negation_and_draft_roundtrip(owner, tmp_path):
    start(owner, tmp_path)
    panel = owner._query_panel
    query = NeuronQuery(
        QueryGroup("all", (RegionNodeCondition((11,), (1,)),), negated=True)
    )
    panel.editor.set_query(query)
    assert panel.editor.query() == query
    state = panel.export_state()
    panel.editor.set_query(NeuronQuery())
    panel.restore_state(state)
    assert panel.editor.query() == query
    leaf = panel.editor.group.children_editors[0]
    leaf.kind.setCurrentIndex(leaf.kind.findData("mask"))
    assert "mask_ids" in panel.editor.query().to_state()["root"]["children"][0]


def test_load_saved_query_keeps_current_data_filter(owner, qt_app, tmp_path):
    start(owner, tmp_path)
    owner._query_panel.run_button.click()
    wait_query(qt_app, owner._query_panel)
    table = owner._neuron_table
    draft = NeuronQuery(
        QueryGroup("all", (QueryCondition("tags", "any", ("reviewed",)),))
    )
    table.set_query(draft)
    panel = table._sets_panel
    panel.refresh()
    panel.summary_table.selectRow(0)
    panel.load_rule()
    assert table.query() == draft
    assert owner._query_panel.editor.query() == NeuronQuery()


def test_manual_picker_keeps_file_ids_distinct_and_rejects_invalid_additions(
    owner, qt_app, tmp_path
):
    import pytest

    from napari_neuron_navigator.widgets.neuron_picker import NeuronPickerDialog

    start(owner, tmp_path)
    owner._query_panel.run_button.click()
    wait_query(qt_app, owner._query_panel)
    flow = owner._workflow
    parent = flow.edit_set_members(flow.active_set(), ["s1/shared"], operation="retain")
    picker = NeuronPickerDialog(owner._db.get_neuron_catalog())
    picker.search.setText("s2/")
    visible = [
        picker.neurons.item(i)
        for i in range(picker.neurons.count())
        if not picker.neurons.item(i).isHidden()
    ]
    assert len(visible) == 1
    visible[0].setSelected(True)
    picker.pasted.setPlainText("s3/shared, s2/shared\ns1/shared")
    added = flow.edit_set_members(parent, picker.selected_file_ids(), operation="add")
    assert added.members == ("s1/shared", "s2/shared", "s3/shared")
    before = flow.saved_sets().to_state()
    picker.pasted.setPlainText("shared")
    with pytest.raises(ValueError, match="Unknown file_id"):
        flow.edit_set_members(parent, picker.selected_file_ids(), operation="add")
    assert flow.saved_sets().to_state() == before
    picker.close()


def test_remove_unselected_saves_a_child_and_exact_removal_recipe(
    owner, qt_app, tmp_path
):
    start(owner, tmp_path)
    owner._query_panel.run_button.click()
    wait_query(qt_app, owner._query_panel)
    table, flow = owner._neuron_table, owner._workflow
    parent = flow.active_set()
    table.select_file_ids(["s2/shared"])
    owner._remove_unselected_from_table_btn.click()
    child = flow.active_set()
    assert child.members == ("s2/shared",)
    operation = flow.store.data["operations"][child.recipe["operation_id"]]
    assert operation["parameters"]["file_ids"] == [
        "s1/shared",
        "s3/shared",
        "s4/shared",
    ]
    assert operation["parameters"]["parent"] == parent.recipe


def test_reference_selection_is_independent_and_survives_atlas_switches(
    owner, tmp_path, profile_atlas
):
    from types import SimpleNamespace

    from napari_neuron_navigator.reference_selection import ReferenceSelectionState

    start(owner, tmp_path)
    atlas = SimpleNamespace(
        atlas_name="first",
        version="1",
        resolution=profile_atlas.resolution_um,
        annotation=profile_atlas.annotation,
        structures=profile_atlas.structures,
    )
    owner._atlas = atlas
    owner._whole_parquet_region_selector.set_atlas(atlas)
    owner._whole_parquet_region_selector.set_selected_ids([11])
    owner._whole_parquet_region_selector.set_include_children_enabled(False)
    saved = owner._capture_reference_selection().to_state()
    owner._query_panel.editor.set_query(
        NeuronQuery(QueryGroup("all", (RegionNodeCondition((22,)),)))
    )
    assert owner._whole_parquet_region_selector.get_selected_ids(False) == [11]
    owner._atlas = SimpleNamespace(**{**vars(atlas), "atlas_name": "second"})
    owner._restore_reference_selection()
    assert owner._whole_parquet_region_selector.get_selected_ids(False) == []
    owner._reference_selection_state = ReferenceSelectionState.from_state(saved)
    owner._atlas = atlas
    owner._restore_reference_selection()
    assert owner._whole_parquet_region_selector.get_selected_ids(False) == [11]
    assert not owner._whole_parquet_region_selector.include_children_enabled()


def test_profile_condition_copies_custom_reference_ids_and_retains_origin(
    owner, tmp_path, profile_atlas, monkeypatch
):
    from types import SimpleNamespace

    from napari_neuron_navigator.analysis.region_query import deserialize_query
    from napari_neuron_navigator.neuron_query import RegionalProfileCondition

    start(owner, tmp_path)
    owner._atlas = SimpleNamespace(
        atlas_name="fixture",
        version="1",
        resolution=profile_atlas.resolution_um,
        annotation=profile_atlas.annotation,
        structures=profile_atlas.structures,
    )
    owner._query_panel.editor.set_query(
        NeuronQuery(
            QueryGroup(
                "all",
                (
                    RegionalProfileCondition(
                        '{"format_version":1,"query":{"type":"unfinished"}}'
                    ),
                ),
            )
        )
    )
    leaf = owner._query_panel.editor.group.children_editors[0]
    owner._region_query_source_combo.setCurrentIndex(1)
    selector = owner._whole_parquet_custom_region_selector
    monkeypatch.setattr(selector, "get_selected_region_ids", lambda: [11, 12])
    copied = []
    monkeypatch.setattr(
        selector, "set_selected_region_ids", lambda ids: copied.append(tuple(ids))
    )
    leaf._use_reference()
    value = leaf.condition
    selection = deserialize_query(value.predicate).region_selection
    assert selection.region_ids == (11, 12)
    assert not selection.include_descendants
    assert value.region_origin == "custom"
    query = owner._query_panel.editor.query()
    assert NeuronQuery.from_state(query.to_state()) == query
    owner._region_query_source_combo.setCurrentIndex(0)
    leaf._show_reference()
    assert owner._region_query_source_combo.currentIndex() == 1
    assert copied[-1] == (11, 12)


def test_mask_set_regenerates_after_restart_from_pinned_array_without_result_cache(
    owner, qt_app, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import numpy as np

    from napari_neuron_navigator.mask_models import layer_identity
    from napari_neuron_navigator.neuron_query import MaskMembershipCondition
    from tests.test_provenance_widget import wait_task

    start(owner, tmp_path)
    shape = (100, 32, 40)
    owner._atlas = SimpleNamespace(
        atlas_name="mask-fixture",
        version="1",
        resolution=(1.0, 1.0, 1.0),
        annotation=np.zeros(shape, dtype=np.uint8),
        structures={},
    )
    volume = np.zeros(shape, dtype=np.uint8)
    volume[10:12, 20, 30] = 1
    layer = owner.viewer.add_labels(volume, name="Controlled mask")
    owner.viewer.layers.selection.active = layer
    owner._use_active_layer_as_mask()
    identity = layer_identity(layer)
    condition = MaskMembershipCondition(
        (identity,), (str(layer.metadata.get("mask_revision", 0)),), (1,), False
    )
    owner._query_panel.editor.set_query(NeuronQuery(QueryGroup("all", (condition,))))
    owner._query_panel.run_query()
    wait_query(qt_app, owner._query_panel)
    item = owner._workflow.active_set()
    assert item.members == ("s1/shared", "s2/shared")
    # Current mask edits must not change the recorded query's historical input.
    layer.data[:] = 0
    layer.events.data()
    owner._checkpoint_recipe_project()
    store = owner._workflow.store
    operation = store.data["operations"][item.recipe["operation_id"]]
    (
        store.folder
        / "provenance"
        / "artifacts"
        / (operation["state_ref"] + ".json.gz")
    ).unlink()
    folder = store.folder
    store.close()
    owner._workflow.store = None
    owner._open_recipe_project(folder)
    wait_task(qt_app, owner)
    monkeypatch.setattr(owner, "_confirm_historical_regeneration", lambda _: True)
    owner._recall_recipe_set(
        owner._workflow.saved_sets().get(item.set_id), rebuild=True
    )
    wait_task(qt_app, owner)
    assert owner._workflow.active_set().set_id == item.set_id
    assert tuple(owner._neuron_table.file_ids()) == item.members
    assert (
        owner._workflow.store.recipe_status(item.recipe["operation_id"]) == "verified"
    )
