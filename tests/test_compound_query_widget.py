"""Exercise the new query-to-set workflow through real Qt controls."""

import time

import pytest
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


def test_query_result_colors_follow_settings_and_stay_with_each_set(
    owner, qt_app, tmp_path, monkeypatch
):
    import numpy as np

    from napari_neuron_navigator.neuron_palette import neuron_palette
    from napari_neuron_navigator.neuron_table_ops import GRAY_RGBA
    from napari_neuron_navigator.startup_settings import StartupSettings
    from napari_neuron_navigator.widgets.startup_settings import StartupSettingsDialog

    start(owner, tmp_path)
    panel, flow, table = owner._query_panel, owner._workflow, owner._neuron_table

    def run(name):
        panel.name_edit.setText(name)
        panel.run_button.click()
        wait_query(qt_app, panel)
        return flow.active_set()

    first = run("Color by default")
    # All four subjects have the same display neuron ID.
    colors = dict(zip(first.members, neuron_palette(4), strict=True))
    assert table.get_full_color_map() == colors
    table.select_file_ids(first.members)
    owner._render_selected_soma_only()
    somas = owner.viewer.layers["Soma Labels"]
    np.testing.assert_allclose(
        somas.face_color, [colors[fid] for fid in somas.metadata["file_ids"]]
    )

    def choose_gray(dialog):
        assert dialog.query_result_colors.currentText() == "Color"
        dialog.query_result_colors.setCurrentText("Gray")
        dialog._save()
        return dialog.result()

    monkeypatch.setattr(StartupSettingsDialog, "exec", choose_gray)
    owner._settings_btn.click()
    assert StartupSettings.load().color_query_results is False
    assert table.get_full_color_map() == colors

    def cancel_edit(dialog):
        assert dialog.query_result_colors.currentText() == "Gray"
        dialog.query_result_colors.setCurrentText("Color")
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(StartupSettingsDialog, "exec", cancel_edit)
    owner._settings_btn.click()
    second = run("Same neurons in gray")
    assert first.members == second.members
    gray = dict.fromkeys(second.members, GRAY_RGBA)
    assert table.get_full_color_map() == gray
    np.testing.assert_allclose(somas.face_color, [GRAY_RGBA] * 4)
    flow.select_saved_set(first)
    assert table.get_full_color_map() == colors
    flow.select_saved_set(second)
    assert table.get_full_color_map() == gray


@pytest.mark.parametrize("kind", ["metadata", "atlas", "custom", "mask"])
def test_query_requires_name_before_starting_work(owner, tmp_path, monkeypatch, kind):
    from napari_neuron_navigator.neuron_query import MaskMembershipCondition

    start(owner, tmp_path)
    panel, flow = owner._query_panel, owner._workflow
    conditions = {
        "metadata": QueryCondition("tags", "any", ("reviewed",)),
        "atlas": RegionNodeCondition((11,)),
        "custom": RegionNodeCondition((11,), origin="custom"),
        "mask": MaskMembershipCondition(("mask",), ("1",)),
    }
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (conditions[kind],))))
    before = len(flow.store.data["operations"])

    def unexpected():
        pytest.fail("An unnamed query must not read masks or launch a worker")

    monkeypatch.setattr(owner, "_generated_mask_layers", unexpected)
    for value in ("", "  \t "):
        panel.name_edit.setText(value)
        assert not panel.run_button.isEnabled()
        panel.run_query()
        assert panel.thread is None
        assert "Enter a set name" in panel.status.text()
        assert len(flow.store.data["operations"]) == before
        assert flow.saved_sets().sets() == ()


def test_query_and_filter_keep_explicit_names_and_block_blank_or_duplicate_names(
    owner, qt_app, tmp_path
):
    start(owner, tmp_path)
    panel, flow, table = owner._query_panel, owner._workflow, owner._neuron_table
    panel.name_edit.setText("  All source neurons  ")
    panel.run_button.click()
    assert not panel.name_edit.isEnabled()
    wait_query(qt_app, panel)
    parent = flow.active_set()
    assert parent.name == "All source neurons"
    assert panel.name_edit.isEnabled()
    assert not panel.run_button.isEnabled()  # Reusing the saved name is invalid.
    count = len(flow.store.data["operations"])
    panel.run_query()
    assert "already exists" in panel.status.text()
    assert len(flow.store.data["operations"]) == count
    table.set_query(NeuronQuery(text="s1/"))
    assert not table.apply_filter_button.isEnabled()
    assert table.commit_filter() is None
    table.set_name_edit.setText(" \t ")
    assert table.commit_filter() is None
    assert len(flow.saved_sets().sets()) == 1
    table.set_name_edit.setText("  Selected subject  ")
    table.apply_filter_button.click()
    assert flow.active_set().name == "Selected subject"
    assert flow.active_set().members == ("s1/shared",)
    assert flow.saved_sets().get(parent.set_id) == parent


def test_search_requires_and_captures_a_name_before_preflight(
    owner, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from napari_neuron_navigator.analysis.search import VoxelSearchRequest

    start(owner, tmp_path)
    search, flow = owner._search_tab, owner._workflow
    search._atlas = SimpleNamespace(resolution=(25.0, 25.0, 25.0))
    launched = []
    monkeypatch.setattr(search, "_start_thread", lambda *args: launched.append(args))
    before = len(flow.store.data["operations"])
    search.name_edit.setText("  ")
    search._run_search()
    assert "Enter a set name" in search._status_label.text()
    assert launched == []
    assert len(flow.store.data["operations"]) == before
    request = VoxelSearchRequest(reference_file_ids=("s1/shared",))
    monkeypatch.setattr(search, "_build_request", lambda: request)
    search.name_edit.setText("  Similar neurons  ")
    search._run_search()
    assert len(launched) == 1
    operation = flow.store.data["operations"][search._recipe_operation_id]
    assert operation["parameters"]["population"]["name"] == "Similar neurons"
    assert search._pending_set_name == "Similar neurons"
    flow.fail(search._recipe_operation_id, "Test finished before computation")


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
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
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
    table.set_name_edit.setText("Filtered fixture")
    table.apply_filter_button.click()
    child = owner._workflow.active_set()
    assert child.members == ("s1/shared",)
    assert child.set_id != parent.set_id
    assert owner._workflow.saved_sets().get(parent.set_id).members == parent.members


def test_manual_removal_and_recall_keep_current_annotations(owner, qt_app, tmp_path):
    start(owner, tmp_path)
    panel, table, flow = owner._query_panel, owner._neuron_table, owner._workflow
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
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


@pytest.mark.parametrize("kind", ["atlas", "profile"])
def test_region_picker_tabs_preserve_origin_and_cancelled_edits(
    owner, tmp_path, profile_atlas, monkeypatch, kind
):
    from types import SimpleNamespace

    from napari_neuron_navigator.analysis.region_query import deserialize_query
    from napari_neuron_navigator.isocortex_layers import (
        CustomRegionHierarchy,
        CustomRegionHierarchyNode,
    )
    from napari_neuron_navigator.neuron_query import RegionalProfileCondition
    from napari_neuron_navigator.widgets.compound_region_query import RegionPickerDialog

    start(owner, tmp_path)
    owner._atlas = SimpleNamespace(
        atlas_name=profile_atlas.atlas_name,
        version=profile_atlas.atlas_version,
        resolution=profile_atlas.resolution_um,
        annotation=profile_atlas.annotation,
        structures=profile_atlas.structures,
    )
    reference = owner._whole_parquet_custom_region_selector
    reference.set_hierarchy(
        CustomRegionHierarchy(
            root=CustomRegionHierarchyNode(
                "Custom group",
                children=(CustomRegionHierarchyNode("Fixture", "FIX", 11),),
            ),
            atlas_name=profile_atlas.atlas_name,
        )
    )
    reference.set_selected_region_ids([11])
    initial = (
        RegionNodeCondition((11,), origin="custom", include_descendants=False)
        if kind == "atlas"
        else RegionalProfileCondition(
            '{"format_version":1,"query":{"type":"unfinished"}}'
        )
    )
    panel = owner._query_panel
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (initial,))))
    leaf = panel.editor.group.children_editors[0]
    assert [leaf.kind.itemText(i) for i in range(leaf.kind.count())] == [
        "Neuron Annotations",
        "Atlas region",
        "Advanced region query",
        "Mask membership",
    ]
    assert leaf.kind.currentData() == kind
    if kind == "atlas":
        assert panel.editor.query().root.children[0] == initial

    def choose_custom(dialog):
        assert [dialog._tabs.tabText(i) for i in range(dialog._tabs.count())] == [
            "Atlas Regions",
            "Custom Regions",
        ]
        if kind == "atlas":
            assert dialog.selection_origin == "custom"
            assert dialog._custom_selector.get_selected_region_ids() == [11]
        dialog._tabs.setCurrentWidget(dialog._custom_selector)
        dialog._custom_selector.set_selected_region_ids([11])
        return dialog.Accepted

    monkeypatch.setattr(RegionPickerDialog, "exec", choose_custom)
    leaf._pick_regions()
    custom = panel.editor.query()
    value = custom.root.children[0]
    if kind == "atlas":
        assert value.origin == "custom"
        assert value.region_ids == value.selected_region_ids == (11,)
        assert value.region_acronyms == value.selected_region_acronyms == ("FIX",)
        assert not value.include_descendants
    else:
        assert value.region_origin == "custom"
        selection = deserialize_query(value.predicate).region_selection
        assert selection.region_ids == (11,)
        assert not selection.include_descendants
    assert leaf.region_label.text() == "FIX"
    state = panel.export_state()
    panel.editor.set_query(NeuronQuery())
    panel.restore_state(state)
    assert panel.editor.query() == custom
    leaf = panel.editor.group.children_editors[0]

    def edit_atlas(dialog, *, accept=False):
        assert dialog.selection_origin == "custom"
        assert dialog._custom_selector.get_selected_region_ids() == [11]
        dialog._tabs.setCurrentWidget(dialog._selector)
        dialog._selector.set_selected_ids([1])
        dialog._selector.set_include_children_enabled(True)
        return dialog.Accepted if accept else dialog.Rejected

    monkeypatch.setattr(RegionPickerDialog, "exec", edit_atlas)
    leaf._pick_regions()
    assert panel.editor.query() == custom
    monkeypatch.setattr(
        RegionPickerDialog, "exec", lambda dialog: edit_atlas(dialog, accept=True)
    )
    leaf._pick_regions()
    value = panel.editor.query().root.children[0]
    if kind == "atlas":
        assert value.origin == "atlas"
        assert value.selected_region_ids == (1,)
        assert value.region_ids == (1, 11, 22, 33)
        assert value.selected_region_acronyms == ("root",)
        assert value.include_descendants
    else:
        assert value.region_origin == "atlas"
        selection = deserialize_query(value.predicate).region_selection
        assert selection.region_ids == (1,)
        assert selection.include_descendants
    assert leaf.region_label.text() == "root + descendants"
    assert reference.get_selected_region_ids() == [11]


def test_region_picker_shows_unavailable_custom_hierarchy(qt_app, profile_atlas):
    from types import SimpleNamespace

    from napari_neuron_navigator.widgets.compound_region_query import RegionPickerDialog

    dialog = RegionPickerDialog()
    dialog.set_atlas(SimpleNamespace(structures=profile_atlas.structures))
    dialog.set_custom_hierarchy(None, unavailable_message="No custom hierarchy here.")
    dialog._tabs.setCurrentWidget(dialog._custom_selector)
    assert dialog._custom_selector.unavailable_message() == "No custom hierarchy here."
    assert not dialog._custom_selector._tree.isEnabled()
    assert dialog.selection(profile_atlas.structures) is None
    dialog._tabs.setCurrentWidget(dialog._selector)
    dialog._selector.set_selected_ids([11])
    assert dialog.selection(profile_atlas.structures).region_ids == (11,)
    dialog.close()


def test_atlas_region_rule_copies_either_reference_source(
    owner, tmp_path, profile_atlas, monkeypatch
):
    from types import SimpleNamespace

    start(owner, tmp_path)
    owner._atlas = SimpleNamespace(
        atlas_name=profile_atlas.atlas_name,
        version=profile_atlas.atlas_version,
        resolution=profile_atlas.resolution_um,
        annotation=profile_atlas.annotation,
        structures=profile_atlas.structures,
    )
    panel = owner._query_panel
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (RegionNodeCondition(),))))
    leaf = panel.editor.group.children_editors[0]
    owner._region_query_source_combo.setCurrentIndex(1)
    selector = owner._whole_parquet_custom_region_selector
    monkeypatch.setattr(selector, "get_selected_region_ids", lambda: [11])
    leaf._use_reference()
    assert leaf.condition.origin == "custom"
    assert leaf.condition.region_ids == (11,)
    assert not leaf.condition.include_descendants
    assert leaf.condition.region_acronyms == ("FIX",)
    owner._region_query_source_combo.setCurrentIndex(0)
    reference = owner._whole_parquet_region_selector
    reference.set_atlas(owner._atlas)
    reference.set_selected_ids([1])
    reference.set_include_children_enabled(True)
    leaf._use_reference()
    assert leaf.condition.origin == "atlas"
    assert leaf.condition.region_ids == (1, 11, 22, 33)
    assert leaf.condition.selected_region_acronyms == ("root",)
    assert leaf.condition.include_descendants


@pytest.mark.parametrize("initial_kind", ["metadata", "atlas", "custom", "mask"])
def test_switching_to_profile_emits_only_a_complete_editor(
    owner, qt_app, tmp_path, monkeypatch, initial_kind
):
    import json
    import sys

    from napari_neuron_navigator.neuron_query import (
        MaskMembershipCondition,
        RegionalProfileCondition,
    )

    start(owner, tmp_path)
    conditions = {
        "metadata": QueryCondition("tags", "any"),
        "atlas": RegionNodeCondition(),
        "custom": RegionNodeCondition(origin="custom"),
        "mask": MaskMembershipCondition(),
    }
    panel = owner._query_panel
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (conditions[initial_kind],))))
    leaf = panel.editor.group.children_editors[0]
    errors, updates = [], []
    monkeypatch.setattr(
        sys, "excepthook", lambda kind, value, traceback: errors.append(value)
    )
    panel.editor.query_changed.connect(updates.append)
    before = owner._workflow.saved_sets().to_state()

    for _ in range(2):
        updates.clear()
        leaf.kind.setCurrentIndex(leaf.kind.findData("profile"))
        assert not errors, [str(error) for error in errors]
        assert len(updates) == 1
        assert isinstance(updates[0].root.children[0], RegionalProfileCondition)
        assert updates[0] == panel.editor.query()
        assert not panel.run_button.isEnabled()  # Region selection is still unfinished.
        leaf.subject.setCurrentIndex(leaf.subject.findData("neurite"))
        draft = json.loads(panel.editor.query().root.children[0].predicate)["query"]
        assert draft["compartment"] == "neurite"
        assert draft["measurement"] == "intersects"
        leaf.subject.setCurrentIndex(leaf.subject.findData("soma"))
        draft = json.loads(panel.editor.query().root.children[0].predicate)["query"]
        assert draft["compartment"] == "soma"
        assert draft["measurement"] == "in_region"
        leaf.kind.setCurrentIndex(
            leaf.kind.findData("atlas" if initial_kind == "custom" else initial_kind)
        )
        qt_app.processEvents()
        assert not errors, [str(error) for error in errors]
    assert owner._workflow.saved_sets().to_state() == before


def test_load_saved_query_keeps_current_data_filter(owner, qt_app, tmp_path):
    start(owner, tmp_path)
    owner._query_panel.name_edit.setText(
        f"Query fixture {len(owner._query_panel.owner._workflow.saved_sets().sets()) + 1}"
    )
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
    owner._query_panel.name_edit.setText(
        f"Query fixture {len(owner._query_panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    owner._query_panel.run_button.click()
    wait_query(qt_app, owner._query_panel)
    flow = owner._workflow
    parent = flow.edit_set_members(
        flow.active_set(),
        ["s1/shared"],
        operation="retain",
        name=f"Fixture set {len(flow.saved_sets().sets()) + 1}",
    )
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
    added = flow.edit_set_members(
        parent,
        picker.selected_file_ids(),
        operation="add",
        name=f"Fixture set {len(flow.saved_sets().sets()) + 1}",
    )
    assert added.members == ("s1/shared", "s2/shared", "s3/shared")
    before = flow.saved_sets().to_state()
    picker.pasted.setPlainText("shared")
    with pytest.raises(ValueError, match="Unknown file_id"):
        flow.edit_set_members(
            parent,
            picker.selected_file_ids(),
            operation="add",
            name=f"Fixture set {len(flow.saved_sets().sets()) + 1}",
        )
    assert flow.saved_sets().to_state() == before
    picker.close()


def test_remove_unselected_saves_a_child_and_exact_removal_recipe(
    owner, qt_app, tmp_path
):
    start(owner, tmp_path)
    owner._query_panel.name_edit.setText(
        f"Query fixture {len(owner._query_panel.owner._workflow.saved_sets().sets()) + 1}"
    )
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


def test_region_labels_use_acronyms_and_keep_descendants_collapsed_after_reload(
    owner, qt_app, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import numpy as np

    from napari_neuron_navigator.widgets.compound_region_query import RegionPickerDialog
    from tests.test_provenance_widget import wait_task

    start(owner, tmp_path)
    # Deliberately distinct numeric IDs and acronyms, with two descendant regions.
    atlas = SimpleNamespace(
        atlas_name="readable-fixture",
        version="1",
        resolution=(1.0, 1.0, 1.0),
        annotation=np.zeros((2, 2, 2), dtype="uint8"),
        structures={
            10: {
                "id": 10,
                "acronym": "MO",
                "name": "Motor areas",
                "structure_id_path": [10],
            },
            11: {
                "id": 11,
                "acronym": "MOp5",
                "name": "Primary motor layer 5",
                "structure_id_path": [10, 11],
            },
            12: {
                "id": 12,
                "acronym": "MOs5",
                "name": "Secondary motor layer 5",
                "structure_id_path": [10, 12],
            },
        },
    )
    owner._atlas = atlas
    reference = owner._whole_parquet_region_selector
    reference.set_atlas(atlas)
    reference.set_selected_ids([10])
    reference.set_include_children_enabled(True)
    panel = owner._query_panel
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (RegionNodeCondition(),))))
    leaf = panel.editor.group.children_editors[0]
    leaf._use_reference()
    assert leaf.region_label.text() == "MO + descendants"
    assert panel.summary.text() == "(Atlas regions MO + descendants (soma))"
    assert leaf.condition.region_ids == (10, 11, 12)
    assert leaf.condition.region_acronyms == ("MO", "MOp5", "MOs5")
    assert leaf.condition.selected_region_acronyms == ("MO",)

    def choose_region(dialog):
        dialog._selector.set_selected_ids([10])
        dialog._selector.set_include_children_enabled(False)
        return dialog.Accepted

    monkeypatch.setattr(RegionPickerDialog, "exec", choose_region)
    leaf._pick_regions()
    assert leaf.region_label.text() == "MO"
    assert "descendants" not in panel.summary.text()
    reference.set_include_children_enabled(True)
    leaf._use_reference()
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    panel.run_query()
    wait_query(qt_app, panel)
    saved = owner._workflow.active_set()
    assert saved.members == ("s1/shared", "s2/shared", "s3/shared", "s4/shared")
    sets = owner._neuron_table._sets_panel
    sets.refresh()
    assert (
        sets.summary_table.item(0, 2).text()
        == "(Atlas regions MO + descendants (soma))"
    )
    folder = owner._workflow.store.folder
    owner._checkpoint_recipe_project()
    owner._workflow.store.close()
    owner._workflow.store = None
    owner._open_recipe_project(folder)
    wait_task(qt_app, owner)
    leaf = panel.editor.group.children_editors[0]
    assert leaf.region_label.text() == "MO + descendants"
    assert panel.summary.text() == "(Atlas regions MO + descendants (soma))"


def test_profile_region_label_uses_acronyms_and_descendant_suffix(owner, tmp_path):
    from types import SimpleNamespace

    from napari_neuron_navigator.analysis.region_query import (
        RegionSelection,
        SomaIn,
        serialize_query,
    )
    from napari_neuron_navigator.neuron_query import RegionalProfileCondition

    start(owner, tmp_path)
    structures = {11: {"acronym": "MOp5"}, 12: {"acronym": "MOs5"}}
    owner._atlas = SimpleNamespace(structures=structures)
    selection = RegionSelection.from_ids(
        [11, 12], structures=structures, include_descendants=True
    )
    condition = RegionalProfileCondition(serialize_query(SomaIn(selection)))
    panel = owner._query_panel
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (condition,))), emit=True)
    leaf = panel.editor.group.children_editors[0]
    expected = (
        "ANY("
        + ", ".join(region.acronym for region in selection.regions)
        + ") + descendants"
    )
    assert leaf.region_label.text() == expected
    assert panel.summary.text() == f"(SOMA IN {expected})"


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
    owner._query_panel.name_edit.setText(
        f"Query fixture {len(owner._query_panel.owner._workflow.saved_sets().sets()) + 1}"
    )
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
