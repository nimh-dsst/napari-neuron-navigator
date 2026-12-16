"""Exercise the query, columns, and live sets with real Qt controls."""

import json

from napari_neuron_navigator.neuron_query import NeuronQuery, QueryCondition, QueryGroup
from tests.test_neuron_table_widget import (
    real_table_widget as real_table_widget,  # noqa: PLC0414
)


def _cohort(table):
    table.import_state(
        {
            "entries": [
                {"file_id": "a/shared", "tags": ["reviewed"], "notes": "Useful trace"},
                {"file_id": "b/shared", "tags": ["reviewed", "artifact"]},
                {"file_id": "c/other", "tags": []},
            ]
        }
    )
    return table._assignment_store.add(
        name="Soma",
        assignment_id="soma",
        assignments={"a/shared": 0, "b/shared": 1},
        input_file_ids=table.file_ids(),
    )


def test_complete_query_and_columns_roundtrip_independently(real_table_widget):
    _module, table = real_table_widget
    _cohort(table)
    table.refresh_cluster_assignments()
    table.set_query(
        NeuronQuery(
            QueryGroup("all", (QueryCondition("cluster", "in", ("0",), "soma"),)),
            "useful",
            search_field="notes",
        )
    )
    table._columns_changed(["tags"])
    assert table.displayed_file_ids() == ["a/shared"]
    table.select_file_ids(["a/shared"])
    saved = json.loads(json.dumps(table.export_state()))
    table.import_state(saved)
    assert table.export_state() == saved
    assert table.displayed_file_ids() == ["a/shared"]
    assert table.get_selected_file_ids() == ["a/shared"]
    assert not hasattr(table, "_table_view_combo")
    assert not hasattr(table, "label_filter_combo")
    assert table._visible_column_keys == {"tags"}
    table.clear_query()
    assert len(table.displayed_file_ids()) == 3
    assert table._visible_column_keys == {"tags"}


def test_cluster_checkbox_can_be_fully_deselected(real_table_widget):
    module, table = real_table_widget
    _cohort(table)
    table.refresh_cluster_assignments()
    table.set_query(
        NeuronQuery(
            QueryGroup("all", (QueryCondition("cluster", "in", ("0", "1"), "soma"),))
        )
    )
    selector = table.query_editor.group.children_editors[0].value_selector
    all_item = selector.items.item(0)
    assert all_item.text() == "All clusters"
    assert all_item.checkState() == module.Qt.Checked
    all_item.setCheckState(module.Qt.Unchecked)
    assert selector.selection() == ()
    assert table.displayed_file_ids() == []
    assert "No neurons match" in table._filter_summary_label.text()
    # Unclustered is independently selectable after every assigned group clears.
    selector.set_selection(["unclustered"], emit=True)
    assert table.displayed_file_ids() == ["c/other"]
    selector.all_neurons_action.trigger()
    assert len(table.displayed_file_ids()) == 3


def test_sets_capture_cluster_and_text_and_follow_annotations(real_table_widget):
    _module, table = real_table_widget
    _cohort(table)
    table.set_query(
        NeuronQuery(
            QueryGroup(
                "all",
                (
                    QueryCondition("tags", "any", ("reviewed",)),
                    QueryCondition("cluster", "in", ("0",), "soma"),
                ),
            ),
            "useful",
            search_field="notes",
        )
    )
    panel = table._sets_panel
    panel.name_edit.setText("Useful soma")
    panel.create_set()
    item = table.neuron_sets.sets()[0]
    assert table.set_members(item.set_id) == ("a/shared",)
    table.clear_query()
    panel.summary_table.selectRow(0)
    panel.show_members()
    assert table.displayed_file_ids() == ["a/shared"]
    table._entries["a/shared"].tags = ()
    table._refresh_annotation_filters()
    assert table.displayed_file_ids() == []
    assert panel.summary_table.item(0, 1).text() == "0"


def test_invalid_reference_survives_save_and_empty_columns_keep_cohort(
    real_table_widget,
):
    _module, table = real_table_widget
    _cohort(table)
    table.set_query(
        NeuronQuery(
            QueryGroup("any", (QueryGroup(), QueryCondition("set", "in", ("missing",))))
        )
    )
    assert "Query invalid" in table._filter_summary_label.text()
    assert table.displayed_file_ids() == []
    saved = table.export_state()
    table.import_state(saved)
    assert table.query().to_state() == saved["data_query"]
    assert "Query invalid" in table._filter_summary_label.text()
    table._columns_changed([])
    assert table._no_columns_label.isHidden() is False
    assert len(table.file_ids()) == 3


def test_named_columns_keep_visibility_through_rename_and_append(real_table_widget):
    _module, table = real_table_widget
    assignment = _cohort(table)
    table.refresh_cluster_assignments()
    table._columns_changed(["neuron_name"])
    table.select_file_ids(["a/shared"])
    table._assignment_store.rename(assignment.assignment_id, "Named run")
    table.refresh_cluster_assignments()
    assert table._visible_column_keys == {"neuron_name"}
    table._assignment_store.add(
        name="Voxel",
        assignment_id="voxel",
        assignments={"a/shared": 2},
        input_file_ids=table.file_ids(),
    )
    table.refresh_cluster_assignments()
    assert table._visible_column_keys == {"neuron_name", "cluster:voxel"}
    assert table.get_selected_file_ids() == ["a/shared"]


def test_hiding_every_column_preserves_raw_row_selection(real_table_widget):
    _module, table = real_table_widget
    _cohort(table)
    table.select_file_ids(["a/shared", "b/shared"])
    table._columns_changed([])
    assert set(table.get_selected_file_ids()) == {"a/shared", "b/shared"}
    table._columns_changed(["notes"])
    assert set(table.get_selected_file_ids()) == {"a/shared", "b/shared"}


def test_search_display_metadata_survives_reload_and_column_changes(real_table_widget):
    _module, table = real_table_widget
    _cohort(table)
    table.set_query_metadata(
        {"a/shared": {"neuron_id": "Same name", "subject": "Mouse Alpha"}}
    )
    table.set_query(NeuronQuery(text="same name", search_field="neuron_id"))
    assert table.displayed_file_ids() == ["a/shared"]
    saved = table.export_state()
    table.import_state(saved)
    table._columns_changed([])
    assert table.displayed_file_ids() == ["a/shared"]


def test_query_caches_survive_column_and_sort_changes(real_table_widget):
    module, table = real_table_widget
    _cohort(table)
    table.set_query(NeuronQuery(text="reviewed", search_field="tags"))
    evaluator = table.query_controller._evaluator
    table._columns_changed(["notes"])
    table._table.sortByColumn(module.COL_NOTES, module.Qt.DescendingOrder)
    table._render_query()
    assert table.query_controller._evaluator is evaluator


def test_search_field_regex_and_invalid_pattern_feedback(real_table_widget, qt_app):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    _module, table = real_table_widget
    _cohort(table)
    editor = table.query_editor
    assert editor.search_field.currentData() == "file_id"
    fields = {
        editor.search_field.itemData(i) for i in range(editor.search_field.count())
    }
    assert fields == {
        "file_id",
        "neuron_id",
        "tags",
        "notes",
        "annotations",
    }
    editor.search_field.setCurrentIndex(editor.search_field.findData("notes"))
    editor.regex_checkbox.setChecked(True)
    editor.search.setText(r"^useful\s+trace$")
    QTest.keyClick(editor.search, Qt.Key_Return)
    assert table.displayed_file_ids() == ["a/shared"]
    assert table.query().search_field == "notes"
    assert table.query().search_regex
    saved = json.loads(json.dumps(table.export_state()))
    table.import_state(saved)
    assert editor.search_field.currentData() == "notes"
    assert editor.regex_checkbox.isChecked()
    assert table.displayed_file_ids() == ["a/shared"]
    editor.search.setText("[")
    QTest.keyClick(editor.search, Qt.Key_Return)
    assert "Invalid regular expression" in table._filter_summary_label.text()
    assert table.displayed_file_ids() == []
    assert table.file_ids() == ["a/shared", "b/shared", "c/other"]
    editor.regex_checkbox.setChecked(False)
    assert not table.query_controller.error
    editor.clear_button.click()
    qt_app.processEvents()
    assert len(table.displayed_file_ids()) == 3
    assert editor.search.text() == ""
    assert editor.search_field.currentData() == "file_id"
    assert not editor.regex_checkbox.isChecked()


def test_live_set_keeps_the_field_and_regex_when_the_active_search_changes(
    real_table_widget,
):
    _module, table = real_table_widget
    _cohort(table)
    table.set_query(
        NeuronQuery(text="^reviewed$", search_field="tags", search_regex=True)
    )
    panel = table._sets_panel
    panel.name_edit.setText("Reviewed tags")
    panel.create_set()
    saved_set = table.neuron_sets.sets()[0]
    assert table.set_members(saved_set.set_id) == ("a/shared", "b/shared")
    table.set_query(NeuronQuery(text="artifact", search_field="notes"))
    assert table.displayed_file_ids() == []
    assert table.set_members(saved_set.set_id) == ("a/shared", "b/shared")
    panel.summary_table.selectRow(0)
    panel.load_rule()
    assert table.query_editor.search_field.currentData() == "tags"
    assert table.query_editor.regex_checkbox.isChecked()
    assert set(table.displayed_file_ids()) == {"a/shared", "b/shared"}


def test_group_column_is_retired_but_boolean_query_groups_still_work(real_table_widget):
    _module, table = real_table_widget
    table.import_state(
        {
            "version": 3,
            "entries": [
                {"file_id": "a/shared", "group": "Reference", "tags": ["reviewed"]}
            ],
            "column_visibility": {
                "version": 1,
                "visible": ["group"],
                "known": ["group", "tags", "cluster:legacy"],
            },
        }
    )
    assert table._entries["a/shared"].tags == ("reviewed", "Reference")
    assert table._visible_column_keys == {"tags"}
    assert "group" not in dict(table._column_choices())
    assert not hasattr(_module, "COL_GROUP")
    assert all(
        table.query_editor.search_field.itemData(i) != "group"
        for i in range(table.query_editor.search_field.count())
    )
    table.query_editor.group.add_group_button.click()
    assert isinstance(table.query().root.children[0], QueryGroup)
    assert table.displayed_file_ids() == []
    assert "empty nested" in table.query_controller.error
