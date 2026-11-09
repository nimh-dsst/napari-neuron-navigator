from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from napari_neuron_navigator.analysis.clustering import ClusterResult
from napari_neuron_navigator.cluster_assignments import ClusterAssignmentStore


def _import_neuron_table_module():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "napari_neuron_navigator"
        / "widgets"
        / "neuron_table.py"
    )
    package_name = "napari_neuron_navigator.widgets"
    original_package = sys.modules.get(package_name)
    if original_package is None:
        package = types.ModuleType(package_name)
        package.__path__ = [str(module_path.parent)]
        sys.modules[package_name] = package

    spec = importlib.util.spec_from_file_location(
        "napari_neuron_navigator.widgets.neuron_table",
        module_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["napari_neuron_navigator.widgets.neuron_table"] = module
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop("napari_neuron_navigator.widgets.neuron_table", None)
        if original_package is None:
            sys.modules.pop(package_name, None)


@pytest.fixture
def real_table_widget(monkeypatch):
    """Exercise Qt's real comparisons without importing the napari widget package."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    module = _import_neuron_table_module()
    widget = module.NeuronTableWidget()
    yield module, widget
    widget.close()
    widget.deleteLater()
    app.processEvents()


@pytest.mark.parametrize(
    "file_ids",
    [
        [],
        ["subject-a/shared", "subject-b/shared"],
        [f"subject-{index}/shared" for index in range(20)],
    ],
)
def test_populate_notifies_once_with_the_complete_cohort(real_table_widget, file_ids):
    from qtpy.QtWidgets import QApplication

    _module, widget = real_table_widget
    widget.populate(["previous/shared"])
    widget.select_file_ids(["previous/shared"])
    QApplication.processEvents()
    states = []
    selections = []
    widget.state_changed.connect(
        lambda: states.append(
            (widget.file_ids(), {key: entry.to_state() for key, entry in widget._entries.items()})
        )
    )
    widget.selection_changed.connect(
        lambda selected: selections.append((selected, widget.file_ids()))
    )

    widget.populate(file_ids)
    QApplication.processEvents()

    assert len(states) == 1
    assert states == [
        (widget.file_ids(), {key: entry.to_state() for key, entry in widget._entries.items()})
    ]
    assert set(states[0][0]) == set(file_ids)
    assert set(states[0][1]) == set(file_ids)
    assert selections == [([], widget.file_ids())]
    assert widget.get_selected_file_ids() == []


@pytest.mark.parametrize("sorting_enabled", [False, True])
@pytest.mark.parametrize("signals_blocked", [False, True])
def test_populate_restores_table_state_after_error(
    real_table_widget, monkeypatch, sorting_enabled, signals_blocked
):
    _module, widget = real_table_widget
    widget._table.setSortingEnabled(sorting_enabled)
    widget._table.blockSignals(signals_blocked)
    notifications = []
    widget.state_changed.connect(lambda: notifications.append(True))

    def fail_to_populate_row(*_args):
        raise RuntimeError("Cannot populate row")

    monkeypatch.setattr(widget, "_populate_row", fail_to_populate_row)
    with pytest.raises(RuntimeError, match="Cannot populate row"):
        widget.populate(["subject-a/shared", "subject-b/shared"])

    assert widget._table.isSortingEnabled() == sorting_enabled
    assert widget._table.signalsBlocked() == signals_blocked
    assert notifications == []


@pytest.mark.parametrize("descending", [False, True])
def test_label_sort_after_annotation_preserves_neuron_metadata(
    real_table_widget, descending
) -> None:
    module, widget = real_table_widget
    ranks = [100, 2, 11, 1, 99, 10, 9]
    ranked_ids = {rank: f"subject-{rank}/shared" for rank in ranks}
    widget.populate(["reference", *ranked_ids.values()])
    widget.apply_state(
        {
            "entries": [
                {"file_id": file_id, "notes": f"Notes for {file_id}", "tags": ["keep"]}
                for file_id in widget.file_ids()
            ]
        }
    )
    before = {row["file_id"]: row for row in widget.export_state()["entries"]}
    order = module.Qt.DescendingOrder if descending else module.Qt.AscendingOrder
    widget._table.sortByColumn(module.COL_LABEL, order)
    updates = {
        "reference": module.NeuronMetadataUpdate(group="reference"),
        **{
            file_id: module.NeuronMetadataUpdate(
                label=f"Rank {rank}",
                group="search result",
                tags=("Search filters: none",),
                replace_tag_prefix="Search ",
            )
            for rank, file_id in ranked_ids.items()
        },
    }

    # Repeating annotation must keep the selected sort and row identities.
    for _ in range(2):
        widget.apply_metadata_updates(updates)
        expected = ["reference", *(ranked_ids[rank] for rank in sorted(ranks))]
        assert widget.file_ids() == (expected[::-1] if descending else expected)
        header = widget._table.horizontalHeader()
        assert header.sortIndicatorSection() == module.COL_LABEL
        assert header.sortIndicatorOrder() == order
        for row, file_id in widget._iter_rows_with_file_ids():
            entry = widget._entries[file_id]
            assert widget._table.item(row, module.COL_LABEL).text() == entry.label
            assert widget._table.item(row, module.COL_NOTES).text() == entry.notes
            expected_state = dict(before[file_id])
            expected_state["group"] = updates[file_id].group
            if file_id != "reference":
                expected_state["label"] = updates[file_id].label
                expected_state["tags"] = ["keep", "Search filters: none"]
            assert entry.to_state() == expected_state


def test_label_sort_tracks_edits_restore_and_rebuild(real_table_widget) -> None:
    module, widget = real_table_widget
    widget.import_state(
        {
            "version": 1,
            "entries": [
                {"file_id": "subject-a/shared", "label": "Rank 10", "notes": "A"},
                {"file_id": "subject-b/shared", "label": "Rank 2", "notes": "B"},
                {"file_id": "reference", "label": "Reference", "group": "reference"},
            ],
        }
    )
    widget._table.sortByColumn(module.COL_LABEL, module.Qt.AscendingOrder)
    assert widget.file_ids() == ["subject-b/shared", "subject-a/shared", "reference"]

    # Edit through Qt, as the cell editor does, while Label sorting is active.
    row = widget._file_id_to_row("subject-a/shared")
    item = widget._table.item(row, module.COL_LABEL)
    assert item.flags() & module.Qt.ItemIsEditable
    item.setText("Rank 1")
    assert widget.file_ids() == ["subject-a/shared", "subject-b/shared", "reference"]
    assert widget._entries["subject-a/shared"].label == "Rank 1"
    assert widget._entries["subject-b/shared"].label == "Rank 2"

    restored_entry = widget._entries["subject-a/shared"].to_state()
    restored_entry["label"] = "Rank 100"
    widget.apply_state({"entries": [restored_entry]})
    expected = ["subject-b/shared", "subject-a/shared", "reference"]
    assert widget.file_ids() == expected
    widget.select_file_ids(["subject-a/shared"])
    saved = widget.export_state()
    widget.import_state(saved)
    widget.refresh_cluster_assignments()
    assert widget.file_ids() == expected
    assert widget.export_state() == saved
    assert widget._entries["subject-a/shared"].notes == "A"
    assert widget._entries["subject-b/shared"].notes == "B"


def test_label_sort_does_not_change_other_columns(real_table_widget) -> None:
    module, widget = real_table_widget
    widget.populate(["n2", "n10"])
    updates = {
        file_id: module.NeuronMetadataUpdate(label=label, group=label)
        for file_id, label in [("n2", "Sample 2"), ("n10", "Sample 10")]
    }
    widget.apply_metadata_updates(updates)
    widget._table.sortByColumn(module.COL_LABEL, module.Qt.AscendingOrder)
    assert widget.file_ids() == ["n2", "n10"]
    widget._table.sortByColumn(module.COL_GROUP, module.Qt.AscendingOrder)
    widget.apply_metadata_updates(updates)
    assert widget.file_ids() == ["n10", "n2"]
    assert widget._table.horizontalHeader().sortIndicatorSection() == module.COL_GROUP


def _filtered_fixture(real_table_widget):
    from qtpy.QtWidgets import QApplication

    module, widget = real_table_widget
    widget.import_state(
        {
            "entries": [
                {
                    "file_id": "subject-a/shared",
                    "label": "Rank 2",
                    "tags": ["TH", "keep"],
                    "cluster_id": 1,
                },
                {
                    "file_id": "subject-b/shared",
                    "label": "Rank 2",
                    "tags": ["CP"],
                    "cluster_id": 1,
                },
                {
                    "file_id": "subject-c/shared",
                    "label": "Rank 10",
                    "tags": ["TH"],
                    "cluster_id": 2,
                },
                {"file_id": "unannotated"},
            ]
        }
    )
    QApplication.processEvents()
    return module, widget


def _shown(widget):
    return {
        file_id
        for row, file_id in widget._iter_rows_with_file_ids()
        if not widget._table.isRowHidden(row)
    }


def test_label_tag_selectors_filter_rows_without_modifying_cohort(real_table_widget):
    from qtpy.QtWidgets import QApplication

    module, widget = _filtered_fixture(real_table_widget)
    before = {key: value.to_state() for key, value in widget._entries.items()}
    ids = set(widget.file_ids())
    assert [
        widget.label_filter_combo.itemData(i)
        for i in range(widget.label_filter_combo.count())
    ] == [None, "", "Rank 2", "Rank 10"]
    assert (
        widget.tag_filter_combo.itemText(widget.tag_filter_combo.findData("TH"))
        == "TH (2)"
    )
    widget.label_filter_combo.setCurrentIndex(
        widget.label_filter_combo.findData("Rank 2")
    )
    assert _shown(widget) == {"subject-a/shared", "subject-b/shared"}
    widget.tag_filter_combo.setCurrentIndex(widget.tag_filter_combo.findData("TH"))
    assert _shown(widget) == {"subject-a/shared"}
    assert widget._filter_summary_label.text() == "Showing 1 of 4 neurons"
    widget._table.sortByColumn(module.COL_LABEL, module.Qt.DescendingOrder)
    QApplication.processEvents()
    assert _shown(widget) == {"subject-a/shared"}
    assert set(widget.file_ids()) == ids
    assert {key: value.to_state() for key, value in widget._entries.items()} == before
    widget.clear_annotation_filters()
    assert _shown(widget) == ids
    assert widget._filter_summary_label.text() == "Showing 4 of 4 neurons"


def test_annotation_filters_intersect_cluster_and_manual_heatmap_filters(
    real_table_widget,
):
    module, widget = _filtered_fixture(real_table_widget)
    widget.apply_filters(
        module.ClusterFilterSelection({2}), ["subject-a/shared", "subject-c/shared"]
    )
    widget.tag_filter_combo.setCurrentIndex(widget.tag_filter_combo.findData("TH"))
    assert _shown(widget) == {"subject-c/shared"}
    widget.label_filter_combo.setCurrentIndex(
        widget.label_filter_combo.findData("Rank 2")
    )
    assert _shown(widget) == set()
    widget.clear_annotation_filters()
    assert _shown(widget) == {"subject-c/shared"}
    widget.apply_filters(module.ClusterFilterSelection())
    assert len(_shown(widget)) == 4


def test_annotation_filter_empty_values_and_annotation_updates(real_table_widget):
    from qtpy.QtWidgets import QApplication

    module, widget = _filtered_fixture(real_table_widget)
    widget.label_filter_combo.setCurrentIndex(widget.label_filter_combo.findData(""))
    widget.tag_filter_combo.setCurrentIndex(widget.tag_filter_combo.findData(""))
    assert _shown(widget) == {"unannotated"}
    widget.apply_metadata_updates(
        {
            "unannotated": module.NeuronMetadataUpdate(
                label="New label", tags=("New tag",)
            )
        }
    )
    QApplication.processEvents()
    assert _shown(widget) == set()
    assert widget.label_filter_combo.findData("New label") >= 0
    assert widget.tag_filter_combo.findData("New tag") >= 0
    widget.label_filter_combo.setCurrentIndex(
        widget.label_filter_combo.findData("New label")
    )
    widget.tag_filter_combo.setCurrentIndex(widget.tag_filter_combo.findData("New tag"))
    assert _shown(widget) == {"unannotated"}
    widget.apply_metadata_updates(
        {
            "unannotated": module.NeuronMetadataUpdate(
                label="Edited label", replace_tag_prefix="New "
            )
        }
    )
    QApplication.processEvents()
    assert _shown(widget) == set()
    assert widget.label_filter_combo.currentData() == "New label"
    assert widget.tag_filter_combo.currentData() == "New tag"
    assert widget.label_filter_combo.currentText() == "New label (0)"
    assert widget.tag_filter_combo.currentText() == "New tag (0)"


def test_filter_options_follow_inline_edits_and_new_cohorts_reset_filters(
    real_table_widget,
):
    from qtpy.QtWidgets import QApplication

    module, widget = _filtered_fixture(real_table_widget)
    row = widget._file_id_to_row("subject-a/shared")
    widget._table.item(row, module.COL_TAGS).setText("TH, Added manually")
    QApplication.processEvents()
    assert widget.tag_filter_combo.findData("Added manually") >= 0
    widget.tag_filter_combo.setCurrentIndex(
        widget.tag_filter_combo.findData("Added manually")
    )
    assert _shown(widget) == {"subject-a/shared"}
    widget.remove_file_ids(["subject-a/shared"])
    QApplication.processEvents()
    assert _shown(widget) == set()
    assert widget.tag_filter_combo.currentText() == "Added manually (0)"
    widget.populate(["replacement"])
    QApplication.processEvents()
    assert widget.label_filter_combo.currentData() is None
    assert widget.tag_filter_combo.currentData() is None
    assert widget.tag_filter_combo.findData("Added manually") == -1
    assert _shown(widget) == {"replacement"}
    widget.clear()
    QApplication.processEvents()
    assert widget._filter_summary_label.text() == "Showing 0 of 0 neurons"


def test_filters_notify_selected_cohort_changes_without_selecting_hidden_neurons(
    real_table_widget,
):
    _, widget = _filtered_fixture(real_table_widget)
    widget.select_file_ids(widget.file_ids())
    selections = []
    widget.selection_changed.connect(selections.append)
    widget.tag_filter_combo.setCurrentIndex(widget.tag_filter_combo.findData("TH"))
    assert set(widget.get_selected_file_ids()) == {
        "subject-a/shared",
        "subject-c/shared",
    }
    assert set(selections[-1]) == {"subject-a/shared", "subject-c/shared"}
    widget.clear_annotation_filters()
    assert set(widget.get_selected_file_ids()) == set(widget.file_ids())


@pytest.mark.parametrize("descending", [False, True])
def test_typed_tags_apply_to_sorted_selection_and_persist(
    real_table_widget, descending
):
    module, widget = _filtered_fixture(real_table_widget)
    selected = {"subject-a/shared", "subject-b/shared"}
    order = module.Qt.DescendingOrder if descending else module.Qt.AscendingOrder
    widget._table.sortByColumn(module.COL_TAGS, order)
    widget.select_file_ids(list(selected))
    before = {key: entry.to_state() for key, entry in widget._entries.items()}
    notifications = []
    widget.state_changed.connect(lambda: notifications.append(True))
    widget.tag_entry_input.setText("  Reviewed manually, keep, Reviewed manually, , ")

    for _ in range(2):
        widget.add_tags_button.click()
        for file_id, entry in widget._entries.items():
            expected = dict(before[file_id])
            if file_id in selected:
                expected["tags"] = list(
                    dict.fromkeys([*expected["tags"], "Reviewed manually", "keep"])
                )
            assert entry.to_state() == expected
            row = widget._file_id_to_row(file_id)
            assert widget._table.item(row, module.COL_TAGS).text() == ", ".join(
                expected["tags"]
            )
        assert set(widget.get_selected_file_ids()) == selected
        assert widget._table.horizontalHeader().sortIndicatorSection() == module.COL_TAGS
        assert widget._table.horizontalHeader().sortIndicatorOrder() == order

    assert len(notifications) == 2
    assert not widget._table.isColumnHidden(module.COL_TAGS)
    assert widget._add_tags_status.text() == "Applied tags to 2 selected row(s)."
    assert widget.tag_filter_combo.findData("Reviewed manually") >= 0
    saved = widget.export_state()
    widget.import_state(saved)
    assert widget.export_state() == saved
    assert widget.tag_entry_input.text() == ""
    assert widget._add_tags_status.isHidden()
    assert not widget.add_tags_button.isEnabled()


def test_typed_tags_skip_hidden_and_unselected_rows(real_table_widget):
    _, widget = _filtered_fixture(real_table_widget)
    # Qt can retain hidden selected indexes after filtering.
    widget.select_file_ids(widget.file_ids())
    widget.tag_filter_combo.set_selection("TH")
    widget.tag_action_scope.setCurrentIndex(widget.tag_action_scope.findData("table"))
    widget.tag_entry_input.setText("Reviewed")
    widget.add_tags_button.click()
    for file_id, entry in widget._entries.items():
        assert ("Reviewed" in entry.tags) == (
            file_id in {"subject-a/shared", "subject-c/shared"}
        )
    widget.select_file_ids(["subject-a/shared"])
    widget.tag_entry_input.setText("Follow up")
    widget.add_tags_button.click()
    assert widget._entries["subject-a/shared"].tags[-1] == "Follow up"
    assert "Follow up" not in widget._entries["subject-c/shared"].tags


def test_typed_tags_require_nonempty_input_and_selection(real_table_widget):
    from qtpy.QtTest import QTest

    module, widget = _filtered_fixture(real_table_widget)
    before = {key: entry.to_state() for key, entry in widget._entries.items()}
    widget.tag_entry_input.setText("Reviewed")
    assert not widget.add_tags_button.isEnabled()
    QTest.keyClick(widget.tag_entry_input, module.Qt.Key_Return)
    widget.select_file_ids(["subject-a/shared"])
    assert widget.add_tags_button.isEnabled()
    widget.tag_entry_input.setText(" , , ")
    assert not widget.add_tags_button.isEnabled()
    QTest.keyClick(widget.tag_entry_input, module.Qt.Key_Return)
    assert {key: entry.to_state() for key, entry in widget._entries.items()} == before

    widget.tag_entry_input.setText("Reviewed")
    QTest.keyClick(widget.tag_entry_input, module.Qt.Key_Return)
    assert widget._entries["subject-a/shared"].tags == ("TH", "keep", "Reviewed")
    widget._table.clearSelection()
    assert not widget.add_tags_button.isEnabled()


def test_typed_tags_refresh_filters_when_selection_stops_matching(real_table_widget):
    _, widget = _filtered_fixture(real_table_widget)
    widget.tag_filter_combo.set_selection("")  # No tags.
    widget.select_file_ids(["unannotated"])
    widget.tag_entry_input.setText("Reviewed")
    widget.add_tags_button.click()
    assert widget._entries["unannotated"].tags == ("Reviewed",)
    assert _shown(widget) == set()
    assert widget.get_selected_file_ids() == []
    assert not widget.add_tags_button.isEnabled()
    assert widget.tag_filter_combo.currentText() == "No tags (0)"
    widget.clear_annotation_filters()
    widget.tag_filter_combo.set_selection("Reviewed")
    assert _shown(widget) == {"unannotated"}


def _cluster_tag_fixture(real_table_widget):
    from qtpy.QtWidgets import QApplication

    module, widget = _filtered_fixture(real_table_widget)
    widget.append_file_ids([7])
    earlier = widget._assignment_store.add(
        name="Soma Location 1",
        assignments={
            "subject-a/shared": 1,
            "subject-b/shared": 2,
            "subject-c/shared": 2,
            7: 10,
            "outside-table": 1,
        },
        input_file_ids=[*widget.file_ids(), "outside-table"],
        unassigned_neuron_ids=["unannotated"],
    )
    active = widget._assignment_store.add(
        name="Voxel Correlation 1",
        assignments={
            "subject-a/shared": 2,
            "subject-b/shared": 1,
            "subject-c/shared": 1,
            7: 0,
        },
        input_file_ids=widget.file_ids(),
        unassigned_neuron_ids=["unannotated"],
    )
    widget.refresh_cluster_assignments()
    widget.cluster_tag_column_combo.setCurrentIndex(
        widget.cluster_tag_column_combo.findData(active.assignment_id)
    )
    QApplication.processEvents()
    return module, widget, earlier, active


@pytest.mark.parametrize(
    ("scope", "affected"),
    [
        ("displayed", {"subject-a/shared", "subject-b/shared"}),
        ("selected", {"subject-b/shared"}),
        ("table", {"subject-a/shared", "subject-b/shared", "subject-c/shared"}),
    ],
)
def test_cluster_tags_use_chosen_column_and_scope_preserving_metadata(
    real_table_widget, scope, affected
):
    from qtpy.QtWidgets import QApplication

    module, widget, earlier, active = _cluster_tag_fixture(real_table_widget)
    widget.cluster_tag_column_combo.setCurrentIndex(
        widget.cluster_tag_column_combo.findData(earlier.assignment_id)
    )
    widget.cluster_tag_selector.set_selection(("Cluster 1", "Cluster 2"))
    assert widget.cluster_tag_selector.currentText() == "2 clusters selected"
    assert (
        widget.cluster_tag_selector.itemText(
            widget.cluster_tag_selector.findData("Cluster 1")
        )
        == "Cluster 1 (1)"
    )
    widget._table.sortByColumn(module.COL_TAGS, module.Qt.DescendingOrder)
    QApplication.processEvents()
    widget.select_file_ids(["subject-b/shared", "subject-c/shared"])
    widget.label_filter_combo.setCurrentIndex(
        widget.label_filter_combo.findData("Rank 2")
    )
    widget.tag_action_scope.setCurrentIndex(widget.tag_action_scope.findData(scope))
    before = {fid: entry.to_state() for fid, entry in widget._entries.items()}
    before_assignments = widget._assignment_store.to_state()
    selected = widget.get_selected_file_ids()
    notifications = []
    widget.state_changed.connect(lambda: notifications.append(True))

    for _ in range(2):
        assert widget.tag_cluster_members_button.isEnabled()
        assert f"Will tag {len(affected)} neurons" in widget._cluster_tag_preview.text()
        widget.tag_cluster_members_button.click()
        for fid, entry in widget._entries.items():
            expected = dict(before[fid])
            if fid in affected:
                expected["tags"] = [
                    *expected["tags"],
                    f"Soma Location 1: Cluster {earlier.label_for(fid)}",
                ]
            assert entry.to_state() == expected
        assert widget.get_selected_file_ids() == selected
        assert widget._assignment_store.to_state() == before_assignments
        assert widget._assignment_store.active_assignment_id == active.assignment_id
        assert (
            widget._table.horizontalHeader().sortIndicatorSection() == module.COL_TAGS
        )
        assert (
            widget._table.horizontalHeader().sortIndicatorOrder()
            == module.Qt.DescendingOrder
        )
    assert len(notifications) == 2
    assert not widget._table.isColumnHidden(module.COL_TAGS)
    saved = widget.export_state()
    widget.import_state(saved)
    assert widget.export_state() == saved
    assert widget.cluster_tag_selector.selected_tags() == ()
    assert not widget.tag_cluster_members_button.isEnabled()


def test_cluster_tag_choices_follow_column_switch_and_membership_changes(
    real_table_widget,
):
    from qtpy.QtWidgets import QApplication

    _, widget, earlier, active = _cluster_tag_fixture(real_table_widget)
    assert widget.cluster_tag_column_combo.currentData() == active.assignment_id
    widget.cluster_tag_selector.set_selection(("Cluster 0", "Cluster 1"))
    assert "Voxel Correlation 1: Cluster 0" in widget._cluster_tag_preview.text()
    widget.cluster_tag_column_combo.setCurrentIndex(
        widget.cluster_tag_column_combo.findData(earlier.assignment_id)
    )
    assert widget.cluster_tag_selector.selected_tags() == ()
    assert not widget.tag_cluster_members_button.isEnabled()
    assert [
        widget.cluster_tag_selector.itemData(i)
        for i in range(widget.cluster_tag_selector.count())
    ] == [None, "Cluster 1", "Cluster 2", "Cluster 10"]
    widget.cluster_tag_selector.set_selection(("Cluster 1", "Cluster 2"))
    widget._assignment_store.rename(earlier.assignment_id, "Renamed run")
    widget._assignment_store.set_active(earlier.assignment_id)
    widget.refresh_cluster_assignments()
    assert widget.cluster_tag_selector.selected_tags() == ("Cluster 1", "Cluster 2")
    assert "Renamed run: Cluster 1" in widget._cluster_tag_preview.text()
    # A new run must not silently replace the user's chosen source column.
    widget._assignment_store.add(name="New run", assignments={7: 4}, input_file_ids=[7])
    widget.refresh_cluster_assignments()
    assert widget.cluster_tag_column_combo.currentData() == earlier.assignment_id
    widget.retain_file_ids([7])
    QApplication.processEvents()
    assert widget.cluster_tag_selector.selected_tags() == ()
    assert not widget.tag_cluster_members_button.isEnabled()
    assert widget.cluster_tag_selector.findData("Cluster 10") >= 0


def test_cluster_tagging_handles_no_members_and_legacy_cluster_column(
    real_table_widget,
):
    from qtpy.QtWidgets import QApplication

    _module, widget = real_table_widget
    assert not widget.tag_cluster_members_button.isEnabled()
    assert not widget.cluster_tag_selector.isEnabled()
    widget.populate(["subject-a/shared", "subject-b/shared", "unassigned"])
    # Exercise the existing single Cluster column without named assignments.
    widget._entries["subject-a/shared"].cluster_id = 0
    widget._entries["subject-b/shared"].cluster_id = 2
    widget._replace_entries(widget._entries_in_table_order())
    QApplication.processEvents()
    assert widget.cluster_tag_column_combo.currentText() == "Cluster"
    widget.cluster_tag_selector.set_selection(("Cluster 0",))
    widget.tag_action_scope.setCurrentIndex(
        widget.tag_action_scope.findData("selected")
    )
    assert not widget.tag_cluster_members_button.isEnabled()
    widget._tag_cluster_members()
    assert all(not entry.tags for entry in widget._entries.values())
    widget.select_file_ids(["unassigned"])
    assert not widget.tag_cluster_members_button.isEnabled()
    widget.select_file_ids(["subject-a/shared"])
    widget.tag_cluster_members_button.click()
    assert widget._entries["subject-a/shared"].tags == ("Cluster: Cluster 0",)
    assert widget._entries["subject-b/shared"].tags == ()
    widget.clear()
    QApplication.processEvents()
    assert widget.cluster_tag_selector.selected_tags() == ()
    assert not widget.tag_cluster_members_button.isEnabled()


def test_cluster_tagging_refreshes_tag_filters_and_appends_other_column_tags(
    real_table_widget,
):
    from qtpy.QtWidgets import QApplication

    _, widget, earlier, active = _cluster_tag_fixture(real_table_widget)
    # A selected cluster 0 is a real membership; unassigned is excluded.
    widget.tag_filter_combo.set_selection("")
    widget.cluster_tag_selector.set_selection(("Cluster 0",))
    widget.tag_cluster_members_button.click()
    assert widget._entries[7].tags == ("Voxel Correlation 1: Cluster 0",)
    assert _shown(widget) == {"unannotated"}
    assert not widget.tag_cluster_members_button.isEnabled()
    assert widget.tag_filter_combo.findData("Voxel Correlation 1: Cluster 0") >= 0
    widget.clear_annotation_filters()
    widget.cluster_tag_column_combo.setCurrentIndex(
        widget.cluster_tag_column_combo.findData(earlier.assignment_id)
    )
    widget.cluster_tag_selector.set_selection(("Cluster 10",))
    widget.tag_cluster_members_button.click()
    assert widget._entries[7].tags == (
        "Voxel Correlation 1: Cluster 0",
        "Soma Location 1: Cluster 10",
    )
    # Tags remain a snapshot if the source column is subsequently renamed.
    widget._assignment_store.rename(active.assignment_id, "Renamed voxel run")
    widget.refresh_cluster_assignments()
    QApplication.processEvents()
    assert widget._entries[7].tags[0] == "Voxel Correlation 1: Cluster 0"


def test_multi_tag_selector_search_modes_and_cardinality(real_table_widget):
    _, widget = _filtered_fixture(real_table_widget)
    widget.tag_filter_combo.set_selection(("TH", "CP"))
    assert _shown(widget) == set()  # All checked tags is the default.
    assert widget.tag_filter_combo.currentText() == "2 tags selected"
    widget.tag_match_combo.setCurrentIndex(widget.tag_match_combo.findData("any"))
    assert _shown(widget) == {
        "subject-a/shared",
        "subject-b/shared",
        "subject-c/shared",
    }
    widget.tag_count_combo.setCurrentIndex(widget.tag_count_combo.findData("single"))
    assert _shown(widget) == {"subject-b/shared", "subject-c/shared"}
    widget.tag_count_combo.setCurrentIndex(widget.tag_count_combo.findData("multiple"))
    assert _shown(widget) == {"subject-a/shared"}
    widget.tag_count_combo.setCurrentIndex(0)
    widget.tag_filter_combo.set_selection(("TH", "keep"))
    widget.tag_match_combo.setCurrentIndex(widget.tag_match_combo.findData("exact"))
    assert _shown(widget) == {"subject-a/shared"}
    widget.tag_filter_combo.set_selection(("TH",))
    assert _shown(widget) == {"subject-c/shared"}
    widget.clear_annotation_filters()
    widget.tag_count_combo.setCurrentIndex(widget.tag_count_combo.findData("multiple"))
    assert _shown(widget) == {"subject-a/shared"}


def test_tag_picker_mouse_and_keyboard_keep_multiple_checks(real_table_widget):
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    module, widget = _filtered_fixture(real_table_widget)
    selector = widget.tag_filter_combo
    widget.show()
    selector.showPopup()
    QApplication.processEvents()
    for tag in ("TH", "CP"):
        index = selector.model().index(selector.findData(tag), 0)
        point = selector.view().visualRect(index).center()
        QTest.mouseClick(selector.view().viewport(), module.Qt.LeftButton, pos=point)
    assert set(selector.selected_tags()) == {"TH", "CP"}
    assert selector.view().isVisible()
    QTest.keyClick(selector.view(), module.Qt.Key_Escape)
    assert set(selector.selected_tags()) == {"TH", "CP"}
    assert selector.currentText() == "2 tags selected"
    selector.showPopup()
    QApplication.processEvents()
    selector.view().setCurrentIndex(selector.model().index(selector.findData("CP"), 0))
    QTest.keyClick(selector.view(), module.Qt.Key_Space)
    assert selector.selected_tags() == ("TH",)
    selector.hidePopup()
    selector.set_selection("")
    assert selector.selected_tags() == ()
    assert _shown(widget) == {"unannotated"}


@pytest.mark.parametrize(
    ("scope", "affected"),
    [
        ("displayed", {"subject-a/shared"}),
        ("selected", {"subject-c/shared"}),
        ("table", {"subject-a/shared", "subject-c/shared"}),
    ],
)
def test_delete_tags_scope_and_undo_preserve_other_metadata(
    real_table_widget, scope, affected
):
    from qtpy.QtWidgets import QApplication

    module, widget = _filtered_fixture(real_table_widget)
    before = {key: entry.to_state() for key, entry in widget._entries.items()}
    widget.tag_filter_combo.set_selection("TH")
    if scope == "selected":
        widget.select_file_ids(["subject-c/shared"])
    else:
        widget.label_filter_combo.setCurrentIndex(
            widget.label_filter_combo.findData("Rank 2")
        )
    widget.tag_action_scope.setCurrentIndex(widget.tag_action_scope.findData(scope))
    widget.delete_tags_button.click()
    assert set(widget.file_ids()) == set(before)
    for file_id, entry in widget._entries.items():
        expected = dict(before[file_id])
        if file_id in affected:
            expected["tags"] = [tag for tag in expected["tags"] if tag != "TH"]
        assert entry.to_state() == expected
    assert widget.undo_tags_button.isEnabled()
    # Undo restores deleted tags without losing a tag added since deletion.
    changed_id = min(affected)
    widget.apply_metadata_updates(
        {changed_id: module.NeuronMetadataUpdate(tags=("New after deletion",))}
    )
    widget.undo_tags_button.click()
    for file_id in before:
        expected_tags = set(before[file_id]["tags"])
        if file_id == changed_id:
            expected_tags.add("New after deletion")
        assert set(widget._entries[file_id].tags) == expected_tags
    assert not widget.undo_tags_button.isEnabled()
    QApplication.processEvents()
    assert "Restored deleted tags" in widget._tag_action_status.text()


def test_tag_deletion_removes_exact_names_and_resets_undo_on_replacement(
    real_table_widget,
):
    from qtpy.QtWidgets import QApplication

    module, widget = _filtered_fixture(real_table_widget)
    widget.apply_metadata_updates(
        {"subject-a/shared": module.NeuronMetadataUpdate(tags=("TH ipsilateral",))}
    )
    QApplication.processEvents()
    widget.tag_filter_combo.set_selection(("TH", "keep"))
    widget.tag_action_scope.setCurrentIndex(widget.tag_action_scope.findData("table"))
    widget.delete_tags_button.click()
    assert widget._entries["subject-a/shared"].tags == ("TH ipsilateral",)
    assert widget._entries["subject-c/shared"].tags == ()
    assert widget._entries["subject-b/shared"].tags == ("CP",)
    assert set(widget.tag_filter_combo.selected_tags()) == {"TH", "keep"}
    widget.populate(["new-source"])
    QApplication.processEvents()
    assert not widget.undo_tags_button.isEnabled()
    widget._undo_tag_deletion()
    assert widget._entries["new-source"].tags == ()


def test_tag_color_combinations_legend_and_saved_state(real_table_widget):
    from qtpy.QtWidgets import QApplication

    module, widget = _filtered_fixture(real_table_widget)
    widget.append_file_ids(["same-tags"])
    widget.apply_metadata_updates(
        {"same-tags": module.NeuronMetadataUpdate(tags=("keep", "TH"))}
    )
    QApplication.processEvents()
    before = {key: value.to_state() for key, value in widget._entries.items()}
    emitted = []
    widget.colors_changed.connect(emitted.append)
    widget.tag_action_scope.setCurrentIndex(widget.tag_action_scope.findData("table"))
    widget.color_tags_button.click()
    assert widget.get_color("subject-a/shared") == widget.get_color("same-tags")
    assert widget.get_color("subject-a/shared") != widget.get_color("subject-c/shared")
    assert widget.get_color("unannotated") == module.GRAY_RGBA
    assert widget._tag_color_legend.rowCount() == 4
    assert emitted
    for file_id, entry in widget._entries.items():
        expected = dict(before[file_id], color=entry.color)
        assert entry.to_state() == expected
    saved = widget.export_state()
    widget.import_state(saved)
    assert widget.export_state() == saved


def test_chosen_tag_color_applies_only_to_scope_and_cancel_is_noop(
    real_table_widget, monkeypatch
):
    from qtpy.QtGui import QColor

    module, widget = _filtered_fixture(real_table_widget)
    before = widget.get_full_color_map()
    widget.tag_filter_combo.set_selection("TH")
    widget.label_filter_combo.setCurrentIndex(
        widget.label_filter_combo.findData("Rank 2")
    )
    chosen = QColor.fromRgbF(0.2, 0.4, 0.6, 1.0)
    monkeypatch.setattr(module.QColorDialog, "getColor", lambda *_: chosen)
    widget.set_tag_color_button.click()
    expected = [chosen.redF(), chosen.greenF(), chosen.blueF(), chosen.alphaF()]
    assert widget.get_color("subject-a/shared") == expected
    for file_id in set(before) - {"subject-a/shared"}:
        assert widget.get_color(file_id) == before[file_id]
    before_cancel = widget.get_full_color_map()
    monkeypatch.setattr(module.QColorDialog, "getColor", lambda *_: QColor())
    widget.set_tag_color_button.click()
    assert widget.get_full_color_map() == before_cancel


class _DummySignal:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def emit(self, *args) -> None:
        self.calls.append(args)


class _DummyItem:
    def __init__(self, file_id, user_role) -> None:
        self._file_id = file_id
        self._user_role = user_role

    def data(self, role):
        return self._file_id if role == self._user_role else None

    def text(self) -> str:
        return str(self._file_id)


class _DummyIndex:
    def __init__(self, row: int, column: int = 0) -> None:
        self._row = int(row)
        self._column = int(column)

    def row(self) -> int:
        return self._row

    def column(self) -> int:
        return self._column


class _DummyModel:
    def index(self, row: int, column: int) -> _DummyIndex:
        return _DummyIndex(row, column)


class _DummyItemSelection:
    def __init__(self) -> None:
        self.ranges: list[tuple[int, int]] = []

    def select(self, top_left: _DummyIndex, bottom_right: _DummyIndex) -> None:
        self.ranges.append((top_left.row(), bottom_right.row()))


class _DummyItemSelectionModel:
    ClearAndSelect = 1
    Rows = 2

    def __init__(self, table: _DummyTable) -> None:
        self._table = table

    def select(self, selection: _DummyItemSelection, _flags: int) -> None:
        self._table._selected_rows.clear()
        for start, stop in selection.ranges:
            self._table._selected_rows.update(range(start, stop + 1))


class _DummyTable:
    def __init__(
        self,
        file_ids: list[object],
        user_role,
        neuron_id_column: int,
    ) -> None:
        self._file_ids = list(file_ids)
        self._user_role = user_role
        self._neuron_id_column = neuron_id_column
        self._sorting_enabled = True
        self._signals_blocked = False
        self.sort_calls: list[tuple[int, object]] = []
        self.hidden_rows: dict[int, bool] = {}
        self._selected_rows: set[int] = set()
        self._column_count = 7
        self.headers: list[str] = []
        self.resize_calls: list[tuple[int, object]] = []
        self.hidden_columns: dict[int, bool] = {}

    def rowCount(self) -> int:
        return len(self._file_ids)

    def state(self):
        from qtpy.QtWidgets import QAbstractItemView

        return QAbstractItemView.NoState

    def columnCount(self) -> int:
        return self._column_count

    def setColumnCount(self, count: int) -> None:
        self._column_count = int(count)

    def setHorizontalHeaderLabels(self, headers: list[str]) -> None:
        self.headers = list(headers)

    def horizontalHeader(self):
        return self

    def setSectionResizeMode(self, column: int, mode) -> None:
        self.resize_calls.append((int(column), mode))

    def setColumnHidden(self, column: int, hidden: bool) -> None:
        self.hidden_columns[int(column)] = bool(hidden)

    def model(self) -> _DummyModel:
        return _DummyModel()

    def selectionModel(self) -> _DummyItemSelectionModel:
        return _DummyItemSelectionModel(self)

    def selectedIndexes(self) -> list[_DummyIndex]:
        return [_DummyIndex(row) for row in sorted(self._selected_rows)]

    def item(self, row: int, column: int):
        if column != self._neuron_id_column:
            return None
        if row < 0 or row >= len(self._file_ids):
            return None
        return _DummyItem(self._file_ids[row], self._user_role)

    def isSortingEnabled(self) -> bool:
        return self._sorting_enabled

    def setSortingEnabled(self, enabled: bool) -> None:
        self._sorting_enabled = bool(enabled)

    def blockSignals(self, blocked: bool) -> bool:
        previous = self._signals_blocked
        self._signals_blocked = bool(blocked)
        return previous

    def clearSelection(self) -> None:
        self._selected_rows.clear()

    def clearContents(self) -> None:
        self._file_ids = []
        self._selected_rows.clear()

    def setRowCount(self, count: int) -> None:
        if count <= 0:
            self._file_ids = []
            self._selected_rows.clear()
            return
        if len(self._file_ids) < count:
            self._file_ids.extend([None] * (count - len(self._file_ids)))
        else:
            self._file_ids = self._file_ids[:count]
            self._selected_rows = {
                row for row in self._selected_rows if row < len(self._file_ids)
            }

    def set_file_id(self, row: int, file_id: object) -> None:
        self._file_ids[row] = file_id

    def sortByColumn(self, column: int, order) -> None:
        self.sort_calls.append((column, order))

    def setRowHidden(self, row: int, hidden: bool) -> None:
        self.hidden_rows[int(row)] = bool(hidden)

    def isRowHidden(self, row: int) -> bool:
        return self.hidden_rows.get(int(row), False)


def _make_widget(module, entries_by_file_id: dict[object, object]):
    widget = module.NeuronTableWidget.__new__(module.NeuronTableWidget)
    widget._entries = dict(entries_by_file_id)
    widget._table = _DummyTable(
        list(entries_by_file_id.keys()),
        module.Qt.UserRole,
        module.COL_NEURON_ID,
    )
    widget.selection_changed = _DummySignal()
    widget.state_changed = _DummySignal()
    widget.preferred_height_row_counts = []

    def _refresh_preferred_height(*, visible_row_count=None) -> None:
        widget.preferred_height_row_counts.append(visible_row_count)

    widget._refresh_preferred_height = _refresh_preferred_height

    def _populate_row(row: int, entry) -> None:
        widget._table.set_file_id(row, entry.file_id)

    widget._populate_row = _populate_row
    return widget


def test_preferred_visible_row_count_grows_and_caps() -> None:
    module = _import_neuron_table_module()

    assert module._preferred_visible_row_count(0) == 4
    assert module._preferred_visible_row_count(3) == 4
    assert module._preferred_visible_row_count(12) == 12
    assert module._preferred_visible_row_count(20) == 20
    assert module._preferred_visible_row_count(200) == 20


def test_preferred_visible_row_count_is_stable_in_fixed_mode() -> None:
    module = _import_neuron_table_module()

    assert module._preferred_visible_row_count(0, adaptive=False) == 8
    assert module._preferred_visible_row_count(200, adaptive=False) == 8


def test_set_adaptive_height_enabled_refreshes_the_viewport() -> None:
    module = _import_neuron_table_module()
    widget = module.NeuronTableWidget.__new__(module.NeuronTableWidget)
    refresh_calls = []
    widget._refresh_preferred_height = lambda: refresh_calls.append(True)

    widget.set_adaptive_height_enabled(False)

    assert widget._adaptive_height_enabled is False
    assert refresh_calls == [True]


def test_neuron_table_populate_uses_file_ids_without_subject_values() -> None:
    module = _import_neuron_table_module()
    widget = _make_widget(module, {})

    widget.populate([1, "n2"])

    assert widget.file_ids() == [1, "n2"]
    assert list(widget._entries) == [1, "n2"]
    assert all(not hasattr(entry, "subject") for entry in widget._entries.values())


def test_neuron_table_focused_views_show_the_requested_columns() -> None:
    module = _import_neuron_table_module()
    store = ClusterAssignmentStore()
    store.add(
        name="Soma Location 1",
        assignments={"n1": 1},
        input_file_ids=["n1"],
    )
    store.add(
        name="Voxel Correlation 1",
        assignments={"n1": 2},
        input_file_ids=["n1"],
    )
    widget = _make_widget(
        module,
        {"n1": module.NeuronEntry(file_id="n1")},
    )
    widget._assignment_store = store
    widget._cluster_column_by_id = {}
    widget._configure_cluster_columns()

    expected_headers = {
        "default": [
            "Neuron Name",
            "Soma Location 1",
            "Voxel Correlation 1 (active)",
            "Color",
        ],
        "notes": [
            "Neuron Name",
            "Notes",
            "Soma Location 1",
            "Voxel Correlation 1 (active)",
            "Color",
        ],
        "visibility": [
            "Vis",
            "Added",
            "Heatmap",
            "Neuron Name",
            "Color",
        ],
        "label": [
            "Neuron Name",
            "Label",
            "Group",
            "Tags",
            "Soma Location 1",
            "Voxel Correlation 1 (active)",
            "Color",
        ],
        "sets": [
            "Neuron Name",
            "Label",
            "Tags",
            "Soma Location 1",
            "Voxel Correlation 1 (active)",
            "Color",
        ],
        "full": [
            "Vis",
            "Added",
            "Heatmap",
            "Neuron Name",
            "Label",
            "Group",
            "Tags",
            "Notes",
            "Soma Location 1",
            "Voxel Correlation 1 (active)",
            "Color",
        ],
    }

    assert [
        definition[0] for definition in module._TABLE_VIEW_DEFINITIONS.values()
    ] == ["Default", "Notes", "Visibility", "Label", "Sets", "Full"]
    for view_key, expected in expected_headers.items():
        widget._current_table_view = view_key
        widget._apply_table_view()
        visible_headers = [
            header
            for column, header in enumerate(widget._table.headers)
            if not widget._table.hidden_columns[column]
        ]
        assert visible_headers == expected


def test_neuron_table_retain_file_ids_preserves_survivor_state() -> None:
    module = _import_neuron_table_module()
    entry_a = module.NeuronEntry(
        file_id="n1",
        color=[0.1, 0.2, 0.3, 1.0],
        cluster_id=7,
        visible=False,
        added_to_scene=True,
        heatmap_layer_names=("alpha Heatmap",),
    )
    entry_b = module.NeuronEntry(file_id="n2")
    entry_c = module.NeuronEntry(
        file_id="n3",
        cluster_id=3,
    )
    widget = _make_widget(
        module,
        {"n1": entry_a, "n2": entry_b, "n3": entry_c},
    )

    widget.retain_file_ids(["n1", "n3"])

    assert widget.file_ids() == ["n1", "n3"]
    assert widget.get_color("n1") == [0.1, 0.2, 0.3, 1.0]
    assert widget.get_cluster_map() == {"n1": 7, "n3": 3}
    assert widget.get_visibility_map() == {"n1": False, "n3": True}
    assert widget.summary().table_count == 2
    assert widget.summary().added_count == 1
    assert widget.summary().visible_count == 1
    assert widget.available_cluster_ids() == [3, 7]
    assert widget._entries["n1"].heatmap_layer_names == ("alpha Heatmap",)
    assert widget.selection_changed.calls == [([],)]
    assert len(widget.state_changed.calls) == 1


def test_neuron_table_remove_file_ids_preserves_remaining_entry_state() -> None:
    module = _import_neuron_table_module()
    entry_a = module.NeuronEntry(file_id="n1")
    entry_b = module.NeuronEntry(
        file_id="n2",
        color=[0.6, 0.4, 0.2, 1.0],
        cluster_id=5,
        visible=False,
        added_to_scene=True,
    )
    entry_c = module.NeuronEntry(file_id="n3")
    widget = _make_widget(
        module,
        {"n1": entry_a, "n2": entry_b, "n3": entry_c},
    )

    widget.remove_file_ids(["n1", "n3"])

    assert widget.file_ids() == ["n2"]
    assert widget.get_color("n2") == [0.6, 0.4, 0.2, 1.0]
    assert widget.get_visibility_map() == {"n2": False}
    assert widget.summary().table_count == 1
    assert widget.summary().added_count == 1
    assert widget.summary().visible_count == 0
    assert widget.available_cluster_ids() == [5]
    assert widget.selection_changed.calls == [([],)]
    assert len(widget.state_changed.calls) == 1


def test_neuron_table_append_file_ids_preserves_state_and_deduplicates() -> None:
    module = _import_neuron_table_module()
    module.QItemSelection = _DummyItemSelection
    module.QItemSelectionModel = _DummyItemSelectionModel
    entry = module.NeuronEntry(
        file_id="n1",
        color=[0.1, 0.2, 0.3, 1.0],
        cluster_id=4,
        visible=False,
        added_to_scene=True,
        heatmap_layer_names=("n1 Heatmap",),
        label="keep",
        notes="preserve",
    )
    widget = _make_widget(module, {"n1": entry})
    widget._table._selected_rows = {0}

    summary = widget.append_file_ids(["n1", "n2", "n2", "n3"])

    assert summary.added_file_ids == ("n2", "n3")
    assert summary.already_present_file_ids == ("n1",)
    assert widget.file_ids() == ["n1", "n2", "n3"]
    assert widget._entries["n1"] is entry
    assert widget._entries["n1"].color == [0.1, 0.2, 0.3, 1.0]
    assert widget._entries["n1"].visible is False
    assert widget._entries["n1"].heatmap_layer_names == ("n1 Heatmap",)
    assert widget._entries["n1"].label == "keep"
    assert widget._entries["n1"].notes == "preserve"
    assert widget.get_selected_file_ids() == ["n1"]


def test_apply_metadata_updates_replaces_only_managed_search_tags() -> None:
    module = _import_neuron_table_module()
    entry = module.NeuronEntry(
        file_id="n1",
        color=[0.1, 0.2, 0.3, 1.0],
        visible=False,
        label="old",
        group="old group",
        tags=("keep", "Search filters: old"),
        notes="preserve",
    )
    widget = _make_widget(module, {"n1": entry})
    cell_updates = []
    widget._set_text_cell = lambda row, column, text, *, editable: cell_updates.append(
        (row, column, text, editable)
    )

    summary = widget.apply_metadata_updates(
        {
            "n1": module.NeuronMetadataUpdate(
                label="Rank 1",
                group="search result",
                tags=("Search scope: Current Table", "Search filters: none"),
                replace_tag_prefix="Search ",
            ),
            "missing": module.NeuronMetadataUpdate(group="reference"),
        }
    )

    assert summary.updated_file_ids == ("n1",)
    assert summary.missing_file_ids == ("missing",)
    assert entry.label == "Rank 1"
    assert entry.group == "search result"
    assert entry.tags == (
        "keep",
        "Search scope: Current Table",
        "Search filters: none",
    )
    assert entry.notes == "preserve"
    assert entry.color == [0.1, 0.2, 0.3, 1.0]
    assert entry.visible is False
    assert len(cell_updates) == 3
    assert len(widget.state_changed.calls) == 1


def test_neuron_table_sort_by_cluster_delegates_to_cluster_column_sort() -> None:
    module = _import_neuron_table_module()
    widget = _make_widget(
        module,
        {
            "n1": module.NeuronEntry(file_id="n1", cluster_id=2),
            "n2": module.NeuronEntry(file_id="n2", cluster_id=1),
        },
    )

    widget.sort_by_cluster()

    assert widget._table.sort_calls == [(module.COL_CLUSTER, module.Qt.AscendingOrder)]


def test_update_cluster_assignments_clears_unassigned_rows() -> None:
    module = _import_neuron_table_module()
    widget = _make_widget(
        module,
        {
            "n1": module.NeuronEntry(file_id="n1", cluster_id=9),
            "n2": module.NeuronEntry(file_id="n2", cluster_id=8),
            "n3": module.NeuronEntry(file_id="n3", cluster_id=7),
        },
    )
    cluster_cells: list[tuple[int, int | None]] = []
    widget._set_cluster_cell = lambda row, cluster_id: cluster_cells.append(
        (row, cluster_id)
    )
    result = ClusterResult(
        correlation_matrix=np.eye(1, dtype=np.float32),
        distance_matrix=np.zeros((1, 1), dtype=np.float32),
        linkage_matrix=np.empty((0, 4), dtype=np.float64),
        neuron_ids=["n1"],
        reorder_indices=np.array([0], dtype=np.intp),
        labels=np.array([2], dtype=np.int32),
        unassigned_neuron_ids=["n2"],
    )

    widget.update_cluster_assignments(result)

    assert widget._entries["n1"].cluster_id == 2
    assert widget._entries["n2"].cluster_id is None
    assert widget._entries["n3"].cluster_id == 7
    assert cluster_cells == [(1, None), (0, 2)]
    assert len(widget.state_changed.calls) == 1


def test_neuron_table_set_heatmap_layer_names_updates_entries_with_string_fallback() -> (
    None
):
    module = _import_neuron_table_module()
    widget = _make_widget(
        module,
        {
            1: module.NeuronEntry(file_id=1),
            "n2": module.NeuronEntry(file_id="n2"),
        },
    )
    heatmap_cells: list[tuple[int, tuple[str, ...]]] = []
    widget._set_heatmap_cell = lambda row, layer_names: heatmap_cells.append(
        (row, tuple(layer_names))
    )

    widget.set_heatmap_layers_by_file_id(
        {
            "1": ["alpha Heatmap", "beta Heatmap"],
        }
    )

    assert widget._entries[1].heatmap_layer_names == (
        "alpha Heatmap",
        "beta Heatmap",
    )
    assert widget._entries["n2"].heatmap_layer_names == ()
    assert heatmap_cells == [
        (0, ("alpha Heatmap", "beta Heatmap")),
        (1, ()),
    ]
    assert len(widget.state_changed.calls) == 1


def test_neuron_table_export_state_includes_label_schema_fields() -> None:
    module = _import_neuron_table_module()
    widget = _make_widget(
        module,
        {
            "n1": module.NeuronEntry(
                file_id="n1",
                color=[0.1, 0.2, 0.3, 1.0],
                cluster_id=4,
                visible=False,
                label="projection",
                group="A",
                tags=("axon", "reviewed"),
                notes="keep",
            )
        },
    )

    state = widget.export_state()

    assert state["entries"] == [
        {
            "file_id": "n1",
            "color": [0.1, 0.2, 0.3, 1.0],
            "cluster_id": 4,
            "visible": False,
            "added_to_scene": False,
            "heatmap_layer_names": [],
            "label": "projection",
            "group": "A",
            "tags": ["axon", "reviewed"],
            "notes": "keep",
        }
    ]


def test_neuron_table_apply_state_restores_matching_label_fields() -> None:
    module = _import_neuron_table_module()
    widget = _make_widget(
        module,
        {
            "n1": module.NeuronEntry(file_id="n1"),
            "n2": module.NeuronEntry(file_id="n2"),
        },
    )
    widget._update_visibility_checkbox = lambda row, visible: None
    widget._update_color_swatch_for_row = lambda row, color: None
    widget._set_cluster_cell = lambda row, cluster_id: None
    widget._set_text_cell = lambda row, column, text, editable: None
    widget.colors_changed = _DummySignal()
    widget.visibility_changed = _DummySignal()

    widget.apply_state(
        {
            "entries": [
                {
                    "file_id": "n1",
                    "subject": "legacy-subject-is-ignored",
                    "label": "projection",
                    "group": "A",
                    "tags": ["axon"],
                    "notes": "keep",
                    "cluster_id": 9,
                    "visible": False,
                    "color": [0.9, 0.8, 0.7, 1.0],
                }
            ]
        }
    )

    entry = widget._entries["n1"]
    assert entry.label == "projection"
    assert entry.group == "A"
    assert entry.tags == ("axon",)
    assert entry.notes == "keep"
    assert entry.cluster_id == 9
    assert entry.visible is False
    assert entry.color == [0.9, 0.8, 0.7, 1.0]
    assert widget._entries["n2"].label == ""


def test_neuron_table_apply_filters_intersects_cluster_and_heatmap_filters() -> None:
    module = _import_neuron_table_module()
    widget = _make_widget(
        module,
        {
            "n1": module.NeuronEntry(file_id="n1", cluster_id=1),
            "n2": module.NeuronEntry(file_id="n2", cluster_id=1),
            "n3": module.NeuronEntry(file_id="n3", cluster_id=2),
        },
    )

    widget.apply_filters(module.ClusterFilterSelection({1}), ["n2", "n3"])

    assert widget._table.hidden_rows == {
        0: True,
        1: False,
        2: True,
    }
    assert widget.preferred_height_row_counts == [1]


def test_neuron_table_apply_filters_manual_heatmap_uses_string_fallback() -> None:
    module = _import_neuron_table_module()
    widget = _make_widget(
        module,
        {
            1: module.NeuronEntry(file_id=1),
            "n2": module.NeuronEntry(file_id="n2"),
        },
    )

    widget.apply_filters(module.ClusterFilterSelection(), ["1"])

    assert widget._table.hidden_rows == {
        0: False,
        1: True,
    }
    assert widget.preferred_height_row_counts == [1]


def test_neuron_table_select_file_ids_selects_multiple_visible_rows_once() -> None:
    module = _import_neuron_table_module()
    module.QItemSelection = _DummyItemSelection
    module.QItemSelectionModel = _DummyItemSelectionModel
    widget = _make_widget(
        module,
        {
            "n1": module.NeuronEntry(file_id="n1"),
            "n2": module.NeuronEntry(file_id="n2"),
            "n3": module.NeuronEntry(file_id="n3"),
        },
    )
    widget._table.setRowHidden(1, True)

    widget.select_file_ids(["n1", "n2", "n3", "n1", "missing"])

    assert widget.get_selected_file_ids() == ["n1", "n3"]
    assert widget.selection_changed.calls == [(["n1", "n3"],)]


def test_neuron_table_selected_file_ids_excludes_rows_hidden_after_selection() -> None:
    module = _import_neuron_table_module()
    widget = _make_widget(
        module,
        {
            "n1": module.NeuronEntry(file_id="n1"),
            "n2": module.NeuronEntry(file_id="n2"),
        },
    )
    widget._table._selected_rows = {0, 1}
    widget._table.setRowHidden(0, True)

    assert widget.get_selected_file_ids() == ["n2"]


def test_neuron_table_named_assignment_columns_preserve_prior_run_and_active_map() -> (
    None
):
    module = _import_neuron_table_module()
    store = ClusterAssignmentStore()
    first = store.add(
        name="Soma Location 1",
        assignments={"n1": 1, "n2": 2, "n3": 2},
        input_file_ids=["n1", "n2", "n3"],
    )
    store.add(
        name="Voxel Correlation 1",
        assignments={"n2": 1, "n3": 2},
        input_file_ids=["n2", "n3"],
        parent_assignment_id=first.assignment_id,
        parent_cluster_ids=[2],
    )
    widget = _make_widget(
        module,
        {
            "n1": module.NeuronEntry(file_id="n1"),
            "n2": module.NeuronEntry(file_id="n2"),
            "n3": module.NeuronEntry(file_id="n3"),
        },
    )
    widget._assignment_store = store
    widget._cluster_column_by_id = {}

    widget.refresh_cluster_assignments()
    widget.sort_by_cluster()

    assert widget._table.headers[8:] == [
        "Soma Location 1",
        "Voxel Correlation 1 (active)",
        "Color",
    ]
    assert widget.get_cluster_map() == {"n1": None, "n2": 1, "n3": 2}
    assert widget._table.sort_calls[-1] == (9, module.Qt.AscendingOrder)
    state = widget.export_state()
    assert state["version"] == 2
    assert len(state["cluster_assignments"]["sets"]) == 2
