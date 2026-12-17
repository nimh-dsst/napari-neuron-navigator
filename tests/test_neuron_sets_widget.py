"""Exercise live set filtering and overlap controls with real Qt widgets."""

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from napari_neuron_navigator.neuron_sets import AnnotationRule
from tests.test_neuron_table_widget import (
    real_table_widget as real_table_widget,  # noqa: PLC0414
)


def _cohort(widget):
    widget.import_state(
        {
            "entries": [
                {"file_id": "a/shared", "tags": ["TH", "CP"]},
                {"file_id": "b/shared", "tags": ["TH"]},
                {"file_id": "c/shared", "tags": ["CP"]},
            ]
        }
    )
    widget._refresh_annotation_filters()


def test_set_view_live_membership_and_show_members_use_whole_cohort(real_table_widget):
    module, widget = real_table_widget
    _cohort(widget)
    widget._sets_section.set_expanded(True)
    assert not widget._sets_panel.isHidden()
    assert not widget._table.isColumnHidden(module.COL_TAGS)
    widget.set_annotation_rule(
        AnnotationRule(tag_filter=("TH",), excluded_tags=("CP",))
    )
    panel = widget._sets_panel
    panel.name_edit.setText("TH without CP")
    panel.create_set()
    item = widget.neuron_sets.sets()[0]
    assert item.rule.members(widget._entries) == ("b/shared",)
    assert panel.summary_table.item(0, 1).text() == "1"

    # The live set updates even when another row filter currently hides members.
    widget.apply_filters(None, heatmap_file_ids=["c/shared"])
    widget._entries["a/shared"].tags = ("TH",)
    widget._refresh_annotation_filters()
    assert panel.summary_table.item(0, 1).text() == "2"
    panel.show_members()
    assert set(widget.displayed_file_ids()) == {"a/shared", "b/shared"}
    assert set(widget.get_selected_file_ids()) == {"a/shared", "b/shared"}
    assert len(widget.file_ids()) == 3

    # Snapshot captures membership for the heatmap, not a dynamic reference.
    requests = []
    widget.set_heatmap_requested.connect(requests.append)
    panel.create_heatmap()
    assert requests[0]["set_id"] == item.set_id
    assert requests[0]["file_ids"] == ["a/shared", "b/shared"]
    widget._entries["b/shared"].tags = ()
    assert requests[0]["file_ids"] == ["a/shared", "b/shared"]


def test_set_state_roundtrip_rules_survive_tag_changes_and_deletion(real_table_widget):
    _module, widget = real_table_widget
    _cohort(widget)
    item = widget.neuron_sets.save("TH", AnnotationRule(tag_filter=("TH",)))
    widget._on_sets_changed()
    state = json.loads(json.dumps(widget.export_state()))
    widget.import_state(state)
    assert widget.neuron_sets.get(item.set_id) == item
    widget._entries["c/shared"].tags = ("TH",)
    assert len(item.rule.members(widget._entries)) == 3
    widget._sets_panel.summary_table.selectRow(0)
    widget._sets_panel.delete_set()
    # Reapplying saved row annotations must not resurrect deleted definitions.
    widget.apply_state(state)
    assert widget.neuron_sets.sets() == ()
    widget.import_state({"entries": []})
    assert widget.neuron_sets.sets() == ()


def test_name_dialog_rejects_blank_names_and_honors_cancel(
    real_table_widget, monkeypatch
):
    from qtpy.QtWidgets import QDialog, QDialogButtonBox

    from napari_neuron_navigator.neuron_sets import require_set_name
    from napari_neuron_navigator.widgets.set_name import SetNameDialog, request_set_name

    _module, widget = real_table_widget
    workflow = SimpleNamespace(validate_set_name=require_set_name)
    dialog = SetNameDialog(widget, workflow)
    try:
        button = dialog.buttons.button(QDialogButtonBox.Ok)
        assert not button.isEnabled()
        dialog.name_edit.setText(" \t ")
        dialog.accept()
        assert dialog.result() != QDialog.Accepted
        assert not button.isEnabled()
        dialog.name_edit.setText("Chosen set")
        assert button.isEnabled()
        dialog.accept()
        assert dialog.result() == QDialog.Accepted
    finally:
        dialog.close()
    monkeypatch.setattr(SetNameDialog, "exec", lambda _: QDialog.Rejected)
    assert request_set_name(widget, workflow) is None


def test_cancel_naming_a_combined_set_does_not_generate_it(
    real_table_widget, monkeypatch
):
    from qtpy.QtCore import QItemSelectionModel

    _module, widget = real_table_widget
    _cohort(widget)
    for name in ("TH", "CP"):
        widget.neuron_sets.save(name, AnnotationRule(tag_filter=(name,)))
    widget._on_sets_changed()
    panel = widget._sets_panel
    selection = panel.summary_table.selectionModel()
    for row in (0, 1):
        selection.select(
            panel.summary_table.model().index(row, 0),
            QItemSelectionModel.Select | QItemSelectionModel.Rows,
        )

    def unexpected(*args, **kwargs):
        pytest.fail("Cancelling the name dialog must not generate a set")

    widget._workflow = SimpleNamespace(store=None, combine_saved_sets=unexpected)
    monkeypatch.setattr(
        "napari_neuron_navigator.widgets.neuron_sets.request_set_name", lambda *_: None
    )
    panel.combine_sets("union")


@pytest.mark.parametrize("direction,accepted", [(0, True), (1, True), (0, False)])
def test_subtraction_control_chooses_direction_and_allows_cancel(
    real_table_widget, monkeypatch, direction, accepted
):
    from qtpy.QtCore import QItemSelectionModel
    from qtpy.QtWidgets import QInputDialog, QPushButton

    _module, widget = real_table_widget
    _cohort(widget)
    left = widget.neuron_sets.save("TH", AnnotationRule(tag_filter=("TH",)))
    right = widget.neuron_sets.save("CP", AnnotationRule(tag_filter=("CP",)))
    widget._on_sets_changed()
    panel = widget._sets_panel
    # Selection order does not choose the subtraction direction.
    selection = panel.summary_table.selectionModel()
    for row in (1, 0):
        selection.select(
            panel.summary_table.model().index(row, 0),
            QItemSelectionModel.Select | QItemSelectionModel.Rows,
        )
    calls, selected, changes = [], [], []
    result = SimpleNamespace(name="Difference 1", members=("b/shared",))

    def combine(items, *, operation, name):
        assert name == "Named difference"
        calls.append((items, operation))
        return result

    widget._workflow = SimpleNamespace(
        store=None, combine_saved_sets=combine, select_saved_set=selected.append
    )
    panel.changed.connect(lambda: changes.append(True))

    def choose(_parent, title, label, choices, current, editable):
        assert title == "Subtract Sets"
        assert "absent from B" in label
        assert choices == ["TH − CP", "CP − TH"]
        assert current == 0 and not editable
        return choices[direction], accepted

    monkeypatch.setattr(QInputDialog, "getItem", choose)
    monkeypatch.setattr(
        "napari_neuron_navigator.widgets.neuron_sets.request_set_name",
        lambda *_: "Named difference",
    )
    button = next(
        b for b in panel.findChildren(QPushButton)
        if b.text() == "Subtract Sets / Create Set"
    )
    button.click()
    if accepted:
        assert calls == [([left, right] if direction == 0 else [right, left], "difference")]
        assert selected == [result]
        assert changes == [True]
        assert "with 1 neuron." in panel.status.text()
    else:
        assert calls == selected == changes == []


@pytest.mark.parametrize("count", [0, 1, 3])
def test_subtraction_requires_two_selected_sets(real_table_widget, monkeypatch, count):
    from qtpy.QtCore import QItemSelectionModel
    from qtpy.QtWidgets import QInputDialog

    _module, widget = real_table_widget
    _cohort(widget)
    for name in ("TH", "CP", "other"):
        widget.neuron_sets.save(name, AnnotationRule(tag_filter=(name,)))
    widget._on_sets_changed()
    panel = widget._sets_panel
    selection = panel.summary_table.selectionModel()
    selection.clearSelection()
    for row in range(count):
        selection.select(
            panel.summary_table.model().index(row, 0),
            QItemSelectionModel.Select | QItemSelectionModel.Rows,
        )

    def unexpected(*_args, **_kwargs):
        pytest.fail("Invalid selection must not open a dialog or publish a set")

    widget._workflow = SimpleNamespace(store=None, combine_saved_sets=unexpected)
    monkeypatch.setattr(QInputDialog, "getItem", unexpected)
    panel.combine_sets("difference")
    assert "Select exactly two" in panel.status.text()


def test_overlap_widget_displays_membership_and_spatial_results(real_table_widget):
    _module, widget = real_table_widget
    _cohort(widget)
    left = widget.neuron_sets.save("TH", AnnotationRule(tag_filter=("TH",)))
    right = widget.neuron_sets.save("CP", AnnotationRule(tag_filter=("CP",)))
    layers = []
    for item, data in ((left, [1, 1, 0, 0]), (right, [0, 1, 1, 0])):
        members = list(item.rule.members(widget._entries))
        layers.append(
            SimpleNamespace(
                name=item.name,
                data=np.array(data).reshape(1, 2, 2),
                metadata={
                    "atlas_name": "test",
                    "mask_query_source": True,
                    "source_file_ids": members,
                    "neuron_set": {**item.to_state(), "file_ids": members},
                },
            )
        )
    overlap_module = importlib.import_module(
        "napari_neuron_navigator.widgets.set_overlap"
    )
    created = []

    def create_mask(mask, sources):
        created.append((mask, sources))
        return SimpleNamespace(name="Intersection")

    panel = overlap_module.SetOverlapWidget(
        widget, lambda: layers, lambda: "test", intersection_mask_creator=create_mask
    )
    assert not panel.create_intersection_button.isEnabled()
    panel.region_combos[0].setCurrentIndex(1)
    assert not panel.create_intersection_button.isEnabled()
    panel.region_combos[1].setCurrentIndex(1)
    assert panel.create_intersection_button.isEnabled()
    # Creation uses the current masks without requiring a previous Compare Sets.
    panel.create_intersection_button.click()
    np.testing.assert_array_equal(created[0][0], np.array([[[0, 1], [0, 0]]]))
    assert created[0][1] == layers
    assert "1 intersecting voxels" in panel.status.text()
    layers[1].data[:] = 0
    panel.create_intersection_button.click()
    assert not created[1][0].any()
    assert "intersection is empty" in panel.status.text()
    layers[1].data[:] = np.array([[[0, 1], [1, 0]]])
    panel.compare()
    assert panel.results.item(2, 1).text() == "1"
    assert panel.results.item(2, 2).text() == "1"
    assert panel.results.item(8, 2).text() == "33.33%"
    widget._entries["c/shared"].tags = ("TH", "CP")
    panel.refresh()
    panel.compare()
    assert "membership has changed" in panel.status.text()
    assert panel.results.item(2, 2).text() == "N/A"
    panel.create_intersection_button.click()
    assert "membership has changed" in panel.status.text()
    assert len(created) == 2
    panel.close()
