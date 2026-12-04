"""Named cluster queries remain explicit while the active run changes."""

from types import SimpleNamespace

import numpy as np
import pytest

from napari_neuron_navigator.neuron_query import NeuronQuery, QueryCondition, QueryGroup


@pytest.fixture
def filter_owner(qt_app, viewer_model, monkeypatch, recipe_project):
    from napari_neuron_navigator.widgets.neuron_viewer import NeuronViewerWidget

    monkeypatch.setattr(
        NeuronViewerWidget, "_start_cached_template_autoload", lambda *_: None
    )
    owner = NeuronViewerWidget(viewer_model)
    recipe_project(owner)
    owner._neuron_table.populate(
        ["subject-a/shared", "subject-b/shared", "subject-c/shared", "unassigned"]
    )
    qt_app.processEvents()
    try:
        yield owner
    finally:
        owner._on_neuron_viewer_destroyed()
        owner.close()
        owner.deleteLater()
        qt_app.processEvents()


def _publish(owner, name, assignments):
    result = SimpleNamespace(
        neuron_ids=list(assignments), labels=np.array(list(assignments.values()))
    )
    table_ids = owner._neuron_table.file_ids()
    assignment = owner._cluster_assignment_store.add(
        name=name,
        assignments=assignments,
        input_file_ids=table_ids,
        unassigned_neuron_ids=[fid for fid in table_ids if fid not in assignments],
        runtime_result=result,
    )
    owner._on_cluster_colors_updated(result, {})
    return assignment


def _shown(owner):
    return set(owner._neuron_table.displayed_file_ids())


def test_new_runs_and_active_switching_preserve_the_named_query(filter_owner, qt_app):
    owner = filter_owner
    first = _publish(owner, "Soma", {"subject-a/shared": 1, "subject-b/shared": 2})
    table = owner._neuron_table
    query = NeuronQuery(
        QueryGroup(
            "all", (QueryCondition("cluster", "in", ("1",), first.assignment_id),)
        )
    )
    table.set_query(query)
    second = _publish(owner, "Voxel", {"subject-a/shared": 2, "subject-b/shared": 1})
    for assignment in (first, second, first, second):
        owner._cluster_assignment_combo.setCurrentIndex(
            owner._cluster_assignment_combo.findData(assignment.assignment_id)
        )
        qt_app.processEvents()
        assert _shown(owner) == {"subject-a/shared"}
        assert table.query() == query
    owner._cluster_assignment_store.rename(first.assignment_id, "Renamed Soma")
    owner._refresh_cluster_assignment_controls()
    assert _shown(owner) == {"subject-a/shared"}
    assert len(table.file_ids()) == 4
    assert not hasattr(owner, "_cluster_filter_combo")


def test_multiselect_bulk_deselection_and_unclustered_use_real_mouse(qt_app):
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest

    from napari_neuron_navigator.widgets.neuron_query import MultiSelect

    picker = MultiSelect()
    picker.set_options(
        [("0", "Cluster 0"), ("2", "Cluster 2"), ("unclustered", "Unclustered")],
        aggregate=True,
    )
    picker.set_selection(("0", "2"))
    picker.show()
    picker.menu().popup(picker.mapToGlobal(QPoint(0, picker.height())))
    qt_app.processEvents()

    def click(value):
        item = next(
            picker.items.item(i)
            for i in range(picker.items.count())
            if picker.items.item(i).data(Qt.UserRole) == value
        )
        rect = picker.items.visualItemRect(item)
        QTest.mouseClick(
            picker.items.viewport(),
            Qt.LeftButton,
            pos=QPoint(rect.left() + 9, rect.center().y()),
        )

    try:
        click("__all_clusters__")
        assert picker.selection() == ()
        assert picker.menu().isVisible()
        click("unclustered")
        click("__all_clusters__")
        assert set(picker.selection()) == {"0", "2", "unclustered"}
        click("__all_clusters__")
        assert picker.selection() == ("unclustered",)
        QTest.keyClick(picker.menu(), Qt.Key_Escape)
    finally:
        picker.menu().hide()
        picker.close()
        picker.deleteLater()
        qt_app.processEvents()


def test_empty_assignment_query_stays_empty_and_assigned_condition_is_live(
    filter_owner,
):
    owner = filter_owner
    empty = _publish(owner, "Empty", {})
    owner._neuron_table.set_query(
        NeuronQuery(
            QueryGroup(
                "all",
                (QueryCondition("cluster", "assigned", source_id=empty.assignment_id),),
            )
        )
    )
    assert _shown(owner) == set()
    empty.assignments.update({"subject-a/shared": 0, "subject-b/shared": 9})
    owner._neuron_table.refresh_cluster_assignments()
    owner._refresh_cluster_filter_controls()
    assert _shown(owner) == {"subject-a/shared", "subject-b/shared"}


def test_new_column_keeps_tag_and_manual_heatmap_conditions(filter_owner, qt_app):
    from napari_neuron_navigator.neuron_state import NeuronMetadataUpdate

    owner = filter_owner
    table = owner._neuron_table
    table.apply_metadata_updates(
        {
            fid: NeuronMetadataUpdate(tags=("Keep",))
            for fid in table.file_ids()
            if fid != "subject-a/shared"
        }
    )
    query = NeuronQuery(
        QueryGroup(
            "all",
            (
                QueryCondition("tags", "all", ("Keep",)),
                QueryCondition("files", "in", ("subject-b/shared", "subject-c/shared")),
            ),
        )
    )
    table.set_query(query)
    _publish(owner, "Sparse", {"subject-a/shared": 1, "subject-b/shared": 2})
    qt_app.processEvents()
    assert table.query() == query
    assert _shown(owner) == {"subject-b/shared", "subject-c/shared"}


def test_deleted_referenced_column_is_invalid_and_survives_reload(
    filter_owner, monkeypatch, tmp_path
):
    from napari_neuron_navigator.widgets import neuron_viewer

    owner = filter_owner
    assignment = _publish(owner, "Reference", {"subject-a/shared": 1})
    table = owner._neuron_table
    table.set_query(
        NeuronQuery(
            QueryGroup(
                "all",
                (QueryCondition("cluster", "in", ("1",), assignment.assignment_id),),
            )
        )
    )
    owner._cluster_assignment_store.delete(assignment.assignment_id)
    owner._refresh_cluster_assignment_controls()
    owner._apply_active_cluster_assignment()
    assert "Missing clustering" in table.query_controller.error
    saved = table.export_state()
    monkeypatch.setattr(
        neuron_viewer,
        "read_enhanced_parquet_metadata",
        lambda _path: {"table_state": saved},
    )
    owner._load_enhanced_table_state(tmp_path / "reloaded.parquet")
    owner._apply_saved_table_state_to_table()
    assert table.query().to_state() == saved["data_query"]
    assert _shown(owner) == set()
    assert "Missing clustering" in table.query_controller.error
