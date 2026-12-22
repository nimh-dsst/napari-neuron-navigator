"""Mask results accepted through the public Query tab and real napari layers."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from napari_neuron_navigator.mask_models import layer_identity
from napari_neuron_navigator.neuron_palette import neuron_palette
from napari_neuron_navigator.neuron_query import (
    MaskMembershipCondition,
    NeuronQuery,
    QueryGroup,
    RegionNodeCondition,
)
from napari_neuron_navigator.neuron_table_ops import GRAY_RGBA
from napari_neuron_navigator.provenance_replay import assignment_map
from napari_neuron_navigator.workers import SomaClusterWorker
from tests.test_compound_query_widget import wait_query
from tests.test_mask_query_widget import _wait
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414

IDS = tuple(f"s{i}/shared" for i in range(1, 9))
X = (10, 11, 14, 16, 20, 25, 31, 38)
REGION = RegionNodeCondition((11,), (1,), region_acronyms=("MOs",))


def launch(owner, *conditions):
    panel = owner._query_panel
    panel.refresh_catalog()
    panel.editor.set_query(NeuronQuery(QueryGroup("all", conditions)))
    panel.name_edit.setText(f"Result {len(owner._workflow.saved_sets().sets()) + 1}")
    assert panel.run_button.isEnabled(), panel.prerequisites.text()
    panel.run_button.click()
    assert panel.thread is not None, panel.status.text()


def run(owner, app, *conditions):
    launch(owner, *conditions)
    wait_query(app, owner._query_panel)
    return owner._workflow.active_set()


@pytest.fixture
def masks(owner, tmp_path, qt_app, request):
    source = tmp_path / "shared.parquet"
    rows = [
        {
            "file_id": fid,
            "subject": fid.split("/")[0],
            "neuron_id": "shared",
            "node_id": j + 1,
            "parent_id": -1 if j == 0 else 1,
            "type": 1 if j == 0 else 3,
            "x": float(x),
            "y": 20.0 + j,
            "z": 30.0,
            "region_id": 11,
            "region_acronym": "MOs",
            "region_name": "Secondary motor area",
        }
        for fid, x in zip(IDS, X, strict=True)
        for j in (0, 1)
    ]
    pd.DataFrame(rows).to_parquet(source, index=False)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(source)
    # Qt may retain the widget until later. Release DuckDB's worker threads
    # at the end of each case, including when setup or an assertion fails.
    request.addfinalizer(owner._db.close)
    shape = (48, 32, 40)
    owner._atlas = SimpleNamespace(
        atlas_name="mask-fixture",
        version="1",
        resolution=(1.0, 1.0, 1.0),
        annotation=np.full(shape, 11, dtype=np.uint8),
        structures={
            11: {
                "id": 11,
                "name": "Secondary motor area",
                "acronym": "MOs",
                "structure_id_path": [11],
            }
        },
    )
    assert run(owner, qt_app, REGION).members == IDS
    masks = {}
    for name, xs in (("A", X[:3]), ("B", X[2:5]), ("C", X[5:7]), ("empty", (44,))):
        data = np.zeros(shape, dtype=np.uint8)
        data[list(xs), 20, 30] = 1
        layer = owner.viewer.add_labels(data, name=name)
        owner.viewer.layers.selection.active = layer
        owner._use_active_layer_as_mask()
        masks[name] = MaskMembershipCondition(
            (layer_identity(layer),),
            (str(layer.metadata["mask_revision"]),),
            (1,),
            False,
        )
    return masks


def cluster(owner, k):
    flow = owner._workflow
    worker = SomaClusterWorker(
        str(owner._db.parquet_path), owner._atlas, None, file_ids=IDS, n_clusters=k
    )
    identity = flow.capture_worker(worker, name=f"Soma {k}")
    results, errors = [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert results, errors
    result = results[0]
    assert len(set(result.labels)) == k
    with flow.publish_worker(
        identity, extra={"result_assignments": assignment_map(result)}
    ):
        owner._cluster_assignment_store.add_result(
            result, name=f"Soma {k}", method_name="Soma", input_file_ids=IDS
        )
        owner._apply_active_cluster_assignment()


@pytest.mark.parametrize("k", [6, 5])
def test_compound_mask_refreshes_active_somas_across_empty_result(
    owner, masks, qt_app, k
):
    cluster(owner, k)
    table = owner._neuron_table
    owner._render_mode_combo.setCurrentText("Both")
    table.select_file_ids([IDS[0], IDS[2]])
    owner._render_selected_neurons()
    table.select_file_ids([IDS[1]])
    owner._render_selected_soma_only()
    layers = owner.viewer.layers
    labels = layers["Soma Labels"]
    labels.selected_data = {0}
    labels.events.highlight()
    assert table.get_selected_file_ids() == [IDS[0]]
    lines, points = layers["Neuron Lines"], layers["Neuron Points"]
    trace_ids = {IDS[0], IDS[2]}
    original_colors = {fid: table.get_color(fid) for fid in trace_ids}
    line_colors = lines.edge_color.copy()
    trace_colors = points.face_color.copy()
    projected_lines = dict(owner._slice_projector._source_data)
    non_soma = np.array(points.metadata["point_types"]) != 1
    reference = owner.viewer.add_image(np.zeros((4, 4, 4)), name="Reference")
    heatmap = owner.viewer.add_image(np.ones((4, 4, 4)), name="Heatmap")
    original_layers = [reference, heatmap, layers["A"], layers["B"], lines, points]
    selections = []
    table.selection_changed.connect(selections.append)
    store = owner._workflow.store
    before = set(store.data["operations"])
    for name, expected, color in (
        ("A", IDS[:3], True),
        ("A", IDS[:3], False),
        ("B", IDS[2:5], True),
        ("C", IDS[5:7], True),
        ("empty", (), True),
        ("B", IDS[2:5], False),
    ):
        owner._startup_settings = replace(
            owner._startup_settings, color_query_results=color
        )
        selections.clear()
        with (
            patch.object(
                owner, "_update_layer_colors", wraps=owner._update_layer_colors
            ) as repaint,
            patch.object(
                owner._db, "get_soma_locations", wraps=owner._db.get_soma_locations
            ) as locations,
        ):
            launch(owner, REGION, masks[name])
            if name == "A" and color:
                # Exercise the timer order observed on Windows. Inserting the
                # trace projection emits highlights on both soma layers.
                owner._soma_slice_projector._do_update_projection()
                owner._slice_projector._do_update_projection()
            wait_query(qt_app, owner._query_panel)
            item = owner._workflow.active_set()
            repaint.assert_not_called()
            if not expected:
                locations.assert_not_called()
        assert selections and not table.get_selected_file_ids()
        assert item.members == expected
        assert table.get_full_color_map() == dict(
            zip(
                expected,
                neuron_palette(len(expected)) if color else [GRAY_RGBA] * len(expected),
                strict=True,
            )
        )
        assert owner._highlighted_file_ids is None
        assert not owner._last_soma_selection
        assert all(layer in layers for layer in original_layers)
        assert owner._scene_render_modes == {
            fid: ("full" if fid in expected else "traces")
            if fid in trace_ids
            else "soma"
            for fid in trace_ids.union(expected)
        }
        assert all(e.added_to_scene for e in table._entries.values())
        np.testing.assert_array_equal(lines.edge_color, line_colors)
        np.testing.assert_array_equal(
            points.face_color[non_soma], trace_colors[non_soma]
        )
        assert owner._slice_projector._source_data == projected_lines
        for fid in trace_ids.difference(expected):
            assert owner._base_display_state_for_file_id(fid) == (
                original_colors[fid],
                True,
            )
        for index in np.flatnonzero(~non_soma):
            fid = points.metadata["file_ids_per_point"][index]
            if fid in expected:
                np.testing.assert_allclose(
                    points.face_color[index], table.get_color(fid)
                )
            else:
                assert points.face_color[index, 3] == 0
        projected = owner._soma_slice_projector
        if expected:
            labels = layers["Soma Labels"]
            assert tuple(labels.metadata["file_ids"]) == expected
            assert not labels.selected_data
            assert set(projected._source_data) == set(expected)
            np.testing.assert_allclose(
                labels.face_color, [table.get_color(fid) for fid in expected]
            )
            overlay = projected.projection_layer
            assert overlay is not None
            assert set(overlay.metadata["file_ids"]) == set(expected)
            assert not overlay.selected_data
            np.testing.assert_allclose(
                overlay.face_color,
                [table.get_color(fid) for fid in overlay.metadata["file_ids"]],
            )
        else:
            assert "Soma Labels" not in layers
            assert not projected._source_data
            assert projected.projection_layer is None
            assert "Soma Slice Projection" not in layers
    for key in set(store.data["operations"]) - before:
        operation = store.data["operations"][key]
        assert not operation.get("annotation_delta")
        assert not operation["kind"].startswith("annotations.")
    owner.viewer.dims.ndisplay = 3
    qt_app.processEvents()
    assert layers["Soma Labels"].visible
    assert not projected.projection_layer.visible
    np.testing.assert_array_equal(lines.edge_color, line_colors)
    np.testing.assert_array_equal(points.face_color[non_soma], trace_colors[non_soma])
    owner.viewer.dims.ndisplay = 2


@pytest.mark.parametrize("clear", ["soma", "both"])
def test_no_auto_add_and_explicit_clear_cancels_empty_refresh(
    owner, masks, qt_app, clear
):
    table = owner._neuron_table
    run(owner, qt_app, masks["A"])
    assert not owner._current_neuron_layers
    assert not owner._scene_render_modes
    table.select_file_ids([IDS[2]])
    owner._render_selected_neurons()
    run(owner, qt_app, masks["empty"])
    owner._clear_scene_layers(clear)
    before = list(owner._current_neuron_layers)
    colors = [layer.edge_color.copy() for layer in before]
    with patch.object(owner._db, "get_soma_locations") as locations:
        run(owner, qt_app, masks["B"])
        locations.assert_not_called()
    assert owner._current_neuron_layers == before
    assert not owner._soma_slice_projector._source_data
    assert table._entries[IDS[2]].added_to_scene == (clear == "soma")
    for layer, color in zip(before, colors, strict=True):
        np.testing.assert_array_equal(layer.edge_color, color)


def test_soma_only_empty_then_recovery_and_clear(owner, masks, qt_app):
    table = owner._neuron_table
    table.select_file_ids([IDS[0]])
    owner._render_selected_soma_only()
    owner._show_slice_projection_cb.setChecked(False)
    run(owner, qt_app, masks["empty"])
    assert not owner._current_neuron_layers
    assert not owner._scene_render_modes
    run(owner, qt_app, masks["C"])
    assert owner.viewer.layers["Soma Labels"].metadata["file_ids"] == list(IDS[5:7])
    assert not owner._soma_slice_projector.enabled
    owner._clear_scene_layers("soma")
    run(owner, qt_app, masks["B"])
    assert not owner._current_neuron_layers


def test_hidden_and_unavailable_somas_are_keyed_by_file_id(
    owner, masks, qt_app, monkeypatch
):
    table = owner._neuron_table
    table.select_file_ids([IDS[0]])
    owner._render_selected_soma_only()
    table._on_visibility_toggled(IDS[3], 0)
    locations = owner._db.get_soma_locations

    def partial_locations(ids):
        frame = locations(ids)
        frame.loc[frame.file_id == IDS[4], "z"] = np.nan
        return frame.iloc[::-1]

    monkeypatch.setattr(owner._db, "get_soma_locations", partial_locations)
    run(owner, qt_app, masks["B"])
    labels = owner.viewer.layers["Soma Labels"]
    assert labels.metadata["file_ids"] == [IDS[3], IDS[2]]
    assert not table._entries[IDS[4]].added_to_scene
    assert set(owner._soma_slice_projector._source_data) == {IDS[2], IDS[3]}
    assert labels.face_color[0, 3] == 0
    assert owner._soma_slice_projector._source_data[IDS[3]][1][3] == 0
    np.testing.assert_allclose(labels.face_color[1], table.get_color(IDS[2]))
    labels.selected_data = {1}
    labels.events.highlight()
    assert table.get_selected_file_ids() == [IDS[2]]


def test_ordinary_query_and_recall_do_not_replace_soma_geometry(owner, masks, qt_app):
    saved = run(owner, qt_app, masks["A"])
    owner._neuron_table.select_file_ids([IDS[1]])
    owner._render_selected_soma_only()
    labels = owner.viewer.layers["Soma Labels"]
    run(owner, qt_app, REGION)
    assert owner.viewer.layers["Soma Labels"] is labels
    owner._workflow.select_saved_set(saved)
    assert owner.viewer.layers["Soma Labels"] is labels
    assert labels.metadata["file_ids"] == [IDS[1]]


def set_soma_options(
    owner, monkeypatch, *, remove, symbol="square", color=None, cancel=False
):
    from qtpy.QtGui import QColor
    from qtpy.QtWidgets import QColorDialog

    from napari_neuron_navigator.widgets.startup_settings import StartupSettingsDialog

    def edit(dialog):
        dialog.remove_outside_data.setChecked(remove)
        assert dialog.soma_symbol.isEnabled() == (not remove)
        assert dialog.soma_color.isEnabled() == (not remove)
        if not remove:
            dialog.soma_symbol.setCurrentIndex(dialog.soma_symbol.findData(symbol))
            if color:
                monkeypatch.setattr(QColorDialog, "getColor", lambda *_: QColor(color))
                dialog.soma_color.click()
        if cancel:
            dialog.reject()
        else:
            dialog._save()
        return dialog.result()

    monkeypatch.setattr(StartupSettingsDialog, "exec", edit)
    owner._settings_btn.click()


def assert_soma_display(
    owner, members, outside=(), *, symbol="square", rgba=(1, 1, 1, 1)
):
    table = owner._neuron_table
    for layer in (
        owner.viewer.layers["Soma Labels"],
        owner._soma_slice_projector.projection_layer,
    ):
        ids = layer.metadata["file_ids"]
        assert len(ids) == len(set(ids))
        assert len(layer.data) == len(ids)
        assert set(ids) == set(members) | set(outside)
        # The canvas uses these indices on color changes even while hidden.
        assert all(i < len(layer.data) for i in layer._view_indices)
        for i, fid in enumerate(ids):
            if fid in members:
                assert str(layer.symbol[i]) == "disc"
                np.testing.assert_allclose(layer.face_color[i], table.get_color(fid))
            elif fid in outside:
                assert str(layer.symbol[i]) == symbol
                np.testing.assert_allclose(layer.face_color[i], rgba)


def test_recall_filters_added_somas_reversibly_by_membership(
    owner, masks, qt_app, monkeypatch
):
    a, b, c = (run(owner, qt_app, masks[name]) for name in "ABC")
    recall = owner._workflow.select_saved_set
    table = owner._neuron_table
    recall(a)
    table.select_file_ids(a.members)
    owner._render_selected_soma_only()
    _wait(qt_app, lambda: owner._soma_slice_projector.projection_layer is not None)
    labels = owner.viewer.layers["Soma Labels"]
    table.select_file_ids([IDS[0]])
    assert labels.shown.all()
    assert labels.face_color[1, 3] == pytest.approx(0.1)
    table.select_file_ids([])
    owner.viewer.dims.ndisplay = 3
    qt_app.processEvents()
    recall(c)
    assert_soma_display(owner, [])
    owner.viewer.dims.ndisplay = 2
    qt_app.processEvents()
    recall(b)
    assert_soma_display(owner, [IDS[2]])
    assert {fid for fid, entry in table._entries.items() if entry.added_to_scene} == {
        IDS[2]
    }
    recall(a)
    assert_soma_display(owner, a.members)
    recall(b)
    head = owner._workflow.store.head
    set_soma_options(owner, monkeypatch, remove=False, cancel=True)
    assert_soma_display(owner, [IDS[2]])
    set_soma_options(owner, monkeypatch, remove=False)
    assert_soma_display(owner, [IDS[2]], IDS[:2])
    set_soma_options(
        owner, monkeypatch, remove=False, symbol="diamond", color="#336699"
    )
    assert_soma_display(
        owner, [IDS[2]], IDS[:2], symbol="diamond", rgba=(0.2, 0.4, 0.6, 1)
    )
    assert owner._workflow.store.head == head
    owner._show_slice_projection_cb.setChecked(False)
    owner._show_slice_projection_cb.setChecked(True)
    _wait(qt_app, lambda: owner._soma_slice_projector.projection_layer is not None)
    assert_soma_display(
        owner, [IDS[2]], IDS[:2], symbol="diamond", rgba=(0.2, 0.4, 0.6, 1)
    )
    set_soma_options(owner, monkeypatch, remove=True)
    assert_soma_display(owner, [IDS[2]])
    owner._clear_scene_layers("soma")
    recall(a)
    assert not owner._current_neuron_layers


def test_comparison_accumulates_mask_somas_until_explicit_clear(
    owner, masks, qt_app, monkeypatch
):
    table = owner._neuron_table
    set_soma_options(owner, monkeypatch, remove=False)
    a = run(owner, qt_app, masks["A"])
    assert not owner._current_neuron_layers
    owner._render_mode_combo.setCurrentText("Both")
    table.select_file_ids(a.members)
    owner._render_selected_neurons()
    lines = owner.viewer.layers["Neuron Lines"]
    points = owner.viewer.layers["Neuron Points"]
    trace_colors = lines.edge_color.copy()
    non_soma = np.array(points.metadata["point_types"]) != 1
    point_colors = points.face_color[non_soma].copy()
    for name, members, outside in (
        ("B", IDS[2:5], IDS[:2]),
        ("B", IDS[2:5], IDS[:2]),
        ("C", IDS[5:7], IDS[:5]),
        ("empty", (), IDS[:7]),
        ("A", IDS[:3], IDS[3:7]),
    ):
        with patch.object(
            owner._db, "get_soma_locations", wraps=owner._db.get_soma_locations
        ) as locations:
            run(owner, qt_app, masks[name])
            if not members:
                locations.assert_not_called()
        assert_soma_display(owner, members, outside)
        for i in np.flatnonzero(~non_soma):
            fid = points.metadata["file_ids_per_point"][i]
            if fid in outside:
                assert points.face_color[i, 3] == 0
                assert points.border_width[i] == 0
        np.testing.assert_array_equal(lines.edge_color, trace_colors)
        np.testing.assert_array_equal(points.face_color[non_soma], point_colors)
    set_soma_options(owner, monkeypatch, remove=True)
    assert_soma_display(owner, a.members)
    owner._clear_scene_layers("soma")
    set_soma_options(owner, monkeypatch, remove=False)
    run(owner, qt_app, masks["C"])
    assert "Soma Labels" not in owner.viewer.layers
    assert lines in owner.viewer.layers


def test_recall_restores_only_previously_added_somas_after_mask_replacement(
    owner, masks, qt_app, monkeypatch
):
    a = run(owner, qt_app, masks["A"])
    owner._neuron_table.select_file_ids(IDS[:2])
    owner._render_selected_soma_only()
    c = run(owner, qt_app, masks["C"])
    assert_soma_display(owner, c.members)
    owner._workflow.select_saved_set(a)
    assert_soma_display(owner, IDS[:2])
    run(owner, qt_app, masks["empty"])
    assert "Soma Labels" not in owner.viewer.layers
    owner._workflow.select_saved_set(c)
    assert_soma_display(owner, c.members)
    set_soma_options(owner, monkeypatch, remove=False)
    assert_soma_display(owner, c.members, IDS[:2])
    owner._clear_scene_layers("both")
    owner._workflow.select_saved_set(a)
    assert not owner._current_neuron_layers


@pytest.mark.parametrize(
    "case", ["cancel", "failed", "removed", "changed", "prepare", "points"]
)
def test_unsuccessful_or_unselected_results_preserve_scene(
    owner, masks, qt_app, monkeypatch, case
):
    panel, flow, table = owner._query_panel, owner._workflow, owner._neuron_table
    parent = flow.active_set()
    current = run(owner, qt_app, masks["A"])
    table.select_file_ids([IDS[0], IDS[1]])
    owner._render_selected_soma_only()
    labels = owner.viewer.layers["Soma Labels"]
    projector = owner._soma_slice_projector
    _wait(qt_app, lambda: projector.projection_layer is not None)
    overlay = projector.projection_layer
    modes = dict(owner._scene_render_modes)
    before = len(flow.saved_sets().sets())

    def fail(*args, **kwargs):
        raise RuntimeError(f"injected {case} failure")

    if case == "failed":
        monkeypatch.setattr(flow, "publish_query_set", fail)
    if case == "prepare":
        monkeypatch.setattr(owner._db, "get_soma_locations", fail)
    if case == "points":
        monkeypatch.setattr(owner._db, "get_soma_points", fail)
    launch(owner, masks["C"])
    # Qt has not yet delivered any queued worker completion.
    if case == "cancel":
        panel.cancel()
        panel._finished(None)
    elif case == "removed":
        owner.viewer.layers.remove(owner.viewer.layers["C"])
    elif case == "changed":
        flow.select_saved_set(parent)
    colors = labels.face_color.copy()
    _wait(qt_app, lambda: panel.thread is None)
    assert owner.viewer.layers["Soma Labels"] is labels
    assert projector is owner._soma_slice_projector
    assert projector.projection_layer is overlay
    assert owner._scene_render_modes == modes
    np.testing.assert_array_equal(labels.face_color, colors)
    assert flow.active_set().set_id == (parent if case == "changed" else current).set_id
    assert len(flow.saved_sets().sets()) == before + (
        case in {"changed", "prepare", "points"}
    )
    if case in {"prepare", "points"}:
        assert panel.status.text().startswith("Saved")
        assert "Could not display" in panel.status.text()
        assert f"injected {case} failure" in panel.status.text()
    elif case == "failed":
        assert "injected failed failure" in panel.status.text()
    elif case == "removed":
        assert "discarded" in panel.status.text()
    elif case == "cancel":
        assert "cancel" in panel.status.text().lower()


@pytest.mark.parametrize("failed_layer", ["Soma Slice Projection", "Soma Labels"])
def test_layer_creation_failure_keeps_the_previous_display(
    owner, masks, qt_app, monkeypatch, failed_layer
):
    owner._neuron_table.select_file_ids([IDS[0]])
    owner._render_selected_soma_only()
    previous = owner._soma_slice_projector
    _wait(qt_app, lambda: previous.projection_layer is not None)
    layers = list(owner.viewer.layers)
    viewer_type = type(owner.viewer)
    add = viewer_type.add_points

    def fail_one_layer(viewer, *args, **kwargs):
        if kwargs.get("name") == failed_layer:
            raise ValueError("layer creation failed")
        return add(viewer, *args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(viewer_type, "add_points", fail_one_layer)
        item = run(owner, qt_app, masks["C"])
    assert item.members == IDS[5:7]
    assert "Could not display" in owner._query_panel.status.text()
    assert owner._soma_slice_projector is previous
    assert list(owner.viewer.layers) == layers
    assert owner._scene_render_modes == {IDS[0]: "soma"}
    run(owner, qt_app, masks["B"])
    assert set(owner._soma_slice_projector._source_data) == set(IDS[2:5])


def test_same_named_user_layers_stay_independent(owner, masks, qt_app):
    viewer = owner.viewer
    coords = np.array([[20.0, 20.0, 20.0]])
    unrelated = [
        viewer.add_points(coords.copy(), name=name)
        for name in ("Soma Labels", "Soma Slice Projection")
    ]
    owner._neuron_table.select_file_ids([IDS[0]])
    owner._render_selected_soma_only()
    _wait(qt_app, lambda: owner._soma_slice_projector.projection_layer is not None)
    run(owner, qt_app, masks["B"])
    assert owner._current_neuron_layers[0].metadata["file_ids"] == list(IDS[2:5])
    run(owner, qt_app, masks["empty"])
    for layer in unrelated:
        assert layer in viewer.layers
        np.testing.assert_array_equal(layer.data, coords)
        assert "file_ids" not in layer.metadata
