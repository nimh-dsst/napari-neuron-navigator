"""Exercise Arbors with real Qt widgets and napari layers without OpenGL."""

from dataclasses import replace
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest

from napari_neuron_navigator.analysis.arbor_profile import default_arbor_profile_path
from napari_neuron_navigator.analysis.region_report import RegionReportSelection
from napari_neuron_navigator.project_io import _is_app_created_layer
from napari_neuron_navigator.widgets import arbor_panel as panel_module
from tests.test_arbor_profile import arbor_source as arbor_source  # noqa: PLC0414
from tests.test_arbor_provider import snapshot as snapshot  # noqa: PLC0414
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414


@pytest.fixture
def panel(viewer_model):
    widget = panel_module.ArborPanel(viewer_model)
    try:
        yield widget
    finally:
        widget.shutdown()
        widget.close()
        widget.deleteLater()


def idle(panel, app):
    deadline = monotonic() + 20
    while panel._job and monotonic() < deadline:
        app.processEvents()
        sleep(0.01)
    assert not panel._job, panel.status.text()
    assert "failed" not in panel.status.text(), panel.status.text()


def test_show_transient_complete_child_edges(panel, snapshot, viewer_model, qt_app):
    other = viewer_model.add_points(
        [[0, 1, 2]], name="Soma Labels", face_color="magenta"
    )
    colors = other.face_color.copy()
    restricted = replace(
        snapshot, cohort_file_ids=("a",), selections=(RegionReportSelection(22),)
    )
    panel.set_snapshot(restricted)
    idle(panel, qt_app)
    assert panel.table.rowCount() == 1
    panel.view.setCurrentText("Arbor regions")
    idle(panel, qt_app)
    panel.table.selectRow(0)
    assert panel._key() == ("a", "2")
    panel.show_button.click()
    idle(panel, qt_app)
    assert viewer_model.dims.ndisplay == 3
    lines, points = panel.highlight.layers
    assert sorted(points.features["node_id"]) == [2, 22, 31, 101]
    assert not points.editable
    assert len(points.data) == 4 and len(lines.data) == 4
    assert any(np.allclose(v, [[5, 6, 15], [30, 0, 0]]) for v in lines.data)
    assert all(x[0] != 5 for x in points.data)
    assert not _is_app_created_layer(lines) and not _is_app_created_layer(points)
    np.testing.assert_allclose(lines.scale, 1 / np.array(snapshot.atlas.resolution_um))
    panel.show_button.click()
    idle(panel, qt_app)
    assert len(viewer_model.layers) == 3
    panel.clear_button.click()
    assert list(viewer_model.layers) == [other]
    np.testing.assert_array_equal(other.face_color, colors)
    panel.set_snapshot(None)
    assert not panel.show_button.isEnabled() and panel.table.rowCount() == 0


def test_selection_change_same_generation_discards_stale_result(
    panel, snapshot, qt_app, monkeypatch
):
    start, release = Event(), Event()
    accepted = []
    panel.result_changed.connect(accepted.append)
    original = panel_module.ArborProfileProvider.open

    def slow(self, current, cancelled):
        value = original(self, current, cancelled)
        if current is snapshot:
            start.set()
            release.wait(5)
        return value

    monkeypatch.setattr(panel_module.ArborProfileProvider, "open", slow)
    panel.set_snapshot(snapshot)
    assert start.wait(5)
    latest = replace(snapshot, selections=(RegionReportSelection(22),))
    panel.set_snapshot(latest)
    release.set()
    idle(panel, qt_app)
    assert [item.snapshot for item in accepted if item] == [latest]
    assert panel.table.rowCount() == 2
    panel.view.setCurrentText("Coverage")
    idle(panel, qt_app)
    assert panel.table.rowCount() == 3
    assert "1 unresolved" in panel.status.text()
    panel.table.selectRow(0)
    assert not panel.show_button.isEnabled()


def test_explicit_build_uses_full_source(panel, snapshot, qt_app):
    path = default_arbor_profile_path(snapshot.source_path)
    path.unlink()
    panel.set_snapshot(replace(snapshot, cohort_file_ids=("a",)))
    assert panel.build.isEnabled() and not path.exists()
    panel.build.click()
    idle(panel, qt_app)
    assert path.exists() and panel.table.rowCount() == 2
    timestamp = path.stat().st_mtime_ns
    panel.set_snapshot(snapshot)
    idle(panel, qt_app)
    assert panel.table.rowCount() == 4
    assert path.stat().st_mtime_ns == timestamp
