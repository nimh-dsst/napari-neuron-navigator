"""Visible offline WebEngine acceptance; run on all supported desktop platforms."""

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NN_RUN_WEBENGINE_TESTS") != "1",
    reason="Requires a visible desktop WebEngine context; use pixi run test-lineage-rendering",
)


def javascript(view, source):
    from qtpy.QtCore import QEventLoop, QTimer

    result = []
    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    view.page().runJavaScript(source, lambda value: (result.append(value), loop.quit()))
    timer.start(5000)
    loop.exec()
    timer.stop()
    assert result, "WebEngine JavaScript callback timed out"
    return result[0]


def wait_until(qt_app, predicate, timeout=20):
    from qtpy.QtTest import QTest

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qt_app.processEvents()
        if predicate():
            return
        QTest.qWait(30)
    raise AssertionError("Visible WebEngine did not become ready before the deadline")


@pytest.mark.parametrize("dark", [False, True])
def test_visible_offline_five_branch_graph_and_exact_host_actions(
    qt_app, tmp_path, dark, monkeypatch
):
    from qtpy.QtGui import QColor, QPalette
    from qtpy.QtWidgets import QWidget

    from napari_neuron_navigator.widgets.set_visualizer import SetVisualizerWidget
    from tests.test_set_lineage import branching_project

    project = branching_project()
    owner = QWidget()
    palette = owner.palette()
    palette.setColor(QPalette.Window, QColor("#24262b" if dark else "#fafafa"))
    palette.setColor(QPalette.WindowText, QColor("#eeeeee" if dark else "#23262b"))
    owner.setPalette(palette)
    owner._workflow = SimpleNamespace(
        store=SimpleNamespace(data=project, project_id="test-project")
    )
    calls = []
    owner._recall_recipe_set = lambda item, rebuild=False: calls.append(
        (item.set_id, rebuild)
    )
    # The controller looks up exact catalog revisions for bridge actions.
    items = {
        item["set_id"]: SimpleNamespace(**item)
        for item in project["saved_sets"]["sets"]
    }
    owner._workflow.saved_sets = lambda: SimpleNamespace(get=items.get)
    widget = SetVisualizerWidget(owner, selected_set=items["A"], parent=owner)
    widget.resize(1450, 850)
    owner.resize(1450, 850)
    owner.show()
    widget.show()
    try:
        wait_until(qt_app, lambda: widget.graph is not None and widget.thread is None)
        wait_until(
            qt_app,
            lambda: javascript(widget.view, "window.lineageReady === true") is True,
        )
        assert javascript(widget.view, "window.lineageGraph.nodes.length") == 13
        assert javascript(widget.view, "window.lineageGraph.edges.length") == 12
        positions = javascript(
            widget.view, "window.lineageGraph.network.getPositions()"
        )
        assert positions["set:child-0:child-0"]["x"] > positions["set:A:A"]["x"]
        wait_until(
            qt_app,
            lambda: (
                javascript(widget.view, "!document.getElementById('show').disabled")
                is True
            ),
        )
        javascript(widget.view, "document.getElementById('show').click()")
        wait_until(qt_app, lambda: bool(calls))
        assert calls == [("A", False)]
        javascript(widget.view, "document.getElementById('regenerate').click()")
        wait_until(qt_app, lambda: len(calls) == 2)
        assert calls[-1] == ("A", True)
        widget.bridge.showSet("A", "wrong-revision")
        assert calls == [("A", False), ("A", True)]
        javascript(widget.view, "document.getElementById('collapse').click()")
        wait_until(
            qt_app,
            lambda: javascript(widget.view, "window.lineageGraph.nodes.length") == 3,
        )
        javascript(widget.view, "document.getElementById('expand').click()")
        assert javascript(widget.view, "window.lineageGraph.nodes.length") == 13
        from qtpy.QtCore import QUrl
        from qtpy.QtWebEngineWidgets import QWebEngineView
        from qtpy.QtWidgets import QFileDialog

        exported = tmp_path / "offline-lineage.html"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *_: (str(exported), "HTML")
        )
        widget.export_html()
        wait_until(qt_app, exported.exists)
        standalone = QWebEngineView(owner)
        standalone.resize(1200, 700)
        standalone.show()
        standalone.load(QUrl.fromLocalFile(str(exported)))
        wait_until(
            qt_app,
            lambda: javascript(standalone, "window.lineageReady === true") is True,
        )
        assert (
            javascript(standalone, "document.getElementById('show').disabled") is True
        )
        assert javascript(standalone, "window.lineageGraph.nodes.length") == 13
        standalone.close()
        standalone.deleteLater()
        javascript(widget.view, "document.getElementById('collapse').click()")
        project["saved_sets"]["sets"][0]["name"] = "Renamed parent after publication"
        widget.refresh()
        wait_until(
            qt_app,
            lambda: (
                widget.thread is None
                and javascript(
                    widget.view,
                    "window.lineageGraph && window.lineageGraph.allNodes.find(n=>n.id==='set:A:A').fullName",
                )
                == "Renamed parent after publication"
            ),
        )
        wait_until(
            qt_app,
            lambda: javascript(widget.view, "window.lineageGraph.nodes.length") == 3,
        )
        javascript(widget.view, "document.getElementById('expand').click()")
        capture = Path(os.environ.get("NN_TEST_ARTIFACT_DIR", str(tmp_path)))
        from qtpy.QtTest import QTest

        QTest.qWait(250)  # Allow Chromium's compositor to paint the expanded graph.
        capture.mkdir(parents=True, exist_ok=True)
        assert widget.grab().save(
            str(capture / f"set-lineage-{'dark' if dark else 'light'}.png")
        )
    finally:
        from qtpy.QtCore import QCoreApplication, QEvent

        widget.close()
        owner.close()
        owner.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_large_focused_graph_navigation_stays_responsive(qt_app, tmp_path):
    import json

    import psutil
    from qtpy.QtCore import QCoreApplication, QEvent
    from qtpy.QtWidgets import QWidget

    from napari_neuron_navigator.widgets.set_visualizer import SetVisualizerWidget

    project = {
        "sources": {"source": {"path": "external.parquet", "neuron_count": 18621}},
        "saved_sets": {"sets": []},
        "operations": {},
    }
    for index in range(1000):
        identity = str(index)
        recipe = {"operation_id": identity, "revision": identity, "source_id": "source"}
        item = {
            "set_id": identity,
            "name": f"Population {index}",
            "recipe": recipe,
            "members": [],
        }
        project["saved_sets"]["sets"].append(item)
        project["operations"][identity] = {
            "id": identity,
            "kind": "set.membership" if index else "query.run",
            "status": "completed",
            "source_id": "source",
            "published_set": item,
            "parameters": {
                "operation": "remove",
                "parent": {"operation_id": str((index - 1) // 5)},
            }
            if index
            else {},
        }
    owner = QWidget()
    owner._workflow = SimpleNamespace(
        store=SimpleNamespace(data=project, project_id="large")
    )
    widget = SetVisualizerWidget(
        owner,
        selected_set=SimpleNamespace(**project["saved_sets"]["sets"][0]),
        parent=owner,
    )
    widget.resize(1450, 850)
    owner.show()
    widget.show()
    started = time.monotonic()
    try:
        wait_until(
            qt_app,
            lambda: (
                widget.thread is None
                and javascript(widget.view, "window.lineageReady === true") is True
            ),
        )
        report = {"sets": 1000, "load_seconds": time.monotonic() - started}
        assert javascript(widget.view, "window.lineageGraph.allNodes.length") == 2001
        assert javascript(widget.view, "window.lineageGraph.nodes.length") == 13
        started = time.monotonic()
        javascript(widget.view, "document.getElementById('overview').click()")
        report["overview_seconds"] = time.monotonic() - started
        assert javascript(widget.view, "window.lineageGraph.nodes.length") == 2001
        started = time.monotonic()
        javascript(widget.view, "document.getElementById('focus').click()")
        report["focus_seconds"] = time.monotonic() - started
        assert javascript(widget.view, "window.lineageGraph.nodes.length") == 13
        report["process_rss_mib"] = psutil.Process().memory_info().rss / 2**20
        destination = Path(os.environ.get("NN_TEST_ARTIFACT_DIR", str(tmp_path)))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "large-lineage.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    finally:
        widget.close()
        owner.close()
        owner.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
