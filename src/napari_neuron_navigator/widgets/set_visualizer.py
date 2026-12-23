"""Offline embedded set lineage with a narrow, identity-checked host bridge."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

from qtpy.QtCore import (
    QCoreApplication,
    QFile,
    QIODevice,
    QObject,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from qtpy.QtWebChannel import QWebChannel
from qtpy.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# napari loads dock widgets after constructing QApplication. Establish the
# shared-context policy before importing WebEngine's widgets in that process.
QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

from qtpy.QtWebEngineCore import (
    QWebEnginePage,
    QWebEngineProfile,
    QWebEngineScript,
    QWebEngineUrlRequestInterceptor,
)
from qtpy.QtWebEngineWidgets import QWebEngineView

from ..set_lineage import LineageGraph, build_set_lineage, set_node_id
from ..set_lineage_html import render_set_lineage

logger = logging.getLogger(__name__)


class _LineagePage(QWebEnginePage):
    """Keep browser failures visible in application and acceptance-test logs."""

    def __init__(self, *args):
        super().__init__(*args)
        self.loadingChanged.connect(self._loading_changed)
        self.renderProcessTerminated.connect(self._render_process_terminated)

    def _loading_changed(self, info):
        logger.info(
            "Lineage browser load: status=%s url=%s error=%s description=%s pid=%s",
            info.status().name,
            info.url().toString(),
            info.errorCode(),
            info.errorString(),
            self.renderProcessPid(),
        )

    def _render_process_terminated(self, status, exit_code):
        log = (
            logger.debug
            if status == self.RenderProcessTerminationStatus.NormalTerminationStatus
            else logger.error
        )
        log(
            "Lineage browser renderer terminated: status=%s exit_code=%s url=%s",
            status.name,
            exit_code,
            self.url().toString(),
        )

    def javaScriptConsoleMessage(self, level, message, line_number, source_id):
        log = (
            logger.error
            if level == self.JavaScriptConsoleMessageLevel.ErrorMessageLevel
            else logger.info
        )
        log("Lineage JavaScript: %s:%s: %s", source_id, line_number, message)


class _OfflineOnly(QWebEngineUrlRequestInterceptor):
    def interceptRequest(self, info):
        if info.requestUrl().scheme() not in {"file", "qrc", "data", "blob"}:
            info.block(True)


class _Bridge(QObject):
    show_requested = Signal(str, str)
    regenerate_requested = Signal(str, str)

    def __init__(self, parent):
        super().__init__(parent)
        self.allowed = set()

    @Slot(str, str)
    def showSet(self, identity, revision):
        if (identity, revision) in self.allowed:
            self.show_requested.emit(identity, revision)

    @Slot(str, str)
    def regenerateSet(self, identity, revision):
        if (identity, revision) in self.allowed:
            self.regenerate_requested.emit(identity, revision)


class _BuildGraph(QObject):
    ready = Signal(object, str)
    error = Signal(str)
    done = Signal()

    def __init__(self, project, focus, dark, region_structures=None):
        super().__init__()
        self.project, self.focus, self.dark = project, focus, dark
        self.region_structures = region_structures

    def run(self):
        try:
            graph = build_set_lineage(
                self.project, region_structures=self.region_structures
            )
            self.ready.emit(
                graph, render_set_lineage(graph, focus_id=self.focus, dark=self.dark)
            )
        except (ValueError, TypeError, KeyError, OSError, ImportError) as exc:
            self.error.emit(str(exc))
        finally:
            self.done.emit()


class SetVisualizerWidget(QWidget):
    def __init__(self, owner, *, selected_set=None, parent=None):
        super().__init__(parent)
        self.owner = owner
        self.graph = None
        self.thread = None
        self._closing = False
        self._focus = (
            set_node_id(selected_set.set_id, selected_set.recipe["operation_id"])
            if selected_set
            else ""
        )
        self._temporary = tempfile.TemporaryDirectory(prefix="nn-set-lineage-")
        self._path = Path(self._temporary.name) / "lineage.html"
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        refresh = QPushButton("Refresh Lineage")
        refresh.clicked.connect(self.refresh)
        export = QPushButton("Export Interactive HTML")
        export.clicked.connect(self.export_html)
        browser = QPushButton("Open HTML in Browser")
        browser.clicked.connect(self.open_browser)
        for button in (refresh, export, browser):
            row.addWidget(button)
        layout.addLayout(row)
        self.status = QLabel("Building lineage from saved project records…")
        layout.addWidget(self.status)
        self.view = QWebEngineView()
        layout.addWidget(self.view, 1)
        self._profile = QWebEngineProfile(QCoreApplication.instance())
        self.view.setPage(_LineagePage(self._profile, self.view))
        self.view.page().destroyed.connect(self._profile.deleteLater)
        self._offline = _OfflineOnly(self.view)
        self.view.page().profile().setUrlRequestInterceptor(self._offline)
        self.bridge = _Bridge(self)
        self.bridge.show_requested.connect(self._show)
        self.bridge.regenerate_requested.connect(self._regenerate)
        self.channel = QWebChannel(self.view.page())
        self.channel.registerObject("lineageHost", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self.view.loadFinished.connect(self._loaded)
        self._view_state_script = None
        self._saved_view_state = getattr(owner, "_set_lineage_view_state", {})
        self._revision = None
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(1500)
        self._refresh_timer.timeout.connect(self._refresh_if_changed)
        self._refresh_timer.start()
        self.refresh()

    def _refresh_if_changed(self):
        store = self.owner._workflow.store
        if (
            not self._closing
            and store
            and (
                self._revision != self._graph_revision(store)
                or self.__dict__.get("_label_atlas")
                is not getattr(self.owner, "_atlas", None)
            )
        ):
            self.refresh()

    @staticmethod
    def _graph_revision(store):
        data = store.data
        return (
            store.project_id,
            tuple(
                (item["set_id"], item["name"])
                for item in data.get("saved_sets", {}).get("sets", ())
            ),
            tuple(
                (key, value["status"])
                for key, value in data.get("operations", {}).items()
            ),
            tuple(
                (key, value["status"]) for key, value in data.get("replays", {}).items()
            ),
        )

    def refresh(self):
        if self.thread or self._closing:
            return
        flow = self.owner._workflow
        if flow.store is None:
            self.status.setText("Open a project to view set lineage.")
            return
        # Store commits replace the manifest object; this reference pins an
        # immutable snapshot without copying all membership arrays on the GUI thread.
        project = flow.store.data
        self._label_atlas = getattr(self.owner, "_atlas", None)
        self._revision = self._graph_revision(flow.store)
        self.thread = QThread(self)
        self.worker = _BuildGraph(
            project,
            self._focus,
            self.palette().window().color().lightness() < 128,
            getattr(self._label_atlas, "structures", {}),
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.ready.connect(self._display)
        self.worker.error.connect(self.status.setText)
        self.worker.done.connect(self.thread.quit)
        self.worker.done.connect(self.worker.deleteLater)
        self.thread.finished.connect(self._cleanup_thread)
        self.thread.start()

    def _cleanup_thread(self):
        thread, self.thread = self.thread, None
        thread.deleteLater()

    def _display(self, graph, html):
        def display(state=None):
            if self._closing:
                return
            self._remember_state(state)
            self.graph = graph
            self.bridge.allowed = {
                (n.details["set_id"], n.details["revision"])
                for n in graph.nodes
                if n.kind == "set"
                and not n.details.get("deleted")
                and not n.details.get("historical")
            }
            # Install the snapshot before navigation so the new document can
            # restore selection and visibility before declaring itself ready.
            scripts = self.view.page().scripts()
            if self._view_state_script is not None:
                scripts.remove(self._view_state_script)
            self._view_state_script = QWebEngineScript()
            self._view_state_script.setName("lineage-view-state")
            self._view_state_script.setInjectionPoint(
                QWebEngineScript.InjectionPoint.DocumentCreation
            )
            self._view_state_script.setWorldId(
                QWebEngineScript.ScriptWorldId.MainWorld.value
            )
            self._view_state_script.setRunsOnSubFrames(False)
            self._view_state_script.setSourceCode(
                "window.initialLineageState = "
                + json.dumps(self._saved_view_state or None)
                + ";"
            )
            scripts.insert(self._view_state_script)
            self._path.write_text(html, encoding="utf-8")
            self.view.load(QUrl.fromLocalFile(str(self._path)))
            self.status.setText(
                f"{len(graph.nodes):,} recorded nodes; source Parquet was not scanned."
            )

        if self.graph is not None:
            self.view.page().runJavaScript("window.lineageState()", display)
        else:
            display()

    def _remember_state(self, state):
        if state:
            self._saved_view_state = state
            self.owner._set_lineage_view_state = state
            self._focus = state.get("selected", self._focus)
            schedule = getattr(self.owner, "_schedule_recipe_layer_save", None)
            if schedule:
                schedule()

    def _loaded(self, succeeded):
        if not succeeded:
            self.status.setText(
                "Could not load the offline lineage view. Export HTML for browser viewing."
            )
            return
        script = QFile(":/qtwebchannel/qwebchannel.js")
        if script.open(QIODevice.ReadOnly):
            source = bytes(script.readAll()).decode("utf-8")
            script.close()
            self.view.page().runJavaScript(
                source
                + "\nnew QWebChannel(qt.webChannelTransport,c=>window.setLineageHost(c.objects.lineageHost));"
            )

    def _item(self, identity, revision):
        item = self.owner._workflow.saved_sets().get(identity)
        if item and item.recipe["operation_id"] == revision:
            return item
        self.status.setText("The referenced set revision is unavailable.")
        return None

    def _show(self, identity, revision):
        item = self._item(identity, revision)
        if item:
            self.owner._recall_recipe_set(item)

    def _regenerate(self, identity, revision):
        item = self._item(identity, revision)
        if item:
            self.owner._recall_recipe_set(item, rebuild=True)

    def export_html(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export interactive set lineage", "set-lineage.html", "HTML (*.html)"
        )
        if not filename or self.graph is None:
            return

        def save(state):
            visible = set((state or {}).get("visible", ()))
            graph = LineageGraph(
                tuple(n for n in self.graph.nodes if n.id in visible),
                tuple(
                    e
                    for e in self.graph.edges
                    if e.source in visible and e.target in visible
                ),
            )
            Path(filename).write_text(
                render_set_lineage(
                    graph,
                    caption=f"Set lineage export · {len(graph.nodes)} nodes in displayed scope",
                    show_deleted=bool((state or {}).get("showDeleted", False)),
                ),
                encoding="utf-8",
            )
            self.status.setText(f"Exported interactive HTML: {filename}")

        self.view.page().runJavaScript("window.lineageState()", save)

    def open_browser(self):
        from qtpy.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._path)))

    def closeEvent(self, event):
        self._closing = True
        self._refresh_timer.stop()
        if self.thread:
            self.thread.finished.connect(self.close)
            event.ignore()
            return
        self._refresh_timer.stop()
        self.view.page().runJavaScript("window.lineageState()", self._remember_state)
        self.view.stop()
        self.view.page().profile().setUrlRequestInterceptor(None)
        self._temporary.cleanup()
        super().closeEvent(event)
