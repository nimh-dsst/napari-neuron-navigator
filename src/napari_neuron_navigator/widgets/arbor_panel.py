"""Regional arbor inspection. The host owns all ordinary report views and exports."""

from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple
from threading import Event

import duckdb
import numpy as np
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..analysis.arbor_profile import build_arbor_profile, default_arbor_profile_path
from ..analysis.arbor_provider import ArborProfileProvider

PAGE_SIZE = 100
_COLUMNS = {
    "Arbors": (
        "File ID",
        "Arbor",
        "Whole cable (µm)",
        "Nodes",
        "Termini",
        "Contains soma",
    ),
    "Arbor regions": (
        "File ID",
        "Arbor",
        "Region ID",
        "Laterality",
        "Cable (µm)",
        "Nodes",
        "Termini",
    ),
    "Coverage": ("File ID", "Status", "Reason"),
}


def _geometry(result, key, cancelled):
    """Fetch one complete tree to include parents across partition boundaries."""
    file_id, arbor_id = key
    ids = set(result.node_ids(file_id, arbor_id, cancelled))
    if cancelled():
        return None
    if not ids:
        raise ValueError("This arbor is no longer in the selected report.")
    with duckdb.connect() as db:
        data = db.execute(
            """
            SELECT node_id, parent_id, x, y, z FROM read_parquet(?)
            WHERE CAST(file_id AS VARCHAR)=? ORDER BY node_id
        """,
            [str(result.snapshot.source_path), file_id],
        ).fetchnumpy()
    coords = np.column_stack([data[axis] for axis in ("x", "y", "z")])
    by_id = {int(node): i for i, node in enumerate(data["node_id"])}
    members = np.array([by_id[node] for node in sorted(ids)])
    parents = data["parent_id"][members]
    child = members[parents != -1]
    start = coords[[by_id[int(node)] for node in parents if node != -1]]
    vectors = np.stack([start, coords[child] - start], axis=1)
    vectors = vectors[np.any(vectors[:, 1] != 0, axis=1)]
    return coords[members], vectors, data["node_id"][members]


def _open_result(snapshot, cancelled):
    result = ArborProfileProvider().open(snapshot, cancelled)
    counts = Counter(row.status for row in result.coverage(cancelled))
    return result, counts


class ArborHighlight:
    """Own only this panel's temporary layers, independently of the soma scene."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.layers = []

    def clear(self):
        for layer in self.layers:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.layers.clear()

    def show(self, key, geometry, resolution):
        points, vectors, node_ids = geometry
        self.clear()
        scale = tuple(1.0 / res for res in resolution)
        name = f"Arbor {key[1]} · {key[0]}"
        meta = {"arbor_highlight": key}
        try:
            # A cut edge starts at the original parent. Only true members
            # receive point markers, including the root and zero-length edges.
            if len(vectors):
                self.layers.append(
                    self.viewer.add_vectors(
                        vectors,
                        scale=scale,
                        vector_style="line",
                        edge_width=3,
                        edge_color="yellow",
                        name=name,
                        metadata=meta,
                    )
                )
            self.layers.append(
                self.viewer.add_points(
                    points,
                    scale=scale,
                    face_color="yellow",
                    border_width=0,
                    size=10,
                    features={"node_id": node_ids},
                    name=name + " nodes",
                    metadata=meta,
                )
            )
            self.layers[-1].editable = False
            self.viewer.dims.ndisplay = 3
        except Exception:
            self.clear()
            raise


class ArborPanel(QWidget):
    """All I/O runs on a worker. Only the latest snapshot can update the host."""

    result_changed = Signal(object)

    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self.highlight = ArborHighlight(viewer)
        self.snapshot = self.result = None
        self._counts = Counter()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arbor")
        self._timer = QTimer(self)
        self._timer.setInterval(75)
        self._timer.timeout.connect(self._poll)
        self._job = None
        self._closed = False
        self._offset = 0
        self._progress = None
        layout = QVBoxLayout(self)
        self.status = QLabel("Open a regional report to inspect arbors.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.build = QPushButton("Build Arbor Profile")
        self.build.setToolTip(
            "Build for every neuron in the source. Replaces the neighboring arbor profile on success."
        )
        self.cancel = QPushButton("Cancel")
        self.progress = QProgressBar()
        self.progress.hide()
        self.view = QComboBox()
        self.view.addItems(list(_COLUMNS))
        self.previous = QPushButton("Previous")
        self.next = QPushButton("Next")
        self.show_button = QPushButton("Show Arbor in 3D")
        self.clear_button = QPushButton("Clear Arbor Highlight")
        self.table = QTableWidget()
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setToolTip(
            "Sort this page using the column headers. Measurements count neurites only."
        )
        self.table.itemSelectionChanged.connect(self._selection_changed)
        for group in (
            (self.build, self.cancel),
            (self.progress,),
            (self.view, self.previous, self.next),
            (self.table,),
            (self.show_button, self.clear_button),
        ):
            row = QHBoxLayout()
            for item in group:
                row.addWidget(item)
            layout.addLayout(row)
        self.build.clicked.connect(self._build)
        self.cancel.clicked.connect(self._cancel)
        self.clear_button.clicked.connect(self._clear_highlight)
        self.show_button.clicked.connect(self._show)
        self.view.currentIndexChanged.connect(lambda *_: self._page(0))
        self.previous.clicked.connect(lambda: self._page(self._offset - PAGE_SIZE))
        self.next.clicked.connect(lambda: self._page(self._offset + PAGE_SIZE))
        self._has_more = False
        self._controls()

    def _controls(self):
        idle = self._job is None
        loaded = self.result is not None and idle
        self.build.setEnabled(self.snapshot is not None and idle)
        self.cancel.setEnabled(not idle)
        self.view.setEnabled(loaded)
        self.previous.setEnabled(loaded and self._offset > 0)
        self.next.setEnabled(loaded and self._has_more)
        self.show_button.setEnabled(loaded and self._key() is not None)
        self.clear_button.setEnabled(bool(self.highlight.layers))

    def _key(self):
        selected = self.table.selectionModel().selectedRows()
        if not selected or self.view.currentText() == "Coverage":
            return None
        return self.table.item(selected[0].row(), 0).data(Qt.UserRole)

    def _clear_highlight(self):
        self.highlight.clear()
        self._controls()

    def _selection_changed(self):
        if self._job and self._job[0] == "geometry":
            self._cancel()
        self._clear_highlight()

    def _cancel(self):
        if self._job:
            self._job[2].set()
            self.cancel.setEnabled(False)
            self.status.setText("Cancelling arbor work…")

    def _start(self, kind, task):
        token = Event()
        self._job = (
            kind,
            self.snapshot,
            token,
            self._executor.submit(task, token.is_set),
        )
        self._timer.start()
        self._controls()

    def set_snapshot(self, snapshot):
        if self._closed:
            return
        self.snapshot = snapshot
        self.result = None
        self.result_changed.emit(None)
        self.table.clearSelection()
        self.table.setRowCount(0)
        self._clear_highlight()
        if self._job:
            kind, old, event, _ = self._job
            if kind == "build" and (
                snapshot is None
                or (
                    snapshot.source_path == old.source_path
                    and snapshot.source == old.source
                    and snapshot.atlas_identity == old.atlas_identity
                )
            ):
                # A full-source build is independent of row selection.
                return
            event.set()
            self._job = None
        self.progress.hide()
        self._controls()
        if snapshot is None:
            self.status.setText("Waiting for a current regional report.")
        elif not default_arbor_profile_path(snapshot.source_path).is_file():
            self.status.setText(
                "No arbor profile. Build for the full source to inspect this cohort."
            )
        else:
            self.status.setText("Validating arbor profile…")
            self._start("open", lambda cancel: _open_result(snapshot, cancel))

    def _build(self):
        snapshot = self.snapshot
        self._progress = ("Starting arbor profile", 0, 1)
        self.progress.show()

        def update(stage, done, total):
            self._progress = (stage, done, total)

        self._start(
            "build",
            lambda cancel: build_arbor_profile(
                snapshot.source_path,
                snapshot.atlas,
                progress_callback=update,
                cancel_check=cancel,
            ),
        )

    def _page(self, offset):
        if self.result is None:
            return
        self._offset = offset
        self.table.clearSelection()
        self.table.setRowCount(0)
        self._clear_highlight()
        result, view = self.result, self.view.currentText()
        self._start("page", lambda cancel: result.page(view, offset, PAGE_SIZE, cancel))

    def _show(self):
        key, result = self._key(), self.result
        if key is not None:
            self._start(
                "geometry", lambda cancel: (key, _geometry(result, key, cancel))
            )

    def _poll(self):
        if self._job is None:
            self._timer.stop()
            return
        kind, snapshot, token, future = self._job
        if kind == "build":
            stage, done, total = self._progress
            self.progress.setRange(0, total)
            self.progress.setValue(done)
            self.status.setText(f"{stage} · {done:,}/{total:,}")
        if not future.done():
            return
        self._timer.stop()
        self._job = None
        self.progress.hide()
        self._controls()
        if token.is_set():
            self.status.setText("Arbor operation cancelled.")
            if kind == "build" and snapshot is not self.snapshot:
                self.set_snapshot(self.snapshot)
            return
        try:
            value = future.result()
            if kind == "build":
                self.set_snapshot(self.snapshot)
            elif snapshot is not self.snapshot:
                return
            elif kind == "open":
                self.result, self._counts = value
                self.result_changed.emit(self.result)
                self._page(0)
            elif kind == "page":
                self._populate(value)
            else:
                key, geometry = value
                if key == self._key():
                    self.highlight.show(key, geometry, snapshot.atlas.resolution_um)
                    self.status.setText(
                        f"Showing whole arbor {key[1]} of {key[0]} · {len(geometry[0]):,} nodes"
                    )
        except Exception as exc:
            logging.getLogger(__name__).exception("Arbor %s failed", kind)
            self.status.setText(f"Arbor {kind} failed. {exc}")
            if kind in ("open", "page"):
                self.result = None
                self.result_changed.emit(None)
        self._controls()

    def _populate(self, rows):
        self._has_more = len(rows) > PAGE_SIZE
        rows = rows[:PAGE_SIZE]
        columns = _COLUMNS[self.view.currentText()]
        self.table.setSortingEnabled(False)
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(astuple(row)):
                cell = QTableWidgetItem()
                cell.setData(Qt.DisplayRole, value if value is not None else "")
                if j == 0 and hasattr(row, "arbor_id"):
                    cell.setData(Qt.UserRole, (row.file_id, row.arbor_id))
                self.table.setItem(i, j, cell)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        coverage = ", ".join(
            f"{self._counts[status]:,} {status}"
            for status in ("resolved", "zero", "unresolved", "unavailable")
        )
        page = self._offset // PAGE_SIZE + 1
        self.status.setText(
            f"Cohort · {coverage}. Page {page} · {len(rows)} rows. "
            "Measurements exclude the soma. See Coverage for details."
        )

    def shutdown(self):
        self._closed = True
        self._timer.stop()
        self._cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.highlight.clear()
