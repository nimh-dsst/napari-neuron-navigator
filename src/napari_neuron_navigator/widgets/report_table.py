"""Paged read-only inspection of compact Arrow report tables."""

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class ReportTable(QWidget):
    row_changed = Signal()
    page_size = 100

    def __init__(self):
        super().__init__()
        self.data = None
        self.offset = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget()
        self.table.setMinimumHeight(150)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemSelectionChanged.connect(self.row_changed.emit)
        layout.addWidget(self.table)
        controls = QHBoxLayout()
        self.previous = QPushButton("Previous")
        self.previous.clicked.connect(lambda: self._page(self.offset - self.page_size))
        self.next = QPushButton("Next")
        self.next.clicked.connect(lambda: self._page(self.offset + self.page_size))
        self.status = QLabel()
        self.status.setWordWrap(True)
        controls.addWidget(self.previous)
        controls.addWidget(self.status, 1)
        controls.addWidget(self.next)
        layout.addLayout(controls)
        self.set_data(None)

    def set_data(self, data, reason=""):
        self.data = data
        self._page(0, reason)

    def selected(self):
        indexes = self.table.selectionModel().selectedRows()
        if self.data is None or not indexes:
            return None
        return self.data.slice(self.offset + indexes[0].row(), 1).to_pylist()[0]

    def _page(self, offset, reason=""):
        self.table.clearSelection()
        self.table.clear()
        self.offset = offset
        size = 0 if self.data is None else len(self.data)
        page = (
            []
            if self.data is None
            else self.data.slice(offset, self.page_size).to_pylist()
        )
        columns = [] if self.data is None else self.data.column_names
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels([c.replace("_", " ") for c in columns])
        self.table.setRowCount(len(page))
        for i, row in enumerate(page):
            for j, value in enumerate(row.values()):
                text = (
                    "—"
                    if value is None
                    else (f"{value:.8g}" if isinstance(value, float) else str(value))
                )
                item = QTableWidgetItem(text)
                item.setToolTip(
                    str(value)
                    if value is not None
                    else "Unavailable. See status or reason in this row."
                )
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self.previous.setEnabled(offset > 0)
        self.next.setEnabled(offset + len(page) < size)
        self.status.setText(
            reason
            or (
                f"{offset + 1:,}–{offset + len(page):,} of {size:,}"
                if size
                else "No rows"
            )
        )
