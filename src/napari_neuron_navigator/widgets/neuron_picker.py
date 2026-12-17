"""Explicit manual additions by source catalog selection and pasted file IDs."""

import re

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QVBoxLayout,
)


class NeuronPickerDialog(QDialog):
    def __init__(self, catalog, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Neurons / Create Child Set")
        self.resize(650, 600)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Choose source neurons and/or paste exact file_id values. The result is saved as a new child set."
            )
        )
        self.search = QLineEdit()
        self.search.setPlaceholderText(
            "Find source neurons by file ID, neuron ID, or subject…"
        )
        layout.addWidget(self.search)
        self.neurons = QListWidget()
        self.neurons.setSelectionMode(QAbstractItemView.ExtendedSelection)
        for row in catalog.to_dict("records"):
            identity = str(row["file_id"])
            item = QListWidgetItem(
                f"{identity} · {row.get('neuron_id', '')} · {row.get('subject', '')}"
            )
            item.setData(Qt.UserRole, identity)
            self.neurons.addItem(item)
        layout.addWidget(self.neurons)
        self.pasted = QPlainTextEdit()
        self.pasted.setPlaceholderText(
            "Paste file_id values, one per line or separated by commas"
        )
        self.pasted.setMaximumHeight(120)
        layout.addWidget(self.pasted)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.search.textChanged.connect(self._filter)

    def _filter(self, text):
        text = text.casefold()
        for index in range(self.neurons.count()):
            item = self.neurons.item(index)
            item.setHidden(text not in item.text().casefold())

    def selected_file_ids(self):
        chosen = [item.data(Qt.UserRole) for item in self.neurons.selectedItems()]
        chosen.extend(
            value.strip()
            for value in re.split(r"[,\r\n]+", self.pasted.toPlainText())
            if value.strip()
        )
        return tuple(dict.fromkeys(chosen))
