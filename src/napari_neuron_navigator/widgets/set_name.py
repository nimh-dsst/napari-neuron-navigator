"""Required naming before set operations and manual membership changes."""

from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from ..neuron_sets import require_set_name


class SetNameDialog(QDialog):
    def __init__(self, parent, workflow):
        super().__init__(parent)
        self.workflow = workflow
        self.setWindowTitle("Name New Set")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("New set name (required):"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Enter a name for the new set")
        layout.addWidget(self.name_edit)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Create Set")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.name_edit.textChanged.connect(self._validate)
        self._validate()

    def _validate(self):
        try:
            self.workflow.validate_set_name(self.name_edit.text())
        except ValueError as exc:
            self.error.setText(str(exc))
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return False
        self.error.clear()
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)
        return True

    def accept(self):
        if self._validate():
            super().accept()


def request_set_name(parent, workflow):
    dialog = SetNameDialog(parent, workflow)
    try:
        if dialog.exec() != QDialog.Accepted:
            return None
        return require_set_name(dialog.name_edit.text())
    finally:
        dialog.deleteLater()
