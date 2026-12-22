"""Startup preferences for the Neuron Navigator Data tab."""

from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ..startup_settings import (
    ATLAS_OPTIONS,
    MAX_MIB,
    MAX_PROJECTS,
    SOMA_SYMBOLS,
    SomaDisplaySettings,
    StartupSettings,
)


class StartupSettingsDialog(QDialog):
    def __init__(self, settings: StartupSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Neuron Navigator Settings")
        self.resize(660, 720)
        layout = QVBoxLayout(self)
        projects = QGroupBox("Temporary projects")
        project_layout = QVBoxLayout(projects)
        folders = QFormLayout()
        folders.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        project_layout.addLayout(folders)
        layout.addWidget(projects)
        self.root = self._path(
            folders, "Temporary project root", settings.project_root, directory=True
        )
        self.root.setPlaceholderText("Leave blank to choose a project manually")
        self.count = QSpinBox()
        self.count.setRange(1, MAX_PROJECTS)
        self.count.setValue(settings.max_projects)
        folders.addRow("Projects to keep", self.count)
        self.storage_limit = QSpinBox()
        self.storage_limit.setRange(1, MAX_MIB)
        self.storage_limit.setValue(settings.max_mib)
        self.storage_limit.setSuffix(" MiB")
        folders.addRow("Total temporary storage", self.storage_limit)
        project_layout.addWidget(
            self._note(
                "Quick Start creates a folder here. Review older projects before deletion "
                "when either limit is exceeded. Use Save Project As... to keep your work."
            )
        )

        defaults = QGroupBox("Startup defaults")
        defaults_layout = QVBoxLayout(defaults)
        fields = QFormLayout()
        fields.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        defaults_layout.addLayout(fields)
        layout.addWidget(defaults)
        self.atlas = QComboBox()
        self.atlas.addItems(ATLAS_OPTIONS)
        self.atlas.setCurrentText(settings.atlas)
        fields.addRow("Default Allen atlas", self.atlas)
        self.parquet = self._path(fields, "Default neuron Parquet", settings.parquet)
        self.profile = self._path(fields, "Regional profile", settings.regional_profile)
        self.profile.setPlaceholderText("Optional · otherwise look beside the Parquet")
        self.cache = self._path(
            fields, "Flatmap cache", settings.flatmap_cache, directory=True
        )
        self.cache.setPlaceholderText("Optional · flatmap region cache folder")
        self.auto_start = QCheckBox("Open the default Parquet on startup")
        self.auto_start.setChecked(settings.auto_start)
        defaults_layout.addWidget(self.auto_start)
        defaults_layout.addWidget(
            self._note(
                "Pick a root and a Parquet to enable automatic startup. Save also opens "
                "the database if enabled and no project is open. "
                "Restart the plugin to switch atlases. Only cached atlases load automatically."
            )
        )

        display = QGroupBox("Display")
        display_layout = QFormLayout(display)
        display_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.query_result_colors = QComboBox()
        self.query_result_colors.addItem("Color", True)
        self.query_result_colors.addItem("Gray", False)
        self.query_result_colors.setCurrentIndex(
            self.query_result_colors.findData(settings.color_query_results)
        )
        self.query_result_colors.setToolTip(
            "Give each neuron in a new query result a palette color or show all in gray."
        )
        display_layout.addRow("Query result colors", self.query_result_colors)
        self.remove_outside_data = QCheckBox("Remove somas outside the Data table")
        self.remove_outside_data.setToolTip(
            "Show only previously added somas that belong to Data. "
            "Uncheck to keep earlier somas for comparison, including across mask queries."
        )
        self.remove_outside_data.setChecked(settings.somas.remove_outside_data)
        display_layout.addRow(self.remove_outside_data)
        self.soma_symbol = QComboBox()
        for symbol, label in SOMA_SYMBOLS.items():
            self.soma_symbol.addItem(label, symbol)
        self.soma_symbol.setCurrentIndex(
            self.soma_symbol.findData(settings.somas.symbol)
        )
        self.soma_color = QPushButton()
        self._set_soma_color(QColor(settings.somas.color))
        self.soma_color.clicked.connect(self._choose_soma_color)
        comparison = QHBoxLayout()
        comparison.addWidget(self.soma_symbol)
        comparison.addWidget(self.soma_color)
        display_layout.addRow("Somas outside Data", comparison)
        for control in (self.soma_symbol, self.soma_color):
            control.setDisabled(self.remove_outside_data.isChecked())
            self.remove_outside_data.toggled.connect(control.setDisabled)
        layout.addWidget(display)

        self.root.textChanged.connect(self._update_controls)
        self.parquet.textChanged.connect(self._update_controls)
        self._update_controls()
        self.error = self._note("")
        self.error.setTextFormat(Qt.PlainText)
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _note(text):
        label = QLabel(text)
        label.setWordWrap(True)
        return label

    def _set_soma_color(self, color):
        self._comparison_color = color
        self.soma_color.setText(f"Color {color.name().upper()}…")
        foreground = "black" if color.lightness() > 127 else "white"
        self.soma_color.setStyleSheet(
            f"QPushButton:enabled {{ background-color: {color.name()}; color: {foreground}; }}"
        )

    def _choose_soma_color(self):
        color = QColorDialog.getColor(
            self._comparison_color, self, "Choose color for somas outside Data"
        )
        if color.isValid():
            self._set_soma_color(color)

    def _path(self, form, label, value, *, directory=False):
        edit = QLineEdit(value)
        edit.setClearButtonEnabled(True)
        button = QPushButton("Browse...")

        def browse():
            if directory:
                path = QFileDialog.getExistingDirectory(self, label, edit.text())
            else:
                path, _ = QFileDialog.getOpenFileName(
                    self, label, edit.text(), "Parquet (*.parquet)"
                )
            if path:
                edit.setText(path)

        button.clicked.connect(browse)
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        row.addWidget(button)
        form.addRow(label, row)
        return edit

    def _update_controls(self):
        root = bool(self.root.text().strip())
        self.storage_limit.setEnabled(root)
        self.count.setEnabled(root)
        self.auto_start.setEnabled(root and bool(self.parquet.text().strip()))

    def _save(self):
        def path(edit):
            text = edit.text().strip()
            return str(Path(text).expanduser().resolve()) if text else ""

        try:
            settings = StartupSettings(
                project_root=path(self.root),
                max_projects=self.count.value(),
                max_mib=self.storage_limit.value(),
                atlas=self.atlas.currentText(),
                parquet=path(self.parquet),
                regional_profile=path(self.profile),
                flatmap_cache=path(self.cache),
                auto_start=self.auto_start.isChecked(),
                color_query_results=self.query_result_colors.currentData(),
                somas=SomaDisplaySettings(
                    remove_outside_data=self.remove_outside_data.isChecked(),
                    symbol=self.soma_symbol.currentData(),
                    color=self._comparison_color.name(),
                ),
            )
            settings.save()
        except (OSError, ValueError, RuntimeError) as exc:
            self.error.setText(str(exc))
            self.error.show()
            self.resize(
                self.width(), max(self.height(), self.heightForWidth(self.width()))
            )
            return
        self.settings = settings
        self.accept()
