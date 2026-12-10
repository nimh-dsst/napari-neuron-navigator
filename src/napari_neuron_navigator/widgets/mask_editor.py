"""Separate 3D mask editor using napari's slice, volume, and Labels tools."""

from __future__ import annotations

import logging
import sys
from copy import deepcopy
from functools import partial
from math import prod
from threading import Event
from time import monotonic

import numpy as np
from qtpy.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..analysis.mask_atlas import region_operand, region_overlap, resolved_region_ids
from ..analysis.mask_operations import (
    MaskOperationCancelled,
    check_cancelled,
    combine_masks,
    detect_objects,
    editable_copy,
    foreground,
    morphology,
    split_hemispheres,
)
from ..mask_import import align_existing_mask, read_mask_nrrd
from ..mask_layers import (
    PreparedMask,
    derived_metadata,
    is_mask,
    mask_colormap,
    publish_masks,
    source_records,
)
from ..mask_models import (
    MaskGrid,
    layer_affine,
    layer_identity,
    native_atlas_grid,
    validate_native_mask,
)
from ._macos_window import native_fullscreen_active
from .collapsible_section import CollapsibleSection
from .mask_editor_references import REFERENCE_KEY, MaskEditorReferences
from .mask_label_selector import MaskLabelSelector
from .region_selector import RegionSelectorWidget

logger = logging.getLogger(__name__)
_IS_MACOS = sys.platform == "darwin"


class _ObjectTableItem(QTableWidgetItem):
    """Sort numeric values without parsing or rounding their display text."""

    def __lt__(self, other):
        left, right = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return left < right
        return super().__lt__(other)


class MaskOperationWorker(QObject):
    finished = Signal(object)
    error = Signal(str)
    done = Signal()
    progress = Signal(str, int, int)

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.cancelled = Event()

    def run(self):
        last = [0.0]

        def progress(message, completed, total):
            if completed == total or monotonic() - last[0] > 0.1:
                last[0] = monotonic()
                self.progress.emit(message, completed, total)

        try:
            result = self.task(self.cancelled.is_set, progress)
            check_cancelled(self.cancelled.is_set)
            self.finished.emit(result)
        except MaskOperationCancelled as exc:
            self.error.emit(str(exc))
        except Exception as exc:
            logger.exception("Mask editor operation failed")
            self.error.emit(str(exc))
        finally:
            self.done.emit()


def snapshot_volume(array, cancel, progress):
    array = np.asarray(array)
    snapshot = np.empty_like(array)
    for start in range(0, array.shape[0], 8):
        check_cancelled(cancel)
        snapshot[start : start + 8] = array[start : start + 8]
        progress("Snapshotting mask", min(start + 8, array.shape[0]), array.shape[0])
    return snapshot


class MaskEditorWidget(QWidget):
    """Controller/controls; a ViewerModel can replace the canvas in Qt tests."""

    def __init__(self, owner, preview_viewer, parent=None):
        super().__init__(parent)
        self.owner, self.preview_viewer = owner, preview_viewer
        self.thread = self.worker = None
        self._closed = self._discard_pending = False
        self._native_close_pending = False
        self._hide_generation = self._input_revision = 0
        self._pending = self._pending_context = self._detection = None
        self._overlap_context = self._overlap_settings = None
        self._draft_dirty = False
        self._atlas_object = None
        self._label_signature = None
        self._label_layer_ids = ()
        self._label_refresh_timer = QTimer(self)
        self._label_refresh_timer.setSingleShot(True)
        self._label_refresh_timer.timeout.connect(self._refresh_label_values)
        self._setup_ui()
        self.refresh_sources()

    def _button(self, text, callback, layout):
        button = QPushButton(text)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def sizeHint(self):
        size = super().sizeHint()
        # Hidden reference pages should not widen the dock at the expense of
        # the canvas. Users can still resize it within the normal limits.
        size.setWidth(460)
        return size

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.addWidget(
            QLabel("Preview here. Create Mask(s) saves new layers in the main viewer.")
        )
        self.controls = QWidget()
        controls_layout = QVBoxLayout(self.controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        self.editor_tabs = QTabWidget()
        controls_layout.addWidget(self.editor_tabs)
        self.mask_page = QWidget()
        box = QVBoxLayout(self.mask_page)
        box.setContentsMargins(4, 4, 4, 4)
        root.addWidget(self.controls, 1)
        self.source_section = CollapsibleSection("Source and labels")
        box.addWidget(self.source_section)
        source_layout = self.source_section.content_layout()
        source_form = QFormLayout()
        source_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.source = QComboBox()
        self.source.currentIndexChanged.connect(self._source_changed)
        source_form.addRow("Source mask", self.source)
        self.grid_details = QLabel("")
        self.grid_details.setWordWrap(True)
        self.labels = MaskLabelSelector()
        self.labels.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.labels.selection_changed.connect(self._invalidate)
        source_form.addRow("Label values", self.labels)
        source_layout.addLayout(source_form)
        self.merge_labels = QCheckBox("Combine selected labels into binary foreground")
        self.merge_labels.toggled.connect(self._invalidate)
        source_layout.addWidget(self.merge_labels)
        preview_actions = QHBoxLayout()
        self._button("Preview Editable Copy", self.preview_copy, preview_actions)
        self.set_color_button = self._button(
            "Set label color…", self.set_label_color, preview_actions
        )
        self.set_color_button.setEnabled(False)
        self.set_color_button.setToolTip(
            "Preview a mask, then select a nonzero label in its napari layer controls."
        )
        source_layout.addLayout(preview_actions)
        tool_form = QFormLayout()
        tool_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.tool_selector = QComboBox()
        tool_form.addRow("Tool", self.tool_selector)
        box.addLayout(tool_form)
        self.tabs = QStackedWidget()
        self.tabs.setMinimumHeight(120)
        self.tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        box.addWidget(self.tabs, 1)

        _objects, object_layout = self._tool_page("Objects")
        self.connectivity = QComboBox()
        for value in (6, 18, 26):
            self.connectivity.addItem(f"{value} neighbors", value)
        self.connectivity.currentIndexChanged.connect(self._invalidate)
        object_layout.addWidget(self.connectivity)
        self._button("Find Objects", self.find_objects, object_layout)
        self.objects = QTableWidget(0, 4)
        self.objects.setHorizontalHeaderLabels(
            ["Object", "Source label", "Voxels", "Volume (µm³)"]
        )
        self.objects.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.objects.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.objects.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.objects.setMinimumHeight(80)
        self.objects.sortByColumn(0, Qt.AscendingOrder)
        self.objects.setSortingEnabled(True)
        object_layout.addWidget(self.objects)
        self._button("Preview Selected Objects", self.preview_objects, object_layout)
        self.reference = QComboBox()
        self.reference.addItem("Left / right (no reference)", None)
        self.reference.addItem("Ipsilateral to left", "left")
        self.reference.addItem("Ipsilateral to right", "right")
        object_layout.addWidget(self.reference)
        self._button(
            "Preview Hemisphere Split", self.preview_hemispheres, object_layout
        )
        _morph, morph_layout = self._tool_page("Morphology")
        form = QFormLayout()
        self.morph_units = QComboBox()
        self.morph_units.addItem("Iterations (voxels)", "iterations")
        self.morph_units.addItem("Physical radius (µm)", "physical")
        self.iterations = QSpinBox()
        self.iterations.setRange(1, 1000)
        self.radius = QDoubleSpinBox()
        self.radius.setRange(0, 10000)
        self.radius.setValue(25)
        form.addRow("Method", self.morph_units)
        form.addRow("Iterations", self.iterations)
        form.addRow("Radius (µm)", self.radius)
        morph_layout.addLayout(form)
        morph_layout.addWidget(
            QLabel(
                "Voxel operations use the connectivity selected in Objects. Outside the volume is background."
            )
        )
        self._button(
            "Preview Dilation", lambda: self.preview_morphology("dilate"), morph_layout
        )
        self._button(
            "Preview Erosion", lambda: self.preview_morphology("erode"), morph_layout
        )
        morph_layout.addStretch()

        combine, combine_layout = self._tool_page("Combine Masks")
        self.combine_tab = combine
        combine_layout.addWidget(
            QLabel(
                "Select two or more masks. Results are binary masks of the selected positive label values."
            )
        )
        self.combine_sources = QListWidget()
        self.combine_sources.setSelectionMode(QAbstractItemView.ExtendedSelection)
        combine_layout.addWidget(self.combine_sources)
        self._button(
            "Preview Intersection",
            lambda: self.preview_combination("intersection"),
            combine_layout,
        )
        self._button(
            "Preview Union", lambda: self.preview_combination("union"), combine_layout
        )
        _atlas_page, atlas_layout = self._tool_page("Allen Regions")
        self.region_section = CollapsibleSection("Choose regions", expanded=False)
        region_layout = self.region_section.content_layout()
        self.region_picker = RegionSelectorWidget(show_include_children=False)
        self.region_picker._tree.setMinimumHeight(100)
        self.region_picker._tree.setMaximumHeight(180)
        region_layout.addWidget(self.region_picker)
        self.descendants = QCheckBox("Include descendants")
        self.descendants.setChecked(True)
        region_layout.addWidget(self.descendants)
        self.hemisphere = QComboBox()
        for name, value in (
            ("Both hemispheres", None),
            ("Left", "left"),
            ("Right", "right"),
        ):
            self.hemisphere.addItem(name, value)
        atlas_layout.addWidget(self.hemisphere)
        self.rollup = QCheckBox("Roll up ancestor regions (rows overlap)")
        atlas_layout.addWidget(self.rollup)
        self._button("Calculate Allen Overlap", self.calculate_overlap, atlas_layout)
        self.overlap = QTableWidget(0, 6)
        self.overlap.setHorizontalHeaderLabels(
            ["ID", "Acronym", "Region", "Voxels", "µm³", "% of selected mask"]
        )
        self.overlap.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.overlap.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.overlap.setMinimumHeight(80)
        self.overlap.setToolTip(
            "Percent denominator: positive selected-mask voxels after the hemisphere filter. Ancestor rows overlap."
        )
        atlas_layout.addWidget(self.overlap)
        self._button("Preview Selected Overlap", self.preview_overlap, atlas_layout)
        self._button(
            "Preview Region Intersection",
            lambda: self.preview_region_operation("intersection"),
            region_layout,
        )
        self._button(
            "Preview Region Union",
            lambda: self.preview_region_operation("union"),
            region_layout,
        )
        atlas_layout.addWidget(self.region_section)

        _import_page, import_layout = self._tool_page("Import")
        self.import_convention = QComboBox()
        self.import_convention.addItem("Anatomical space from NRRD header", "header")
        self.import_convention.addItem(
            "Header coordinates are already in atlas axes", "atlas"
        )
        self.import_convention.addItem(
            "Already on atlas grid (explicit native interpretation)", "native"
        )
        import_layout.addWidget(self.import_convention)
        self.import_units = QComboBox()
        self.import_units.addItem("Units from header", None)
        self.import_units.addItem("Micrometers (µm)", "um")
        self.import_units.addItem("Millimeters (mm)", "mm")
        import_layout.addWidget(self.import_units)
        self.align_import = QCheckBox("Align to Atlas Grid (nearest neighbor)")
        import_layout.addWidget(self.align_import)
        self.registered_import = QCheckBox(
            "I confirm this volume is anatomically registered\nto the selected atlas"
        )
        import_layout.addWidget(self.registered_import)
        import_layout.addWidget(
            QLabel(
                "Header anatomical coordinates use the selected atlas's anatomical corner convention. Grid alignment does not register anatomy. Review origin, spacing, and overlays before using an imported mask."
            )
        )
        self._button("Import NRRD...", self.import_nrrd, import_layout)
        self._button(
            "Align Selected Mask to Atlas Grid", self.align_selected_mask, import_layout
        )
        import_layout.addStretch()

        self.advanced_section = CollapsibleSection(
            "Advanced / grid details", expanded=False
        )
        advanced_layout = self.advanced_section.content_layout()
        budget = QHBoxLayout()
        budget.addWidget(QLabel("Working memory budget (MiB)"))
        self.memory_budget = QSpinBox()
        self.memory_budget.setRange(64, 65536)
        self.memory_budget.setValue(2048)
        budget.addWidget(self.memory_budget)
        advanced_layout.addLayout(budget)
        advanced_layout.addWidget(self.grid_details)
        box.addWidget(self.advanced_section)
        self.editor_tabs.addTab(self.mask_page, "Masks")
        self.references = MaskEditorReferences(self)
        self.editor_tabs.addTab(self.references, "References")
        self.output_name = QLineEdit()
        self.output_name.setPlaceholderText(
            "Optional output name; split results receive suffixes"
        )
        root.addWidget(self.output_name)
        save_actions = QHBoxLayout()
        self.create = self._button("Create Mask(s)", self.commit_outputs, save_actions)
        self.create.setEnabled(False)
        self.discard_all_button = self._button(
            "Discard All", self.discard_all, save_actions
        )
        root.addLayout(save_actions)
        self.discard_all_button.setToolTip(
            "Cancel active work and clear editor previews, edits, and result tables. Saved masks are kept."
        )
        self.progress = QProgressBar()
        job_actions = QHBoxLayout()
        job_actions.addWidget(self.progress, 1)
        self.cancel = self._button("Cancel", self.cancel_job, job_actions)
        root.addLayout(job_actions)
        self.cancel.setEnabled(False)
        self.progress.hide()
        self.cancel.hide()
        self.status = QLabel("Select a mask or import a NRRD.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.setMinimumWidth(420)
        self.setMaximumWidth(620)
        for combo in self.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(18)
        for label in self.findChildren(QLabel):
            label.setWordWrap(True)
        self.combine_sources.itemSelectionChanged.connect(self._source_changed)
        self.tabs.currentChanged.connect(self._source_changed)
        self.tool_selector.currentIndexChanged.connect(self.tabs.setCurrentIndex)
        self.tabs.currentChanged.connect(self.tool_selector.setCurrentIndex)
        self.preview_viewer.layers.selection.events.active.connect(
            self._update_color_button
        )

    def _tool_page(self, title):
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        scroll.setWidget(content)
        page_layout.addWidget(scroll)
        self.tabs.addWidget(page)
        self.tool_selector.addItem(title)
        return page, layout

    def _color_layer(self):
        layer = self.preview_viewer.layers.selection.active
        if self._pending and any(layer is draft for draft in self._draft_layers()):
            return layer
        return None

    def _update_color_button(self, *_args):
        layer = self._color_layer()
        label = int(layer.selected_label) if layer is not None else 0
        self.set_color_button.setEnabled(layer is not None and label > 0)
        self.set_color_button.setToolTip(
            f"Choose the display color for label {label} in {layer.name}."
            if layer is not None and label > 0
            else "Preview a mask, then select a nonzero label in its napari layer controls."
        )

    def set_label_color(self):
        """Change the selected draft label's appearance without changing voxels."""
        from napari.utils import DirectLabelColormap

        layer = self._color_layer()
        if layer is None or self.thread is not None:
            return
        label = int(layer.selected_label)
        if label <= 0:
            return
        current = deepcopy(layer.colormap)
        current.use_selection = False
        initial = current.map(label)
        color = QColorDialog.getColor(
            QColor.fromRgbF(*map(float, initial)),
            self,
            f"Color for label {label} — {layer.name}",
            QColorDialog.ShowAlphaChannel,
        )
        if not color.isValid() or self._color_layer() is not layer:
            return
        if isinstance(current, DirectLabelColormap):
            colors = dict(current.color_dict)
        else:
            values = set()
            for start in range(0, layer.data.shape[0], 8):
                values.update(map(int, np.unique(layer.data[start : start + 8])))
            colors = {value: current.map(value) for value in values}
        # Newly painted IDs should stay visible even after choosing a direct
        # color mapping. Background stays transparent in every case.
        if None not in colors or colors[None][3] == 0:
            colors[None] = (0.8, 0.8, 0.8, 1.0)
        colors[0] = (0.0, 0.0, 0.0, 0.0)
        colors[label] = color.getRgbF()
        layer.colormap = DirectLabelColormap(
            color_dict=colors,
            use_selection=layer.show_selected_label,
            selection=label,
        )
        self.status.setText(
            f"Color updated for label {label}. Create Mask(s) saves the preview and its colors."
        )

    def _layers(self):
        return [layer for layer in self.owner._iter_viewer_layers() if is_mask(layer)]

    def refresh_sources(self):
        if self._closed:
            return
        previous = self.source.currentData()
        selected = {
            item.data(Qt.UserRole) for item in self.combine_sources.selectedItems()
        }
        self.source.blockSignals(True)
        self.combine_sources.blockSignals(True)
        self.source.clear()
        self.combine_sources.clear()
        for layer in self._layers():
            identity = layer_identity(layer)
            self.source.addItem(layer.name, identity)
            item = QListWidgetItem(layer.name)
            item.setData(Qt.UserRole, identity)
            self.combine_sources.addItem(item)
            item.setSelected(identity in selected)
        index = self.source.findData(previous)
        self.source.setCurrentIndex(max(0, index))
        self.source.blockSignals(False)
        self.combine_sources.blockSignals(False)
        self._refresh_label_values()
        atlas = getattr(self.owner, "_atlas", None)
        if atlas is not self._atlas_object:
            self._atlas_object = atlas
            self.references.set_atlas(atlas)
            if atlas is not None:
                self.region_picker.set_atlas(atlas)
            self._invalidate()
        if previous != self.source.currentData():
            self._invalidate()

    def _source_changed(self, *_args):
        self._invalidate()
        self._refresh_label_values()

    def _refresh_label_values(self, layers=None):
        if self._closed:
            return
        if layers is None:
            ids = (
                {
                    item.data(Qt.UserRole)
                    for item in self.combine_sources.selectedItems()
                }
                if self.tabs.currentWidget() is self.combine_tab
                else {self.source.currentData()}
            )
            layers = [layer for layer in self._layers() if layer_identity(layer) in ids]
        signature = tuple(
            (layer, layer.metadata.get("mask_revision", 0), id(layer.data))
            for layer in layers
        )
        if signature == self._label_signature:
            return
        identities = tuple(layer_identity(layer) for layer in layers)
        arrays = [np.asarray(layer.data) for layer in layers]
        integer_masks = all(array.dtype.kind in "bui" for array in arrays)
        values = set()
        if integer_masks:
            for array in arrays:
                # Scan in slabs rather than copying/sorting a whole atlas volume.
                for start in range(0, array.shape[0], 8):
                    values.update(
                        int(value)
                        for value in np.unique(array[start : start + 8])
                        if value > 0
                    )
        self.labels.set_values(
            values,
            reset=identities != self._label_layer_ids,
            empty_text=(
                "No mask selected"
                if not layers
                else "No nonzero labels"
                if integer_masks
                else "All positive voxels"
            ),
        )
        self._label_signature = signature
        self._label_layer_ids = identities

    def _invalidate(self, *_args):
        self._input_revision += 1
        self._label_refresh_timer.start(0)
        self.create.setEnabled(False)
        if any(
            not layer.metadata.get(REFERENCE_KEY)
            for layer in self.preview_viewer.layers
        ):
            self.status.setText(
                "Inputs changed. Existing previews are kept; preview the operation again before creating masks, or use Discard All."
            )

    def _bind_preview_canvas(self):
        """Use this viewer's GL context when replacing or discarding its layers."""
        window = getattr(self.preview_viewer, "window", None)
        qt_viewer = getattr(window, "_qt_viewer", None)
        canvas = getattr(getattr(qt_viewer, "canvas", None), "_scene_canvas", None)
        if canvas is not None:
            canvas.set_current()

    def discard_all(self):
        """Explicitly discard temporary editor work, keeping saved masks intact."""
        self.cancel_job()
        self._discard_pending = self.thread is not None
        self._input_revision += 1
        self._pending = self._pending_context = self._detection = None
        self._bind_preview_canvas()
        self._clear_preview_layers()
        self._draft_dirty = False
        self.create.setEnabled(False)
        self.objects.setRowCount(0)
        self.overlap.setRowCount(0)
        self._overlap_context = None
        self._overlap_settings = None
        self.output_name.clear()
        self.grid_details.clear()
        self.progress.setValue(0)
        self._update_color_button()
        self.status.setText(
            "Discarded all editor previews and results. Saved masks are unchanged."
            + (" Cancelling active work." if self._discard_pending else "")
        )

    def _clear_preview_layers(self):
        for layer in list(self.preview_viewer.layers):
            if not layer.metadata.get(REFERENCE_KEY):
                self.preview_viewer.layers.remove(layer)

    def _selected_layers(self, multiple=False):
        ids = (
            {item.data(Qt.UserRole) for item in self.combine_sources.selectedItems()}
            if multiple
            else {self.source.currentData()}
        )
        layers = [layer for layer in self._layers() if layer_identity(layer) in ids]
        if len(layers) < (2 if multiple else 1):
            raise ValueError(
                "Select at least two masks." if multiple else "Select a source mask."
            )
        return layers

    def _labels(self, layers=None):
        self._refresh_label_values(layers)
        return self.labels.selected_labels()

    def _context(self, layers):
        flow = self.owner._workflow
        return (
            flow.store,
            flow.store.data["active_source"],
            getattr(self.owner, "_atlas", None),
            tuple(
                (
                    layer,
                    layer_identity(layer),
                    layer.metadata.get("mask_revision", 0),
                    id(layer.data),
                    layer_affine(layer).tobytes(),
                )
                for layer in layers
            ),
            self._input_revision,
        )

    def _current(self, context):
        if context is None:
            return False
        store, source, atlas, layers, revision = context
        if (
            self._closed
            or revision != self._input_revision
            or self.owner._workflow.store is not store
            or store._lock_stream is None
        ):
            return False
        if (
            store.data["active_source"] != source
            or getattr(self.owner, "_atlas", None) is not atlas
        ):
            return False
        live = self.owner._iter_viewer_layers()
        return all(
            any(layer is candidate for candidate in live)
            and layer.metadata.get("layer_uuid") == identity
            and layer.metadata.get("mask_revision", 0) == revision
            and id(layer.data) == data_id
            and layer_affine(layer).tobytes() == transform
            for layer, identity, revision, data_id, transform in layers
        )

    def _run(self, task, callback, *, layers=(), bytes_per_voxel=12):
        if self._closed:
            raise ValueError("The mask editor has shut down.")
        if self.thread is not None:
            raise ValueError("Wait for the current mask operation or cancel it.")
        self.owner._workflow.require_project(source=True)
        if getattr(self.owner, "_project_task", None) is not None:
            raise ValueError("Wait for the current project operation.")
        required = sum(np.asarray(layer.data).nbytes for layer in layers)
        required += (
            max((np.asarray(layer.data).size for layer in layers), default=0)
            * bytes_per_voxel
        )
        if required > self.memory_budget.value() * 1024**2:
            raise ValueError(
                f"Estimated working arrays need {required / 1024**2:.0f} MiB. Select fewer outputs or explicitly increase the memory budget; no data were reduced."
            )
        self.owner._flush_recipe_layer_save()
        context = self._context(layers)
        self._job_context = context
        self.controls.setEnabled(False)
        self.create.setEnabled(False)
        self.cancel.setEnabled(True)
        self.progress.show()
        self.cancel.show()
        self.progress.setValue(0)
        thread = QThread(self)
        worker = MaskOperationWorker(task)
        worker.moveToThread(thread)
        self.thread, self.worker = thread, worker
        for draft in self._draft_layers():
            draft.editable = False

        def finished(result):
            if worker.cancelled.is_set() or not self._current(context):
                self.status.setText(
                    "Result discarded because inputs or project changed; no masks were created."
                )
                return
            try:
                callback(result, context)
            except Exception as exc:
                logger.exception("Could not publish mask editor result")
                self.status.setText(f"Could not create masks: {exc}")

        worker.finished.connect(finished)
        worker.error.connect(self.status.setText)
        worker.progress.connect(
            lambda message, completed, total: (
                self.status.setText(message),
                self.progress.setValue(int(100 * completed / total) if total else 0),
            )
        )
        worker.done.connect(thread.quit, Qt.DirectConnection)
        worker.done.connect(worker.deleteLater)

        def cleaned():
            self.thread = self.worker = None
            self.controls.setEnabled(True)
            self.create.setEnabled(
                bool(self._pending) and self._current(self._pending_context)
            )
            self.cancel.setEnabled(False)
            self.progress.hide()
            self.cancel.hide()
            self._update_color_button()
            QTimer.singleShot(0, self.references.load_requested_template)
            for draft in self._draft_layers():
                draft.editable = bool(self._pending and len(self._pending) == 1)
            if self._discard_pending:
                self._discard_pending = False
                self.progress.setValue(0)
                self.status.setText(
                    "Discarded all editor previews and results. Saved masks are unchanged."
                )

        thread.finished.connect(cleaned)
        thread.finished.connect(thread.deleteLater)
        thread.started.connect(worker.run)
        thread.start()

    def _inputs(self, multiple=False, native=False):
        layers = self._selected_layers(multiple)
        atlas = getattr(self.owner, "_atlas", None)
        if native:
            if atlas is None:
                raise ValueError(
                    "Load an atlas before using Allen regions or hemisphere splitting."
                )
            for layer in layers:
                validate_native_mask(layer, atlas)
        grids = [MaskGrid.from_layer(layer, atlas) for layer in layers]
        for grid in grids[1:]:
            grids[0].assert_compatible(grid)
        return (
            layers,
            grids[0],
            source_records(layers, atlas),
            self._labels(layers),
            atlas,
        )

    @staticmethod
    def _snapshots(arrays, records, store, cancel, progress):
        records = deepcopy(records)
        snapshots = []
        for array, record in zip(arrays, records, strict=True):
            snapshot = snapshot_volume(array, cancel, progress)
            foreground(snapshot)  # validation includes finite values
            record["array_artifact"] = store.put_array(snapshot)
            snapshots.append(snapshot)
        return snapshots, records

    def _operation(
        self,
        name,
        function,
        *,
        multiple=False,
        native=False,
        extra=None,
        bytes_per_voxel=16,
    ):
        try:
            layers, grid, records, labels, atlas = self._inputs(multiple, native)
            arrays = tuple(layer.data for layer in layers)
            store = self.owner._workflow.store
            params = {"labels": labels, **(extra or {})}
            colormap = (
                deepcopy(layers[0].colormap)
                if name == "Edited copy" and hasattr(layers[0], "selected_label")
                else None
            )
            if colormap is not None:
                colormap.use_selection = False
            atlas_name = getattr(atlas, "atlas_name", None)
            eligible = atlas is not None
            if eligible:
                try:
                    for layer in layers:
                        validate_native_mask(layer, atlas)
                except ValueError:
                    eligible = False

            def task(cancel, progress):
                snapshots, pinned = self._snapshots(
                    arrays, records, store, cancel, progress
                )
                if name.startswith("Region "):
                    params["resolved_region_ids"] = resolved_region_ids(
                        atlas, params["region_ids"], params["include_descendants"]
                    )
                results = function(snapshots, labels, atlas, cancel, progress)
                outputs = []
                for suffix, volume in results.items():
                    metadata = derived_metadata(pinned, name, params)
                    metadata.update(
                        mask_query_source=bool(eligible), atlas_name=atlas_name
                    )
                    metadata["mask_foreground_voxels"] = int(np.count_nonzero(volume))
                    metadata["mask_binary"] = name != "Edited copy"
                    outputs.append(
                        PreparedMask(
                            f"{name}: {records[0]['name']} {suffix}".strip(),
                            volume,
                            grid,
                            metadata,
                            colormap=colormap,
                        )
                    )
                return outputs

            self._run(
                task, self._show_outputs, layers=layers, bytes_per_voxel=bytes_per_voxel
            )
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def _draft_layer(self):
        return next(iter(self._draft_layers()), None)

    def _draft_layers(self):
        return [
            layer
            for layer in self.preview_viewer.layers
            if layer.metadata.get("mask_editor_draft")
        ]

    def _drafts_current(self, context):
        return all(
            any(layer is current for current in self._draft_layers())
            and layer.metadata.get("mask_editor_revision", 0) == revision
            and id(layer.data) == data_id
            and layer_affine(layer).tobytes() == transform
            for layer, revision, data_id, transform in context
        )

    def _show_outputs(self, outputs, context):
        self._bind_preview_canvas()
        self._clear_preview_layers()
        self._pending, self._pending_context = outputs, context
        self._draft_dirty = False
        if (
            context[3]
            and MaskGrid.from_layer(context[3][0][0], context[2]).frame
            == outputs[0].grid.frame
        ):
            source = context[3][0][0]
            data = np.asarray(source.data).view()
            # The context layer is made noneditable below. Keep its view
            # writable: napari's accelerated uint64 colormap requires that
            # buffer flag even though color conversion only reads the input.
            method = (
                self.preview_viewer.add_labels
                if data.dtype.kind in "bui"
                else self.preview_viewer.add_image
            )
            layer = method(
                data,
                name=f"Source context: {source.name}",
                affine=layer_affine(source),
                opacity=0.2,
            )
            layer.editable = False
        for index, output in enumerate(outputs):
            options = {}
            if output.colormap is not None:
                options["colormap"] = deepcopy(output.colormap)
            elif output.metadata.get("mask_binary"):
                colors = (
                    (0.1, 0.85, 1.0, 1.0),
                    (1.0, 0.35, 0.65, 1.0),
                    (0.9, 0.85, 0.15, 1.0),
                )
                color = colors[index % len(colors)]
                output.metadata["color"] = color
                options["colormap"] = mask_colormap(color)
            layer = self.preview_viewer.add_labels(
                output.data,
                name=output.name,
                affine=np.asarray(output.grid.viewer_affine),
                metadata={
                    "mask_editor_draft": True,
                    "mask_editor_output_index": index,
                    "mask_editor_revision": 0,
                    "mask_grid": output.grid.to_dict(),
                },
                visible=True,
                **options,
            )
            layer.editable = len(outputs) == 1
            if not output.metadata.get("mask_binary"):
                for start in range(0, output.data.shape[0], 8):
                    values = np.asarray(output.data[start : start + 8])
                    positive = values[values > 0]
                    if positive.size:
                        layer.selected_label = int(positive[0])
                        break
            callback = partial(self._draft_changed, layer=layer)
            for name in (
                "data",
                "paint",
                "scale",
                "translate",
                "rotate",
                "shear",
                "affine",
                "colormap",
            ):
                event = getattr(layer.events, name, None)
                if event is not None:
                    event.connect(callback)
            layer.events.selected_label.connect(self._update_color_button)
        self.create.setEnabled(bool(outputs))
        self._update_color_button()
        if outputs:
            self._show_grid_details(outputs[0].grid)
        counts = [output.metadata.get("mask_foreground_voxels") for output in outputs]
        counts = [count for count in counts if count is not None]
        self.status.setText(
            f"Preview: {len(outputs)} mask(s). "
            + (
                f"{sum(counts):,} foreground voxels across results; empty masks: {counts.count(0)}. "
                if counts
                else ""
            )
            + "Create Mask(s) saves them in the main viewer."
        )

    def _draft_changed(self, _event=None, *, layer=None):
        self._draft_dirty = True
        if layer is not None:
            layer.metadata["mask_editor_revision"] += 1
            if layer is self._draft_layer():
                try:
                    self._show_grid_details(MaskGrid.from_layer(layer))
                except ValueError as exc:
                    self.grid_details.setText(f"Invalid preview grid: {exc}")
        if self.thread is None:
            self.status.setText(
                "Preview edited. Create Mask(s) saves the current labels and alignment and updates voxel counts."
                if self._current(self._pending_context)
                else "Preview edited and kept. Inputs changed; preview the operation again before creating masks, or use Discard All."
            )

    def _show_grid_details(self, grid):
        self.grid_details.setText(
            f"Preview grid: {grid.shape}; frame: {grid.frame}; origin (µm if calibrated): {np.asarray(grid.physical_affine)[:3, 3].tolist()}"
        )

    def preview_copy(self):
        self._operation(
            "Edited copy",
            lambda arrays, labels, _atlas, _cancel, _progress: {
                "": editable_copy(arrays[0], labels)
            },
        )

    def find_objects(self):
        try:
            layers, grid, records, labels, _atlas = self._inputs()
            arrays = tuple(layer.data for layer in layers)
            store = self.owner._workflow.store
            connectivity, merge = (
                self.connectivity.currentData(),
                self.merge_labels.isChecked(),
            )

            def task(cancel, progress):
                snapshots, pinned = self._snapshots(
                    arrays, records, store, cancel, progress
                )
                components, objects = detect_objects(
                    snapshots[0],
                    connectivity,
                    labels=labels,
                    merge_labels=merge,
                    cancel=cancel,
                    progress=progress,
                )
                return components, objects, grid, pinned

            def show(result, context):
                self._pending = None
                self.create.setEnabled(False)
                self._detection = (
                    *result,
                    context,
                    {
                        "connectivity": connectivity,
                        "labels": labels,
                        "merge_labels": merge,
                    },
                )
                components, objects, grid, _pinned = result
                self._bind_preview_canvas()
                self._clear_preview_layers()
                layer = self.preview_viewer.add_labels(
                    components, name="3D objects", affine=np.asarray(grid.viewer_affine)
                )
                layer.editable = False
                sorting = self.objects.isSortingEnabled()
                self.objects.setSortingEnabled(False)
                try:
                    self.objects.clearContents()
                    self.objects.setRowCount(len(objects))
                    volume = grid.voxel_volume_um3
                    for row, obj in enumerate(objects):
                        for col, value in enumerate(
                            (
                                obj.component_id,
                                obj.source_label or "Binary",
                                obj.voxels,
                                obj.voxels * volume if volume else "Uncalibrated",
                            )
                        ):
                            text = f"{value:g}" if col == 3 and volume else str(value)
                            item = _ObjectTableItem(text)
                            item.setData(Qt.UserRole, value)
                            self.objects.setItem(row, col, item)
                finally:
                    self.objects.setSortingEnabled(sorting)
                self.status.setText(
                    f"Found {len(objects):,} 3D objects. Select rows, then Preview Selected Objects."
                )

            self._run(task, show, layers=layers, bytes_per_voxel=24)
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def preview_objects(self):
        try:
            if self._detection is None:
                raise ValueError("Run Find Objects first.")
            components, objects, grid, pinned, context, params = self._detection
            if not self._current(context):
                raise ValueError("Source changed; run Find Objects again.")
            rows = sorted(
                {index.row() for index in self.objects.selectionModel().selectedRows()}
            )
            if not rows:
                raise ValueError("Select at least one object row.")
            by_id = {obj.component_id: obj for obj in objects}
            selected = [
                by_id[self.objects.item(row, 0).data(Qt.UserRole)] for row in rows
            ]

            def task(cancel, progress):
                outputs = []
                for index, obj in enumerate(selected):
                    check_cancelled(cancel)
                    metadata = derived_metadata(
                        pinned,
                        "split_objects",
                        {
                            **params,
                            "component_id": obj.component_id,
                            "source_label": obj.source_label,
                            "bounds": obj.bounds,
                        },
                    )
                    metadata.update(
                        mask_query_source=pinned[0]["metadata"].get(
                            "mask_query_source", False
                        ),
                        atlas_name=pinned[0]["metadata"].get("atlas_name"),
                    )
                    metadata.update(mask_binary=True, mask_foreground_voxels=obj.voxels)
                    outputs.append(
                        PreparedMask(
                            f"Object {obj.component_id}: {pinned[0]['name']}",
                            (components == obj.component_id).astype(np.uint8),
                            grid,
                            metadata,
                        )
                    )
                    progress("Splitting objects", index + 1, len(selected))
                return outputs

            self._run(
                task,
                self._show_outputs,
                layers=[record[0] for record in context[3]],
                bytes_per_voxel=len(selected) + 12,
            )
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def preview_hemispheres(self):
        reference = self.reference.currentData()
        self._operation(
            "Hemisphere",
            lambda arrays, labels, atlas, cancel, _progress: split_hemispheres(
                arrays[0], atlas, labels=labels, reference=reference, cancel=cancel
            ),
            native=True,
            extra={"reference_hemisphere": reference},
            bytes_per_voxel=12,
        )

    def preview_morphology(self, operation):
        physical = self.morph_units.currentData() == "physical"
        iterations, radius = self.iterations.value(), self.radius.value()
        connectivity, merge = (
            self.connectivity.currentData(),
            self.merge_labels.isChecked(),
        )
        try:
            _layers, grid, _records, _labels, _atlas = self._inputs()
            spacing = grid.spacing if physical else None
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))
            return

        def perform(arrays, labels, _atlas, cancel, progress):
            selected = foreground(arrays[0], labels)
            if (
                not merge
                and arrays[0].dtype.kind in "bui"
                and len(np.unique(arrays[0][selected])) > 1
            ):
                raise ValueError(
                    "Select one label or enable Combine selected labels for binary morphology."
                )
            return {
                "": morphology(
                    arrays[0],
                    operation,
                    iterations=iterations,
                    connectivity=connectivity,
                    radius_um=radius if physical else None,
                    spacing=spacing,
                    labels=labels,
                    cancel=cancel,
                    progress=progress,
                )
            }

        self._operation(
            operation.capitalize(),
            perform,
            extra={
                "iterations": iterations,
                "connectivity": connectivity,
                "radius_um": radius if physical else None,
            },
            bytes_per_voxel=40 if physical else 12,
        )

    def preview_combination(self, operation):
        self._operation(
            operation.capitalize(),
            lambda arrays, labels, _atlas, cancel, progress: {
                "": combine_masks(
                    arrays, operation, labels=labels, cancel=cancel, progress=progress
                )
            },
            multiple=True,
        )

    def calculate_overlap(self):
        rollup, hemisphere = self.rollup.isChecked(), self.hemisphere.currentData()
        try:
            layers, _grid, records, labels, atlas = self._inputs(native=True)
            arrays, store = (
                tuple(layer.data for layer in layers),
                self.owner._workflow.store,
            )

            def task(cancel, progress):
                snapshots, _pinned = self._snapshots(
                    arrays, records, store, cancel, progress
                )
                return region_overlap(
                    snapshots[0],
                    atlas,
                    labels=labels,
                    rollup=rollup,
                    hemisphere=hemisphere,
                    cancel=cancel,
                    progress=progress,
                )

            def show(rows, context):
                self._overlap_context = context
                self._overlap_settings = {
                    "include_descendants": rollup,
                    "hemisphere": hemisphere,
                }
                self.overlap.setToolTip(
                    f"Calculated counts: {'ancestor totals' if rollup else 'direct annotations'}; "
                    f"hemisphere: {hemisphere or 'both'}. Selected-row previews use these settings. "
                    "Percent denominator: positive selected-mask voxels after this hemisphere filter."
                )
                self.overlap.setRowCount(len(rows))
                for row, values in enumerate(rows):
                    for column, key in enumerate(
                        (
                            "region_id",
                            "acronym",
                            "name",
                            "voxels",
                            "volume_um3",
                            "mask_percent",
                        )
                    ):
                        self.overlap.setItem(
                            row, column, QTableWidgetItem(str(values[key]))
                        )
                self.status.setText(
                    f"{len(rows)} intersecting regions; percentages use {rows[0]['mask_voxels'] if rows else 0:,} selected-mask voxels. Ancestor rows may overlap."
                )

            self._run(task, show, layers=layers)
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def preview_overlap(self):
        rows = self.overlap.selectionModel().selectedRows()
        if (
            not rows
            or self._overlap_context is None
            or self._overlap_settings is None
            or not self._current(self._overlap_context)
        ):
            self.status.setText(
                "Calculate current overlap and select region rows first."
            )
            return
        ids = [int(self.overlap.item(row.row(), 0).text()) for row in rows]
        if 0 in ids or any(value not in self.owner._atlas.structures for value in ids):
            self.status.setText(
                "Select named Allen regions; background/unknown rows cannot be atlas operands."
            )
            return
        self.preview_region_operation(
            "intersection", region_ids=ids, settings=self._overlap_settings
        )

    def preview_region_operation(self, operation, *, region_ids=None, settings=None):
        ids = list(
            region_ids
            if region_ids is not None
            else self.region_picker.get_selected_ids(include_children=False)
        )
        if settings is None:
            settings = {
                "include_descendants": self.descendants.isChecked(),
                "hemisphere": self.hemisphere.currentData(),
            }
        descendants, hemisphere = (
            settings["include_descendants"],
            settings["hemisphere"],
        )

        def perform(arrays, labels, atlas, cancel, progress):
            operand, _resolved = region_operand(
                atlas,
                ids,
                include_descendants=descendants,
                hemisphere=hemisphere,
                cancel=cancel,
            )
            return {
                "": combine_masks(
                    [foreground(arrays[0], labels), operand],
                    operation,
                    cancel=cancel,
                    progress=progress,
                )
            }

        self._operation(
            f"Region {operation}",
            perform,
            native=True,
            extra={
                "region_ids": ids,
                "include_descendants": descendants,
                "hemisphere": hemisphere,
            },
        )

    def import_nrrd(self, _checked=False, *, path=None):
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Import mask NRRD", "", "NRRD (*.nrrd *.nhdr)"
            )
        if not path:
            return
        atlas = getattr(self.owner, "_atlas", None)
        if atlas is not None and not self.registered_import.isChecked():
            self.status.setText(
                "Confirm the volume is anatomically registered to the selected atlas before importing."
            )
            return
        convention, units, align = (
            self.import_convention.currentData(),
            self.import_units.currentData(),
            self.align_import.isChecked(),
        )
        budget = self.memory_budget.value() * 1024**2

        def task(cancel, progress):
            # Inspect declared allocation before decompressing the NRRD payload.
            from pathlib import Path

            from ..flatmap_loader import _read_nrrd_header

            header = _read_nrrd_header(path)
            sizes = tuple(map(int, header.get("sizes", ())))
            target = int(np.prod(atlas.annotation.shape)) if atlas is not None else 0
            if (
                len(sizes) != 3
                or any(v <= 0 for v in sizes)
                or (prod(sizes) * 16 + target * 16) > budget
            ):
                raise ValueError(
                    "NRRD dimensions or estimated import/alignment arrays exceed the working memory budget."
                )
            imported = read_mask_nrrd(
                path,
                atlas=atlas,
                align=align,
                convention=convention,
                units=units,
                cancel=cancel,
                progress=progress,
            )
            return [
                PreparedMask(
                    f"Imported: {Path(path).stem}",
                    imported.data,
                    imported.grid,
                    imported.metadata,
                )
            ]

        try:
            self._run(task, self._show_outputs)
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def commit_outputs(self):
        try:
            if not self._pending or not self._current(self._pending_context):
                raise ValueError("Preview a current result before creating masks.")
            outputs = self._pending
            name = self.output_name.text().strip()
            store = self.owner._workflow.store
            by_index = {}
            for draft in self._draft_layers():
                index = draft.metadata.get("mask_editor_output_index")
                if index in by_index:
                    raise ValueError(
                        "Preview layers were duplicated; preview the operation again before saving."
                    )
                by_index[index] = draft
            if set(by_index) != set(range(len(outputs))):
                raise ValueError(
                    "Preview layers changed; preview the operation again before saving."
                )
            drafts = [by_index[index] for index in range(len(outputs))]
            arrays = tuple(draft.data for draft in drafts)
            grids = tuple(MaskGrid.from_layer(draft) for draft in drafts)
            colormaps = tuple(deepcopy(draft.colormap) for draft in drafts)
            for colormap in colormaps:
                colormap.use_selection = False
            revisions = tuple(
                draft.metadata["mask_editor_revision"] for draft in drafts
            )
            draft_context = tuple(
                (draft, revision, id(draft.data), layer_affine(draft).tobytes())
                for draft, revision in zip(drafts, revisions, strict=True)
            )
            atlas = getattr(self.owner, "_atlas", None)
            native_grid = native_atlas_grid(atlas) if atlas is not None else None

            def task(cancel, progress):
                saved = []
                for index, (output, array, grid, revision, colormap) in enumerate(
                    zip(outputs, arrays, grids, revisions, colormaps, strict=True)
                ):
                    data = snapshot_volume(array, cancel, progress)
                    mask = foreground(data)
                    metadata = deepcopy(output.metadata)
                    if metadata.get("color") is not None:
                        unselected = deepcopy(colormap)
                        unselected.use_selection = False
                        metadata["color"] = list(map(float, unselected.map(1)))
                    metadata["mask_foreground_voxels"] = int(np.count_nonzero(mask))
                    metadata["mask_binary"] = bool(
                        data.max(initial=0) <= 1 and data.min(initial=0) >= 0
                    )
                    metadata["mask_grid"] = grid.to_dict()
                    metadata["mask_query_source"] = False
                    if native_grid is not None:
                        try:
                            native_grid.assert_compatible(grid)
                        except ValueError:
                            pass  # Transformed masks remain editor sources until aligned.
                        else:
                            metadata["mask_query_source"] = True
                    if revision or grid != output.grid:
                        metadata["mask_edited"] = True
                    metadata["mask_provenance_ref"] = store.put_artifact(metadata)
                    artifact = store.put_array(data)
                    output_name = (
                        f"{name} {index + 1}"
                        if name and len(outputs) > 1
                        else name or output.name
                    )
                    saved.append(
                        PreparedMask(
                            output_name, data, grid, metadata, artifact, colormap
                        )
                    )
                check_cancelled(cancel)
                return saved

            def publish(saved, _context):
                if not self._drafts_current(draft_context):
                    self.status.setText(
                        "Preview changed during saving; no masks were created. Retry saving the current preview."
                    )
                    return
                created = publish_masks(self.owner, saved)
                self._pending = None
                self.create.setEnabled(False)
                self._update_color_button()
                message = f"Created and saved {len(created)} independent mask(s) in the main viewer."
                if atlas is not None and any(
                    not output.metadata["mask_query_source"] for output in saved
                ):
                    message += " Masks outside the atlas grid need Align Selected Mask to Atlas Grid before neuron queries."
                self.status.setText(message)

            self._run(
                task,
                publish,
                layers=[entry[0] for entry in self._pending_context[3]],
                bytes_per_voxel=len(outputs) + 4,
            )
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def align_selected_mask(self):
        try:
            layers, grid, records, _labels, atlas = self._inputs()
            if atlas is None or not self.registered_import.isChecked():
                raise ValueError(
                    "Load an atlas and confirm anatomical registration before aligning a saved mask."
                )
            array, store = layers[0].data, self.owner._workflow.store

            def task(cancel, progress):
                snapshots, pinned = self._snapshots(
                    [array], records, store, cancel, progress
                )
                data, target = align_existing_mask(
                    snapshots[0], grid, atlas, cancel=cancel, progress=progress
                )
                metadata = derived_metadata(
                    pinned, "align_to_atlas", {"interpolation": "nearest"}
                )
                metadata.update(mask_query_source=True, atlas_name=atlas.atlas_name)
                return [
                    PreparedMask(
                        f"Aligned: {records[0]['name']}", data, target, metadata
                    )
                ]

            target_bytes = int(np.prod(atlas.annotation.shape)) * (
                array.dtype.itemsize + 16
            )
            if target_bytes + array.nbytes > self.memory_budget.value() * 1024**2:
                raise ValueError(
                    "Atlas alignment exceeds the working memory budget; increase it explicitly or choose a coarser atlas."
                )
            self._run(task, self._show_outputs, layers=layers, bytes_per_voxel=16)
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def cancel_job(self):
        if self.worker is not None:
            self.worker.cancelled.set()
            self.status.setText(
                "Cancelling after the current numerical step; no final masks will be created."
            )

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Close:
            # Closing dismisses this reusable viewer; only Discard All clears it.
            event.ignore()
            self.hide_editor()
            return True
        return super().eventFilter(watched, event)

    def reopen(self):
        """Cancel a pending dismissal and keep the same viewer and working data."""
        self._hide_generation += 1
        self._native_close_pending = False
        self.references.request_default_template()

    def hide_editor(self):
        if self._native_close_pending:
            return
        window = self.window()
        if _IS_MACOS and window.isFullScreen():
            self._native_close_pending = True
            self._hide_generation += 1
            request = self._hide_generation
            window.showNormal()
            QTimer.singleShot(50, partial(self._wait_for_native_close, request))
            return
        window.hide()

    def _wait_for_native_close(self, request):
        """Keep the canvas alive until the native fullscreen animation ends."""
        if not self._native_close_pending or request != self._hide_generation:
            return
        try:
            if native_fullscreen_active(self.window()):
                QTimer.singleShot(50, partial(self._wait_for_native_close, request))
                return
        except (OSError, RuntimeError) as exc:
            logger.warning("Could not verify mask editor fullscreen exit: %s", exc)
            self._native_close_pending = False
            self.status.setText(
                "Could not verify Full Screen exit. Leave Full Screen, wait for the window to settle, then close it again."
            )
            return
        QTimer.singleShot(0, partial(self._finish_native_close, request))

    def _finish_native_close(self, request):
        """Hide after the native transition, retaining the viewer and its canvas."""
        if not self._native_close_pending or request != self._hide_generation:
            return
        self._native_close_pending = False
        self.window().hide()

    def shutdown(self, *, wait=False):
        self.cancel_job()
        if self.thread is not None:
            if not wait:
                return False
            self.thread.quit()
            self.thread.wait()
        self._closed = True
        self._label_refresh_timer.stop()
        self.hide_editor()
        # Only owner/application shutdown stops these background helpers. The
        # hidden viewer, canvas, layers, and drafts remain allocated.
        window = getattr(
            getattr(self.preview_viewer, "window", None), "_qt_window", None
        )
        stop = getattr(window, "_stop_worker_threads", None)
        if callable(stop):
            stop()
        return True
