"""Independent atlas context for the mask editor's preview viewer."""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..analysis.mask_operations import check_cancelled
from ..region_appearance import structure_catalog
from ..surface_compat import add_surface_with_axis_order
from .reference_layers import region_label_colormap
from .region_selector import RegionSelectorWidget

REFERENCE_KEY = "mask_editor_reference"


def prepare_references(
    atlas, *, template, segmentation, meshes, region_ids, budget, cancel, progress
):
    """Read atlas arrays/meshes off the GUI thread; retain native voxel axes."""
    layers, missing = [], []
    check_cancelled(cancel)
    if template:
        progress("Loading atlas background", 0, 1)
        reference = np.asarray(atlas.reference)
        if reference.ndim != 3 or reference.shape != atlas.annotation.shape:
            raise ValueError("The atlas background must match its 3D annotation grid.")
        if reference.nbytes > budget:
            raise ValueError(
                "Atlas background exceeds the working memory budget in Advanced / grid details."
            )
        layers.append(
            (
                "image",
                reference,
                {
                    "name": "Atlas background",
                    "colormap": "gray",
                    "blending": "additive",
                },
            )
        )
    catalog = structure_catalog(atlas.structures)
    selected = set(region_ids)
    if (segmentation or meshes) and not selected:
        raise ValueError("Choose at least one region in References → Regions.")
    if selected - catalog.keys():
        raise ValueError("Choose regions from the currently loaded atlas.")
    if segmentation:
        annotation = np.asarray(atlas.annotation)
        if (
            annotation.nbytes + sum(np.asarray(data).nbytes for _, data, _ in layers)
            > budget
        ):
            raise ValueError(
                "Reference volumes exceed the working memory budget in Advanced / grid details."
            )
        represented = sorted(
            region_id
            for region_id, structure in catalog.items()
            if region_id in selected
            or selected.intersection(structure.get("structure_id_path", ()))
        )
        data = np.zeros_like(annotation)
        for start in range(0, annotation.shape[0], 8):
            check_cancelled(cancel)
            slab = annotation[start : start + 8]
            data[start : start + 8] = np.where(np.isin(slab, represented), slab, 0)
            progress(
                "Preparing reference segmentation",
                min(start + 8, annotation.shape[0]),
                annotation.shape[0],
            )
        layers.append(
            (
                "labels",
                data,
                {
                    "name": "Reference region segmentation",
                    "colormap": region_label_colormap(atlas, represented),
                    "blending": "translucent_no_depth",
                    "metadata": {"represented_region_ids": represented},
                },
            )
        )
    if meshes:
        parents = [
            region_id
            for region_id in sorted(selected)
            if not selected.intersection(
                catalog[region_id].get("structure_id_path", ())[:-1]
            )
        ]
        for index, region_id in enumerate(parents):
            check_cancelled(cancel)
            structure = catalog[region_id]
            acronym = structure["acronym"]
            progress(f"Loading reference mesh {acronym}", index, len(parents))
            try:
                mesh = atlas.mesh_from_structure(acronym)
                vertices = np.asarray(mesh.points, dtype=np.float32)
                triangles = [
                    np.asarray(cell.data, dtype=np.int32)
                    for cell in mesh.cells
                    if getattr(cell, "type", "triangle") == "triangle"
                ]
                faces = (
                    np.concatenate(triangles)
                    if triangles
                    else np.empty((0, 3), dtype=np.int32)
                )
                if (
                    vertices.ndim != 2
                    or vertices.shape[1] != 3
                    or not len(vertices)
                    or faces.ndim != 2
                    or faces.shape[1] != 3
                    or not len(faces)
                ):
                    raise ValueError("No usable triangular mesh")
                if (
                    not np.isfinite(vertices).all()
                    or faces.min() < 0
                    or faces.max() >= len(vertices)
                ):
                    raise ValueError("Invalid mesh coordinates or faces")
            except (KeyError, OSError, ValueError, AttributeError) as exc:
                missing.append(f"{acronym}: {exc}")
                continue
            rgb = (
                np.asarray(
                    structure.get("rgb_triplet", (128, 128, 128)), dtype=np.float32
                )
                / 255
            )
            layers.append(
                (
                    "surface",
                    (vertices, faces),
                    {
                        "name": f"Reference region: {acronym}",
                        "scale": tuple(1 / np.asarray(atlas.resolution, dtype=float)),
                        "vertex_colors": np.tile(rgb, (len(vertices), 1)),
                        "blending": "translucent_no_depth",
                        "metadata": {"region_id": region_id},
                    },
                )
            )
    check_cancelled(cancel)
    return layers, missing


class MaskEditorReferences(QWidget):
    """Display-only settings and region selection, separate from mask operands."""

    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.atlas = None
        self._revision = 0
        self._template_requested = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.pages = QTabWidget()
        layout.addWidget(self.pages, 1)
        background = QWidget()
        bg_layout = QVBoxLayout(background)
        self.show_template = QCheckBox("Show atlas fluorescent background")
        self.show_template.setChecked(True)
        bg_layout.addWidget(self.show_template)
        self.template_opacity = self._opacity(bg_layout, "Background opacity", 30)
        background_note = QLabel(
            "Display the loaded atlas's reference template behind your mask. Choose references, then click Apply references."
        )
        background_note.setWordWrap(True)
        bg_layout.addWidget(background_note)
        bg_layout.addStretch()
        self.pages.addTab(background, "Background")
        regions = QWidget()
        region_layout = QVBoxLayout(regions)
        self.region_selector = RegionSelectorWidget(show_include_children=False)
        self.region_selector._tree.setMinimumHeight(100)
        region_layout.addWidget(self.region_selector, 1)
        self.show_segmentation = QCheckBox("Show region segmentation")
        self.show_meshes = QCheckBox("Show region meshes (3D)")
        region_layout.addWidget(self.show_segmentation)
        self.segmentation_opacity = self._opacity(
            region_layout, "Segmentation opacity", 30
        )
        region_layout.addWidget(self.show_meshes)
        self.mesh_opacity = self._opacity(region_layout, "Mesh opacity", 30)
        note = QLabel(
            "Segmentation includes selected regions and their descendants. Meshes show selected parent regions; redundant child meshes are omitted."
        )
        note.setWordWrap(True)
        region_layout.addWidget(note)
        region_scroll = QScrollArea()
        region_scroll.setWidgetResizable(True)
        region_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        region_scroll.setWidget(regions)
        self.pages.addTab(region_scroll, "Regions")
        actions = QHBoxLayout()
        self.apply_button = QPushButton("Apply references")
        self.apply_button.clicked.connect(self.apply)
        self.clear_button = QPushButton("Clear references")
        self.clear_button.clicked.connect(self.clear)
        actions.addWidget(self.apply_button)
        actions.addWidget(self.clear_button)
        layout.addLayout(actions)
        self.status = QLabel("Load an atlas in the main window to display references.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.region_selector.selection_changed.connect(self._changed)
        for checkbox in (self.show_template, self.show_segmentation, self.show_meshes):
            checkbox.toggled.connect(self._changed)
        for slider in (
            self.template_opacity,
            self.segmentation_opacity,
            self.mesh_opacity,
        ):
            slider.valueChanged.connect(self._update_opacity)
        self.set_atlas(None)

    @staticmethod
    def _opacity(layout, title, value):
        form = QFormLayout()
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(value)
        slider.setAccessibleName(title)
        form.addRow(title, slider)
        layout.addLayout(form)
        return slider

    def layers(self):
        return [
            layer
            for layer in self.editor.preview_viewer.layers
            if layer.metadata.get(REFERENCE_KEY)
        ]

    def set_atlas(self, atlas):
        if atlas is not self.atlas:
            self.clear()
            self.region_selector.clear()
            self.atlas = atlas
            if atlas is not None:
                self.region_selector.set_atlas(atlas)
                self.show_template.setChecked(True)
                if self.editor.isVisible():
                    self.request_default_template()
        self.pages.setEnabled(atlas is not None)
        self.apply_button.setEnabled(atlas is not None)
        self.status.setText(
            "Choose references, then click Apply references."
            if atlas is not None
            else "Load an atlas in the main window to display references."
        )

    def request_default_template(self):
        """Queue the default background after window/source setup completes."""
        if self.atlas is not None and self.show_template.isChecked():
            self._template_requested = True
            QTimer.singleShot(0, self.load_requested_template)

    def load_requested_template(self):
        if not self._template_requested or self.editor._closed:
            return
        if self.atlas is None or not self.show_template.isChecked():
            self._template_requested = False
            return
        if any(layer._type_string == "image" for layer in self.layers()):
            self._template_requested = False
            return
        if self.editor.thread is None:
            self._template_requested = False
            self.apply()

    def _changed(self, *_args):
        self._revision += 1
        if self.atlas is not None:
            self.status.setText(
                "Click Apply references to display the current selection."
            )

    def _update_opacity(self, *_args):
        sliders = {
            "image": self.template_opacity,
            "labels": self.segmentation_opacity,
            "surface": self.mesh_opacity,
        }
        for layer in self.layers():
            layer.opacity = sliders[layer._type_string].value() / 100

    def clear(self):
        self._template_requested = False
        self._revision += 1
        self.editor._bind_preview_canvas()
        for layer in self.layers():
            self.editor.preview_viewer.layers.remove(layer)
        for checkbox in (self.show_template, self.show_segmentation, self.show_meshes):
            checkbox.setChecked(False)
        self.status.setText("Reference layers cleared.")

    def apply(self):
        self._template_requested = False
        if self.atlas is None:
            return
        atlas, revision = self.atlas, self._revision
        settings = {
            "template": self.show_template.isChecked(),
            "segmentation": self.show_segmentation.isChecked(),
            "meshes": self.show_meshes.isChecked(),
            "region_ids": self.region_selector.get_selected_ids(include_children=False),
            "budget": self.editor.memory_budget.value() * 1024**2,
        }
        if not any(settings[key] for key in ("template", "segmentation", "meshes")):
            self.clear()
            return

        def publish(result, _context):
            if self.atlas is not atlas or self._revision != revision:
                self.status.setText(
                    "References changed while loading; click Apply references again."
                )
                return
            specs, missing = result
            viewer = self.editor.preview_viewer
            active = viewer.layers.selection.active
            added = []
            self.editor._bind_preview_canvas()
            try:
                for kind, data, options in specs:
                    options = dict(options)
                    options["metadata"] = {
                        **options.get("metadata", {}),
                        REFERENCE_KEY: True,
                        "atlas_name": atlas.atlas_name,
                    }
                    if kind == "surface":
                        layer = add_surface_with_axis_order(viewer, data, **options)
                    else:
                        layer = getattr(viewer, f"add_{kind}")(data, **options)
                        if kind == "labels":
                            layer.editable = False
                    added.append(layer)
            except Exception:
                for layer in added:
                    viewer.layers.remove(layer)
                if active is not None and any(
                    layer is active for layer in viewer.layers
                ):
                    viewer.layers.selection.active = active
                raise
            for layer in self.layers():
                if not any(layer is new for new in added):
                    viewer.layers.remove(layer)
            for index, layer in enumerate(added):
                layer.name = specs[index][2]["name"]
                viewer.layers.move(viewer.layers.index(layer), index)
            if active is not None and any(layer is active for layer in viewer.layers):
                viewer.layers.selection.active = active
            if any(kind == "surface" for kind, _, _ in specs):
                viewer.dims.ndisplay = 3
            self._update_opacity()
            message = f"Showing {len(added)} reference layer(s)."
            if missing:
                message += " Meshes unavailable: " + "; ".join(missing)
            self.status.setText(message)
            self.editor.status.setText(message)

        try:
            self.status.setText("Loading references…")
            self.editor._run(
                lambda cancel, progress: prepare_references(
                    atlas, **settings, cancel=cancel, progress=progress
                ),
                publish,
            )
            self.editor.worker.error.connect(self.status.setText)
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))
