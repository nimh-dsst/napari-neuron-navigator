"""Editor/controller integration with real Qt and layers, without OpenGL."""

import threading
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from qtpy.QtCore import QItemSelectionModel, Qt

from napari_neuron_navigator.mask_layers import PreparedMask, publish_masks
from napari_neuron_navigator.mask_models import MaskGrid, layer_affine, layer_identity
from tests.test_mask_operations import atlas as atlas  # noqa: PLC0414
from tests.test_mask_query_widget import _wait
from tests.test_project_layer_rebuild import setup_project
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414

pytestmark = pytest.mark.filterwarnings(
    "ignore::pydantic.warnings.PydanticDeprecatedSince20"
)


@pytest.fixture
def editor(owner, qt_app):
    from napari.components import ViewerModel

    from napari_neuron_navigator.widgets.mask_editor import MaskEditorWidget

    preview = ViewerModel()
    control = MaskEditorWidget(owner, preview)
    owner._mask_editor = control
    yield control
    control.cancel_job()
    _wait(qt_app, lambda: control.thread is None)
    control.shutdown()
    owner._mask_editor = None
    preview.layers.clear()
    control.deleteLater()
    qt_app.processEvents()


def add_source(owner, tmp_path):
    setup_project(owner, tmp_path)
    data = np.zeros(owner._atlas.annotation.shape, dtype=np.uint16)
    data[1:3, 1:3, 1:3] = 7
    return owner.viewer.add_labels(
        data,
        name="Source",
        metadata={
            "mask_query_source": True,
            "atlas_name": owner._atlas.atlas_name,
            "source_file_ids": ["s1/shared", "s3/shared"],
        },
    )


def test_editable_copy_is_independent_and_atomically_saved(
    editor, owner, qt_app, tmp_path
):
    source = add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._pending, editor.status.text()
    assert len(owner.viewer.layers) == 1
    draft = editor._draft_layer()
    assert not np.shares_memory(source.data, draft.data)
    draft.data[0, 0, 0] = 9
    draft.events.data()
    editor.output_name.setText("Edited")
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(owner.viewer.layers) == 2, editor.status.text()
    result = owner.viewer.layers["Edited"]
    assert result.data[0, 0, 0] == 9 and source.data[0, 0, 0] == 0
    assert result.metadata["mask_edited"]
    assert result.metadata["source_file_ids"] == ["s1/shared", "s3/shared"]
    pinned = result.metadata["mask_sources"][0]
    np.testing.assert_array_equal(
        owner._workflow.store.get_array(pinned["array_artifact"]), source.data
    )
    assert result.metadata["layer_uuid"] != source.metadata["layer_uuid"]
    state = owner._workflow.store.get_artifact(
        owner._workflow.store.data["interface_state"]
    )
    assert {record["metadata"]["name"] for record in state["layers"]} == {
        "Source",
        "Edited",
    }


def label_choices(editor):
    return [
        editor.labels.items.item(index).text()
        for index in range(editor.labels.items.count())
    ]


@pytest.fixture
def editor_references(editor, owner, tmp_path, atlas):
    source = add_source(owner, tmp_path)
    atlas.reference = np.arange(atlas.annotation.size, dtype=np.uint16).reshape(
        atlas.annotation.shape
    )
    for region_id, rgb in ((10, [255, 0, 0]), (11, [0, 255, 0]), (12, [0, 0, 255])):
        atlas.structures[region_id]["rgb_triplet"] = rgb
    points = np.asarray(
        [[0, 0, 0], [10, 0, 0], [0, 20, 0], [0, 0, 30]], dtype=np.float32
    )
    faces = np.asarray([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)
    atlas.mesh_from_structure = lambda _acronym: SimpleNamespace(
        points=points, cells=[SimpleNamespace(type="triangle", data=faces)]
    )
    source.data = (atlas.annotation > 0).astype(np.uint8)
    source.metadata["atlas_name"] = atlas.atlas_name
    owner._atlas = atlas
    editor.refresh_sources()
    return editor.references, atlas, source


def test_editor_reference_background_and_segmentation_are_independent(
    editor, editor_references, owner, qt_app
):
    refs, atlas, source = editor_references
    assert [editor.editor_tabs.tabText(i) for i in range(2)] == ["Masks", "References"]
    assert refs.region_selector is not editor.region_picker
    editor.region_picker.set_selected_ids([12])
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    before = draft.data.copy()
    revision = editor._input_revision
    refs.region_selector.set_selected_ids([11])
    refs.show_template.setChecked(True)
    refs.show_segmentation.setChecked(True)
    refs.apply_button.click()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(refs.layers()) == 2, editor.status.text()
    background, segments = refs.layers()
    assert background.data is atlas.reference
    np.testing.assert_array_equal(
        segments.data, np.where(atlas.annotation == 11, 11, 0)
    )
    assert not segments.editable
    assert segments.blending == "translucent_no_depth"
    np.testing.assert_allclose(segments.colormap.map(11), [0, 1, 0, 1])
    assert editor.region_picker.get_selected_ids(include_children=False) == [12]
    assert editor._input_revision == revision
    assert editor.preview_viewer.layers.selection.active is draft
    assert editor.create.isEnabled()
    np.testing.assert_array_equal(draft.data, before)
    assert list(owner.viewer.layers) == [source]
    refs.template_opacity.setValue(65)
    refs.segmentation_opacity.setValue(42)
    assert background.opacity == pytest.approx(0.65)
    assert segments.opacity == pytest.approx(0.42)
    refs.apply()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(refs.layers()) == 2  # Applying again replaces, rather than duplicates.
    assert [layer.name for layer in refs.layers()] == [
        "Atlas background",
        "Reference region segmentation",
    ]


def test_default_template_loads_on_open_and_respects_clear(
    editor, editor_references, qt_app
):
    refs, atlas, _source = editor_references
    assert refs.show_template.isChecked()
    editor.reopen()
    _wait(qt_app, lambda: editor.thread is None and len(refs.layers()) == 1)
    background = refs.layers()[0]
    assert background.data is atlas.reference
    assert background.visible and background.opacity == pytest.approx(0.3)
    editor.reopen()
    qt_app.processEvents()
    assert editor.thread is None
    assert refs.layers() == [background]
    refs.clear()
    editor.reopen()
    qt_app.processEvents()
    assert not refs.show_template.isChecked()
    assert not refs.layers()
    assert editor.thread is None


def test_default_template_waits_for_active_mask_operation(
    editor, editor_references, qt_app
):
    refs, _atlas, source = editor_references
    editor.preview_copy()
    editor.reopen()
    _wait(qt_app, lambda: editor.thread is None and len(refs.layers()) == 1)
    np.testing.assert_array_equal(editor._draft_layer().data, source.data)
    assert editor.create.isEnabled()
    assert editor.preview_viewer.layers.selection.active is editor._draft_layer()


def test_default_template_loads_when_atlas_becomes_available(
    editor, editor_references, owner, qt_app
):
    refs, atlas, _source = editor_references
    owner._atlas = None
    editor.refresh_sources()
    assert not refs.pages.isEnabled()
    editor.show()
    owner._atlas = atlas
    editor.refresh_sources()
    _wait(qt_app, lambda: editor.thread is None and len(refs.layers()) == 1)
    assert refs.show_template.isChecked()
    assert refs.layers()[0].data is atlas.reference
    editor.hide()


def test_reference_layers_survive_preview_replacement_discard_and_hide(
    editor, editor_references, qt_app
):
    refs, _atlas, _source = editor_references
    refs.show_template.setChecked(True)
    refs.apply()
    _wait(qt_app, lambda: editor.thread is None)
    background = refs.layers()[0]
    editor.find_objects()
    _wait(qt_app, lambda: editor.thread is None)
    assert refs.layers() == [background]
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    editor.show()
    editor.hide_editor()
    editor.reopen()
    assert editor._draft_layer() is draft
    assert refs.layers() == [background]
    editor.discard_all()
    assert refs.layers() == [background]
    assert not editor._draft_layers()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    refs.clear_button.click()
    assert not refs.layers()
    assert editor._draft_layer() is draft
    assert not refs.show_template.isChecked()


def test_reference_meshes_and_parent_segmentation_stay_in_atlas_axes(
    editor, editor_references, qt_app
):
    refs, atlas, _source = editor_references
    refs.show_template.setChecked(False)
    requested = []
    load_mesh = atlas.mesh_from_structure
    atlas.mesh_from_structure = lambda acronym: (
        requested.append(acronym),
        load_mesh(acronym),
    )[1]
    refs.region_selector.set_selected_ids([10, 11])
    refs.show_segmentation.setChecked(True)
    refs.show_meshes.setChecked(True)
    refs.apply()
    _wait(qt_app, lambda: editor.thread is None)
    assert requested == ["P"]
    assert len(refs.layers()) == 2, editor.status.text()
    segments, mesh = refs.layers()
    np.testing.assert_array_equal(segments.data, atlas.annotation)
    np.testing.assert_allclose(mesh.scale, 1 / np.asarray(atlas.resolution))
    np.testing.assert_allclose(mesh.data_to_world(mesh.data[0][1]), [1, 0, 0])
    assert editor.preview_viewer.dims.ndisplay == 3
    editor.preview_viewer.dims.order = (2, 0, 1)
    np.testing.assert_array_equal(mesh._view_vertices, mesh.data[0][:, [2, 0, 1]])


def test_unavailable_reference_meshes_are_reported(editor, editor_references, qt_app):
    refs, atlas, _source = editor_references
    refs.show_template.setChecked(False)
    load_mesh = atlas.mesh_from_structure

    def missing(acronym):
        if acronym == "A":
            raise FileNotFoundError("No mesh file")
        return load_mesh(acronym)

    atlas.mesh_from_structure = missing
    refs.region_selector.set_selected_ids([11, 12])
    refs.show_meshes.setChecked(True)
    refs.apply()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(refs.layers()) == 1
    assert refs.layers()[0].metadata["region_id"] == 12
    assert "Meshes unavailable: A" in refs.status.text()


@pytest.mark.parametrize("change", ["cancel", "selection", "atlas"])
def test_cancelled_or_stale_references_do_not_publish(
    editor, editor_references, owner, qt_app, monkeypatch, change
):
    from napari_neuron_navigator.widgets import mask_editor_references

    refs, _atlas, _source = editor_references
    started, release = threading.Event(), threading.Event()
    real = mask_editor_references.prepare_references

    def gated(*args, **kwargs):
        started.set()
        release.wait(5)
        return real(*args, **kwargs)

    monkeypatch.setattr(mask_editor_references, "prepare_references", gated)
    refs.show_template.setChecked(True)
    refs.apply()
    _wait(qt_app, started.is_set)
    if change == "cancel":
        editor.cancel_job()
    elif change == "selection":
        refs.region_selector.set_selected_ids([12])
    else:
        owner._atlas = None
        editor.refresh_sources()
    release.set()
    _wait(qt_app, lambda: editor.thread is None)
    assert not refs.layers()
    if change == "atlas":
        assert not refs.pages.isEnabled()


def test_reference_failure_preserves_loaded_context(editor, editor_references, qt_app):
    refs, _atlas, _source = editor_references
    refs.show_template.setChecked(True)
    refs.apply()
    _wait(qt_app, lambda: editor.thread is None)
    background = refs.layers()[0]
    refs.show_segmentation.setChecked(True)
    refs.apply()
    _wait(qt_app, lambda: editor.thread is None)
    assert refs.layers() == [background]
    assert "Choose at least one region" in refs.status.text()


def test_reference_layers_are_excluded_from_saved_masks(
    editor, editor_references, owner, qt_app
):
    refs, _atlas, source = editor_references
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    refs.show_template.setChecked(True)
    refs.show_segmentation.setChecked(True)
    refs.region_selector.set_selected_ids([11])
    refs.apply()
    _wait(qt_app, lambda: editor.thread is None)
    editor.output_name.setText("Mask with reference context")
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(owner.viewer.layers) == 2
    np.testing.assert_array_equal(owner.viewer.layers[-1].data, source.data)
    assert len(refs.layers()) == 2
    state = owner._workflow.store.get_artifact(
        owner._workflow.store.data["interface_state"]
    )
    assert {record["metadata"]["name"] for record in state["layers"]} == {
        source.name,
        "Mask with reference context",
    }


def test_imported_label_dropdown_filters_actual_voxels(editor, owner, qt_app, tmp_path):
    import nrrd

    add_source(owner, tmp_path)
    data = np.zeros(owner._atlas.annotation.shape, dtype=np.uint64)
    large_id = 2**60 + 7
    data[0, 0, :3] = [2, 300, large_id]
    path = tmp_path / "multilabel.nrrd"
    nrrd.write(str(path), data)
    editor.import_convention.setCurrentIndex(
        editor.import_convention.findData("native")
    )
    editor.registered_import.setChecked(True)
    editor.import_nrrd(path=str(path))
    _wait(qt_app, lambda: editor.thread is None)
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    imported = owner.viewer.layers[-1]
    editor.source.setCurrentIndex(editor.source.findData(layer_identity(imported)))

    assert label_choices(editor) == ["2", "300", str(large_id)]
    assert editor.labels.text() == "All labels (3)"
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    np.testing.assert_array_equal(editor._draft_layer().data, data)

    editor.labels.items.item(0).setCheckState(Qt.Unchecked)
    assert not editor.create.isEnabled()
    assert editor._labels() == (300, large_id)
    editor.find_objects()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor.objects.rowCount() == 2, editor.status.text()
    assert {editor.objects.item(row, 1).text() for row in range(2)} == {
        "300",
        str(large_id),
    }
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    np.testing.assert_array_equal(
        editor._draft_layer().data, np.isin(data, [300, large_id])
    )
    np.testing.assert_array_equal(imported.data, data)


def test_label_choices_follow_source_edits_without_losing_subset(
    editor, owner, qt_app, tmp_path
):
    source = add_source(owner, tmp_path)
    source.data[0, 0, 0] = 300
    source.events.data()
    editor.refresh_sources()
    editor.labels.set_selection(["300"], emit=True)
    source.name = "Renamed mask"
    assert editor.labels.selection() == ("300",)

    source.data[0, 0, 1] = 11
    source.events.data()
    qt_app.processEvents()
    assert label_choices(editor) == ["7", "11", "300"]
    assert editor._labels() == (300,)

    editor.labels.select_all_action.trigger()
    source.data[0, 0, 2] = 99
    source.events.data()
    qt_app.processEvents()
    assert label_choices(editor) == ["7", "11", "99", "300"]
    assert editor._labels() is None

    editor.labels.set_selection(["300"], emit=True)
    source.data[0, 0, 0] = 0
    source.events.data()
    qt_app.processEvents()
    assert label_choices(editor) == ["7", "11", "99"]
    assert editor.labels.selection() == ()
    editor.preview_copy()
    assert editor.thread is None
    assert "Select at least one label value" in editor.status.text()


def test_label_dropdown_stays_open_for_multiple_checks(editor, owner, qt_app, tmp_path):
    from qtpy.QtCore import QPoint
    from qtpy.QtTest import QTest

    source = add_source(owner, tmp_path)
    source.data[0, 0, :2] = [1, 300]
    source.events.data()
    editor.refresh_sources()
    editor.show()
    menu = editor.labels.menu()
    menu.popup(editor.labels.mapToGlobal(editor.labels.rect().bottomLeft()))
    qt_app.processEvents()
    try:
        for row in (0, 1):
            items = editor.labels.items
            rect = items.visualItemRect(items.item(row))
            QTest.mouseClick(
                items.viewport(), Qt.LeftButton, pos=QPoint(10, rect.center().y())
            )
            qt_app.processEvents()
            assert menu.isVisible()
        assert editor._labels() == (300,)
    finally:
        menu.hide()
        editor.hide()


def test_label_choices_reset_for_another_source_and_empty_masks(
    editor, owner, qt_app, tmp_path
):
    source = add_source(owner, tmp_path)
    source.data[0, 0, 0] = 300
    source.events.data()
    editor.refresh_sources()
    editor.labels.set_selection(["300"], emit=True)
    binary = owner.viewer.add_labels(
        np.ones_like(source.data), name="Binary", metadata={"mask_source": True}
    )
    editor.source.setCurrentIndex(editor.source.findData(layer_identity(binary)))
    assert label_choices(editor) == ["1"]
    assert editor.labels.selection() == ("1",)
    editor.labels.clear_action.trigger()
    editor.preview_copy()
    assert editor.thread is None
    assert "Select at least one label value" in editor.status.text()
    editor.labels.select_all_action.trigger()
    assert editor._labels() is None

    binary.data[:] = 0
    binary.events.data()
    qt_app.processEvents()
    assert label_choices(editor) == []
    assert editor.labels.text() == "No nonzero labels"
    assert not editor.labels.isEnabled()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    assert not np.any(editor._draft_layer().data)
    owner.viewer.layers.clear()
    assert editor.labels.text() == "No mask selected"


def test_combination_label_choices_union_selected_inputs(
    editor, owner, qt_app, tmp_path
):
    first = add_source(owner, tmp_path)
    data = np.zeros_like(first.data)
    data[0, 0, 0] = 300
    second = owner.viewer.add_labels(
        data,
        name="Second",
        metadata={"mask_source": True, "atlas_name": owner._atlas.atlas_name},
    )
    editor.tabs.setCurrentWidget(editor.combine_tab)
    assert not editor.labels.isEnabled()
    for index in range(editor.combine_sources.count()):
        editor.combine_sources.item(index).setSelected(True)
    assert label_choices(editor) == ["7", "300"]
    editor.labels.set_selection(["300"], emit=True)
    editor.preview_combination("union")
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._pending, editor.status.text()
    np.testing.assert_array_equal(editor._draft_layer().data, second.data > 0)

    editor.labels.search.setText("30")
    assert editor.labels.items.item(0).isHidden()
    assert not editor.labels.items.item(1).isHidden()
    editor.tabs.setCurrentIndex(0)
    assert label_choices(editor) == ["7"]
    assert editor.labels.search.text() == ""
    assert editor._labels() is None


def test_scalar_mask_keeps_all_positive_foreground(editor, owner, qt_app, tmp_path):
    source = add_source(owner, tmp_path)
    owner.viewer.layers.clear()
    data = source.data.astype(np.float32)
    data[0, 0, 0], data[0, 0, 1] = 0.5, -1
    owner.viewer.add_image(data, name="Scalar mask", metadata={"mask_source": True})
    assert editor.labels.text() == "All positive voxels"
    assert not editor.labels.isEnabled()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    np.testing.assert_array_equal(editor._draft_layer().data, data > 0)


@pytest.mark.parametrize("palette", ["cyclic", "direct"])
def test_label_color_changes_only_appearance_and_survives_reopen(
    editor, owner, qt_app, tmp_path, monkeypatch, palette
):
    from napari.utils import DirectLabelColormap
    from qtpy.QtGui import QColor
    from qtpy.QtWidgets import QColorDialog

    from tests.test_project_layer_rebuild import reopen_without_close_checkpoint

    source = add_source(owner, tmp_path)
    source.data = source.data.astype(np.uint64)
    large_id = 2**60 + 7
    source.data[0, 0, 0] = large_id
    source.events.data()
    before = source.data.copy()
    source_palette = deepcopy(source.colormap)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    if palette == "direct":
        draft.colormap = DirectLabelColormap(
            color_dict={
                None: "transparent",
                0: "transparent",
                7: "blue",
                large_id: "yellow",
            }
        )
    original = deepcopy(draft.colormap)
    draft.selected_label = 7
    draft.show_selected_label = True
    chosen = QColor.fromRgbF(0.2, 0.8, 0.4, 0.75)
    dialogs = []

    def choose(initial, _parent, title, _options):
        np.testing.assert_allclose(initial.getRgbF(), original.map(7), atol=2e-5)
        dialogs.append(title)
        return chosen

    monkeypatch.setattr(QColorDialog, "getColor", choose)
    assert editor.set_color_button.isEnabled()
    editor.set_color_button.click()
    assert len(dialogs) == 1 and "label 7" in dialogs[0]
    assert draft.show_selected_label and draft.colormap.use_selection
    assert draft.colormap.selection == 7
    draft.show_selected_label = False
    np.testing.assert_allclose(draft.colormap.map(7), chosen.getRgbF(), atol=2e-5)
    np.testing.assert_allclose(draft.colormap.map(large_id), original.map(large_id))
    assert draft.colormap.map(0)[3] == 0
    assert draft.colormap.map(12345)[3] > 0
    np.testing.assert_array_equal(draft.data, before)
    np.testing.assert_array_equal(source.data, before)
    np.testing.assert_allclose(source.colormap.map(7), source_palette.map(7))

    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    saved = owner.viewer.layers[-1]
    identity = layer_identity(saved)
    assert not editor.set_color_button.isEnabled()
    np.testing.assert_allclose(saved.colormap.map(7), chosen.getRgbF(), atol=2e-5)
    np.testing.assert_allclose(saved.colormap.map(large_id), original.map(large_id))
    np.testing.assert_array_equal(saved.data, before)
    reopen_without_close_checkpoint(owner, owner._workflow.store.folder, qt_app)
    restored = next(
        layer for layer in owner.viewer.layers if layer_identity(layer) == identity
    )
    np.testing.assert_allclose(restored.colormap.map(7), chosen.getRgbF(), atol=2e-5)
    np.testing.assert_allclose(restored.colormap.map(large_id), original.map(large_id))
    assert restored.colormap.map(0)[3] == 0
    np.testing.assert_array_equal(restored.data, before)
    editor.source.setCurrentIndex(editor.source.findData(identity))
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    np.testing.assert_allclose(
        editor._draft_layer().colormap.map(7), chosen.getRgbF(), atol=2e-5
    )


def test_color_dialog_cancellation_and_background_leave_preview_unchanged(
    editor, owner, qt_app, tmp_path, monkeypatch
):
    from qtpy.QtGui import QColor
    from qtpy.QtWidgets import QColorDialog

    assert not editor.set_color_button.isEnabled()
    add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    assert draft.selected_label == 7
    draft.selected_label = 0
    assert not editor.set_color_button.isEnabled()
    draft.selected_label = 7
    editor.preview_viewer.layers.selection.active = editor.preview_viewer.layers[0]
    assert not editor.set_color_button.isEnabled()
    editor.preview_viewer.layers.selection.active = draft
    assert editor.set_color_button.isEnabled()
    palette = draft.colormap
    revision = draft.metadata["mask_editor_revision"]
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor())
    editor.set_color_button.click()
    assert draft.colormap is palette
    assert draft.metadata["mask_editor_revision"] == revision
    editor.discard_all()
    assert not editor.set_color_button.isEnabled()


@pytest.mark.parametrize("height", [600, 760])
def test_editor_navigation_and_save_stay_visible_at_normal_window_sizes(
    editor, owner, qt_app, tmp_path, height
):
    from qtpy.QtCore import QPoint, QRect
    from qtpy.QtWidgets import QScrollArea

    add_source(owner, tmp_path)
    editor.resize(460, height)
    editor.show()
    qt_app.processEvents()
    assert editor.height() <= height
    assert editor.width() <= 460
    assert editor.source_section.is_expanded()
    assert not editor.advanced_section.is_expanded()
    assert not editor.region_section.is_expanded()
    assert [editor.tool_selector.itemText(i) for i in range(5)] == [
        "Objects",
        "Morphology",
        "Combine Masks",
        "Allen Regions",
        "Import",
    ]
    for index in range(5):
        editor.tool_selector.setCurrentIndex(index)
        qt_app.processEvents()
        assert editor.tabs.currentIndex() == index
        scroll = editor.tabs.currentWidget().findChild(QScrollArea)
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        qt_app.processEvents()
        for widget in (
            editor.source,
            editor.labels,
            editor.set_color_button,
            editor.tool_selector,
            editor.create,
            editor.discard_all_button,
        ):
            bounds = QRect(widget.mapTo(editor, QPoint()), widget.size())
            assert widget.isVisible() and editor.rect().contains(bounds)
    expanded_height = editor.tabs.height()
    editor.source_section.set_expanded(False)
    _wait(qt_app, lambda: editor.tabs.height() > expanded_height)
    editor.advanced_section.set_expanded(True)
    qt_app.processEvents()
    assert editor.memory_budget.isVisible()
    assert editor.tool_selector.isVisible() and editor.create.isVisible()
    editor.hide()


def test_rename_selection_and_duplicate_uuid_preserve_original_identity(
    editor, owner, qt_app, tmp_path
):
    source = add_source(owner, tmp_path)
    editor.refresh_sources()
    selector = owner._mask_layer_selector
    selector.set_selected_layer_names([source.name])
    identity = layer_identity(source)
    source.name = "Renamed"
    assert selector.get_selected_layer_ids() == [identity]
    assert owner._selected_mask_query_layers() == [source]
    clone = owner.viewer.add_labels(
        source.data.copy(), name="Copy", metadata=deepcopy(source.metadata)
    )
    owner.viewer.layers.move(1, 0)
    assert source.metadata["layer_uuid"] == identity
    assert clone.metadata["layer_uuid"] != identity


def test_atomic_failure_leaves_no_subset(editor, owner, tmp_path, monkeypatch):
    source = add_source(owner, tmp_path)
    owner._flush_recipe_layer_save()
    store = owner._workflow.store
    before = store.data["interface_state"]
    grid = MaskGrid.from_layer(source, owner._atlas)
    artifact = store.put_array(source.data)
    outputs = [
        PreparedMask(str(i), source.data.copy(), grid, {"mask_source": True}, artifact)
        for i in range(2)
    ]

    def fail():
        raise OSError("disk full")

    monkeypatch.setattr(owner, "_save_recipe_interface", fail)
    with pytest.raises(OSError, match="disk full"):
        publish_masks(owner, outputs)
    assert list(owner.viewer.layers) == [source]
    assert store.data["interface_state"] == before


@pytest.mark.parametrize("action", ["cancel", "edit", "transform", "remove", "project"])
def test_late_object_detection_does_not_publish_stale_results(
    editor, owner, qt_app, tmp_path, monkeypatch, action
):
    from napari_neuron_navigator.widgets import mask_editor

    source = add_source(owner, tmp_path)
    editor.refresh_sources()
    started, release = threading.Event(), threading.Event()
    real_detect = mask_editor.detect_objects

    def gated(*args, **kwargs):
        started.set()
        release.wait(5)
        return real_detect(*args, **kwargs)

    monkeypatch.setattr(mask_editor, "detect_objects", gated)
    editor.find_objects()
    _wait(qt_app, started.is_set)
    if action == "cancel":
        editor.cancel_job()
    elif action == "edit":
        source.data[0, 0, 0] = 1
        source.events.data()
    elif action == "transform":
        source.translate = (1, 0, 0)
    elif action == "remove":
        owner.viewer.layers.remove(source)
    else:
        owner._create_recipe_project(tmp_path / "another-project")
    release.set()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._detection is None
    assert not editor.create.isEnabled()


def test_repeated_masks_and_blurs_retain_previous_data(editor, owner, tmp_path):
    add_source(owner, tmp_path)
    owner.viewer.layers.clear()
    data = np.zeros(owner._atlas.annotation.shape, dtype=np.float32)
    data[1, 1, 1] = 4
    source = owner.viewer.add_image(
        data,
        name="Heatmap",
        metadata={
            "heatmap_source": True,
            "heatmap_native_grid": True,
            "atlas_name": owner._atlas.atlas_name,
        },
    )
    first = owner._add_blurred_heatmap_layer("Blur", data, [source], 0, "separate")
    second = owner._add_blurred_heatmap_layer("Blur", data, [source], 1, "separate")
    a = owner._add_mask_layer("Mask", data > 0, [first], 1, None, "manual", "separate")
    b = owner._add_mask_layer("Mask", data > 2, [second], 2, None, "manual", "separate")
    assert len(owner.viewer.layers) == 5
    assert a.name != b.name and first.name != second.name
    np.testing.assert_array_equal(a.data, data > 0)
    assert a.metadata["mask_sources"][0]["metadata"]["blur_sigma"] == 0
    assert b.metadata["mask_sources"][0]["metadata"]["blur_sigma"] == 1


def test_objects_preview_and_persistent_split(editor, owner, qt_app, tmp_path):
    source = add_source(owner, tmp_path)
    source.data[8, 5, 5] = 7
    source.events.data()
    editor.refresh_sources()
    editor.find_objects()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor.objects.rowCount() == 2, editor.status.text()
    editor.objects.selectAll()
    editor.preview_objects()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(editor._pending) == 2, editor.status.text()
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(owner.viewer.layers) == 3, editor.status.text()
    restored = [layer for layer in owner.viewer.layers if layer is not source]
    assert sum(np.count_nonzero(layer.data) for layer in restored) == 9


def test_object_table_sorts_values_and_previews_selected_components(
    editor, owner, qt_app, tmp_path
):
    source = add_source(owner, tmp_path)
    labels = [2, 10, 30, 40, 50, 60, 70, 80, 90, 100, 2**60 + 6, 2**60 + 7]
    counts = [2, 10, 3, 12, 4, 11, 5, 1, 6, 9, 7, 8]
    data = np.zeros(source.data.shape, dtype=np.uint64)
    for plane, (label, count) in enumerate(zip(labels, counts)):
        data[plane].flat[:count] = label
    source.data = data
    editor.refresh_sources()
    editor.find_objects()
    _wait(qt_app, lambda: editor.thread is None)
    table = editor.objects
    assert table.rowCount() == len(labels), editor.status.text()
    assert table.isSortingEnabled()
    expected = [
        (index + 1, label, count, count * 1000)
        for index, (label, count) in enumerate(zip(labels, counts))
    ]

    def displayed_rows():
        return [
            tuple(int(table.item(row, col).text()) for col in range(3))
            + (float(table.item(row, 3).text()),)
            for row in range(table.rowCount())
        ]

    assert displayed_rows() == expected
    for column in range(table.columnCount()):
        for order in (Qt.AscendingOrder, Qt.DescendingOrder):
            table.sortByColumn(column, order)
            assert displayed_rows() == sorted(
                expected,
                key=lambda row: row[column],
                reverse=order == Qt.DescendingOrder,
            )

    # Repopulating an already sorted table must keep complete rows together.
    editor.find_objects()
    _wait(qt_app, lambda: editor.thread is None)
    assert table.horizontalHeader().sortIndicatorSection() == 3
    assert table.horizontalHeader().sortIndicatorOrder() == Qt.DescendingOrder
    assert displayed_rows() == sorted(expected, key=lambda row: row[3], reverse=True)

    selected_ids = {int(table.item(row, 0).text()) for row in (0, 3)}
    for row in (0, 3):
        table.selectionModel().select(
            table.model().index(row, 0),
            QItemSelectionModel.Select | QItemSelectionModel.Rows,
        )
    table.sortByColumn(1, Qt.AscendingOrder)
    components = editor._detection[0].copy()
    editor.preview_objects()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._pending, editor.status.text()
    assert {
        output.metadata["mask_parameters"]["component_id"]
        for output in editor._pending
    } == selected_ids
    for output in editor._pending:
        component_id = output.metadata["mask_parameters"]["component_id"]
        np.testing.assert_array_equal(output.data, components == component_id)
        assert output.metadata["mask_foreground_voxels"] == counts[component_id - 1]
    np.testing.assert_array_equal(source.data, data)


def test_object_table_sorts_binary_uncalibrated_results(
    editor, owner, qt_app, tmp_path
):
    source = add_source(owner, tmp_path)
    source.metadata.pop("atlas_name")
    source.data[8, 5, 5] = 7
    source.events.data()
    editor.refresh_sources()
    editor.merge_labels.setChecked(True)
    editor.find_objects()
    _wait(qt_app, lambda: editor.thread is None)
    table = editor.objects
    assert table.rowCount() == 2, editor.status.text()
    for column in range(table.columnCount()):
        for order in (Qt.AscendingOrder, Qt.DescendingOrder):
            table.sortByColumn(column, order)
            for row in range(table.rowCount()):
                assert table.item(row, 1).text() == "Binary"
                assert table.item(row, 3).text() == "Uncalibrated"
    table.sortByColumn(2, Qt.AscendingOrder)
    assert [table.item(row, 2).text() for row in range(2)] == ["1", "8"]


def test_histogram_background_creation_keeps_both_thresholds_and_pinned_inputs(
    editor, owner, qt_app, tmp_path, monkeypatch
):
    source = add_source(owner, tmp_path)
    owner.viewer.layers.remove(source)
    volume = np.zeros(owner._atlas.annotation.shape, dtype=np.float32)
    volume[1, 1, 1], volume[2, 2, 2] = 3, 8
    heatmap = owner.viewer.add_image(
        volume,
        name="Heatmap",
        metadata={
            "heatmap_source": True,
            "heatmap_native_grid": True,
            "atlas_name": owner._atlas.atlas_name,
            "source_file_ids": ["s1/shared"],
        },
    )
    monkeypatch.setattr(owner, "_selected_histogram_layers", lambda: [heatmap])
    for threshold in (2, 5):
        owner._mask_lower_threshold_spin.setValue(threshold)
        owner._create_masks_from_heatmaps()
        _wait(qt_app, lambda: owner._histogram_mask_thread is None)
    masks = owner._generated_mask_layers()
    assert len(masks) == 2, owner._histogram_status_label.text()
    assert sorted(np.count_nonzero(layer.data) for layer in masks) == [1, 2]
    assert {layer.metadata["lower_threshold"] for layer in masks} == {2, 5}
    for mask in masks:
        pinned = mask.metadata["mask_sources"][0]["array_artifact"]
        np.testing.assert_array_equal(owner._workflow.store.get_array(pinned), volume)


def test_hemisphere_overlap_and_nrrd_import_use_editor_pipeline(
    editor, owner, qt_app, tmp_path
):
    import nrrd

    from tests.test_mask_operations import atlas as atlas_fixture

    add_source(owner, tmp_path)
    atlas = atlas_fixture.__wrapped__()
    owner._atlas = atlas
    owner.viewer.layers.clear()
    data = np.ones(atlas.annotation.shape, dtype=np.uint8)
    owner.viewer.add_labels(
        data,
        name="Bilateral",
        metadata={"mask_query_source": True, "atlas_name": atlas.atlas_name},
    )
    editor.refresh_sources()
    editor.preview_hemispheres()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(editor._pending) == 2, editor.status.text()
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(owner.viewer.layers) == 3, editor.status.text()
    editor.calculate_overlap()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor.overlap.rowCount() == 3, editor.status.text()
    editor.overlap.selectRow(1)
    editor.preview_overlap()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._pending, editor.status.text()
    path = tmp_path / "new_mask.nrrd"
    nrrd.write(str(path), data.astype(np.uint16) * 300)
    editor.import_convention.setCurrentIndex(
        editor.import_convention.findData("native")
    )
    editor.registered_import.setChecked(True)
    editor.import_nrrd(path=str(path))
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._pending[0].data.max() == 300, editor.status.text()
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    assert owner.viewer.layers[-1].metadata["nrrd_role"] == "mask"


def test_editor_outputs_survive_project_reopen_with_identity_and_voxels(
    editor, owner, qt_app, tmp_path
):
    from tests.test_project_layer_rebuild import reopen_without_close_checkpoint

    source = add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    expected = {
        layer.metadata["layer_uuid"]: layer.data.copy() for layer in owner.viewer.layers
    }
    folder = owner._workflow.store.folder
    reopen_without_close_checkpoint(owner, folder, qt_app)
    assert len(owner.viewer.layers) == 2
    for layer in owner.viewer.layers:
        np.testing.assert_array_equal(
            layer.data, expected[layer.metadata["layer_uuid"]]
        )
    assert source not in owner.viewer.layers


def test_equal_count_merged_groups_do_not_replace_each_other(
    editor, owner, qt_app, tmp_path, monkeypatch
):
    add_source(owner, tmp_path)
    owner.viewer.layers.clear()
    heatmaps = []
    for index in range(4):
        data = np.zeros(owner._atlas.annotation.shape, dtype=np.float32)
        data[index + 1, 1, 1] = 3
        heatmaps.append(
            owner.viewer.add_image(
                data,
                name=f"H{index}",
                metadata={
                    "heatmap_source": True,
                    "heatmap_native_grid": True,
                    "atlas_name": owner._atlas.atlas_name,
                },
            )
        )
    monkeypatch.setattr(owner, "_current_histogram_create_mode", lambda: "merged")
    owner._mask_lower_threshold_spin.setValue(1)
    for group in (heatmaps[:2], heatmaps[2:]):
        monkeypatch.setattr(
            owner, "_selected_histogram_layers", lambda selected=group: selected
        )
        owner._create_masks_from_heatmaps()
        _wait(qt_app, lambda: owner._histogram_mask_thread is None)
    masks = owner._generated_mask_layers()
    assert len(masks) == 2, owner._histogram_status_label.text()
    assert masks[0].name != masks[1].name
    assert masks[0].data.sum() == masks[1].data.sum() == 2
    assert not np.any(masks[0].data & masks[1].data)


def test_close_hides_editor_and_active_worker_finishes_normally(
    editor, owner, qt_app, tmp_path, monkeypatch
):
    from qtpy.QtWidgets import QMainWindow

    from napari_neuron_navigator.widgets import mask_editor

    add_source(owner, tmp_path)
    editor.refresh_sources()
    window = editor._test_window = QMainWindow()
    window.setCentralWidget(editor)
    window.installEventFilter(editor)
    window.show()
    started, release = threading.Event(), threading.Event()
    real = mask_editor.detect_objects

    def gated(*args, **kwargs):
        started.set()
        release.wait(5)
        return real(*args, **kwargs)

    monkeypatch.setattr(mask_editor, "detect_objects", gated)
    editor.find_objects()
    _wait(qt_app, started.is_set)
    assert not window.close()
    assert not window.isVisible()
    assert not editor.worker.cancelled.is_set()
    assert owner._mask_editor is editor
    release.set()
    _wait(qt_app, lambda: editor.thread is None)
    assert not editor._closed
    assert editor._detection is not None
    assert editor.objects.rowCount() == 1
    assert editor.preview_viewer.layers
    assert len(owner.viewer.layers) == 1


@pytest.mark.parametrize("busy", [False, True])
def test_macos_fullscreen_close_waits_for_native_exit(
    editor, owner, qt_app, tmp_path, monkeypatch, busy
):
    from qtpy.QtWidgets import QMainWindow

    from napari_neuron_navigator.widgets import mask_editor

    add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    draft.paint((0, 0, 0), 9)
    draft.translate = (2, 0, 0)
    edited = draft.data.copy()
    transform = layer_affine(draft)
    window = editor._test_window = QMainWindow()
    window.setCentralWidget(editor)
    window.installEventFilter(editor)
    window.show()
    state = {"fullscreen": True, "normal_calls": 0}
    monkeypatch.setattr(mask_editor, "_IS_MACOS", True)
    monkeypatch.setattr(window, "isFullScreen", lambda: state["fullscreen"])

    def show_normal():
        state["normal_calls"] += 1
        state["fullscreen"] = False

    monkeypatch.setattr(window, "showNormal", show_normal)
    queued = []
    monkeypatch.setattr(
        mask_editor,
        "QTimer",
        SimpleNamespace(singleShot=lambda _delay, callback: queued.append(callback)),
    )
    native_state = {"fullscreen": True}
    monkeypatch.setattr(
        mask_editor,
        "native_fullscreen_active",
        lambda _window: native_state["fullscreen"],
    )
    if busy:
        started, release = threading.Event(), threading.Event()
        real = mask_editor.detect_objects

        def gated(*args, **kwargs):
            started.set()
            release.wait(5)
            return real(*args, **kwargs)

        monkeypatch.setattr(mask_editor, "detect_objects", gated)
        editor.find_objects()
        _wait(qt_app, started.is_set)
    assert not window.close()
    if busy:
        assert not editor.worker.cancelled.is_set()

    assert state["normal_calls"] == 1
    assert editor._native_close_pending
    assert not editor._closed
    assert owner._mask_editor is editor
    assert editor._draft_layer() is draft
    assert len(owner.viewer.layers) == 1
    # Repeated close requests during the native animation must not release the
    # editor just because showNormal() already changed Qt's requested state.
    assert not window.close()
    assert state["normal_calls"] == 1

    assert len(queued) == 1
    # Qt already says normal, but AppKit is still animating. No spontaneous
    # QWidget state event is needed to finish once native state changes.
    queued.pop(0)()
    assert len(queued) == 1
    assert not editor._closed
    assert editor._draft_layer() is draft
    native_state["fullscreen"] = False
    queued.pop(0)()
    assert len(queued) == 1
    assert not editor._closed
    assert editor._draft_layer() is draft
    queued.pop(0)()
    assert not editor._closed
    assert not editor._native_close_pending
    assert not window.isVisible()
    assert owner._mask_editor is editor
    assert editor._pending is not None
    assert editor._draft_layer() is draft
    np.testing.assert_array_equal(draft.data, edited)
    np.testing.assert_array_equal(layer_affine(draft), transform)
    assert len(owner.viewer.layers) == 1
    if busy:
        release.set()
        _wait(qt_app, lambda: editor.thread is None)
        assert editor._detection is not None
    editor._dock = SimpleNamespace(show=lambda: None)
    owner._open_mask_editor()
    assert owner._mask_editor is editor
    assert window.isVisible()


def test_unavailable_native_state_leaves_editor_open(
    editor, owner, qt_app, tmp_path, monkeypatch
):
    from qtpy.QtWidgets import QMainWindow

    from napari_neuron_navigator.widgets import mask_editor

    add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    window = editor._test_window = QMainWindow()
    window.setCentralWidget(editor)
    window.installEventFilter(editor)
    editor._native_close_pending = True

    def unavailable(_window):
        raise RuntimeError("Native fullscreen state unavailable")

    monkeypatch.setattr(mask_editor, "native_fullscreen_active", unavailable)
    editor._wait_for_native_close(editor._hide_generation)
    assert not editor._closed
    assert not editor._native_close_pending
    assert owner._mask_editor is editor
    assert editor._draft_layer() is not None
    assert editor.controls.isEnabled()
    assert editor.create.isEnabled()
    assert "Leave Full Screen" in editor.status.text()


def test_reopening_reuses_window_and_preserves_preview_edits(
    editor, owner, qt_app, tmp_path, monkeypatch
):
    import napari
    from qtpy.QtWidgets import QMainWindow

    add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    draft.paint((0, 0, 0), 9)
    draft.scale = (2, 1, 1)
    data, transform = draft.data.copy(), layer_affine(draft)
    window = editor._test_window = QMainWindow()
    window.setCentralWidget(editor)
    window.installEventFilter(editor)
    window.show()
    editor._dock = SimpleNamespace(show=lambda: None)
    monkeypatch.setattr(
        napari, "Viewer", lambda **_kwargs: pytest.fail("Created another viewer")
    )
    editor.output_name.setText("Keep this draft")
    for _ in range(3):
        assert not window.close()
        assert not window.isVisible()
        owner._open_mask_editor()
        assert owner._mask_editor is editor
        assert editor.window() is window
        assert window.isVisible()
        assert editor._draft_layer() is draft
        assert editor.output_name.text() == "Keep this draft"
        assert editor.create.isEnabled()
        np.testing.assert_array_equal(draft.data, data)
        np.testing.assert_array_equal(layer_affine(draft), transform)


@pytest.mark.parametrize("hide_queued", [False, True])
def test_reopening_cancels_pending_native_hide(
    editor, owner, qt_app, tmp_path, monkeypatch, hide_queued
):
    from qtpy.QtWidgets import QMainWindow

    from napari_neuron_navigator.widgets import mask_editor

    add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    window = editor._test_window = QMainWindow()
    window.setCentralWidget(editor)
    window.installEventFilter(editor)
    window.show()
    editor._dock = SimpleNamespace(show=lambda: None)
    queued = []
    monkeypatch.setattr(mask_editor, "_IS_MACOS", True)
    monkeypatch.setattr(window, "isFullScreen", lambda: True)
    monkeypatch.setattr(window, "showNormal", lambda: None)
    monkeypatch.setattr(mask_editor, "native_fullscreen_active", lambda _window: False)
    monkeypatch.setattr(
        mask_editor,
        "QTimer",
        SimpleNamespace(singleShot=lambda _delay, callback: queued.append(callback)),
    )
    assert not window.close()
    if hide_queued:
        queued.pop(0)()
    owner._open_mask_editor()
    for callback in queued:
        callback()
    assert window.isVisible()
    assert not editor._native_close_pending
    assert editor._draft_layer() is draft
    assert owner._mask_editor is editor
    # Fixture teardown should not start a simulated native transition.
    monkeypatch.setattr(window, "isFullScreen", lambda: False)


def test_discard_all_clears_only_temporary_editor_work(editor, owner, qt_app, tmp_path):
    source = add_source(owner, tmp_path)
    before = source.data.copy()
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    saved = owner.viewer.layers[-1]
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    editor.calculate_overlap()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor.overlap.rowCount()
    editor._draft_layer().paint((0, 0, 0), 9)
    editor.output_name.setText("Discard this draft")
    for _ in range(2):
        editor.discard_all_button.click()
        assert not editor.preview_viewer.layers
        assert editor._pending is editor._pending_context is editor._detection is None
        assert editor._overlap_context is editor._overlap_settings is None
        assert not editor.objects.rowCount()
        assert not editor.overlap.rowCount()
        assert not editor.output_name.text()
        assert not editor.grid_details.text()
        assert not editor.create.isEnabled()
        assert list(owner.viewer.layers) == [source, saved]
        np.testing.assert_array_equal(source.data, before)
        np.testing.assert_array_equal(saved.data, before)
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._pending
    assert editor.create.isEnabled()


@pytest.mark.parametrize("operation", ["detect", "save"])
def test_discard_all_cancels_active_work_without_late_results(
    editor, owner, qt_app, tmp_path, monkeypatch, operation
):
    from napari_neuron_navigator.widgets import mask_editor

    add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    started, release = threading.Event(), threading.Event()
    function = "detect_objects" if operation == "detect" else "snapshot_volume"
    real = getattr(mask_editor, function)

    def gated(*args, **kwargs):
        started.set()
        release.wait(5)
        return real(*args, **kwargs)

    monkeypatch.setattr(mask_editor, function, gated)
    if operation == "detect":
        editor.find_objects()
    else:
        editor.commit_outputs()
    _wait(qt_app, started.is_set)
    assert editor.discard_all_button.isEnabled()
    editor.discard_all_button.click()
    assert editor.worker.cancelled.is_set()
    assert not editor.preview_viewer.layers
    release.set()
    _wait(qt_app, lambda: editor.thread is None)
    assert not editor.preview_viewer.layers
    assert editor._detection is editor._pending is None
    assert not editor.objects.rowCount()
    assert len(owner.viewer.layers) == 1
    assert "Discarded all" in editor.status.text()


def test_owner_shutdown_hides_without_destroying_editor_work(
    editor, owner, qt_app, tmp_path, monkeypatch
):
    from qtpy.QtWidgets import QMainWindow

    add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    window = editor._test_window = QMainWindow()
    window.setCentralWidget(editor)
    window.installEventFilter(editor)
    window.show()
    monkeypatch.setattr(window, "close", lambda: pytest.fail("Destroyed the window"))
    assert editor.shutdown(wait=True)
    assert not window.isVisible()
    assert editor._draft_layer() is draft
    assert editor._pending is not None
    assert owner._mask_editor is editor
    assert len(owner.viewer.layers) == 1


@pytest.mark.parametrize("change", ["labels", "source", "project"])
def test_invalidated_preview_is_preserved_and_cannot_be_saved(
    editor, owner, qt_app, tmp_path, change
):
    source = add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    draft.paint((0, 0, 0), 9)
    edited = draft.data.copy()
    if change == "labels":
        editor.labels.clear_action.trigger()
    elif change == "source":
        source.data[1, 1, 1] = 0
        source.events.data()
    else:
        owner._create_recipe_project(tmp_path / "another-project")
    assert editor._draft_layer() is draft
    np.testing.assert_array_equal(draft.data, edited)
    assert not editor.create.isEnabled()
    count = len(owner.viewer.layers)
    editor.commit_outputs()
    assert editor.thread is None
    assert len(owner.viewer.layers) == count
    assert "current result" in editor.status.text()


def test_painted_binary_preview_labels_and_counts_survive_reopen(
    editor, owner, qt_app, tmp_path
):
    from tests.test_project_layer_rebuild import reopen_without_close_checkpoint

    source = add_source(owner, tmp_path)
    before = source.data.copy()
    editor.refresh_sources()
    editor.preview_morphology("dilate")
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    original_count = np.count_nonzero(draft.data)
    draft.brush_size = 1
    draft.paint((0, 0, 0), 2)
    assert draft.data[0, 0, 0] == 2
    assert draft.colormap.map(np.array([2], dtype=draft.data.dtype))[0, 3] > 0
    assert draft.colormap.map(np.array([2], dtype=draft.data.dtype))[0, :3].max() > 0.5
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    saved = owner.viewer.layers[-1]
    assert saved.metadata["mask_foreground_voxels"] == original_count + 1
    assert saved.metadata["mask_binary"] is False
    assert saved.metadata["mask_query_source"] is True
    assert saved.metadata["mask_edited"] is True
    assert saved.data[0, 0, 0] == 2
    assert saved.colormap.map(np.array([2], dtype=saved.data.dtype))[0, 3] > 0
    assert saved.colormap.map(np.array([0], dtype=saved.data.dtype))[0, 3] == 0
    np.testing.assert_array_equal(source.data, before)
    identity = saved.metadata["layer_uuid"]
    reopen_without_close_checkpoint(owner, owner._workflow.store.folder, qt_app)
    restored = next(
        layer for layer in owner.viewer.layers if layer_identity(layer) == identity
    )
    assert restored.data[0, 0, 0] == 2
    assert restored.colormap.map(np.array([2], dtype=restored.data.dtype))[0, 3] > 0
    assert restored.metadata["mask_foreground_voxels"] == original_count + 1


@pytest.mark.parametrize(
    "transform,value",
    [
        ("translate", (2, 0, 0)),
        ("scale", (2, 1, 1)),
        ("rotate", ((1, 0, 0), (0, 0, -1), (0, 1, 0))),
        ("affine", ((1, 0, 0, 2), (0, 1, 0.25, 0), (0, 0, 1, 0), (0, 0, 0, 1))),
    ],
)
def test_draft_transform_grid_and_query_eligibility_survive_reopen(
    editor, owner, qt_app, tmp_path, transform, value
):
    from tests.test_project_layer_rebuild import reopen_without_close_checkpoint

    source = add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    setattr(draft, transform, np.asarray(value))
    expected = layer_affine(draft)
    expected_physical = np.diag([*owner._atlas.resolution, 1]) @ expected
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(owner.viewer.layers) == 2, editor.status.text()
    saved = owner.viewer.layers[-1]
    np.testing.assert_allclose(layer_affine(saved), expected, atol=1e-12)
    np.testing.assert_allclose(
        saved.metadata["mask_grid"]["physical_affine"], expected_physical, atol=1e-12
    )
    np.testing.assert_array_equal(saved.data, source.data)
    assert not saved.metadata["mask_query_source"]
    assert saved.metadata["mask_edited"]
    assert saved not in owner._generated_mask_layers()
    assert "Align Selected Mask to Atlas Grid" in editor.status.text()
    identity = saved.metadata["layer_uuid"]
    reopen_without_close_checkpoint(owner, owner._workflow.store.folder, qt_app)
    restored = next(
        layer for layer in owner.viewer.layers if layer_identity(layer) == identity
    )
    np.testing.assert_allclose(layer_affine(restored), expected, atol=1e-12)
    assert not restored.metadata["mask_query_source"]


@pytest.mark.parametrize("rollup", [False, True])
@pytest.mark.parametrize("hemisphere", [None, "right"])
def test_selected_overlap_matches_recorded_table_settings(
    editor, owner, qt_app, tmp_path, atlas, rollup, hemisphere
):
    add_source(owner, tmp_path)
    owner._atlas = atlas
    owner.viewer.layers.clear()
    atlas.annotation[1, 0, 0] = atlas.annotation[1, 0, 5] = 10
    owner.viewer.add_labels(
        np.ones(atlas.annotation.shape, dtype=np.uint8),
        name="All",
        metadata={"mask_query_source": True, "atlas_name": atlas.atlas_name},
    )
    editor.refresh_sources()
    editor.rollup.setChecked(rollup)
    editor.hemisphere.setCurrentIndex(editor.hemisphere.findData(hemisphere))
    editor.calculate_overlap()
    _wait(qt_app, lambda: editor.thread is None)
    row = next(
        i
        for i in range(editor.overlap.rowCount())
        if editor.overlap.item(i, 0).text() == "10"
    )
    count = int(editor.overlap.item(row, 3).text())
    # Table rows retain the meaning of the completed calculation when other
    # controls are changed before the user asks to preview a selected row.
    editor.descendants.setChecked(not rollup)
    editor.rollup.setChecked(not rollup)
    editor.hemisphere.setCurrentIndex(editor.hemisphere.findData("left"))
    editor.overlap.selectRow(row)
    editor.preview_overlap()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._pending, editor.status.text()
    output = editor._pending[0]
    assert np.count_nonzero(output.data) == count
    assert output.metadata["mask_parameters"]["include_descendants"] is rollup
    assert output.metadata["mask_parameters"]["hemisphere"] == hemisphere


@pytest.mark.parametrize("change", ["data", "transform", "colormap"])
def test_preview_change_during_save_discards_result(
    editor, owner, qt_app, tmp_path, monkeypatch, change
):
    from napari_neuron_navigator.widgets import mask_editor

    add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    draft = editor._draft_layer()
    started, release = threading.Event(), threading.Event()
    real = mask_editor.snapshot_volume

    def gated(*args, **kwargs):
        started.set()
        release.wait(5)
        return real(*args, **kwargs)

    monkeypatch.setattr(mask_editor, "snapshot_volume", gated)
    editor.commit_outputs()
    _wait(qt_app, started.is_set)
    if change == "transform":
        draft.translate = (3, 0, 0)
    elif change == "colormap":
        from napari_neuron_navigator.mask_layers import mask_colormap

        draft.colormap = mask_colormap((1.0, 0.0, 0.0, 1.0))
    else:
        draft.data[0, 0, 0] = 2
        draft.events.data()
    release.set()
    _wait(qt_app, lambda: editor.thread is None)
    assert len(owner.viewer.layers) == 1
    assert "preview changed" in editor.status.text().lower()


def test_transformed_saved_mask_can_be_aligned_for_queries(
    editor, owner, qt_app, tmp_path
):
    source = add_source(owner, tmp_path)
    editor.refresh_sources()
    editor.preview_copy()
    _wait(qt_app, lambda: editor.thread is None)
    editor._draft_layer().translate = (2, 0, 0)
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    shifted = owner.viewer.layers[-1]
    assert not shifted.metadata["mask_query_source"]
    editor.refresh_sources()
    editor.source.setCurrentIndex(editor.source.findData(layer_identity(shifted)))
    editor.registered_import.setChecked(True)
    editor.align_selected_mask()
    _wait(qt_app, lambda: editor.thread is None)
    assert editor._pending, editor.status.text()
    editor.commit_outputs()
    _wait(qt_app, lambda: editor.thread is None)
    aligned = owner.viewer.layers[-1]
    expected = np.zeros_like(source.data)
    expected[2:] = source.data[:-2]
    np.testing.assert_array_equal(aligned.data, expected)
    np.testing.assert_array_equal(layer_affine(aligned), np.eye(4))
    assert aligned.metadata["mask_query_source"]
    assert aligned in owner._generated_mask_layers()
