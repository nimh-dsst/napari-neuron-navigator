"""Editor/controller integration with real Qt and layers, without OpenGL."""

import threading
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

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
        editor.labels.setText("7")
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


@pytest.mark.parametrize("change", ["data", "transform"])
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
