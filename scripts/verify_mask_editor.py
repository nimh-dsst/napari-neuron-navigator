"""Exercise the separate editor in visible napari windows on synthetic data.

Run with ``pixi run python scripts/verify_mask_editor.py --output-dir PATH``
on a desktop with OpenGL. Writes screenshots and a JSON result, never real data.
This is an automated desktop smoke check, not human use-case verification.
On macOS, add ``--fullscreen-cycles 3`` to verify native close/reopen behavior.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


def verify_editor_layout(editor, output_dir):
    """Check pinned navigation/actions while each tool's contents can scroll."""
    from qtpy.QtCore import QPoint, QRect
    from qtpy.QtWidgets import QApplication, QScrollArea

    app = QApplication.instance()
    editor.window().resize(1250, 760)
    app.processEvents()
    assert editor.height() >= editor._dock.height() * 0.9
    assert editor.width() <= 480
    assert editor.source_section.is_expanded()
    assert not editor.advanced_section.is_expanded()
    assert not editor.region_section.is_expanded()
    for index in range(editor.tool_selector.count()):
        editor.tool_selector.setCurrentIndex(index)
        app.processEvents()
        scroll = editor.tabs.currentWidget().findChild(QScrollArea)
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        app.processEvents()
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
        scroll.verticalScrollBar().setValue(0)
        app.processEvents()
        if index in (0, 3):
            editor.grab().save(str(output_dir / f"mask-editor-controls-{index}.png"))
    editor.tool_selector.setCurrentIndex(0)
    return {"tool_menu_and_save_visible": True}


def verify_editor_references(editor, output_dir, wait):
    """Inspect atlas context without changing the editable mask or operands."""
    from qtpy.QtWidgets import QApplication

    editor.preview_copy()
    wait(lambda: editor.thread is None)
    draft = editor._draft_layer()
    data = draft.data.copy()
    refs = editor.references
    editor.region_picker.set_selected_ids([12])
    refs.region_selector.set_selected_ids([11])
    refs.show_template.setChecked(True)
    refs.show_segmentation.setChecked(True)
    refs.show_meshes.setChecked(True)
    refs.template_opacity.setValue(15)
    refs.segmentation_opacity.setValue(15)
    refs.mesh_opacity.setValue(15)
    refs.apply_button.click()
    wait(lambda: editor.thread is None)
    assert len(refs.layers()) == 3, editor.status.text()
    image, labels, mesh = refs.layers()
    atlas = editor.owner._atlas
    assert image.data is atlas.reference
    np.testing.assert_array_equal(labels.data > 0, atlas.annotation == 11)
    np.testing.assert_allclose(mesh.scale, 1 / np.asarray(atlas.resolution))
    assert editor.preview_viewer.layers.selection.active is draft
    np.testing.assert_array_equal(draft.data, data)
    assert editor.create.isEnabled()
    assert editor.region_picker.get_selected_ids(include_children=False) == [12]
    editor.editor_tabs.setCurrentWidget(refs)
    refs.pages.setCurrentIndex(1)
    refs.region_selector._tree.expandAll()
    QApplication.processEvents()
    editor.grab().save(str(output_dir / "mask-editor-references-controls.png"))
    editor.editor_tabs.setCurrentWidget(editor.mask_page)
    return {"atlas_reference_layers": 3, "reference_region_selection_independent": True}


def verify_fullscreen_close(owner, cycles):
    """Exercise AppKit's close button and inspect native visibility, not just Qt."""
    import ctypes

    import napari
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QApplication

    from napari_neuron_navigator.mask_models import layer_affine

    app = QApplication.instance()
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    send_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    send_uint = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    perform_close = ctypes.CFUNCTYPE(
        None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    )(("objc_msgSend", objc))

    def selector(name):
        return objc.sel_registerName(name.encode())

    original = [(layer, layer.data.copy()) for layer in owner.viewer.layers]
    state = {"completed": 0, "done": False}
    failures, retained_windows = [], []

    def later(delay, callback):
        def guarded():
            try:
                callback()
            except Exception as exc:  # noqa: BLE001 - propagate Qt callback failures
                traceback.print_exc()
                failures.append(exc)
                app.exit(1)

        QTimer.singleShot(delay, guarded)

    def start_cycle():
        owner._open_mask_editor()
        editor = owner._mask_editor
        assert editor is not None
        if "editor" not in state:
            state["editor"] = editor
            state["window"] = editor.window()
            state["canvas"] = (
                editor.preview_viewer.window._qt_viewer.canvas._scene_canvas
            )
            editor.preview_copy()
        else:
            assert editor is state["editor"]
            assert_preserved()

        def show_preview():
            if editor.thread is not None:
                later(50, show_preview)
                return
            assert editor._pending, editor.status.text()
            if "draft" not in state:
                draft = editor._draft_layer()
                draft.brush_size = 1
                draft.paint((20, 16, 18), 2)
                draft.translate = (2, 0, 0)
                editor.output_name.setText("Retained edited draft")
                state["draft"] = draft
                state["data"] = draft.data.copy()
                state["transform"] = layer_affine(draft)
                state["layers"] = list(editor.preview_viewer.layers)
            window = editor.window()
            window.showFullScreen()
            later(1800, lambda: close_fullscreen(editor, window))

        later(50, show_preview)

    def close_fullscreen(editor, window):
        assert window.isFullScreen()
        native = send(int(window.winId()), selector("window"))
        assert native
        # Retain native handles while checking repeated hide/reopen cycles.
        send(native, selector("retain"))
        retained_windows.append(native)
        assert send_uint(native, selector("styleMask")) & (1 << 14)
        perform_close(native, selector("performClose:"), None)
        assert editor._native_close_pending
        assert not editor._closed
        assert editor._draft_layer() is not None
        later(1800, lambda: check_closed(native))

    def check_closed(native):
        assert not send_bool(native, selector("isVisible")), (
            "Native ghost window remains"
        )
        assert not (send_uint(native, selector("styleMask")) & (1 << 14))
        assert_preserved()
        assert not state["window"].isVisible()
        assert list(owner.viewer.layers) == [layer for layer, _ in original]
        for layer, data in original:
            np.testing.assert_array_equal(layer.data, data)
        assert owner.window().isVisible()
        state["completed"] += 1
        if state["completed"] < cycles:
            later(200, start_cycle)
        else:
            owner._open_mask_editor()
            assert_preserved()
            editor = state["editor"]
            assert editor.window().isVisible()
            editor.preview_morphology("dilate")
            editor.window().close()
            later(50, finish_hidden_operation)

    def finish_hidden_operation():
        editor = state["editor"]
        if editor.thread is not None:
            later(50, finish_hidden_operation)
            return
        assert not editor.window().isVisible()
        assert editor._pending, editor.status.text()
        assert editor._pending[0].metadata["mask_operation"] == "Dilate"
        owner._open_mask_editor()
        editor.discard_all_button.click()
        assert not editor._draft_layers()
        assert all(
            layer.metadata.get("mask_editor_reference")
            for layer in editor.preview_viewer.layers
        )
        assert len(editor.references.layers()) == 3
        assert editor._pending is None
        assert list(owner.viewer.layers) == [layer for layer, _ in original]
        assert editor.window() is state["window"]
        assert (
            editor.preview_viewer.window._qt_viewer.canvas._scene_canvas
            is state["canvas"]
        )
        editor.preview_copy()
        later(50, finish_discard_check)

    def assert_preserved():
        editor = owner._mask_editor
        assert editor is state["editor"]
        assert not editor._closed
        assert editor.window() is state["window"]
        assert (
            editor.preview_viewer.window._qt_viewer.canvas._scene_canvas
            is state["canvas"]
        )
        assert list(editor.preview_viewer.layers) == state["layers"]
        assert editor._draft_layer() is state["draft"]
        assert editor.output_name.text() == "Retained edited draft"
        assert editor.create.isEnabled()
        np.testing.assert_array_equal(state["draft"].data, state["data"])
        np.testing.assert_array_equal(layer_affine(state["draft"]), state["transform"])

    def finish_discard_check():
        editor = state["editor"]
        if editor.thread is not None:
            later(50, finish_discard_check)
            return
        assert editor._pending, editor.status.text()
        assert editor._draft_layer() is not None
        assert list(owner.viewer.layers) == [layer for layer, _ in original]
        for layer, data in original:
            np.testing.assert_array_equal(layer.data, data)
        state["done"] = True
        app.exit(0)

    def timeout():
        if not state["done"]:
            raise RuntimeError("Native fullscreen close/reopen check timed out")

    later(0, start_cycle)
    later(45000, timeout)
    try:
        napari.run()
        if failures:
            raise failures[0]
        assert state["completed"] == cycles
    finally:
        for native in retained_windows:
            send(native, selector("release"))
    return {
        "fullscreen_close_cycles": cycles,
        "native_windows_dismissed": True,
        "editor_window_and_canvas_reused": True,
        "edited_draft_retained": True,
        "hidden_operation_completed": True,
        "discard_all_keeps_saved_masks": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fullscreen-cycles", type=int, default=0)
    args = parser.parse_args()
    if args.fullscreen_cycles < 0 or (
        args.fullscreen_cycles and sys.platform != "darwin"
    ):
        parser.error("--fullscreen-cycles requires macOS and a nonnegative count")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Keep desktop verification independent of saved window/fullscreen state
    # and avoid changing the user's napari preferences.
    os.environ["NAPARI_CONFIG"] = str(
        args.output_dir.resolve() / "napari-settings.yaml"
    )
    import napari
    from qtpy.QtGui import QColor
    from qtpy.QtWidgets import QApplication

    from napari_neuron_navigator.widgets.neuron_viewer import NeuronViewerWidget

    app = QApplication.instance() or QApplication([])
    NeuronViewerWidget._start_cached_template_autoload = lambda *_: None
    source = args.output_dir / "source.parquet"
    pd.DataFrame(
        {
            "file_id": ["a/shared", "b/shared"],
            "subject": ["a", "b"],
            "neuron_id": ["shared", "shared"],
            "node_id": [1, 1],
            "parent_id": [-1, -1],
            "type": [1, 1],
            "x": [200.0, 200.0],
            "y": [320.0, 320.0],
            "z": [240.0, 780.0],
            "region_id": [11, 12],
            "region_acronym": ["L", "R"],
            "region_name": ["Left", "Right"],
        }
    ).to_parquet(source)
    main_viewer = napari.Viewer(title="Mask editor validation — main")
    owner = NeuronViewerWidget(main_viewer)
    main_viewer.window.add_dock_widget(owner)

    def wait(predicate, timeout=45):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            sleep(0.01)
        raise RuntimeError("Desktop mask operation timed out")

    try:
        owner._create_recipe_project(args.output_dir / "project")
        owner._load_parquet_path(source)
        shape = (40, 32, 36)
        annotation = np.full(shape, 11, dtype=np.uint16)
        annotation[:, :, :18] = 12
        hemispheres = np.ones(shape, dtype=np.uint8)
        hemispheres[:, :, :18] = 2
        owner._atlas = SimpleNamespace(
            atlas_name="synthetic_mask_atlas",
            version="1",
            annotation=annotation,
            resolution=(10, 20, 30),
            hemispheres=hemispheres,
            left_hemisphere_value=1,
            right_hemisphere_value=2,
            space=SimpleNamespace(
                origin=("a", "s", "r"), axes_description=("ap", "si", "rl")
            ),
            structures={
                10: {
                    "id": 10,
                    "name": "Brain",
                    "acronym": "B",
                    "structure_id_path": [10],
                },
                11: {
                    "id": 11,
                    "name": "Left region",
                    "acronym": "L",
                    "structure_id_path": [10, 11],
                },
                12: {
                    "id": 12,
                    "name": "Right region",
                    "acronym": "R",
                    "structure_id_path": [10, 12],
                },
            },
        )
        z, y, x = np.indices(shape)
        owner._atlas.reference = (
            1000
            * np.exp(
                -(((z - 20) / 15) ** 2 + ((y - 16) / 12) ** 2 + ((x - 18) / 15) ** 2)
            )
        ).astype(np.uint16)
        owner._atlas.structures[11]["rgb_triplet"] = [255, 180, 0]
        owner._atlas.structures[12]["rgb_triplet"] = [80, 140, 255]

        def region_mesh(acronym):
            bounds = (
                (-0.5, 39.5),
                (-0.5, 31.5),
                (17.5, 35.5) if acronym == "L" else (-0.5, 17.5),
            )
            vertices = np.asarray(
                [[a, b, c] for a in bounds[0] for b in bounds[1] for c in bounds[2]],
                dtype=np.float32,
            )
            vertices *= np.asarray(owner._atlas.resolution, dtype=np.float32)
            faces = np.asarray(
                [
                    [0, 1, 2],
                    [1, 2, 3],
                    [4, 5, 6],
                    [5, 6, 7],
                    [0, 1, 4],
                    [1, 4, 5],
                    [2, 3, 6],
                    [3, 6, 7],
                    [0, 2, 4],
                    [2, 4, 6],
                    [1, 3, 5],
                    [3, 5, 7],
                ],
                dtype=np.int32,
            )
            return SimpleNamespace(
                points=vertices, cells=[SimpleNamespace(type="triangle", data=faces)]
            )

        owner._atlas.mesh_from_structure = region_mesh
        mask = ((z - 20) / 10) ** 2 + ((y - 16) / 8) ** 2 + ((x - 9) / 6) ** 2 < 1
        mask |= ((z - 20) / 10) ** 2 + ((y - 16) / 8) ** 2 + ((x - 26) / 6) ** 2 < 1
        mask[20, 16, 9:27] = (
            True  # A bridge prevents connected-components-only hemisphere splitting.
        )
        source_mask = main_viewer.add_labels(
            mask.astype(np.uint8),
            name="Bridged bilateral mask",
            metadata={"mask_query_source": True, "atlas_name": owner._atlas.atlas_name},
        )
        owner._open_mask_editor()
        editor = owner._mask_editor
        assert editor is not None
        wait(lambda: editor.thread is None and bool(editor.references.layers()))
        assert editor.references.show_template.isChecked()
        assert len(editor.references.layers()) == 1
        layout_result = verify_editor_layout(editor, args.output_dir)
        reference_result = verify_editor_references(editor, args.output_dir, wait)
        editor.find_objects()
        wait(lambda: editor.thread is None)
        assert editor.objects.rowCount() == 1, editor.status.text()
        editor.preview_hemispheres()
        wait(lambda: editor.thread is None)
        assert len(editor._pending) == 2, editor.status.text()
        editor.commit_outputs()
        wait(lambda: editor.thread is None)
        assert len(main_viewer.layers) == 3, editor.status.text()
        parts = [layer.data for layer in main_viewer.layers if layer is not source_mask]
        np.testing.assert_array_equal(parts[0] + parts[1], mask)
        assert not np.any(parts[0] & parts[1])
        preview = editor.preview_viewer
        preview.dims.ndisplay = 2
        preview.dims.set_point(0, 20)
        preview.reset_view()
        for _ in range(30):
            app.processEvents()
            sleep(0.01)
        preview.screenshot(
            path=str(args.output_dir / "mask-editor-slices.png"),
            canvas_only=False,
            flash=False,
        )
        preview.dims.ndisplay = 3
        preview.reset_view()
        preview.scene.camera.angles = (20, 30, 45)
        for _ in range(30):
            app.processEvents()
            sleep(0.01)
        preview.screenshot(
            path=str(args.output_dir / "mask-editor-3d.png"),
            canvas_only=False,
            flash=False,
        )
        pixels = preview.screenshot(canvas_only=True, flash=False).astype(float)
        red, green, blue = (pixels[..., channel] for channel in range(3))
        pink = (red > 80) & (blue > 60) & (red > 1.3 * green) & (blue > green)
        cyan = (green > 40) & (blue > 50) & (green > 1.4 * red) & (blue > 1.4 * red)
        assert np.count_nonzero(pink) > 50, "Reference volumes hide the pink mask"
        assert np.count_nonzero(cyan) > 50, "Reference volumes hide the cyan mask"
        editor.calculate_overlap()
        wait(lambda: editor.thread is None)
        assert editor.overlap.rowCount() == 2, editor.status.text()
        preview.dims.ndisplay = 2
        editor.preview_morphology("dilate")
        wait(lambda: editor.thread is None)
        draft = editor._draft_layer()
        draft.brush_size = 3
        draft.paint((20, 16, 18), 2)
        draft.translate = (2, 0, 0)
        draft.selected_label = 2
        chosen_color = QColor(46, 204, 113)
        with patch(
            "napari_neuron_navigator.widgets.mask_editor.QColorDialog.getColor",
            return_value=chosen_color,
        ):
            editor.set_color_button.click()
        np.testing.assert_allclose(
            draft.colormap.map(2), chosen_color.getRgbF(), atol=2e-5
        )
        assert draft.colormap.map(np.array([2], dtype=draft.data.dtype))[0, 3] > 0
        expected_count = int(np.count_nonzero(draft.data > 0))
        preview.dims.set_point(0, 22)
        preview.reset_view()
        for _ in range(30):
            app.processEvents()
            sleep(0.01)
        preview.screenshot(
            path=str(args.output_dir / "mask-editor-edited-labels.png"),
            canvas_only=False,
            flash=False,
        )
        editor.commit_outputs()
        wait(lambda: editor.thread is None)
        saved = main_viewer.layers[-1]
        assert np.any(saved.data == 2)
        np.testing.assert_allclose(
            saved.colormap.map(2), chosen_color.getRgbF(), atol=2e-5
        )
        assert saved.colormap.map(np.array([2], dtype=saved.data.dtype))[0, 3] > 0
        assert saved.metadata["mask_foreground_voxels"] == expected_count
        assert not saved.metadata["mask_binary"]
        np.testing.assert_array_equal(saved.data_to_world((0, 0, 0)), (2, 0, 0))
        assert not saved.metadata["mask_query_source"]

        # A parent with one directly annotated voxel exposes mismatches between
        # direct-count rows and descendant-inclusive region-tree operations.
        owner._atlas.annotation[20, 16, 18] = 10
        editor.calculate_overlap()
        wait(lambda: editor.thread is None)
        parent_row = next(
            i
            for i in range(editor.overlap.rowCount())
            if editor.overlap.item(i, 0).text() == "10"
        )
        direct_count = int(editor.overlap.item(parent_row, 3).text())
        assert direct_count == 1
        editor.descendants.setChecked(True)
        editor.overlap.selectRow(parent_row)
        editor.preview_overlap()
        wait(lambda: editor.thread is None)
        assert np.count_nonzero(editor._pending[0].data) == direct_count
        result = {
            "objects_before_split": 1,
            "split_masks": 2,
            "partition_is_exact": True,
            "overlapping_allen_regions": 2,
            "painted_label_visible": True,
            "saved_foreground_count": expected_count,
            "preview_translation_preserved": True,
            "direct_overlap_preview_voxels": direct_count,
            "chosen_label_color_saved": True,
            "template_visible_by_default": True,
            "mask_colors_visible_with_references": True,
            **layout_result,
            **reference_result,
            "screenshots": [
                "mask-editor-references-controls.png",
                "mask-editor-controls-0.png",
                "mask-editor-controls-3.png",
                "mask-editor-slices.png",
                "mask-editor-3d.png",
                "mask-editor-edited-labels.png",
            ],
        }
        if args.fullscreen_cycles:
            result.update(verify_fullscreen_close(owner, args.fullscreen_cycles))
        (args.output_dir / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        owner._on_neuron_viewer_destroyed()
        main_viewer.close()
        app.processEvents()


if __name__ == "__main__":
    main()
