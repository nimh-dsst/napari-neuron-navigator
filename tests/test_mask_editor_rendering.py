"""Native macOS mask editor dismissal with the real Qt/OpenGL event loop."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("NN_RUN_RENDERING_TESTS") != "1",
    reason="Requires native macOS desktop OpenGL; run pixi run test-rendering",
)
def test_fullscreen_mask_editor_closes_without_native_ghost(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_mask_editor.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output-dir",
            str(tmp_path),
            "--fullscreen-cycles",
            "3",
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["tool_menu_and_save_visible"]
    assert result["chosen_label_color_saved"]
    assert result["template_visible_by_default"]
    assert result["atlas_reference_layers"] == 3
    assert result["reference_region_selection_independent"]
    assert result["mask_colors_visible_with_references"]
    assert result["fullscreen_close_cycles"] == 3
    assert result["native_windows_dismissed"]
    assert result["editor_window_and_canvas_reused"]
    assert result["edited_draft_retained"]
    assert result["hidden_operation_completed"]
    assert result["discard_all_keeps_saved_masks"]
