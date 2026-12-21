"""Shared Qt fixtures that keep widget interaction tests independent of OpenGL."""

import pytest


@pytest.fixture(autouse=True)
def isolated_startup_settings(monkeypatch, request):
    """Never open a developer's default data or offer to clean up their projects."""

    def preferences():
        from qtpy.QtCore import QSettings

        path = request.getfixturevalue("tmp_path") / "startup.ini"
        return QSettings(str(path), QSettings.IniFormat)

    monkeypatch.setattr(
        "napari_neuron_navigator.startup_settings._preferences", preferences
    )


@pytest.fixture(scope="module")
def qt_app():
    from qtpy.QtWidgets import QApplication

    # Chromium requires argv[0] when WebEngine initializes its command line.
    app = QApplication.instance() or QApplication(["napari-neuron-navigator-tests"])
    yield app


@pytest.fixture
def viewer_model(qt_app):
    """Use real napari layers and events without constructing a VisPy canvas."""
    from napari.components import ViewerModel

    viewer = ViewerModel()
    yield viewer
    viewer.layers.clear()
    qt_app.processEvents()


@pytest.fixture
def recipe_project(tmp_path):
    """Explicitly start a durable project for existing integration workflows."""
    from napari_neuron_navigator.neuron_provenance import file_identity

    count = 0

    def start(owner, source=None):
        nonlocal count
        count += 1
        owner._create_recipe_project(tmp_path / f"recipe-project-{count}")
        if source is None:
            import pandas as pd

            source = tmp_path / f"recipe-source-{count}.parquet"
            pd.DataFrame(
                {
                    "file_id": [
                        "subject-a/shared",
                        "subject-b/shared",
                        "subject-c/shared",
                        "unassigned",
                    ],
                    "neuron_id": ["shared"] * 4,
                    "subject": ["a", "b", "c", "d"],
                    "type": [1] * 4,
                    "x": [0.0] * 4,
                    "y": [0.0] * 4,
                    "z": [0.0] * 4,
                    "region_acronym": ["MOs"] * 4,
                    "region_id": [11] * 4,
                    "region_name": ["Secondary motor area"] * 4,
                    "node_id": [1] * 4,
                    "parent_id": [-1] * 4,
                }
            ).to_parquet(source)
        owner._workflow.activate_source(
            file_identity(source), owner._neuron_table.export_state()
        )
        return owner._workflow.store

    return start
