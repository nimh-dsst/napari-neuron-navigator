"""Scene/heatmap status refreshes must not create per-cell annotation history."""

import pandas as pd
from qtpy.QtCore import Qt

from tests.test_provenance_widget import owner as owner  # noqa: PLC0414


def test_2033_neuron_scene_and_heatmap_updates_do_not_write_annotation_operations(
    owner, recipe_project, qt_app, tmp_path
):
    from napari_neuron_navigator.widgets.neuron_table import COL_ADDED, COL_TAGS

    identifiers = [f"subject-{index}/shared" for index in range(2033)]
    source = tmp_path / "somas.parquet"
    pd.DataFrame(
        {
            "file_id": identifiers,
            "neuron_id": ["shared"] * len(identifiers),
            "type": [1] * len(identifiers),
            "x": list(range(len(identifiers))),
            "y": [0.0] * len(identifiers),
            "z": [0.0] * len(identifiers),
        }
    ).to_parquet(source, index=False)
    store = recipe_project(owner, source)
    table = owner._neuron_table
    table.populate(identifiers)
    qt_app.processEvents()
    original_head = store.head
    original_manifest = store.manifest_path.read_bytes()
    notifications = []
    table.state_changed.connect(lambda: notifications.append(True))
    table._table.setSortingEnabled(True)
    table.set_added_file_ids(set(identifiers))
    table.set_heatmap_layers_by_file_id(
        {fid: ("alpha Heatmap",) for fid in identifiers}
    )
    assert len(notifications) == 2
    assert all(entry.added_to_scene for entry in table._entries.values())
    assert all(
        entry.heatmap_layer_names == ("alpha Heatmap",)
        for entry in table._entries.values()
    )
    assert table._table.isSortingEnabled() and not table._table.signalsBlocked()
    # Even an individual Qt event must be rejected before opening a transaction.
    row = table._file_id_to_row(identifiers[0])
    table._table.item(row, COL_ADDED).setData(Qt.UserRole, -1)
    table._table.item(row, COL_TAGS).setData(Qt.UserRole, "sort key only")
    qt_app.processEvents()
    assert store.head == original_head
    assert store.manifest_path.read_bytes() == original_manifest


def test_inline_metadata_edits_still_commit_once_and_keep_tags_and_notes(
    owner, recipe_project, qt_app
):
    from napari_neuron_navigator.widgets.neuron_table import COL_NOTES, COL_TAGS

    store = recipe_project(owner)
    table = owner._neuron_table
    identifiers = ["subject-a/shared", "subject-b/shared"]
    table.populate(identifiers)
    before = len(store.data["operations"])
    row = table._file_id_to_row(identifiers[0])
    item = table._table.item(row, COL_TAGS)
    item.setText("TH,  Motor  ")
    qt_app.processEvents()
    assert table._entries[identifiers[0]].tags == ("TH", "Motor")
    assert item.text() == "TH, Motor"
    assert len(store.data["operations"]) == before + 1
    assert store.data["operations"][store.head]["annotation_delta"]
    item.setData(Qt.UserRole, "another sort key")
    assert len(store.data["operations"]) == before + 1
    row = table._file_id_to_row(identifiers[1])
    table._table.item(row, COL_NOTES).setText("Keep this neuron")
    qt_app.processEvents()
    assert len(store.data["operations"]) == before + 2
    saved = {entry["file_id"]: entry for entry in store.state()["entries"]}
    assert saved[identifiers[0]]["tags"] == ["TH", "Motor"]
    assert saved[identifiers[1]]["notes"] == "Keep this neuron"
