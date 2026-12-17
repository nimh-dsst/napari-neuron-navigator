"""Real Qt profile queries publish sets before annotation operations."""

from __future__ import annotations

import time

import pandas as pd
import pytest

from napari_neuron_navigator.analysis.region_profile import (
    Compartment,
    build_region_profile,
)
from napari_neuron_navigator.analysis.region_query import (
    RegionalMeasurement,
    RegionalThreshold,
    RegionSelection,
    ThresholdComparison,
    serialize_query,
)
from napari_neuron_navigator.neuron_query import (
    NeuronQuery,
    QueryCondition,
    QueryGroup,
    RegionalProfileCondition,
    RegionNodeCondition,
)
from tests.region_profile_stage0_fixtures import morphology_fixture_frame
from tests.test_provenance_widget import owner as owner  # noqa: PLC0414
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414


def wait_query(app, panel):
    deadline = time.monotonic() + 20
    while panel.thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert panel.thread is None, panel.status.text()


@pytest.fixture
def query_owner(owner, qt_app, profile_atlas, tmp_path):
    from napari_neuron_navigator.widgets.neuron_table import NeuronMetadataUpdate

    frame = morphology_fixture_frame()
    lower_tip = (frame.file_id == "mirror-lower.swc") & (frame.node_id == 900)
    frame.loc[lower_tip, ["x", "region_id", "region_acronym"]] = [25, 22, "MID"]
    outside = frame[frame.file_id == "mirror-lower.swc"].copy()
    outside["file_id"], outside["subject"] = "outside-cohort.swc", "outside"
    outside["x"], outside["region_id"], outside["region_acronym"] = 25, 22, "MID"
    source = tmp_path / "source.parquet"
    pd.concat([frame, outside], ignore_index=True).to_parquet(source, index=False)
    build_region_profile(source, profile_atlas)
    owner._create_recipe_project(tmp_path / "project")
    owner._load_parquet_path(source)
    owner._atlas = profile_atlas
    panel = owner._query_panel
    panel.editor.set_query(
        NeuronQuery(QueryGroup("all", (RegionNodeCondition((11,), (1,)),)))
    )
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    panel.run_query()
    wait_query(qt_app, panel)
    assert panel.status.text().startswith("Saved"), panel.status.text()
    table = owner._neuron_table
    assert set(table.file_ids()) == {"mirror-lower.swc", "mirror-upper.swc"}
    table.apply_metadata_updates(
        {fid: NeuronMetadataUpdate(tags=("keep",)) for fid in table.file_ids()}
    )
    with owner._workflow.change("annotations.edit", {}):
        table._entries["mirror-upper.swc"].notes = "Preserve this note"
    condition = RegionalProfileCondition(
        serialize_query(
            RegionalThreshold(
                Compartment.NEURITE,
                RegionalMeasurement.TERMINUS_COUNT,
                ThresholdComparison.GREATER_THAN,
                0,
                RegionSelection.from_ids([22]),
            )
        )
    )
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (condition,))))
    panel.scope.setCurrentIndex(panel.scope.findData("set"))
    return owner


def test_profile_query_saves_child_then_tags_members_without_losing_parent_annotations(
    query_owner, qt_app
):
    from napari_neuron_navigator.widgets.neuron_table import NeuronMetadataUpdate

    owner = query_owner
    flow, table, panel = owner._workflow, owner._neuron_table, owner._query_panel
    parent = flow.active_set()
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    panel.run_query()
    wait_query(qt_app, panel)
    child = flow.active_set()
    assert child.set_id != parent.set_id
    assert child.members == ("mirror-lower.swc",)
    assert set(flow.saved_sets().get(parent.set_id).members) == {
        "mirror-lower.swc",
        "mirror-upper.swc",
    }
    table.apply_metadata_updates(
        {"mirror-lower.swc": NeuronMetadataUpdate(tags=("MID termini",))}
    )
    owner._recall_recipe_set(parent)
    assert table._entries["mirror-lower.swc"].tags == ("keep", "MID termini")
    assert table._entries["mirror-upper.swc"].notes == "Preserve this note"


def test_zero_matches_still_create_a_saved_empty_set(query_owner, qt_app):
    owner, panel = query_owner, query_owner._query_panel
    parent = owner._workflow.active_set()
    query = panel.editor.query()
    panel.editor.set_query(
        NeuronQuery(
            QueryGroup(
                "all",
                (
                    *query.root.children,
                    QueryCondition("tags", "all", ("absent",)),
                ),
            )
        )
    )
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    panel.run_query()
    wait_query(qt_app, panel)
    child = owner._workflow.active_set()
    assert child.members == ()
    assert child.set_id != parent.set_id
    assert owner._workflow.saved_sets().get(parent.set_id).members == parent.members


def test_switching_data_during_query_keeps_captured_scope_and_new_selection(
    query_owner, qt_app
):
    owner, panel = query_owner, query_owner._query_panel
    flow = owner._workflow
    parent = flow.active_set()
    other = flow.edit_set_members(
        parent,
        (),
        operation="retain",
        name=f"Fixture set {len(flow.saved_sets().sets()) + 1}",
    )
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    panel.run_query()
    flow.select_saved_set(other)
    wait_query(qt_app, panel)
    assert flow.active_set().set_id == other.set_id
    assert owner._neuron_table.file_ids() == []
    results = [
        item
        for item in flow.saved_sets().sets()
        if item.set_id not in {parent.set_id, other.set_id}
    ]
    assert len(results) == 1
    assert results[0].members == ("mirror-lower.swc",)


def test_unfinished_conditions_block_run_and_empty_metadata_selection_is_valid(
    query_owner, qt_app
):
    owner, panel = query_owner, query_owner._query_panel
    panel.name_edit.setText("Empty metadata result")
    panel.editor.set_query(NeuronQuery(QueryGroup("all", (RegionNodeCondition(),))))
    panel._validate_draft()
    assert not panel.run_button.isEnabled()
    panel.editor.set_query(
        NeuronQuery(QueryGroup("all", (QueryCondition("tags", "any", ()),)))
    )
    panel._validate_draft()
    assert panel.run_button.isEnabled()
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    panel.run_button.click()
    wait_query(qt_app, panel)
    assert owner._workflow.active_set().members == ()


def test_cancel_discards_queued_completion_without_new_set_or_tags(query_owner, qt_app):
    owner, panel = query_owner, query_owner._query_panel
    before = owner._workflow.saved_sets().to_state()
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    panel.run_query()
    panel.cancel()
    wait_query(qt_app, panel)
    assert owner._workflow.saved_sets().to_state() == before
    assert "cancel" in panel.status.text().lower()


def test_profile_prerequisites_and_query_draft_are_independent_of_data_preview(
    query_owner,
):
    owner, panel = query_owner, query_owner._query_panel
    before = panel.editor.query()
    owner._neuron_table.set_query(NeuronQuery(text="mirror-upper"))
    assert panel.editor.query() == before
    owner._regional_profile_sidecar_path().unlink()
    panel._validate_draft()
    assert not panel.run_button.isEnabled()
    assert "profile" in panel.prerequisites.text().lower()


def test_regenerate_menu_restores_historical_annotations_after_restart(
    query_owner, qt_app, monkeypatch
):
    from napari_neuron_navigator.widgets.neuron_table import NeuronMetadataUpdate
    from tests.test_provenance_widget import wait_task

    owner, panel = query_owner, query_owner._query_panel
    panel.name_edit.setText(
        f"Query fixture {len(panel.owner._workflow.saved_sets().sets()) + 1}"
    )
    panel.run_query()
    wait_query(qt_app, panel)
    child = owner._workflow.active_set()
    owner._neuron_table.apply_metadata_updates(
        {"mirror-lower.swc": NeuronMetadataUpdate(tags=("later",))}
    )
    folder = owner._workflow.store.folder
    owner._checkpoint_recipe_project()
    owner._workflow.store.close()
    owner._workflow.store = None
    owner._open_recipe_project(folder)
    wait_task(qt_app, owner)
    assert "later" in owner._neuron_table._entries["mirror-lower.swc"].tags
    monkeypatch.setattr(owner, "_confirm_historical_regeneration", lambda _: True)
    sets = owner._neuron_table._sets_panel
    sets.refresh()
    for row in range(sets.summary_table.rowCount()):
        if sets.summary_table.item(row, 0).text() == child.name:
            sets.summary_table.selectRow(row)
            break
    sets.rebuild_set()
    wait_task(qt_app, owner)
    assert owner._workflow.active_set().set_id == child.set_id
    assert owner._neuron_table._entries["mirror-lower.swc"].tags == ("keep",)
