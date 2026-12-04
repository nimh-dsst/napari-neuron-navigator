"""Names are validated and reserved before expensive clustering starts."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from napari_neuron_navigator.cluster_assignments import ClusterAssignmentStore
from tests.test_cluster_filter_widget import (
    filter_owner as filter_owner,  # noqa: PLC0414
)


@pytest.mark.parametrize("name", ["", " ", "\t\n"])
def test_all_clustering_entry_points_reject_blank_names(
    filter_owner, monkeypatch, name
):
    owner = filter_owner
    analysis = owner._analysis_tab
    analysis._clustering_name_input.setText(name)
    resolve = MagicMock(side_effect=AssertionError("Scope was resolved before naming"))
    monkeypatch.setattr(analysis, "_resolve_cluster_query_file_scope", resolve)
    analysis._run_clustering_pipeline()
    resolve.assert_not_called()
    assert "clustering name" in analysis._progress_label.text()
    assert not analysis._run_corr_btn.isEnabled()
    regional = owner._regional_clustering
    regional._source_path, regional._atlas = "/missing/source.parquet", object()
    regional.clustering_name.setText(name)
    settings = MagicMock(
        side_effect=AssertionError("Features were requested before naming")
    )
    monkeypatch.setattr(regional, "_settings", settings)
    regional.run()
    settings.assert_not_called()
    assert "clustering name" in regional.status.text()
    assert not regional.run_button.isEnabled()
    assert len(owner._cluster_assignment_store) == 0


def test_reservation_prevents_silent_rename_and_releases_on_cancel():
    store = ClusterAssignmentStore()
    token = store.reserve_run_name("  Cortical soma  ")
    other = store.add(name="Other", assignments={}, input_file_ids=[])
    with pytest.raises(ValueError, match="already exists"):
        store.rename(other.assignment_id, "Cortical soma")
    with pytest.raises(ValueError, match="already exists"):
        store.reserve_run_name("CORTICAL SOMA")
    result = SimpleNamespace(neuron_ids=["a/shared"], labels=np.array([0]))
    assignment = store.add_result(
        result,
        name="Cortical soma",
        name_reservation=token,
        method_name="Soma Location",
    )
    assert assignment.name == "Cortical soma"
    assert not store._reserved_names
    token = store.reserve_run_name("Cancelled")
    store.release_run_name(token)
    assert store.validate_run_name("Cancelled") == "Cancelled"


def test_analysis_request_captures_the_submitted_name(monkeypatch):
    from tests.test_analysis_region_options import (
        _DummyViewer,
        _import_analysis_tab_module,
    )

    module = _import_analysis_tab_module()
    analysis = module.AnalysisTabWidget(_DummyViewer())
    analysis._clustering_name_input.setText("Before preflight")
    analysis._db, analysis._atlas = object(), object()
    analysis._cluster_assignment_store = ClusterAssignmentStore()
    monkeypatch.setattr(
        analysis,
        "_resolve_cluster_query_file_scope",
        lambda: (True, ["a/shared", "b/shared"], "Current Table", 2),
    )
    analysis._cluster_region_scope_combo.setCurrentText("Current Table")
    requests = []
    monkeypatch.setattr(analysis, "_start_clustering_preflight", requests.append)
    analysis._run_clustering_pipeline()
    assert requests[0].run_name == "Before preflight"
    analysis._clustering_name_input.setText("After preflight")
    assert analysis._pending_cluster_context["run_name"] == "Before preflight"
    analysis._release_pending_run_name()
