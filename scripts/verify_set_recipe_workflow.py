"""Exercise the scientific set workflow in napari with an external Parquet.

Run with pixi run python scripts/verify_set_recipe_workflow.py --source PATH
--output /private/tmp/recipe-verification. This writes only to the output folder.
The region defaults to MOs (including descendants). It does not download atlases.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import napari
from brainglobe_atlasapi import BrainGlobeAtlas
from napari.qt import get_stylesheet
from qtpy.QtWidgets import QApplication

from napari_neuron_navigator.cluster_assignments import ClusterAssignmentStore
from napari_neuron_navigator.neuron_query import (
    NeuronQuery,
    QueryCondition,
    QueryContext,
    QueryEvaluator,
    QueryGroup,
    RegionNodeCondition,
)
from napari_neuron_navigator.neuron_state import NeuronEntry, NeuronMetadataUpdate
from napari_neuron_navigator.widgets.neuron_viewer import NeuronViewerWidget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--region", default="MOs")
    parser.add_argument("--atlas", default="allen_mouse_25um")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve()
    original_stat = source.stat()
    report = {
        "source": str(source),
        "region": args.region,
        "atlas": args.atlas,
        "verification": "scripted desktop acceptance; not human manual verification",
    }
    atlas = BrainGlobeAtlas(args.atlas, check_latest=False)
    NeuronViewerWidget._start_cached_template_autoload = lambda *_: None
    viewer = napari.Viewer()
    app = QApplication.instance()

    def wait(predicate, timeout=600):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise TimeoutError("Workflow step timed out")
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()

    def widget():
        result = NeuronViewerWidget(viewer)
        viewer.window.add_dock_widget(result, name="Recipe verification")
        result._atlas = atlas
        result._analysis_tab.set_atlas(atlas)
        result._analysis_tab._confirm_large_clustering_run = lambda _count: True
        result.resize(950, 1000)
        result.show()
        app.processEvents()
        return result

    owner = widget()
    project = args.output / "project"
    if project.exists() and any(project.iterdir()):
        raise ValueError("Use a new output directory; the project already exists.")
    assert not owner._source_load_btn.isEnabled()
    owner._create_recipe_project(project)
    print("Verifying the original source", flush=True)
    started = time.perf_counter()
    owner._load_recipe_source(source)
    wait(lambda: owner._project_task is None)
    assert owner._db is not None, owner._recipe_status.text()
    report["source_open_seconds"] = time.perf_counter() - started
    selector = owner._whole_parquet_region_selector
    selector.set_atlas(atlas)
    identifier = next(
        int(key)
        for key, structure in atlas.structures.items()
        if structure["acronym"] == args.region
    )
    selector.select_region_by_id(identifier)
    selector.set_include_children_enabled(True)
    owner._query_panel.editor.set_query(
        NeuronQuery(
            QueryGroup(
                "all",
                (
                    RegionNodeCondition(
                        tuple(selector.get_selected_ids(True)),
                        (1,),
                        selected_region_ids=(identifier,),
                        region_acronyms=tuple(selector.get_query_acronyms()),
                    ),
                ),
            )
        )
    )
    owner._query_panel.name_edit.setText("MOs soma cohort")
    owner._query_panel.run_button.click()
    wait(lambda: owner._query_panel.thread is None)
    table = owner._neuron_table
    report["region_neurons"] = len(table.file_ids())
    print(f"Region cohort: {len(table.file_ids())} neurons", flush=True)
    assert len(table.file_ids()) >= 20, owner._regions_status_label.text()
    analysis = owner._analysis_tab
    analysis._cluster_region_scope_combo.setCurrentText("All Set Members")
    analysis._clustering_method_combo.setCurrentText("Soma Location")
    analysis._algorithm_combo.setCurrentText("Hierarchical")
    analysis._method_combo.setCurrentText("ward")
    analysis._n_clusters_spin.setValue(10)
    analysis._clustering_name_input.setText("Recipe soma Ward ten")
    analysis._run_corr_btn.click()
    wait(lambda: analysis._worker_thread is None and not owner._workflow._pending)
    first = owner._cluster_assignment_store.active
    assert first is not None, analysis._progress_label.text()
    assert len(set(first.assignments.values())) == 10
    report["soma_run"] = {
        "algorithm": "hierarchical/ward",
        "input_neurons": len(first.input_file_ids),
        "assigned_neurons": len(first.assignments),
        "clusters": 10,
    }
    table.set_query(
        NeuronQuery(
            QueryGroup(
                "all", (QueryCondition("cluster", "in", ("7",), first.assignment_id),)
            )
        )
    )
    cluster_seven = table.displayed_file_ids()
    assert len(cluster_seven) >= 3
    selected = cluster_seven[:-1]
    table.select_file_ids(selected)
    report["soma_cluster_seven_neurons"] = len(cluster_seven)
    report["manual_subset_neurons"] = len(selected)
    analysis._cluster_region_scope_combo.setCurrentText("Selected Rows")
    analysis._clustering_method_combo.setCurrentText("Voxel Correlation")
    analysis._method_combo.setCurrentText("average")
    analysis._n_clusters_spin.setValue(2)
    analysis._clustering_name_input.setText("Recipe voxel refinement")
    print(f"Voxel correlation on {len(selected)} selected neurons", flush=True)
    owner._workflow.name_selection = lambda: "Recipe refinement input"
    analysis._run_corr_btn.click()
    wait(lambda: analysis._worker_thread is None and not owner._workflow._pending)
    second = owner._cluster_assignment_store.active
    assert second is not None and second.assignment_id != first.assignment_id, (
        analysis._progress_label.text()
    )
    assert set(second.input_file_ids) == set(selected)
    binding = second.run_metadata["recipe"]["input_set"]
    selection = owner._workflow.saved_sets().get(binding["set_id"])
    assert selection.recipe["revision"] == binding["revision"]
    assert set(selection.members) == set(selected)
    assert owner._workflow.active_set().set_id != selection.set_id
    label = min(second.assignments.values())
    report["voxel_run"] = {
        "algorithm": "corrected Pearson/hierarchical/average",
        "input_neurons": len(selected),
        "assigned_neurons": len(second.assignments),
        "chosen_cluster": label,
    }
    table.cluster_tag_column_combo.setCurrentIndex(
        table.cluster_tag_column_combo.findData(second.assignment_id)
    )
    table.cluster_tag_selector.set_selection((f"Cluster {label}",), emit=True)
    table.tag_cluster_members_button.click()
    tag = f"{second.name}: Cluster {label}"
    table.set_query(
        NeuronQuery(
            QueryGroup(
                "all",
                (
                    QueryCondition(
                        "cluster", "in", (str(label),), second.assignment_id
                    ),
                    QueryCondition("tags", "all", (tag,)),
                ),
            )
        )
    )
    expected = tuple(sorted(table.displayed_file_ids()))
    assert expected
    panel = table._sets_panel
    panel.name_edit.setText("MOs saved refinement")
    panel.create_button.click()
    item = owner._workflow.active_set()
    assert item.members == expected
    report["set_members"] = len(expected)
    report["set_file_ids"] = list(expected)
    report["recipe"] = item.recipe
    table.clear_query()
    table.apply_metadata_updates(
        {expected[0]: NeuronMetadataUpdate(tags=("working edit after set save",))}
    )
    working_step = owner._workflow.store.head
    owner._save_current_project()

    # Time the query engine over the full canonical catalog, independent of the
    # selected scientific cohort. Synthetic categories are only benchmark input.
    catalog = owner._db.get_neuron_catalog()
    entries = {
        str(fid): NeuronEntry(str(fid), tags=("benchmark",)) for fid in catalog.file_id
    }
    assignments = ClusterAssignmentStore()
    run = assignments.add(
        name="Benchmark categories",
        assignments={fid: index % 10 for index, fid in enumerate(entries)},
        input_file_ids=entries,
    )
    query = NeuronQuery(
        QueryGroup(
            "all",
            (
                QueryCondition("tags", "all", ("benchmark",)),
                QueryCondition("cluster", "in", ("1", "3"), run.assignment_id),
            ),
        ),
        text=".+",
        search_regex=True,
    )
    context = QueryContext(entries, assignments=assignments)
    timings = []
    for _ in range(30):
        tick = time.perf_counter()
        QueryEvaluator(context).evaluate(query)
        timings.append(1000 * (time.perf_counter() - tick))
    report["full_catalog_query_benchmark"] = {
        "neurons": len(entries),
        "iterations": len(timings),
        "median_ms": statistics.median(timings),
        "p95_ms": sorted(timings)[int(0.95 * len(timings)) - 1],
        "scope": "query engine; excludes QTableWidget rendering",
    }
    owner.close()
    owner._workflow.store.close()
    viewer.window.remove_dock_widget(owner)
    owner.deleteLater()
    app.processEvents()
    owner = widget()
    print("Reopening the project in a fresh widget/session context", flush=True)
    owner._open_recipe_project(project)
    wait(lambda: owner._project_task is None)
    assert owner._workflow.store is not None, owner._recipe_status.text()
    restored = owner._neuron_table.neuron_sets.get(item.set_id)
    owner._recall_recipe_set(restored)
    assert (
        "working edit after set save" in owner._neuron_table._entries[expected[0]].tags
    )
    started = time.perf_counter()
    owner._confirm_historical_regeneration = lambda _binding: True
    restored_panel = owner._neuron_table._sets_panel
    restored_panel.refresh()
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QPushButton

    for row in range(restored_panel.summary_table.rowCount()):
        if (
            restored_panel.summary_table.item(row, 0).data(Qt.UserRole)
            == restored.set_id
        ):
            restored_panel.summary_table.selectRow(row)
            break
    next(
        button
        for button in restored_panel.findChildren(QPushButton)
        if button.text().startswith("Regenerate Set")
    ).click()
    wait(lambda: owner._project_task is None)
    assert tuple(sorted(owner._neuron_table.displayed_file_ids())) == expected, (
        owner._recipe_status.text()
    )
    report["rebuild_seconds"] = time.perf_counter() - started
    assert (
        "working edit after set save"
        not in owner._neuron_table._entries[expected[0]].tags
    )
    owner._regenerate_history_point(
        owner._workflow.store.data["operations"][working_step]
    )
    wait(lambda: owner._project_task is None)
    assert (
        "working edit after set save" in owner._neuron_table._entries[expected[0]].tags
    )
    owner._neuron_table._sets_section.set_expanded(True)
    for theme in ("dark", "light"):
        owner.setStyleSheet(get_stylesheet(theme))
        app.processEvents()
        owner._neuron_table._sets_panel.grab().save(
            str(args.output / f"sets-{theme}.png")
        )
    assert (source.stat().st_size, source.stat().st_mtime_ns) == (
        original_stat.st_size,
        original_stat.st_mtime_ns,
    )
    assert not list(project.rglob("*.parquet"))
    report["source_unchanged"] = True
    report["result"] = "passed"
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    owner.close()
    viewer.close()
    app.processEvents()


if __name__ == "__main__":
    main()
