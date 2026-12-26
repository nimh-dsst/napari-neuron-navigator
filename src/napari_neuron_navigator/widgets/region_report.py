"""Anatomical cohort report in Analysis → Regional Analysis."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import duckdb
from qtpy.QtCore import QObject, Qt, QThread, QTimer, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..analysis.arbor_report import ArborSnapshot
from ..analysis.neuron_segments import stream_segments
from ..analysis.region_profile import (
    RegionalProfileAtlas,
    default_region_profile_path,
)
from ..analysis.region_report import (
    COMBINED_LATERALITY,
    REPORT_COLUMNS,
    REPORT_LATERALITIES,
    RegionReport,
    RegionReportMeasurements,
    RegionReportSelection,
)
from ..analysis.region_report_export import publish_export, stage_export
from ..analysis.report_details import build_report
from .collapsible_section import CollapsibleSection
from .region_filter_editor import RegionFilterEditorWidget
from .report_table import ReportTable

# A closing dock must not destroy a still-running QThread. Workers own only
# snapshots and finish after cancellation; this keeps their threads alive then.
_LIVE_REPORT_THREADS: set[QThread] = set()
logger = logging.getLogger(__name__)


class RegionalReportWorker(QObject):
    """Validate and summarize a sidecar on a worker-owned DuckDB connection."""

    ready = Signal(int, object)
    partial = Signal(int, object)
    error = Signal(int, str)
    done = Signal()

    def __init__(
        self,
        generation,
        source_path,
        atlas,
        file_ids,
        split,
        exclusions,
        *,
        sidecar_path=None,
    ):
        super().__init__()
        self.generation = generation
        self.source_path = source_path
        self.sidecar_path = sidecar_path or default_region_profile_path(source_path)
        self.atlas = atlas
        self.file_ids = file_ids
        self.split = split
        self.exclusions = exclusions
        self._cancelled = Event()
        self._connection = None

    def cancel(self) -> None:
        self._cancelled.set()
        if self._connection is not None:
            try:
                self._connection.interrupt()
            except duckdb.Error:
                pass

    def run(self) -> None:
        connection = duckdb.connect()
        self._connection = connection
        try:
            if self._cancelled.is_set():
                return
            atlas = (
                self.atlas
                if isinstance(self.atlas, RegionalProfileAtlas)
                else RegionalProfileAtlas.from_atlas(self.atlas)
            )
            result = build_report(
                connection,
                self.source_path,
                self.sidecar_path,
                atlas,
                self.file_ids,
                self.split,
                self.exclusions,
                self._cancelled.is_set,
            )
            if not self._cancelled.is_set():
                if result.details and result.details.unavailable:
                    self.error.emit(self.generation, result.details.unavailable)
                    self.partial.emit(self.generation, result)
                else:
                    self.ready.emit(self.generation, result)
        except Exception as exc:
            if not self._cancelled.is_set():
                logger.exception("Regional cohort report failed")
                self.error.emit(self.generation, str(exc))
        finally:
            self._connection = None
            connection.close()
            self.done.emit()


class _DetailJob(QObject):
    """Interruptible, independent reads for one linked breakdown or an export."""

    ready = Signal(int, object)
    error = Signal(int, str)
    done = Signal()

    def __init__(self, serial, operation):
        super().__init__()
        self.serial = serial
        self.operation = operation
        self.cancelled = Event()
        self.connection = None
        self.staged = None

    def cancel(self):
        self.cancelled.set()
        if self.staged is not None:
            self.staged.unlink(missing_ok=True)
        if self.connection is not None:
            try:
                self.connection.interrupt()
            except duckdb.Error:
                pass

    def run(self):
        try:
            with duckdb.connect() as connection:
                self.connection = connection
                if not self.cancelled.is_set():
                    value = self.operation(connection, self.cancelled.is_set)
                    if isinstance(value, Path):
                        self.staged = value
                        if self.cancelled.is_set():
                            value.unlink(missing_ok=True)
                            return
                    self.ready.emit(self.serial, value)
        except Exception as exc:
            if not self.cancelled.is_set():
                logger.exception("Report operation failed")
                self.error.emit(self.serial, str(exc))
        finally:
            self.connection = None
            self.done.emit()


class _ReportItem(QTreeWidgetItem):
    """Sort counts and measurements numerically, including expanded groups."""

    def __lt__(self, other):
        column = self.treeWidget().sortColumn()
        left = self.data(column, Qt.UserRole)
        right = other.data(column, Qt.UserRole)
        if (
            isinstance(left, (int, float))
            and isinstance(right, (int, float))
            and left != right
        ):
            return left < right
        if self.text(column) != other.text(column):
            return self.text(column) < other.text(column)
        return self.text(0) < other.text(0)


class RegionReportWidget(QWidget):
    """Show direct regions expanded and unique-neuron aggregates collapsed."""

    arbor_snapshot_changed = Signal(object)
    build_profile_requested = Signal()
    tag_neurons_requested = Signal(object)

    def __init__(
        self,
        cohort_provider: Callable[[str], Sequence[object]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._cohort_provider = cohort_provider
        self._source_path = None
        self._sidecar_path = None
        self._atlas = None
        self._worker = None
        self._thread = None
        self._generation = 0
        self._displayed_generation = 0
        self._request_key = None
        self._report: RegionReport | None = None
        self._closing = False
        self._arbor_revision = 0
        self.arbor_snapshot = None
        self._arbor_result = None
        self._job = None
        self._job_serial = 0
        self._job_destination = None
        self._populating = False
        self._collapsed_groups: set[tuple[int, str]] = set()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._start_report)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.section = CollapsibleSection("Region Report", expanded=False)
        layout.addWidget(self.section)
        content = self.section.content_layout()
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Cohort:"))
        self.cohort_combo = QComboBox()
        self.cohort_combo.addItem("Data table", "table")
        self.cohort_combo.addItem("Selected rows", "selected")
        controls.addWidget(self.cohort_combo)
        self.split_laterality = QCheckBox("Split by laterality")
        controls.addWidget(self.split_laterality)
        content.addLayout(controls)
        actions = QHBoxLayout()
        self.refresh_button = QPushButton("Refresh Report")
        self.refresh_button.clicked.connect(self.refresh)
        actions.addWidget(self.refresh_button)
        self.build_button = QPushButton("Build Regional Profile")
        self.build_button.clicked.connect(self.build_profile_requested.emit)
        actions.addWidget(self.build_button)
        content.addLayout(actions)
        self.views = QTabWidget()
        content.addWidget(self.views)
        summary = QWidget()
        self.views.addTab(summary, "Region Summary")
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        grouping = QHBoxLayout()
        grouping.addWidget(QLabel("Anatomical grouping:"))
        expand = QPushButton("Expand All")
        expand.clicked.connect(self._expand_all)
        grouping.addWidget(expand)
        collapse = QPushButton("Collapse All")
        collapse.clicked.connect(self._collapse_all)
        grouping.addWidget(collapse)
        summary_layout.addLayout(grouping)
        note = QLabel(
            "Expand to show direct-region contributions; collapse a branch to "
            "aggregate its descendants. Each neuron is counted once per group. "
            "Percentages and the cohort mean use all cohort neurons. The contributor mean uses neurons present. See Somas for anatomical membership across sides."
        )
        note.setWordWrap(True)
        summary_layout.addWidget(note)
        self.tree = QTreeWidget()
        self.tree.setMinimumHeight(340)
        # Qt's native alternate-row palette can stay white under napari's
        # dark stylesheet. Use the inherited theme background for every row.
        self.tree.setAlternatingRowColors(False)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSortingEnabled(True)
        self.tree.itemExpanded.connect(self._expanded)
        self.tree.itemCollapsed.connect(self._collapsed)
        self.tree.itemSelectionChanged.connect(self._update_tag_selection)
        summary_layout.addWidget(self.tree)
        self.tag_button = QPushButton("Tag Neurons in Data")
        self.tag_button.setToolTip(
            "Append region tags to matching cohort neurons in Data. "
            "Existing Labels and Tags are preserved."
        )
        self.tag_button.setEnabled(False)
        self.tag_button.clicked.connect(self._tag_neurons_in_data)
        summary_layout.addWidget(self.tag_button)
        self.tag_status = QLabel(
            "Select one or more report rows to tag matching neurons in Data."
        )
        self.tag_status.setWordWrap(True)
        summary_layout.addWidget(self.tag_status)
        soma_page = QWidget()
        soma_layout = QVBoxLayout(soma_page)
        soma_layout.addWidget(QLabel("Soma location (µm) and size (raw SWC units)"))
        self.somas = ReportTable()
        soma_layout.addWidget(self.somas)
        soma_layout.addWidget(
            QLabel("Soma membership across sides, before process exclusions")
        )
        self.soma_regions = ReportTable()
        soma_layout.addWidget(self.soma_regions)
        self.views.addTab(soma_page, "Somas")
        regions_page = QWidget()
        regions_layout = QVBoxLayout(regions_page)
        self.regions = ReportTable()
        regions_layout.addWidget(
            QLabel("Direct regional totals and whole-neuron comparisons")
        )
        regions_layout.addWidget(self.regions)
        self.segments_button = QPushButton("Show Connected Segments for Selected Total")
        self.segments_button.setEnabled(False)
        self.segments_button.clicked.connect(self._show_segments)
        regions_layout.addWidget(self.segments_button)
        self.segments = ReportTable()
        regions_layout.addWidget(self.segments)
        self.regions.row_changed.connect(self._region_changed)
        self.views.addTab(regions_page, "Neuron Regions")
        self.whole = ReportTable()
        self.views.addTab(self.whole, "Whole Neurons")
        export_actions = QHBoxLayout()
        self.export_button = QPushButton("Export Report…")
        self.export_button.clicked.connect(self._choose_export)
        self.export_button.setEnabled(False)
        export_actions.addWidget(self.export_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel_job)
        self.cancel_button.setEnabled(False)
        export_actions.addWidget(self.cancel_button)
        content.addLayout(export_actions)
        self.job_status = QLabel()
        self.job_status.setWordWrap(True)
        content.addWidget(self.job_status)
        self.exclusion_section = CollapsibleSection("Exclude Regions", expanded=False)
        self.exclusion_editor = RegionFilterEditorWidget(
            anatomical_exclusions_only=True
        )
        self.exclusion_section.content_layout().addWidget(self.exclusion_editor)
        content.addWidget(self.exclusion_section)
        self.status = QLabel("Load a neuron Parquet and atlas, then choose a cohort.")
        self.status.setWordWrap(True)
        content.addWidget(self.status)
        self._configure_columns(False)
        self.build_button.setEnabled(False)
        self.cohort_combo.currentIndexChanged.connect(self.invalidate)
        self.split_laterality.toggled.connect(self.invalidate)
        self.exclusion_editor.rules_changed.connect(self.invalidate)
        self.section.expanded_changed.connect(self._section_toggled)

    def _configure_columns(self, split: bool) -> None:
        headers = list(REPORT_COLUMNS)
        if split:
            headers.insert(1, "Laterality")
        self.tree.setColumnCount(len(headers))
        self.tree.setHeaderLabels(headers)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Interactive)
        self.tree.setColumnWidth(0, 320)
        self.tree.sortByColumn(3 if split else 2, Qt.DescendingOrder)
        self.tree.headerItem().setToolTip(
            0,
            "Atlas region name and acronym. Sorting applies within anatomical siblings.",
        )

    def set_context(
        self,
        source_path: str | Path | None,
        atlas: object | None,
        *,
        sidecar_path: Path | None = None,
    ) -> None:
        """Invalidate snapshots when the source or loaded atlas changes."""
        path = None if source_path is None else str(source_path)
        if (
            path == self._source_path
            and atlas is self._atlas
            and sidecar_path == self._sidecar_path
        ):
            return
        self._source_path = path
        self._sidecar_path = sidecar_path
        self._atlas = atlas
        self._collapsed_groups.clear()
        self.exclusion_editor.clear()
        self.build_button.setEnabled(path is not None and atlas is not None)
        self.refresh()

    def _section_toggled(self, expanded: bool) -> None:
        if expanded:
            self.refresh()
        else:
            self._timer.stop()

    def refresh(self, *_args) -> None:
        self._request_key = None
        self.invalidate()

    def invalidate(self, *_args) -> None:
        """Debounce cohort changes, ignoring color/visibility-only table edits."""
        if self._closing:
            return
        scope = self.cohort_combo.currentData()
        ids = tuple(sorted({str(value) for value in self._cohort_provider(scope)}))
        key = (
            self._source_path,
            id(self._atlas),
            ids,
            self.split_laterality.isChecked(),
            self.exclusion_editor.excluded_region_ids(),
            scope,
        )
        if key == self._request_key:
            return
        self._request_key = key
        self._generation += 1
        self._report = None
        self._cancel_job()
        self.job_status.clear()
        self.export_button.setEnabled(False)
        for table in (
            self.somas,
            self.soma_regions,
            self.regions,
            self.whole,
            self.segments,
        ):
            table.set_data(None)
        if self._worker is not None:
            self._worker.cancel()
        self.tree.clear()
        self._update_tag_selection()
        if self._source_path is None or self._atlas is None:
            self.status.setText(
                "Load a neuron Parquet and compatible atlas for the report."
            )
            self._displayed_generation = self._generation
        elif not ids:
            self.status.setText(
                "Select neuron rows in Data to report on Selected rows."
                if scope == "selected"
                else "Add neurons to the Data table to generate a report."
            )
            self._displayed_generation = self._generation
        else:
            self.status.setText(f"Updating report for {len(ids):,} cohort neurons...")
            if self.section.is_expanded():
                self._timer.start()

    def _start_report(self) -> None:
        if self._closing or self._worker is not None or self._request_key is None:
            return
        source, _atlas_id, ids, split, exclusions, _scope = self._request_key
        if source is None or self._atlas is None or not ids:
            return
        sidecar = self._sidecar_path or default_region_profile_path(source)
        if not sidecar.is_file() and not Path(source).is_file():
            self._report_error(
                self._generation,
                "No regional profile is available. Click Build Regional Profile first.",
            )
            return
        thread = QThread()
        worker = RegionalReportWorker(
            self._generation,
            source,
            self._atlas,
            ids,
            split,
            exclusions,
            sidecar_path=sidecar,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.ready.connect(self._accept_report)
        worker.partial.connect(self._accept_report)
        worker.error.connect(self._report_error)
        worker.done.connect(worker.deleteLater)
        worker.done.connect(thread.quit)
        thread.finished.connect(lambda: self._thread_finished(thread))
        thread.finished.connect(thread.deleteLater)
        self._worker, self._thread = worker, thread
        _LIVE_REPORT_THREADS.add(thread)
        thread.start()

    def _thread_finished(self, thread) -> None:
        _LIVE_REPORT_THREADS.discard(thread)
        if self._thread is thread:
            self._worker = self._thread = None
        if (
            not self._closing
            and self.section.is_expanded()
            and self._displayed_generation != self._generation
        ):
            self._timer.start(0)

    def _report_error(self, generation: int, message: str) -> None:
        if not self._closing and generation == self._generation:
            self._displayed_generation = generation
            self.status.setText(f"Report unavailable: {message}")

    def _accept_report(self, generation: int, report: RegionReport) -> None:
        if self._closing or generation != self._generation:
            return
        self._displayed_generation = generation
        self._report = report
        details = report.details
        if details is not None:
            self.somas.set_data(details.somas)
            self.soma_regions.set_data(details.soma_regions)
            self.regions.set_data(details.regions, details.unavailable)
            self.whole.set_data(details.whole, details.unavailable)
            self.export_button.setEnabled(True)
            if details.unavailable:
                self.status.setText(
                    f"Cohort: {report.cohort_count:,} neurons. Somas available. Regional measurements unavailable: {details.unavailable}"
                )
                self._update_tag_selection()
                return
        # Reuse the clustering picker, including an explicit unmapped bucket.
        structures = dict(self._atlas.structures)
        structures[0] = {
            "id": 0,
            "name": "Outside / unmapped",
            "acronym": "unmapped",
            "structure_id_path": [0],
        }
        picker_atlas = SimpleNamespace(
            atlas_name=getattr(self._atlas, "atlas_name", ""), structures=structures
        )
        self.exclusion_editor.set_atlas_and_allowed_ids(
            picker_atlas, set(report.available_region_ids)
        )
        self._populate_report(report)
        region_count = sum(bool(node.direct) for node in report.nodes)
        self.status.setText(
            f"Cohort: {report.cohort_count:,} neurons; "
            f"{region_count:,} direct regions with neurites after exclusions. "
            "Cable and termini include all non-soma neurites."
        )

    def _populate_report(self, report: RegionReport) -> None:
        self._populating = True
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        self._configure_columns(report.split_laterality)
        sides = (
            REPORT_LATERALITIES if report.split_laterality else (COMBINED_LATERALITY,)
        )
        try:
            for side in sides:
                nodes = {
                    node.region_id: node
                    for node in report.nodes
                    if any(value.laterality == side for value in node.aggregate)
                }
                items = {}
                for region_id, node in nodes.items():
                    metrics = next(v for v in node.aggregate if v.laterality == side)
                    item = self._make_item(
                        node.label,
                        metrics,
                        report.split_laterality,
                        selection=RegionReportSelection(region_id, side),
                    )
                    item.group_key = (region_id, side)
                    item.setToolTip(
                        0, f"Atlas ID {region_id}. Collapse to aggregate descendants."
                    )
                    items[region_id] = item
                for region_id, node in nodes.items():
                    parent = items.get(node.parent_id)
                    if parent is None:
                        self.tree.addTopLevelItem(items[region_id])
                    else:
                        parent.addChild(items[region_id])
                for region_id, node in nodes.items():
                    item = items[region_id]
                    direct = next(
                        (v for v in node.direct if v.laterality == side), None
                    )
                    if item.childCount() and direct is not None:
                        item.addChild(
                            self._make_item(
                                f"{node.label} [direct]",
                                direct,
                                report.split_laterality,
                                selection=RegionReportSelection(region_id, side, False),
                            )
                        )
                    item.setExpanded(item.group_key not in self._collapsed_groups)
                    self._update_group_cells(item)
        finally:
            self._populating = False
            self.tree.setSortingEnabled(True)
            self._update_tag_selection()

    def _make_item(self, label, metrics, split, *, selection=None) -> _ReportItem:
        item = _ReportItem([label])
        item.metrics = metrics
        item.group_key = None
        item.report_selection = selection
        item.split = split
        if selection is not None:
            column = len(REPORT_COLUMNS) - 1 + int(split)
            item.setText(column, str(selection.region_id))
            item.setData(column, Qt.UserRole, selection.region_id)
        if split:
            item.setText(1, metrics.laterality.capitalize())
        self._update_group_cells(item)
        return item

    def _update_group_cells(self, item: _ReportItem) -> None:
        metrics: RegionReportMeasurements = item.metrics
        start = 2 if item.split else 1
        expanded_group = item.childCount() > 0 and item.isExpanded()
        for index, value in enumerate(metrics.values()):
            column = start + index
            item.setData(column, Qt.UserRole, value)
            text = f"{value:,}" if isinstance(value, int) else f"{value:,.6f}"
            if index in (1, 4):
                text = f"{value:.2f}"
            item.setText(column, "" if expanded_group else text)
            item.setTextAlignment(column, Qt.AlignRight | Qt.AlignVCenter)

    def _expanded(self, item) -> None:
        if not self._populating and item.group_key is not None:
            self._collapsed_groups.discard(item.group_key)
            self._update_group_cells(item)
            self._update_tag_selection()

    def _collapsed(self, item) -> None:
        if not self._populating and item.group_key is not None:
            self._collapsed_groups.add(item.group_key)
            self._update_group_cells(item)
            self._update_tag_selection()

    def _selected_matches(self):
        if self._report is None or self._displayed_generation != self._generation:
            return ()
        selections = []
        for item in self.tree.selectedItems():
            parent = item.parent()
            while parent is not None and parent.isExpanded():
                parent = parent.parent()
            # Ignore selected children hidden by a collapsed ancestor.
            if parent is None and item.report_selection is not None:
                selections.append(item.report_selection)
        return self._report.match_rows(selections)

    def _update_tag_selection(self) -> None:
        if self._populating:
            return
        matches = self._selected_matches()
        self._update_arbor_snapshot(tuple(m.selection for m in matches))
        file_ids = {file_id for match in matches for file_id in match.file_ids}
        self.tag_button.setEnabled(bool(file_ids))
        self.tag_status.setText(
            f"Selected report rows match {len(file_ids):,} cohort neurons. "
            "Tagging preserves existing Labels and Tags."
            if file_ids
            else "Select one or more report rows to tag matching neurons in Data."
        )

    def _tag_neurons_in_data(self) -> None:
        # A table/context change must invalidate the row selection before it
        # can apply metadata to a different cohort.
        self.invalidate()
        tags: dict[str, list[str]] = {}
        for match in self._selected_matches():
            for file_id in match.file_ids:
                tags.setdefault(file_id, []).append(f"Region: {match.label}")
        if tags:
            self.tag_neurons_requested.emit(
                {
                    file_id: tuple(dict.fromkeys(values))
                    for file_id, values in tags.items()
                }
            )

    def on_neurons_tagged(self, updated_count: int, missing_count: int = 0) -> None:
        """Display the result of the parent-owned Data metadata transaction."""
        message = f"Applied region tags to {updated_count:,} neurons in Data."
        if missing_count:
            message += f" {missing_count:,} neurons are no longer in the Data table."
        self.tag_status.setText(message)

    def _expand_all(self) -> None:
        self.tree.expandAll()

    def _collapse_all(self) -> None:
        self.tree.collapseAll()

    def collapsed_region_ids(self) -> tuple[int, ...]:
        """Return anatomical group roots; clustering resolves overlaps once."""
        return tuple(sorted({region_id for region_id, _side in self._collapsed_groups}))

    def shutdown(self) -> None:
        """Stop scheduling work and discard results after dock teardown."""
        self._closing = True
        self._cancel_job()
        self.arbor_snapshot = self._arbor_result = None
        self._timer.stop()
        if self._worker is not None:
            self._worker.cancel()

    def install_arbor_panel(self, panel):
        """Optional panel provided by the arbor detector."""
        self.views.addTab(panel, "Arbors")

    def _update_arbor_snapshot(self, selections):
        report = self._report
        details = report.details if report else None
        previous = self.arbor_snapshot
        snapshot = None
        if details and details.metadata:
            if previous is not None and previous.selections == selections:
                return
            self._arbor_revision += 1
            snapshot = ArborSnapshot(
                details.source.resolve(),
                details.metadata.source,
                details.metadata.atlas,
                previous.atlas if previous else details.atlas,
                self._arbor_revision,
                report.cohort_file_ids,
                frozenset(node.region_id for node in report.nodes if node.direct),
                report.split_laterality,
                selections,
            )
        elif previous is None:
            return
        if self._job_destination is not None:
            self._cancel_job()
        self.arbor_snapshot = snapshot
        self._arbor_result = None
        self.arbor_snapshot_changed.emit(snapshot)

    def set_arbor_result(self, result):
        if self._closing:
            return False
        if result is not None:
            if self.arbor_snapshot is None or result.snapshot != self.arbor_snapshot:
                return False
            result.run.validate(
                self.arbor_snapshot,
                result.run.method_version,
                result.run.parameters_json,
            )
        if self._job_destination is not None:
            self._cancel_job()
        self._arbor_result = result
        return True

    def _region_changed(self):
        if self._job_destination is None and self._job is not None:
            self._cancel_job()
        self.segments.set_data(None, "Select a total to inspect its segments.")
        self.segments_button.setEnabled(
            self.regions.selected() is not None and self._job is None
        )

    def _show_segments(self):
        import pyarrow as pa

        self.invalidate()
        selected = self.regions.selected()
        if not selected or self._report is None:
            return
        report = self._report
        details = report.details

        def reconstruct(connection, cancelled):
            details.check_inputs()
            parts = stream_segments(
                connection,
                details.source,
                details.atlas,
                report.split_laterality,
                details.regions,
                cancelled,
                file_id=selected["file_id"],
            )
            rows = [
                asdict(part)
                for part in parts
                if part.region_id == selected["region_id"]
                and part.laterality == selected["laterality"]
            ]
            details.check_inputs()
            return pa.Table.from_pylist(rows)

        self._start_job(reconstruct, None)

    def _choose_export(self):
        self.invalidate()
        if self._report is None:
            return
        report = self._report
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Report",
            "region_report.xlsx",
            "Excel workbook (*.xlsx);;CSV and JSON (*.zip)",
        )
        if not path or self._report is not report:
            return
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(
                ".zip" if "*.zip" in selected_filter else ".xlsx"
            )
        self._export(destination)

    def _export(self, destination):
        self.invalidate()
        report = self._report
        if not report or not report.details:
            return
        scope = self.cohort_combo.currentText()
        arbors = self._arbor_result

        def export(connection, cancelled):
            return stage_export(
                connection, report, destination, scope, arbors, cancelled
            )

        self._start_job(export, destination)

    def _start_job(self, operation, destination):
        self._cancel_job()
        self._job_serial += 1
        job = _DetailJob(self._job_serial, operation)
        self._job = job
        self._job_destination = destination
        self.cancel_button.setEnabled(True)
        self.segments_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.job_status.setText(
            "Exporting report…" if destination else "Reconstructing segments…"
        )
        thread = QThread()
        _LIVE_REPORT_THREADS.add(thread)
        thread.worker = job
        job.moveToThread(thread)
        thread.started.connect(job.run)
        job.ready.connect(self._job_ready)
        job.error.connect(self._job_error)
        job.done.connect(job.deleteLater)
        job.done.connect(thread.quit)
        thread.finished.connect(lambda: _LIVE_REPORT_THREADS.discard(thread))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _complete_job(self, message):
        self._job = self._job_destination = None
        self.job_status.setText(message)
        self.cancel_button.setEnabled(False)
        self.segments_button.setEnabled(self.regions.selected() is not None)
        self.export_button.setEnabled(bool(self._report and self._report.details))

    def _cancel_job(self):
        if self._job is not None:
            self._job_serial += 1
            self._job.cancel()
            self._complete_job("Cancelled.")

    def _job_error(self, serial, message):
        if serial == self._job_serial and not self._closing:
            self._complete_job(f"Report operation failed: {message}")

    def _job_ready(self, serial, value):
        self.invalidate()
        current = (
            not self._closing
            and serial == self._job_serial
            and self._report is not None
        )
        try:
            if isinstance(value, Path):
                destination = self._job_destination
                if publish_export(value, destination, self._report, current):
                    self._complete_job(f"Exported {destination.name}")
            elif current:
                self.segments.set_data(value)
                self._complete_job(f"{len(value):,} connected segments")
        except (OSError, ValueError) as exc:
            self._job_error(serial, str(exc))
