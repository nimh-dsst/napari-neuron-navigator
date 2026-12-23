"""Neuron selection table widget.

Provides an interactive table for viewing and controlling neurons:
- Toggle neuron visibility on/off
- Track whether a neuron is currently added to the scene
- Choose visible columns independently of queries
- View neuron name and cluster assignments
- Apply tags to selected rows
- Edit neuron colors via color picker
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from qtpy.QtCore import QItemSelection, QItemSelectionModel, Qt, QTimer, Signal
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..cluster_assignments import ClusterAssignmentStore
from ..neuron_palette import MAX_DISTINCT_COLORS, neuron_palette
from ..neuron_query import (
    NeuronQuery,
    NeuronQueryController,
    QueryCondition,
    QueryContext,
    QueryEvaluator,
    QueryGroup,
)
from ..neuron_sets import NeuronSetStore
from ..neuron_state import (
    NeuronEntry,
    NeuronMetadataUpdate,
    decode_data_state,
    encode_data_state,
)
from ..neuron_table_ops import (
    GRAY_RGBA,
    ClusterFilterSelection,
    NeuronTableSummary,
    added_flags,
    cluster_ids_available,
    cluster_sort_value,
    has_unclustered_entries,
    label_sort_key,
    recolor_cluster_distinct,
    summarize_neuron_table,
    tag_combination_colors,
    visibility_for_selected_cluster,
)
from ..provenance_workflow import project_change
from .collapsible_section import CollapsibleSection
from .neuron_query import MultiSelect, NeuronQueryWidget
from .neuron_sets import NeuronSetsWidget
from .tag_selector import TagSelector

if TYPE_CHECKING:
    from ..analysis.clustering import ClusterResult

logger = logging.getLogger(__name__)

# Column indices
COL_VISIBLE = 0
COL_ADDED = 1
COL_HEATMAP = 2
COL_NEURON_ID = 3
COL_TAGS = 4
COL_NOTES = 5
COL_CLUSTER = 6
COL_COLOR = 7
_BASE_HEADERS = [
    "Vis",
    "Added",
    "Heatmap",
    "Neuron Name",
    "Tags",
    "Notes",
]
_EDITABLE_METADATA_COLUMNS = {
    COL_TAGS: "tags",
    COL_NOTES: "notes",
}

_BASE_COLUMN_KEYS = (
    "visible",
    "added",
    "heatmap",
    "neuron_name",
    "tags",
    "notes",
)

# Keep a useful empty-state viewport, then grow with the result set until the
# table is tall enough for routine multi-neuron work.  Larger result sets keep
# using the table's own scrollbar so the controls below it remain reachable.
_MIN_PREFERRED_VISIBLE_ROWS = 4
_MAX_PREFERRED_VISIBLE_ROWS = 20
_FIXED_VISIBLE_ROWS = 8


def _preferred_visible_row_count(
    visible_row_count: int,
    *,
    adaptive: bool = True,
) -> int:
    """Return the bounded number of rows the table should make visible."""
    if not adaptive:
        return _FIXED_VISIBLE_ROWS
    return min(
        max(int(visible_row_count), _MIN_PREFERRED_VISIBLE_ROWS),
        _MAX_PREFERRED_VISIBLE_ROWS,
    )


class _NumericSortItem(QTableWidgetItem):
    """Table item that sorts by numeric key stored in ``Qt.UserRole``."""

    def __lt__(self, other: QTableWidgetItem) -> bool:
        left = self.data(Qt.UserRole)
        right = other.data(Qt.UserRole)
        if left is not None and right is not None:
            return float(left) < float(right)
        return super().__lt__(other)


@dataclass(frozen=True)
class AppendSummary:
    """Outcome of appending unique neuron identities to the table."""

    added_file_ids: tuple[object, ...] = ()
    already_present_file_ids: tuple[object, ...] = ()

    @property
    def added_count(self) -> int:
        """Return the number of newly appended neurons."""
        return len(self.added_file_ids)

    @property
    def already_present_count(self) -> int:
        """Return the number of requested neurons already in the table."""
        return len(self.already_present_file_ids)


@dataclass(frozen=True)
class MetadataUpdateSummary:
    """Outcome of one batch metadata update."""

    updated_file_ids: tuple[object, ...] = ()
    missing_file_ids: tuple[object, ...] = ()

    @property
    def updated_count(self) -> int:
        return len(self.updated_file_ids)

    @property
    def missing_count(self) -> int:
        return len(self.missing_file_ids)


class NeuronTableWidget(QWidget):
    """Interactive table for neuron selection, color editing, and visibility.

    Signals
    -------
    colors_changed : dict
        Emitted when neuron colors change. Payload is ``{file_id: [r,g,b,a]}``.
    visibility_changed : dict
        Emitted when neuron visibility changes. Payload is ``{file_id: bool}``.
    state_changed
        Emitted when tracked table state changes in a way that affects summary UI.
    """

    colors_changed = Signal(dict)
    visibility_changed = Signal(dict)
    selection_changed = Signal(list)
    state_changed = Signal()
    query_changed = Signal()
    columns_changed = Signal()
    set_heatmap_requested = Signal(object)
    set_members_shown = Signal(list)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        assignment_store: ClusterAssignmentStore | None = None,
    ):
        super().__init__(parent)
        self._entries: dict[object, NeuronEntry] = {}
        # ``ClusterAssignmentStore`` is falsey while empty because it defines
        # ``__len__``.  Test explicitly so the initially empty shared store is
        # retained rather than silently replaced with a private one.
        self._assignment_store = (
            assignment_store
            if assignment_store is not None
            else ClusterAssignmentStore()
        )
        self._cluster_column_by_id: dict[str, int] = {}
        self.query_controller = NeuronQueryController()
        self._query_revision = 0
        self._visible_column_keys = {"neuron_name", "tags", "color"}
        self._known_column_keys = set()
        self._query_heatmaps = {}
        self._query_metadata = {}
        self._deleted_tags_undo = {}
        self.neuron_sets = NeuronSetStore()
        self.active_set_reference = None
        self._setup_ui()
        # Batch row/cell notifications so loading a large cohort rebuilds the
        # annotation catalog once, after the bulk update reaches the event loop.
        self._annotation_filter_timer = QTimer(self)
        self._annotation_filter_timer.setSingleShot(True)
        self._annotation_filter_timer.timeout.connect(self._refresh_annotation_filters)
        self.state_changed.connect(lambda: self._annotation_filter_timer.start(0))
        self.selection_changed.connect(self._update_tag_action_controls)

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.active_set_label = QLabel("No saved set selected")
        self.active_set_label.setWordWrap(True)
        layout.addWidget(self.active_set_label)

        self.query_editor = NeuronQueryWidget(self)
        self.query_editor.query_changed.connect(self.set_query)
        layout.addWidget(self.query_editor)
        column_row = QHBoxLayout()
        self._filter_summary_label = QLabel("Showing 0 of 0 neurons")
        self._filter_summary_label.setWordWrap(True)
        column_row.addWidget(self._filter_summary_label, 1)
        self.columns_combo = MultiSelect("Columns")
        self.columns_combo.selection_changed.connect(self._columns_changed)
        column_row.addWidget(self.columns_combo)
        column_row.addWidget(QLabel("New set name:"))
        self.set_name_edit = QLineEdit()
        self.set_name_edit.setPlaceholderText("New set name (required)")
        self.set_name_edit.setAccessibleName("New set name (required)")
        column_row.addWidget(self.set_name_edit)
        self.apply_filter_button = QPushButton("Apply Filter / Create Set")
        self.apply_filter_button.setEnabled(False)
        self.set_name_edit.textChanged.connect(
            lambda text: self.apply_filter_button.setEnabled(bool(text.strip()))
        )
        self.apply_filter_button.clicked.connect(lambda: self.commit_filter())
        column_row.addWidget(self.apply_filter_button)
        layout.addLayout(column_row)
        self._no_columns_label = QLabel(
            "No columns selected. Choose columns to display."
        )
        self._no_columns_label.setVisible(False)
        layout.addWidget(self._no_columns_label)
        self._sets_section = CollapsibleSection("Sets", expanded=False)
        self._sets_panel = NeuronSetsWidget(self)
        self._sets_panel.changed.connect(self._on_sets_changed)
        self._sets_panel.heatmap_requested.connect(self.set_heatmap_requested.emit)
        self._sets_section.content_layout().addWidget(self._sets_panel)
        layout.addWidget(self._sets_section)

        self.tag_tools = CollapsibleSection("Tag Tools", expanded=False)
        tools_layout = self.tag_tools.content_layout()
        tag_choices = QHBoxLayout()
        tag_choices.addWidget(QLabel("Tags to edit:"))
        self.tag_action_selector = TagSelector(
            all_text="Choose tags", include_untagged=False
        )
        self.tag_action_selector.selection_changed.connect(
            self._update_tag_action_controls
        )
        tag_choices.addWidget(self.tag_action_selector, 1)
        tools_layout.addLayout(tag_choices)
        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel("Tag action scope:"))
        self.tag_action_scope = QComboBox()
        self.tag_action_scope.addItem("Displayed rows", "displayed")
        self.tag_action_scope.addItem("Selected rows", "selected")
        self.tag_action_scope.addItem("Entire table", "table")
        self.tag_action_scope.currentIndexChanged.connect(
            self._update_tag_action_controls
        )
        scope_row.addWidget(self.tag_action_scope, 1)
        tools_layout.addLayout(scope_row)

        cluster_tags_group = QGroupBox("Cluster Membership Tags")
        cluster_tags_layout = QVBoxLayout(cluster_tags_group)
        cluster_column_row = QHBoxLayout()
        cluster_column_row.addWidget(QLabel("Clustering column:"))
        self.cluster_tag_column_combo = QComboBox()
        self.cluster_tag_column_combo.currentIndexChanged.connect(
            self._on_cluster_tag_column_changed
        )
        cluster_column_row.addWidget(self.cluster_tag_column_combo, 1)
        cluster_tags_layout.addLayout(cluster_column_row)
        cluster_tags_row = QHBoxLayout()
        cluster_tags_row.addWidget(QLabel("Clusters:"))
        self.cluster_tag_selector = TagSelector(
            all_text="Choose clusters", include_untagged=False, item_name="cluster"
        )
        self.cluster_tag_selector.selection_changed.connect(
            self._update_tag_action_controls
        )
        cluster_tags_row.addWidget(self.cluster_tag_selector, 1)
        self.tag_cluster_members_button = QPushButton("Tag Cluster Members")
        self.tag_cluster_members_button.clicked.connect(self._tag_cluster_members)
        cluster_tags_row.addWidget(self.tag_cluster_members_button)
        cluster_tags_layout.addLayout(cluster_tags_row)
        self._cluster_tag_preview = QLabel()
        self._cluster_tag_preview.setTextFormat(Qt.PlainText)
        self._cluster_tag_preview.setWordWrap(True)
        cluster_tags_layout.addWidget(self._cluster_tag_preview)
        tools_layout.addWidget(cluster_tags_group)

        action_row = QHBoxLayout()
        self.delete_tags_button = QPushButton("Delete Checked Tags")
        self.delete_tags_button.clicked.connect(self._delete_checked_tags)
        action_row.addWidget(self.delete_tags_button)
        self.undo_tags_button = QPushButton("Undo Tag Deletion")
        self.undo_tags_button.clicked.connect(self._undo_tag_deletion)
        action_row.addWidget(self.undo_tags_button)
        self.color_tags_button = QPushButton("Color by Tag Combination")
        self.color_tags_button.clicked.connect(self._color_by_tags)
        action_row.addWidget(self.color_tags_button)
        self.set_tag_color_button = QPushButton("Set Color...")
        self.set_tag_color_button.clicked.connect(self._set_tag_scope_color)
        action_row.addWidget(self.set_tag_color_button)
        tools_layout.addLayout(action_row)
        hint = QLabel(
            "Check tag names above to delete only those tags. Automatic colors use "
            "each neuron's complete tag combination; untagged neurons are gray. "
            "Set Color applies one chosen color to the action scope."
        )
        hint.setWordWrap(True)
        tools_layout.addWidget(hint)
        self._tag_action_preview = QLabel()
        self._tag_action_preview.setWordWrap(True)
        tools_layout.addWidget(self._tag_action_preview)
        self._tag_action_status = QLabel()
        self._tag_action_status.setWordWrap(True)
        tools_layout.addWidget(self._tag_action_status)
        self._tag_color_legend = QTableWidget(0, 3)
        self._tag_color_legend.setHorizontalHeaderLabels(
            ["Last applied tag combination", "Neurons", "Color"]
        )
        self._tag_color_legend.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._tag_color_legend.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self._tag_color_legend.setVisible(False)
        tools_layout.addWidget(self._tag_color_legend)
        layout.addWidget(self.tag_tools)

        add_tags_row = QHBoxLayout()
        add_tags_label = QLabel("Add tags:")
        add_tags_row.addWidget(add_tags_label)
        self.tag_entry_input = QLineEdit()
        self.tag_entry_input.setPlaceholderText("Enter tags, separated by commas")
        self.tag_entry_input.setToolTip(
            "Add tags to the selected rows, keeping their existing tags. "
            "Separate multiple tags with commas."
        )
        add_tags_label.setBuddy(self.tag_entry_input)
        self.tag_entry_input.textChanged.connect(self._update_tag_action_controls)
        self.tag_entry_input.returnPressed.connect(self._add_tags_to_selected_rows)
        add_tags_row.addWidget(self.tag_entry_input, 1)
        self.add_tags_button = QPushButton("Apply to Selected Rows")
        self.add_tags_button.clicked.connect(self._add_tags_to_selected_rows)
        add_tags_row.addWidget(self.add_tags_button)
        layout.addLayout(add_tags_row)
        self._add_tags_status = QLabel()
        self._add_tags_status.setWordWrap(True)
        self._add_tags_status.setVisible(False)
        layout.addWidget(self._add_tags_status)

        self._table = QTableWidget(0, COL_COLOR + 1)
        self._adaptive_height_enabled = True
        self._table_maximum_height = self._table.maximumHeight()
        self._configure_cluster_columns()
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.ExtendedSelection)

        self._configure_header_resize_modes()
        self._apply_column_visibility()

        self._table.verticalHeader().setVisible(False)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        self._table.itemChanged.connect(self._on_item_changed)
        self._table.setSortingEnabled(True)

        layout.insertWidget(layout.indexOf(self._no_columns_label) + 1, self._table)
        self._refresh_preferred_height(visible_row_count=0)
        self._refresh_cluster_tag_columns()
        self._update_tag_action_controls()

    def _refresh_preferred_height(
        self,
        *,
        visible_row_count: int | None = None,
    ) -> None:
        """Grow the table with its visible rows, up to the viewport row cap."""
        adaptive = bool(self.__dict__.get("_adaptive_height_enabled", True))
        if visible_row_count is None:
            visible_row_count = (
                sum(
                    not self._table.isRowHidden(row)
                    for row in range(self._table.rowCount())
                )
                if adaptive
                else 0
            )

        preferred_rows = _preferred_visible_row_count(
            visible_row_count,
            adaptive=adaptive,
        )
        horizontal_header = self._table.horizontalHeader()
        header_height = max(
            horizontal_header.height(),
            horizontal_header.sizeHint().height(),
        )
        row_height = self._table.verticalHeader().defaultSectionSize()
        scrollbar_height = self._table.horizontalScrollBar().sizeHint().height()
        frame_height = 2 * self._table.frameWidth()
        preferred_height = (
            header_height
            + preferred_rows * row_height
            + scrollbar_height
            + frame_height
        )

        if adaptive:
            # Reset the maximum left behind by ``setFixedHeight`` before
            # lowering or raising the adaptive minimum.
            self._table.setMaximumHeight(
                self.__dict__.get(
                    "_table_maximum_height",
                    self._table.maximumHeight(),
                )
            )
            self._table.setMinimumHeight(preferred_height)
        else:
            self._table.setFixedHeight(preferred_height)
        self._table.updateGeometry()
        self.updateGeometry()

    def set_adaptive_height_enabled(self, enabled: bool) -> None:
        """Switch between a fixed viewport and row-aware table height."""
        self._adaptive_height_enabled = bool(enabled)
        self._refresh_preferred_height()

    def _assignment_sets(self):
        """Return saved assignment sets, tolerating legacy test widgets."""
        store = self.__dict__.get("_assignment_store")
        return () if store is None else store.sets()

    def _active_assignment_id(self) -> str | None:
        store = self.__dict__.get("_assignment_store")
        return None if store is None else store.active_assignment_id

    def _color_column(self) -> int:
        """Return the current Color column index."""
        return COL_CLUSTER + max(len(self._assignment_sets()), 1)

    def _cluster_column(self, assignment_id: str | None = None) -> int:
        """Return the requested or active cluster column index."""
        columns = self.__dict__.get("_cluster_column_by_id", {})
        resolved_id = assignment_id or self._active_assignment_id()
        return columns.get(resolved_id, COL_CLUSTER)

    def _configure_cluster_columns(self) -> None:
        """Configure headers for all saved assignment sets."""
        assignment_sets = self._assignment_sets()
        self._cluster_column_by_id = {
            assignment.assignment_id: COL_CLUSTER + index
            for index, assignment in enumerate(assignment_sets)
        }
        active_id = self._active_assignment_id()
        cluster_headers = [
            (
                f"{assignment.name} (active)"
                if assignment.assignment_id == active_id
                else assignment.name
            )
            for assignment in assignment_sets
        ]
        if not cluster_headers:
            cluster_headers = ["Cluster"]
        headers = [*_BASE_HEADERS, *cluster_headers, "Color"]
        set_column_count = getattr(self._table, "setColumnCount", None)
        set_headers = getattr(self._table, "setHorizontalHeaderLabels", None)
        if not callable(set_column_count) or not callable(set_headers):
            return
        set_column_count(len(headers))
        set_headers(headers)
        self._apply_column_visibility()

    def _configure_header_resize_modes(self) -> None:
        """Apply resize policies after dynamic column changes."""
        header_getter = getattr(self._table, "horizontalHeader", None)
        if not callable(header_getter):
            return
        header = header_getter()
        header.setSectionResizeMode(COL_VISIBLE, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(COL_ADDED, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(COL_HEATMAP, QHeaderView.Stretch)
        header.setSectionResizeMode(COL_NEURON_ID, QHeaderView.Stretch)
        header.setSectionResizeMode(COL_TAGS, QHeaderView.Stretch)
        header.setSectionResizeMode(COL_NOTES, QHeaderView.Stretch)
        for column in range(COL_CLUSTER, self._color_column()):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self._color_column(), QHeaderView.ResizeToContents)

    def _column_choices(self):
        choices = list(zip(_BASE_COLUMN_KEYS, _BASE_HEADERS))
        choices.extend(
            ("cluster:" + assignment.assignment_id, assignment.name)
            for assignment in self._assignment_sets()
        )
        if not self._assignment_sets():
            choices.append(("cluster:legacy", "Cluster"))
        choices.append(("color", "Color"))
        return choices

    def _apply_column_visibility(self):
        choices = self._column_choices()
        available = {key for key, _ in choices}
        known = self.__dict__.get("_known_column_keys", set())
        visible = self.__dict__.setdefault(
            "_visible_column_keys", {"neuron_name", "tags", "color"}
        )
        visible.update(key for key in available - known if key.startswith("cluster:"))
        visible.intersection_update(available)
        self._known_column_keys = available
        for column, (key, _name) in enumerate(choices):
            self._table.setColumnHidden(column, key not in visible)
        if "columns_combo" in self.__dict__:
            self.columns_combo.set_options(choices, retain_missing=False)
            self.columns_combo.set_selection(sorted(visible))
            self._no_columns_label.setVisible(not visible)

    def _columns_changed(self, keys):
        self._visible_column_keys = set(keys)
        self._apply_column_visibility()
        self.columns_changed.emit()

    def show_metadata_columns(self):
        """Reveal editable metadata without resetting other column choices."""
        self._visible_column_keys.add("tags")
        self._apply_column_visibility()
        self.columns_changed.emit()

    def query_context(self):
        workflow = self.__dict__.get("_workflow")
        source_id = (
            workflow.store.data["active_source"]
            if workflow and workflow.store
            else None
        )
        return QueryContext(
            self._entries,
            self.__dict__.get("_assignment_store"),
            self.neuron_sets,
            self._query_metadata,
            source_id,
            region_structures=getattr(
                getattr(self.__dict__.get("_recipe_owner"), "_atlas", None),
                "structures",
                {},
            ),
        )

    def set_query_metadata(self, metadata):
        self._query_metadata = {
            str(key): dict(value) for key, value in metadata.items()
        }
        self._query_revision += 1
        self._render_query()

    def set_members(self, set_id):
        return tuple(sorted(QueryEvaluator(self.query_context()).set_members(set_id)))

    def query(self):
        return self.query_controller.query

    def flush_query_edits(self):
        if self.query_editor.timer.isActive():
            self.query_editor.timer.stop()
            self.set_query(self.query_editor.query())

    @project_change("data.query", lambda self, query: {"query": query.to_state()})
    def set_query(self, query):
        self.query_controller.query = query
        self._refresh_query_catalog()
        if self.query_editor.query() != query:
            self.query_editor.set_query(query)
        self._render_query()
        self.query_changed.emit()

    def set_heatmap_options(self, options):
        self._query_heatmaps = {
            str(identity): (name, tuple(map(str, ids)))
            for identity, name, ids in options
        }
        self._refresh_query_catalog()

    def _refresh_query_catalog(self):
        if "query_editor" not in self.__dict__:
            return
        counts = Counter(
            tag for entry in self._entries.values() for tag in set(entry.tags)
        )
        assignments = self._assignment_sets()
        self.query_editor.refresh(
            {
                "tags": [
                    (tag, f"{tag} ({counts[tag]:,})")
                    for tag in sorted(counts, key=label_sort_key)
                ],
                "assignments": [(a.assignment_id, a.name) for a in assignments],
                "clusters": {
                    a.assignment_id: [
                        (str(v), f"Cluster {v}")
                        for v in sorted(set(a.assignments.values()))
                    ]
                    + [("unclustered", "Unclustered")]
                    for a in assignments
                },
                "sets": [(item.set_id, item.name) for item in self.neuron_sets.sets()],
                "heatmaps": [
                    (identity, value[0])
                    for identity, value in self._query_heatmaps.items()
                ],
                "heatmap_ids": {
                    identity: value[1]
                    for identity, value in self._query_heatmaps.items()
                },
            }
        )

    def _refresh_annotation_filters(self):
        """Refresh catalogs once per annotation/cohort change, then evaluate."""
        self._query_revision = self.__dict__.get("_query_revision", 0) + 1
        counts = Counter(
            tag for entry in self._entries.values() for tag in set(entry.tags)
        )
        self.tag_action_selector.set_tag_options(counts, 0)
        self._refresh_query_catalog()
        self._refresh_set_controls()
        self._refresh_cluster_tag_columns()
        self._render_query()

    def annotation_rule(self):
        """Return the complete query for saved live sets."""
        return self.query()

    def set_annotation_rule(self, rule):
        self.set_query(rule)

    def _refresh_set_controls(self):
        if "_sets_panel" in self.__dict__:
            self._sets_panel.refresh()

    def _on_sets_changed(self):
        self._query_revision = self.__dict__.get("_query_revision", 0) + 1
        self._refresh_query_catalog()
        self._refresh_set_controls()
        self._render_query()
        self.state_changed.emit()

    def show_set_members(self, set_id):
        self.set_query(
            NeuronQuery(QueryGroup("all", (QueryCondition("set", "in", (set_id,)),)))
        )
        self.select_file_ids(self.displayed_file_ids())
        self.set_members_shown.emit(self.displayed_file_ids())

    def displayed_file_ids(self):
        return [
            file_id
            for row, file_id in self._iter_rows_with_file_ids()
            if not self._table.isRowHidden(row)
        ]

    def load_neuron_sets(self, state, *, merge=False):
        self.neuron_sets.load_state(state, merge=merge)
        self._on_sets_changed()

    def _apply_annotation_filters(self, *_args):
        self._render_query()

    def clear_annotation_filters(self):
        self.clear_query()

    def clear_query(self):
        if "query_editor" in self.__dict__:
            self.set_query(NeuronQuery())

    @project_change("cohort.replace")
    def populate(self, file_ids: list[object]) -> None:
        """Fill the table with neurons from a query result.

        Parameters
        ----------
        file_ids : list[object]
            Per-neuron ``file_id`` values to show as neuron names.
        """
        self._reset_tag_actions()
        if "query_controller" in self.__dict__:
            self.query_controller.query = NeuronQuery()
            self.query_editor.set_query(NeuronQuery())
        colors = neuron_palette(len(file_ids))
        entries = []
        for row, file_id in enumerate(file_ids):
            color = colors[row] if row < len(colors) else list(GRAY_RGBA)
            entries.append(NeuronEntry(file_id=file_id, color=color))

        # Bulk replacement rebuilds dynamic columns with cell signals blocked,
        # then notifies observers once the complete cohort is ready.
        self._replace_entries(entries)

    def _populate_row(self, row: int, entry: NeuronEntry) -> None:
        """Populate a single table row from a NeuronEntry."""
        # Visible checkbox
        cb = QCheckBox()
        cb.setChecked(entry.visible)
        cb.stateChanged.connect(partial(self._on_visibility_toggled, entry.file_id))
        cb_widget = QWidget()
        cb_layout = QHBoxLayout(cb_widget)
        cb_layout.addWidget(cb)
        cb_layout.setAlignment(Qt.AlignCenter)
        cb_layout.setContentsMargins(0, 0, 0, 0)
        self._table.setCellWidget(row, COL_VISIBLE, cb_widget)

        # Added state
        self._set_added_cell(row, entry.added_to_scene)

        # Heatmap state
        self._set_heatmap_cell(row, entry.heatmap_layer_names)

        # Neuron name (the unique file_id key)
        id_item = QTableWidgetItem(str(entry.file_id))
        id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
        id_item.setData(Qt.UserRole, entry.file_id)
        self._table.setItem(row, COL_NEURON_ID, id_item)

        self._set_text_cell(
            row, COL_TAGS, self._tags_display(entry.tags), editable=True
        )
        self._set_text_cell(row, COL_NOTES, entry.notes, editable=True)

        # Saved cluster assignments. Legacy widgets without a store retain the
        # original single Cluster column.
        assignment_sets = self._assignment_sets()
        if assignment_sets:
            for assignment in assignment_sets:
                self._set_cluster_cell(
                    row,
                    assignment.label_for(entry.file_id),
                    assignment_id=assignment.assignment_id,
                )
        else:
            self._set_cluster_cell(row, entry.cluster_id)

        # Color swatch button
        btn = QPushButton()
        btn.setFixedSize(24, 24)
        self._apply_color_style(btn, entry.color)
        btn.clicked.connect(partial(self._on_color_clicked, entry.file_id))
        self._table.setCellWidget(row, self._color_column(), btn)

    def _set_added_cell(self, row: int, added: bool) -> None:
        """Set the Added column cell text and sort key."""
        item = self._table.item(row, COL_ADDED)
        if item is None:
            item = QTableWidgetItem()
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self._table.setItem(row, COL_ADDED, item)

        item.setText("Yes" if added else "No")
        item.setData(Qt.UserRole, 1 if added else 0)

    def _set_heatmap_cell(
        self,
        row: int,
        layer_names: Iterable[object],
    ) -> None:
        """Set the Heatmap column cell text and sort key."""
        item = self._table.item(row, COL_HEATMAP)
        if item is None:
            item = QTableWidgetItem()
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self._table.setItem(row, COL_HEATMAP, item)

        display = ", ".join(str(name) for name in layer_names)
        item.setText(display)
        item.setData(Qt.UserRole, display.casefold())

    def _set_cluster_cell(
        self,
        row: int,
        cluster_id: int | None,
        *,
        assignment_id: str | None = None,
    ) -> None:
        """Set cluster cell text and numeric sort key."""
        column = self._cluster_column(assignment_id)
        item = self._table.item(row, column)
        if item is None or not isinstance(item, _NumericSortItem):
            item = _NumericSortItem()
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self._table.setItem(row, column, item)

        item.setText("" if cluster_id is None else str(cluster_id))
        item.setData(Qt.UserRole, cluster_sort_value(cluster_id))

    def _set_text_cell(
        self,
        row: int,
        column: int,
        text: str,
        *,
        editable: bool,
    ) -> None:
        """Set a text cell, using numeric-aware comparison for labels."""
        item = self._table.item(row, column)
        item_type = QTableWidgetItem
        if item is None or not isinstance(item, item_type):
            item = item_type() if item is None else item_type(item)
            flags = item.flags()
            if not editable:
                flags &= ~Qt.ItemIsEditable
            item.setFlags(flags)
            self._table.setItem(row, column, item)
        item.setText(str(text))
        item.setData(Qt.UserRole, str(text).casefold())

    @staticmethod
    def _normalise_tags(value: object) -> tuple[str, ...]:
        """Return tags as a normalized tuple."""
        if value is None:
            return ()
        if isinstance(value, (str, bytes)):
            text = value.decode("utf-8") if isinstance(value, bytes) else value
            return tuple(part.strip() for part in text.split(",") if part.strip())
        try:
            return tuple(str(part).strip() for part in value if str(part).strip())
        except TypeError:
            text = str(value).strip()
            return (text,) if text else ()

    @staticmethod
    def _tags_display(tags: Iterable[object]) -> str:
        """Return tags for display in the editable table cell."""
        return ", ".join(str(tag) for tag in tags)

    def _apply_color_style(self, btn: QPushButton, color: list[float]) -> None:
        """Set the button background to the given RGBA color."""
        r, g, b, a = [int(c * 255) for c in color[:4]]
        btn.setStyleSheet(
            f"background-color: rgba({r},{g},{b},{a}); border: 1px solid gray;"
        )

    def _on_color_clicked(self, file_id: str) -> None:
        """Open a color dialog when a color swatch is clicked."""
        entry = self._entries.get(file_id)
        if entry is None:
            return

        current = QColor.fromRgbF(*entry.color[:4])
        new_color = QColorDialog.getColor(
            current, self, "Choose Neuron Color", QColorDialog.ShowAlphaChannel
        )
        if not new_color.isValid():
            return

        rgba = [
            new_color.redF(),
            new_color.greenF(),
            new_color.blueF(),
            new_color.alphaF(),
        ]
        entry.color = rgba
        self._update_color_swatch(file_id)
        self.colors_changed.emit({file_id: rgba})

    def _on_selection_changed(self) -> None:
        """Emit selection_changed when table row selection changes."""
        self.selection_changed.emit(self.get_selected_file_ids())

    def _on_visibility_toggled(self, file_id: str, state: int) -> None:
        """Handle a visibility checkbox state change."""
        entry = self._entries.get(file_id)
        if entry is None:
            return

        entry.visible = bool(state)
        self.visibility_changed.emit(
            {fid: e.visible for fid, e in self._entries.items()}
        )
        self.state_changed.emit()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        """Start an annotation transaction only for an actual metadata edit."""
        # Qt emits this signal for read-only Added/Heatmap cells and sort roles
        # too. Keep the transaction decorator on the validated mutation below.
        column = item.column()
        field_name = _EDITABLE_METADATA_COLUMNS.get(column)
        if field_name is None:
            return

        file_id = self._file_id_from_row(item.row())
        if file_id is None:
            return
        entry = self._entries.get(file_id)
        if entry is None:
            return

        text = item.text().strip()
        value = self._normalise_tags(text) if field_name == "tags" else text
        if value == getattr(entry, field_name):
            return
        self._commit_metadata_edit(item, file_id, field_name, value)

    @project_change(
        "annotations.edit",
        lambda self, item, file_id, field_name, value: {
            "file_id": str(file_id),
            "field": field_name,
        },
    )
    def _commit_metadata_edit(
        self,
        item: QTableWidgetItem,
        file_id: object,
        field_name: str,
        value: tuple[str, ...] | str,
    ) -> None:
        """Persist one edited value, keeping formatting/sort-role signals internal."""
        setattr(self._entries[file_id], field_name, value)
        display = self._tags_display(value) if field_name == "tags" else value
        signals_blocked = self._table.blockSignals(True)
        try:
            if item.text() != display:
                item.setText(display)
            item.setData(Qt.UserRole, display.casefold())
        finally:
            self._table.blockSignals(signals_blocked)
        self.state_changed.emit()

    def _file_id_from_row(self, row: int) -> object | None:
        """Resolve a row to its file_id using item metadata."""
        item = self._table.item(row, COL_NEURON_ID)
        if item is None:
            return None

        file_id = item.data(Qt.UserRole)
        if file_id is not None:
            return file_id

        text = item.text()
        return text if text else None

    def _iter_rows_with_file_ids(self) -> list[tuple[int, object]]:
        """Return all table rows that map to a neuron file_id."""
        out: list[tuple[int, object]] = []
        for row in range(self._table.rowCount()):
            file_id = self._file_id_from_row(row)
            if file_id is not None:
                out.append((row, file_id))
        return out

    def _file_id_to_row_map(self) -> dict[object, int]:
        """Build a map from file_id to current table row."""
        return {file_id: row for row, file_id in self._iter_rows_with_file_ids()}

    def _file_id_to_row(self, file_id: object) -> int | None:
        """Get the current table row for a given file_id."""
        return self._file_id_to_row_map().get(file_id)

    def _update_visibility_checkbox(self, row: int, visible: bool) -> None:
        """Set row visibility checkbox state without emitting checkbox signals."""
        cb_widget = self._table.cellWidget(row, COL_VISIBLE)
        if cb_widget is None:
            return

        cb = cb_widget.findChild(QCheckBox)
        if cb is None:
            return

        was_blocked = cb.blockSignals(True)
        cb.setChecked(visible)
        cb.blockSignals(was_blocked)

    def _update_color_swatch(self, file_id: str) -> None:
        """Update the color swatch button for a given neuron."""
        entry = self._entries.get(file_id)
        if entry is None:
            return

        row = self._file_id_to_row(file_id)
        if row is None:
            return

        self._update_color_swatch_for_row(row, entry.color)

    def _update_color_swatch_for_row(self, row: int, color: list[float]) -> None:
        """Update the color swatch button for one known table row."""
        btn = self._table.cellWidget(row, self._color_column())
        if btn is not None:
            self._apply_color_style(btn, color)

    def _entries_in_table_order(self) -> list[NeuronEntry]:
        """Return tracked entries in the table's current row order."""
        ordered: list[NeuronEntry] = []
        for _row, file_id in self._iter_rows_with_file_ids():
            entry = self._entries.get(file_id)
            if entry is not None:
                ordered.append(entry)
        return ordered

    def _replace_entries(self, entries: list[NeuronEntry]) -> None:
        """Replace the table contents with the provided entries."""
        sorting_enabled = self._table.isSortingEnabled()
        signals_blocked = self._table.blockSignals(True)
        self._table.setSortingEnabled(False)
        try:
            self._table.clearSelection()
            self._table.clearContents()
            self._configure_cluster_columns()
            self._configure_header_resize_modes()
            self._table.setRowCount(0)
            self._entries = {entry.file_id: entry for entry in entries}
            self._table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                self._populate_row(row, entry)
        finally:
            self._table.setSortingEnabled(sorting_enabled)
            self._table.blockSignals(signals_blocked)

        self._refresh_preferred_height(visible_row_count=len(entries))
        self._refresh_cluster_tag_columns()
        self.selection_changed.emit([])
        self.state_changed.emit()

    def refresh_cluster_assignments(self, *, preserve_selection: bool = True) -> None:
        """Rebuild dynamic assignment columns from the shared store."""
        selected = self.get_selected_file_ids() if preserve_selection else []
        entries = self._entries_in_table_order()
        active_map = self.get_cluster_map()
        for entry in entries:
            entry.cluster_id = active_map.get(entry.file_id)
        self._replace_entries(entries)
        if selected:
            self.select_file_ids(selected)

    # --- Public API ---

    def get_selected_file_ids(self) -> list[object]:
        """Return the file_ids of the currently selected rows."""
        selection_getter = getattr(self._table, "selectionModel", None)
        selection_model = selection_getter() if callable(selection_getter) else None
        rows_getter = getattr(selection_model, "selectedRows", None)
        indexes = (
            rows_getter() if callable(rows_getter) else self._table.selectedIndexes()
        )
        rows = sorted({idx.row() for idx in indexes})
        selected: list[object] = []
        for row in rows:
            # A Qt ``Select All`` can leave indexes selected after a cluster
            # filter hides their rows.  "Selected Rows" clustering should use
            # only the rows the user can currently see and act on.
            if self._table.isRowHidden(row):
                continue
            file_id = self._file_id_from_row(row)
            if file_id is not None:
                selected.append(file_id)
        return selected

    def get_color(self, file_id: str) -> list[float]:
        """Return the RGBA color for a neuron."""
        entry = self._entries.get(file_id)
        return list(entry.color) if entry else list(GRAY_RGBA)

    def get_full_color_map(self) -> dict[str, list[float]]:
        """Return a mapping of all file_ids to their current RGBA colors."""
        return {fid: list(e.color) for fid, e in self._entries.items()}

    def get_cluster_map(self) -> dict[object, int | None]:
        """Return a mapping of all file_ids to their current cluster assignment."""
        store = self.__dict__.get("_assignment_store")
        if store is not None and store.active is not None:
            return store.active_map(self._entries.keys())
        return {fid: e.cluster_id for fid, e in self._entries.items()}

    def get_visibility_map(self) -> dict[str, bool]:
        """Return a mapping of all file_ids to their visibility state."""
        return {fid: e.visible for fid, e in self._entries.items()}

    def file_ids(self) -> list[object]:
        """Return the file_ids currently shown in the table row order."""
        return [file_id for _row, file_id in self._iter_rows_with_file_ids()]

    def export_state(self):
        """Encode the entire Data cohort independently of source storage."""
        cluster_map = self.get_cluster_map()
        for file_id, entry in self._entries.items():
            entry.cluster_id = cluster_map.get(file_id)
        state = encode_data_state(
            self._entries_in_table_order(),
            self.assignment_state(),
            self.neuron_sets.to_state(),
            self.query(),
            sorted(self._visible_column_keys),
            selected=self.get_selected_file_ids(),
            known_columns=sorted(self._known_column_keys),
            metadata=self._query_metadata,
        )
        state["active_set"] = self.__dict__.get("active_set_reference")
        workflow = self.__dict__.get("_workflow")
        if workflow and workflow.store:
            state["provenance"] = {
                "version": 1,
                "project_id": workflow.store.project_id,
                "source_id": workflow.store.data["active_source"],
                "head": workflow.store.head,
                "annotation_ref": workflow.annotation_ref,
            }
        return state

    def assignment_state(self) -> dict[str, object]:
        """Return the complete named-assignment registry."""
        store = self.__dict__.get("_assignment_store")
        if store is None:
            return ClusterAssignmentStore().to_state()
        return store.to_state()

    def import_state(self, state):
        entries, query, columns = decode_data_state(state)
        incoming_sets = NeuronSetStore()
        incoming_sets.load_state(state.get("neuron_sets", {}))
        self._reset_tag_actions()
        self.neuron_sets = incoming_sets
        self.active_set_reference = state.get("active_set")
        item = (
            self.neuron_sets.get(self.active_set_reference["set_id"])
            if self.active_set_reference
            else None
        )
        self.active_set_label.setText(
            f"Set: {item.name} · {len(item.members):,} neurons · revision {self.active_set_reference['revision'][:10]}"
            if item
            else "No saved set selected"
        )
        self._query_metadata = dict(state.get("neuron_metadata", {}))
        self._load_assignment_state(state, entries)
        if columns is not None:
            self._visible_column_keys = set(columns.get("visible", ()))
            self._known_column_keys = set(
                columns.get("known", columns.get("visible", ()))
            )
        self.query_controller.query = query
        self.query_editor.set_query(query)
        self._replace_entries(entries)
        self._refresh_annotation_filters()
        self.select_file_ids(state.get("selected_file_ids", ()))

    def _load_assignment_state(
        self,
        state: Mapping[str, object],
        entries: Iterable[NeuronEntry],
    ) -> None:
        """Load v2 assignments or migrate legacy row cluster values."""
        if "_assignment_store" not in self.__dict__:
            return
        store = self.__dict__.get("_assignment_store")
        if store is None:
            store = ClusterAssignmentStore()
            self._assignment_store = store
        raw_assignments = state.get("cluster_assignments")
        if isinstance(raw_assignments, Mapping):
            store.load_state(raw_assignments)
            return
        if len(store) > 0:
            return
        legacy = {entry.file_id: entry.cluster_id for entry in entries}
        store.import_legacy(legacy)

    def apply_state(
        self,
        state: Mapping[str, object],
        *,
        preserve_membership: bool = True,
        restore_query: bool = False,
    ) -> None:
        """Apply saved per-neuron fields to matching current table rows."""
        self._query_revision = self.__dict__.get("_query_revision", 0) + 1
        raw_entries = state.get("entries", [])
        if isinstance(raw_entries, Mapping):
            iterable = raw_entries.values()
        else:
            try:
                iterable = list(raw_entries)  # type: ignore[arg-type]
            except TypeError:
                iterable = []

        parsed_entries: list[NeuronEntry] = []
        by_string_file_id = {}
        for raw_entry in iterable:
            if not isinstance(raw_entry, Mapping):
                continue
            entry = NeuronEntry.from_state(raw_entry)
            parsed_entries.append(entry)
            by_string_file_id[str(entry.file_id)] = entry

        self._load_assignment_state(state, parsed_entries)

        if not by_string_file_id:
            return

        row_map = self._file_id_to_row_map()
        sorting_enabled = self._table.isSortingEnabled()
        self._table.setSortingEnabled(False)
        try:
            for file_id, entry in list(self._entries.items()):
                saved = by_string_file_id.get(str(file_id))
                if saved is None:
                    continue
                entry.color = list(saved.color)
                store = self.__dict__.get("_assignment_store")
                entry.cluster_id = (
                    store.active.label_for(file_id)
                    if store is not None and store.active is not None
                    else saved.cluster_id
                )
                entry.visible = saved.visible
                entry.tags = saved.tags
                entry.notes = saved.notes
                if not preserve_membership:
                    entry.added_to_scene = saved.added_to_scene
                    entry.heatmap_layer_names = saved.heatmap_layer_names

                row = row_map.get(file_id)
                if row is None:
                    continue
                self._update_visibility_checkbox(row, entry.visible)
                self._update_color_swatch_for_row(row, entry.color)
                for assignment in self._assignment_sets():
                    self._set_cluster_cell(
                        row,
                        assignment.label_for(file_id),
                        assignment_id=assignment.assignment_id,
                    )
                if not self._assignment_sets():
                    self._set_cluster_cell(row, entry.cluster_id)
                self._set_text_cell(
                    row,
                    COL_TAGS,
                    self._tags_display(entry.tags),
                    editable=True,
                )
                self._set_text_cell(row, COL_NOTES, entry.notes, editable=True)
                if not preserve_membership:
                    self._set_added_cell(row, entry.added_to_scene)
                    self._set_heatmap_cell(row, entry.heatmap_layer_names)
        finally:
            self._table.setSortingEnabled(sorting_enabled)

        self.visibility_changed.emit(self.get_visibility_map())
        self.colors_changed.emit(self.get_full_color_map())
        if self._assignment_sets():
            self.refresh_cluster_assignments(preserve_selection=True)
        if restore_query:
            _rows, query, columns = decode_data_state(state)
            self._query_metadata = dict(state.get("neuron_metadata", {}))
            if columns is not None:
                self._visible_column_keys = set(columns.get("visible", ()))
                self._known_column_keys = set(
                    columns.get("known", columns.get("visible", ()))
                )
                self._apply_column_visibility()
            self.set_query(query)
        self.state_changed.emit()

    def summary(self) -> NeuronTableSummary:
        """Return summary counts for the current table contents."""
        return summarize_neuron_table(
            self.get_cluster_map(),
            {fid: entry.added_to_scene for fid, entry in self._entries.items()},
            {fid: entry.visible for fid, entry in self._entries.items()},
        )

    def clear(self) -> None:
        """Clear all table rows and tracked neuron state."""
        self._reset_tag_actions()
        self.clear_annotation_filters()
        sorting_enabled = self._table.isSortingEnabled()
        signals_blocked = self._table.blockSignals(True)
        self._table.setSortingEnabled(False)
        try:
            self._table.clearContents()
            self._table.setRowCount(0)
            self._entries.clear()
        finally:
            self._table.setSortingEnabled(sorting_enabled)
            self._table.blockSignals(signals_blocked)

        self._refresh_preferred_height(visible_row_count=0)
        self.state_changed.emit()

    @project_change("cohort.retain")
    def retain_file_ids(
        self,
        file_ids: list[object] | tuple[object, ...],
    ) -> None:
        """Keep only the supplied neuron IDs while preserving survivor state."""
        keep_ids = set(file_ids)
        survivors = [
            entry
            for entry in self._entries_in_table_order()
            if entry.file_id in keep_ids
        ]
        self._replace_entries(survivors)

    @project_change("cohort.append")
    def append_file_ids(
        self,
        file_ids: Iterable[object],
    ) -> AppendSummary:
        """Append new ``file_id`` rows while preserving all existing state."""
        requested = list(dict.fromkeys(file_ids))
        existing_entries = self._entries_in_table_order()
        existing_ids = {entry.file_id for entry in existing_entries}
        already_present = tuple(
            file_id for file_id in requested if file_id in existing_ids
        )
        added_ids = tuple(
            file_id for file_id in requested if file_id not in existing_ids
        )
        if not added_ids:
            return AppendSummary(
                added_file_ids=(),
                already_present_file_ids=already_present,
            )

        selected_ids = self.get_selected_file_ids()
        palette = neuron_palette(len(existing_entries) + len(added_ids))
        new_entries: list[NeuronEntry] = []
        for offset, file_id in enumerate(added_ids, start=len(existing_entries)):
            color = palette[offset] if offset < len(palette) else list(GRAY_RGBA)
            new_entries.append(NeuronEntry(file_id=file_id, color=list(color)))

        self._replace_entries([*existing_entries, *new_entries])
        if selected_ids:
            self.select_file_ids(selected_ids)
        return AppendSummary(
            added_file_ids=added_ids,
            already_present_file_ids=already_present,
        )

    @project_change("annotations.update")
    def apply_metadata_updates(
        self,
        updates: Mapping[object, NeuronMetadataUpdate],
    ) -> MetadataUpdateSummary:
        """Apply group/tag changes to existing rows as one transaction."""
        if not updates:
            return MetadataUpdateSummary()
        row_map = self._file_id_to_row_map()
        string_ids = {str(file_id): file_id for file_id in self._entries}
        sorting_enabled = self._table.isSortingEnabled()
        signals_blocked = self._table.blockSignals(True)
        self._table.setSortingEnabled(False)
        updated: list[object] = []
        missing: list[object] = []
        try:
            for requested_id, update in updates.items():
                file_id = requested_id
                entry = self._entries.get(file_id)
                if entry is None:
                    resolved = string_ids.get(str(requested_id))
                    if resolved is not None:
                        file_id = resolved
                        entry = self._entries.get(resolved)
                if entry is None:
                    missing.append(requested_id)
                    continue

                retained_tags = list(entry.tags)
                if update.replace_tag_prefix is not None:
                    retained_tags = [
                        tag
                        for tag in retained_tags
                        if not str(tag).startswith(update.replace_tag_prefix)
                    ]
                if update.remove_tags:
                    removed = set(update.remove_tags)
                    retained_tags = [tag for tag in retained_tags if tag not in removed]
                entry.tags = tuple(
                    dict.fromkeys(
                        str(tag).strip()
                        for tag in (*retained_tags, *update.tags)
                        if str(tag).strip()
                    )
                )

                row = row_map.get(file_id)
                if row is not None:
                    self._set_text_cell(
                        row,
                        COL_TAGS,
                        self._tags_display(entry.tags),
                        editable=True,
                    )
                updated.append(file_id)
        finally:
            self._table.setSortingEnabled(sorting_enabled)
            self._table.blockSignals(signals_blocked)

        if updated:
            self._query_revision = self.__dict__.get("_query_revision", 0) + 1
            self.state_changed.emit()
        return MetadataUpdateSummary(
            updated_file_ids=tuple(updated),
            missing_file_ids=tuple(missing),
        )

    @project_change("cohort.remove")
    def remove_file_ids(
        self,
        file_ids: list[object] | tuple[object, ...],
    ) -> None:
        """Remove the supplied neuron IDs while preserving survivor state."""
        remove_ids = set(file_ids)
        survivors = [
            entry
            for entry in self._entries_in_table_order()
            if entry.file_id not in remove_ids
        ]
        self._replace_entries(survivors)

    def set_added_file_ids(self, file_ids_in_scene: set[object] | list[object]) -> None:
        """Set whether each neuron is currently added to the scene."""
        flags = added_flags(self._entries.keys(), file_ids_in_scene)
        row_map = self._file_id_to_row_map()

        sorting_enabled = self._table.isSortingEnabled()
        signals_blocked = self._table.blockSignals(True)
        self._table.setSortingEnabled(False)
        try:
            for file_id, added in flags.items():
                entry = self._entries.get(file_id)
                if entry is None:
                    continue

                entry.added_to_scene = added
                row = row_map.get(file_id)
                if row is not None:
                    self._set_added_cell(row, added)
        finally:
            self._table.setSortingEnabled(sorting_enabled)
            self._table.blockSignals(signals_blocked)
        self.state_changed.emit()

    @staticmethod
    def _normalized_heatmap_layer_names(layer_names: object) -> tuple[str, ...]:
        """Return layer names as a deduplicated display tuple."""
        if layer_names is None:
            return ()
        if isinstance(layer_names, (str, bytes)):
            raw_names = [layer_names]
        else:
            try:
                raw_names = list(layer_names)
            except TypeError:
                raw_names = [layer_names]

        names: list[str] = []
        seen: set[str] = set()
        for name in raw_names:
            display = str(name)
            if not display or display in seen:
                continue
            names.append(display)
            seen.add(display)
        return tuple(names)

    def set_heatmap_layers_by_file_id(
        self,
        heatmap_layers_by_file_id: Mapping[object, object],
    ) -> None:
        """Set Data-tab heatmap layer names for each neuron."""
        exact = {
            file_id: self._normalized_heatmap_layer_names(layer_names)
            for file_id, layer_names in heatmap_layers_by_file_id.items()
        }
        by_string = {
            str(file_id): layer_names for file_id, layer_names in exact.items()
        }
        row_map = self._file_id_to_row_map()

        sorting_enabled = self._table.isSortingEnabled()
        signals_blocked = self._table.blockSignals(True)
        self._table.setSortingEnabled(False)
        try:
            for file_id in self._entries:
                entry = self._entries.get(file_id)
                if entry is None:
                    continue

                layer_names = exact.get(file_id, by_string.get(str(file_id), ()))
                entry.heatmap_layer_names = layer_names
                row = row_map.get(file_id)
                if row is not None:
                    self._set_heatmap_cell(row, layer_names)
        finally:
            self._table.setSortingEnabled(sorting_enabled)
            self._table.blockSignals(signals_blocked)
        self.state_changed.emit()

    def available_cluster_ids(self) -> list[int]:
        """Return sorted unique cluster IDs in the table."""
        return cluster_ids_available(self.get_cluster_map())

    def has_unclustered_entries(self) -> bool:
        """Return whether any table row has no cluster assignment."""
        return has_unclustered_entries(self.get_cluster_map())

    def apply_cluster_filter(
        self,
        selection: ClusterFilterSelection | int | None,
    ) -> None:
        """Hide rows outside the selected cluster groups."""
        self.apply_filters(selection)

    def apply_filters(self, selection, heatmap_file_ids=None):
        """Translate explicit programmatic filters into visible query rules."""
        from ..neuron_table_ops import _coerce_cluster_selection

        selected = _coerce_cluster_selection(selection)
        condition = None
        if not selected.is_all:
            assignment = self._assignment_store.active
            if assignment is not None:
                values = tuple(
                    map(
                        str,
                        set(assignment.assignments.values())
                        if selected.all_clusters
                        else selected.cluster_ids,
                    )
                )
                if selected.include_unclustered:
                    values += ("unclustered",)
                condition = QueryCondition(
                    "cluster",
                    "in",
                    values,
                    assignment.assignment_id,
                    assignment.name,
                    "cluster_filter",
                )
        query = self.query().with_condition("cluster_filter", condition)
        condition = (
            None
            if heatmap_file_ids is None
            else QueryCondition(
                "files",
                "in",
                tuple(map(str, heatmap_file_ids)),
                description="Manual heatmap",
                key="heatmap_filter",
            )
        )
        self.set_query(query.with_condition("heatmap_filter", condition))

    def _render_query(self):
        before = self.get_selected_file_ids()
        matched = self.query_controller.evaluate(
            self.query_context(), revision=self.__dict__.get("_query_revision", 0)
        )
        for row, file_id in self._iter_rows_with_file_ids():
            self._table.setRowHidden(row, str(file_id) not in matched)
        self._refresh_preferred_height(visible_row_count=len(matched))
        self._filter_summary_label.setText(
            "Query invalid: " + self.query_controller.error
            if self.query_controller.error
            else f"Showing {len(matched):,} of {len(self._entries):,} neurons"
            + (" — No neurons match" if not matched and self._entries else "")
        )
        after = self.get_selected_file_ids()
        if before != after:
            self.selection_changed.emit(after)
        self._update_tag_action_controls()

    def commit_filter(self, name=None):
        """Commit metadata preview against every member of the active set."""
        from ..analysis.compound_query import CompoundQueryResult

        workflow = self.__dict__.get("_workflow")
        try:
            if workflow is None:
                raise ValueError("Open a project and select a saved set first.")
            name = workflow.validate_set_name(
                self.set_name_edit.text() if name is None else name
            )
            self.flush_query_edits()
            request = workflow.capture_query_request(
                self.query(), selected_set=True, name=name, bindings={"origin": "data_filter"}
            )
            members = tuple(
                sorted(QueryEvaluator(self.query_context()).evaluate(self.query()))
            )
            result = CompoundQueryResult(members, None, request.to_state(), {}, 0.0)
            item = workflow.publish_query_set(request, result)
            workflow.select_saved_set(item)
            return item
        except ValueError as exc:
            self._filter_summary_label.setText(str(exc))
            return None

    def _cluster_tag_source(self) -> tuple[str, dict[object, int | None]]:
        """Read the chosen column by assignment identity, independently of the active run."""
        assignment_id = self.cluster_tag_column_combo.currentData()
        if assignment_id is None:
            if self._assignment_sets():
                return "", {}
            return "Cluster", {
                fid: entry.cluster_id for fid, entry in self._entries.items()
            }
        assignment = self._assignment_store.get(assignment_id)
        if assignment is None:
            return "", {}
        return assignment.name, {
            file_id: assignment.label_for(file_id) for file_id in self._entries
        }

    def _refresh_cluster_tag_columns(self) -> None:
        """Keep column identities and cluster choices current as assignments change."""
        if "cluster_tag_column_combo" not in self.__dict__:
            return
        combo = self.cluster_tag_column_combo
        previous = combo.currentData()
        assignment_sets = self._assignment_sets()
        choices = [
            (
                f"{assignment.name} (active)"
                if assignment.assignment_id == self._active_assignment_id()
                else assignment.name,
                assignment.assignment_id,
            )
            for assignment in assignment_sets
        ] or [("Cluster", None)]
        blocked = combo.blockSignals(True)
        try:
            combo.clear()
            for title, assignment_id in choices:
                combo.addItem(title, assignment_id)
            index = combo.findData(previous)
            if index < 0:
                index = max(0, combo.findData(self._active_assignment_id()))
            combo.setCurrentIndex(index)
        finally:
            combo.blockSignals(blocked)
        if combo.currentData() != previous:
            self.cluster_tag_selector.set_selection(None, emit=False)
        self._refresh_cluster_tag_choices()

    def _on_cluster_tag_column_changed(self, _index: int) -> None:
        self.cluster_tag_selector.set_selection(None, emit=False)
        self._refresh_cluster_tag_choices()

    def _refresh_cluster_tag_choices(self) -> None:
        _name, labels = self._cluster_tag_source()
        counts = Counter(
            f"Cluster {label}" for label in labels.values() if label is not None
        )
        # Unlike annotation filters, stale membership choices must not carry
        # over to a different run or silently target a different cluster.
        self.cluster_tag_selector.set_selection(
            tuple(
                tag
                for tag in self.cluster_tag_selector.selected_tags()
                if tag in counts
            ),
            emit=False,
        )
        self.cluster_tag_selector.set_tag_options(counts, 0)
        self.cluster_tag_selector.setEnabled(bool(counts))
        self._update_tag_action_controls()

    def _cluster_tag_updates(self, file_ids) -> dict[object, NeuronMetadataUpdate]:
        selected = set(self.cluster_tag_selector.selected_tags())
        if not selected:
            return {}
        name, labels = self._cluster_tag_source()
        return {
            file_id: NeuronMetadataUpdate(tags=(f"{name}: Cluster {labels[file_id]}",))
            for file_id in file_ids
            if labels.get(file_id) is not None
            and f"Cluster {labels[file_id]}" in selected
        }

    def _cluster_tag_origin(self):
        name, labels = self._cluster_tag_source()
        selected = set(self.cluster_tag_selector.selected_tags())
        return {
            "origin": {
                "kind": "cluster_tags",
                "assignment_id": self.cluster_tag_column_combo.currentData(),
                "run_name": name,
                "cluster_ids": sorted(
                    {
                        int(label)
                        for label in labels.values()
                        if label is not None and f"Cluster {label}" in selected
                    }
                ),
                "scope": self.tag_action_scope.currentData(),
                "file_ids": list(map(str, self._tag_action_file_ids())),
                "template": "{name}: Cluster {cluster}",
            }
        }

    @project_change("annotations.cluster_tags", lambda self: self._cluster_tag_origin())
    def _tag_cluster_members(self) -> None:
        """Append a column-specific membership tag to each matching row in scope."""
        updates = self._cluster_tag_updates(self._tag_action_file_ids())
        if not updates:
            self._tag_action_status.setText(
                "Choose clusters with members in the tag action scope."
            )
            return
        summary = self.apply_metadata_updates(updates)
        self.show_metadata_columns()
        self._refresh_annotation_filters()
        self._tag_action_status.setText(
            f"Applied cluster membership tags to {summary.updated_count:,} neurons."
        )

    def _tag_action_file_ids(self):
        scope = self.tag_action_scope.currentData()
        if scope == "selected":
            return self.get_selected_file_ids()
        if scope == "table":
            return list(self._entries)
        return [
            file_id
            for row, file_id in self._iter_rows_with_file_ids()
            if not self._table.isRowHidden(row)
        ]

    def _update_tag_action_controls(self, *_args):
        if "delete_tags_button" not in self.__dict__:
            return
        self.add_tags_button.setEnabled(
            bool(self._normalise_tags(self.tag_entry_input.text()))
            and bool(self.get_selected_file_ids())
        )
        ids = self._tag_action_file_ids()
        tags = set(self.tag_action_selector.selected_tags())
        affected = [
            file_id for file_id in ids if tags.intersection(self._entries[file_id].tags)
        ]
        self.delete_tags_button.setEnabled(bool(affected))
        self.undo_tags_button.setEnabled(
            any(file_id in self._entries for file_id in self._deleted_tags_undo)
        )
        self.color_tags_button.setEnabled(bool(ids))
        self.set_tag_color_button.setEnabled(bool(ids))
        self._tag_action_preview.setText(
            f"Scope: {len(ids):,} neurons. {len(tags):,} checked tag(s); "
            f"deletion affects {len(affected):,} neurons."
        )
        updates = self._cluster_tag_updates(ids)
        self.tag_cluster_members_button.setEnabled(bool(updates))
        names = sorted(
            {update.tags[0] for update in updates.values()}, key=label_sort_key
        )
        self._cluster_tag_preview.setText(
            f"Will tag {len(updates):,} neurons in the tag action scope. "
            f"Tags: {'; '.join(names)}. Existing tags are kept."
            if updates
            else "Choose clusters to add '<clustering column>: Cluster <number>' tags "
            "to their members in the tag action scope. Tags record membership at "
            "the time of application."
        )

    def _reset_tag_actions(self):
        self._deleted_tags_undo = {}
        if "tag_action_selector" in self.__dict__:
            self.tag_action_selector.set_selection(None, emit=False)
        if "cluster_tag_selector" in self.__dict__:
            self.cluster_tag_selector.set_selection(None, emit=False)
        if "tag_entry_input" in self.__dict__:
            self.tag_entry_input.clear()
            self._add_tags_status.clear()
            self._add_tags_status.setVisible(False)
        legend = self.__dict__.get("_tag_color_legend")
        if legend is not None:
            legend.setVisible(False)
            legend.setRowCount(0)
            self._tag_action_status.clear()

    def _add_tags_to_selected_rows(self) -> None:
        """Append typed tags to the visible selection, preserving other fields."""
        tags = self._normalise_tags(self.tag_entry_input.text())
        file_ids = self.get_selected_file_ids()
        if not tags or not file_ids:
            return
        summary = self.apply_metadata_updates(
            {file_id: NeuronMetadataUpdate(tags=tags) for file_id in file_ids}
        )
        self.show_metadata_columns()
        self._refresh_annotation_filters()
        self._add_tags_status.setText(
            f"Applied tags to {summary.updated_count:,} selected row(s)."
        )
        self._add_tags_status.setVisible(True)

    @project_change("annotations.delete_tags")
    def _delete_checked_tags(self):
        selected = set(self.tag_action_selector.selected_tags())
        removed = {
            file_id: tuple(
                tag for tag in self._entries[file_id].tags if tag in selected
            )
            for file_id in self._tag_action_file_ids()
        }
        removed = {file_id: tags for file_id, tags in removed.items() if tags}
        if not removed:
            self._tag_action_status.setText(
                "Check tag names and choose a scope with matching neurons."
            )
            return
        self._deleted_tags_undo = removed
        self.apply_metadata_updates(
            {
                file_id: NeuronMetadataUpdate(remove_tags=tags)
                for file_id, tags in removed.items()
            }
        )
        self.show_metadata_columns()
        self._tag_action_status.setText(
            f"Deleted {sum(map(len, removed.values())):,} tag assignment(s) from "
            f"{len(removed):,} neurons. Undo Tag Deletion restores these tags."
        )
        self._refresh_annotation_filters()

    @project_change("annotations.undo")
    def _undo_tag_deletion(self):
        restored = {
            file_id: NeuronMetadataUpdate(tags=tags)
            for file_id, tags in self._deleted_tags_undo.items()
            if file_id in self._entries
        }
        self.apply_metadata_updates(restored)
        self._deleted_tags_undo = {}
        self._tag_action_status.setText(
            f"Restored deleted tags on {len(restored):,} neurons."
        )
        self._refresh_annotation_filters()

    def _color_by_tags(self):
        ids = self._tag_action_file_ids()
        if not ids:
            return
        colors, legend = tag_combination_colors(
            {file_id: entry.tags for file_id, entry in self._entries.items()}
        )
        self.update_colors({file_id: colors[file_id] for file_id in ids})
        counts = Counter(
            tuple(sorted(set(self._entries[file_id].tags), key=label_sort_key))
            for file_id in ids
        )
        self._tag_color_legend.setRowCount(len(counts))
        for row, group in enumerate(group for group in legend if group in counts):
            self._tag_color_legend.setItem(
                row, 0, QTableWidgetItem(" + ".join(group) if group else "No tags")
            )
            self._tag_color_legend.setItem(row, 1, QTableWidgetItem(str(counts[group])))
            swatch = QTableWidgetItem()
            swatch.setBackground(QColor.fromRgbF(*legend[group]))
            self._tag_color_legend.setItem(row, 2, swatch)
        self._tag_color_legend.setVisible(True)
        self._tag_action_status.setText(
            f"Applied tag-combination colors to {len(ids):,} neurons. Reapply after changing tags."
            + (
                f" The palette repeats beyond {MAX_DISTINCT_COLORS} tagged combinations."
                if len([group for group in legend if group]) > MAX_DISTINCT_COLORS
                else ""
            )
        )
        self.state_changed.emit()

    def _set_tag_scope_color(self):
        ids = self._tag_action_file_ids()
        if not ids:
            return
        chosen = QColorDialog.getColor(
            QColor.fromRgbF(*self._entries[ids[0]].color),
            self,
            "Choose Color for Tag Action Scope",
            QColorDialog.ShowAlphaChannel,
        )
        if not chosen.isValid():
            return
        rgba = [chosen.redF(), chosen.greenF(), chosen.blueF(), chosen.alphaF()]
        self.update_colors({file_id: rgba for file_id in ids})
        self._tag_color_legend.setVisible(False)
        self._tag_action_status.setText(
            f"Applied the chosen color to {len(ids):,} neurons."
        )
        self.state_changed.emit()

    def hide_all_not_in_cluster(
        self,
        selection: ClusterFilterSelection | int | None,
    ) -> None:
        """Set visibility off for neurons outside the selected cluster groups."""
        cluster_map = self.get_cluster_map()
        visibility = visibility_for_selected_cluster(cluster_map, selection)

        row_map = self._file_id_to_row_map()
        changed = False
        for file_id, visible in visibility.items():
            entry = self._entries.get(file_id)
            if entry is None:
                continue
            if entry.visible != visible:
                changed = True
            entry.visible = visible
            row = row_map.get(file_id)
            if row is not None:
                self._update_visibility_checkbox(row, visible)

        if changed:
            self.visibility_changed.emit(self.get_visibility_map())
            self.state_changed.emit()

    def set_all_visible(self) -> None:
        """Set visibility on for all neurons."""
        row_map = self._file_id_to_row_map()
        changed = False
        for file_id, entry in self._entries.items():
            if not entry.visible:
                changed = True
            entry.visible = True
            row = row_map.get(file_id)
            if row is not None:
                self._update_visibility_checkbox(row, True)

        if changed:
            self.visibility_changed.emit(self.get_visibility_map())
            self.state_changed.emit()

    def recolor_cluster_distinct(
        self,
        selection: ClusterFilterSelection | int | None,
        gray_others: bool = True,
    ) -> None:
        """Recolor selected groups distinctly; optionally gray non-selected."""
        cluster_map = self.get_cluster_map()
        updates = recolor_cluster_distinct(
            cluster_map, selection, gray_others=gray_others
        )
        if not updates:
            return

        row_map = self._file_id_to_row_map()
        changed: dict[str, list[float]] = {}
        for file_id, rgba in updates.items():
            entry = self._entries.get(file_id)
            if entry is None:
                continue
            if list(entry.color) == list(rgba):
                continue
            entry.color = list(rgba)
            row = row_map.get(file_id)
            if row is not None:
                self._update_color_swatch(file_id)
            changed[file_id] = list(rgba)

        if changed:
            self.colors_changed.emit(changed)

    def sort_by_cluster(self) -> None:
        """Sort rows by ascending numeric cluster assignment."""
        self._table.sortByColumn(self._cluster_column(), Qt.AscendingOrder)

    def update_cluster_assignments(self, result: ClusterResult) -> None:
        """Update the Cluster column from a ClusterResult.

        Parameters
        ----------
        result : ClusterResult
            Clustering result containing neuron_ids and labels.
        """
        store = self.__dict__.get("_assignment_store")
        if store is not None and store.active is not None:
            if store.active.runtime_result is not result:
                raise ValueError(
                    "Publish a named clustering assignment before updating the table."
                )
            self.refresh_cluster_assignments()
            return

        row_map = self._file_id_to_row_map()
        row_map_by_string = {str(file_id): row for file_id, row in row_map.items()}
        entries_by_string = {
            str(file_id): entry for file_id, entry in self._entries.items()
        }

        sorting_enabled = self._table.isSortingEnabled()
        self._table.setSortingEnabled(False)
        try:
            for neuron_id in getattr(result, "unassigned_neuron_ids", []) or []:
                entry = self._entries.get(neuron_id)
                if entry is None:
                    entry = entries_by_string.get(str(neuron_id))
                if entry is None:
                    continue
                entry.cluster_id = None
                row = row_map.get(neuron_id, row_map_by_string.get(str(neuron_id)))
                if row is not None:
                    self._set_cluster_cell(row, entry.cluster_id)

            for neuron_id, label in zip(result.neuron_ids, result.labels):
                entry = self._entries.get(neuron_id)
                if entry is None:
                    entry = entries_by_string.get(str(neuron_id))
                if entry is None:
                    continue
                entry.cluster_id = int(label)
                row = row_map.get(neuron_id, row_map_by_string.get(str(neuron_id)))
                if row is not None:
                    self._set_cluster_cell(row, entry.cluster_id)
        finally:
            self._table.setSortingEnabled(sorting_enabled)
        self.state_changed.emit()

    def select_file_ids(self, file_ids: list[str]) -> None:
        """Programmatically select table rows matching *file_ids*.

        Temporarily blocks the ``selection_changed`` signal to avoid
        feedback loops (e.g. soma click → table select → signal → …).
        """
        row_map = self._file_id_to_row_map()
        selected_rows: list[int] = []
        seen_file_ids: set[object] = set()
        for fid in file_ids:
            if fid in seen_file_ids:
                continue
            seen_file_ids.add(fid)

            row = row_map.get(fid)
            if row is not None and not self._table.isRowHidden(row):
                selected_rows.append(row)

        selection_model = self._table.selectionModel()
        selection = QItemSelection()
        model = self._table.model()
        last_column = max(self._table.columnCount() - 1, 0)
        for row in selected_rows:
            selection.select(
                model.index(row, 0),
                model.index(row, last_column),
            )

        previous_blocked = self._table.blockSignals(True)
        try:
            if selection_model is None or not selected_rows:
                self._table.clearSelection()
            else:
                selection_model.select(
                    selection,
                    QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
                )
        finally:
            self._table.blockSignals(previous_blocked)
        # Emit once after all rows are selected
        self.selection_changed.emit(self.get_selected_file_ids())

    def update_colors(
        self,
        color_map: dict[str, list[float]],
        *,
        emit_signal: bool = True,
    ) -> None:
        """Batch-update neuron colors from a color map.

        Emits a single ``colors_changed`` signal at the end when requested.

        Parameters
        ----------
        color_map : dict[str, list[float]]
            Mapping of file_id to RGBA color.
        """
        row_map = self._file_id_to_row_map()
        sorting_enabled = self._table.isSortingEnabled()
        self._table.setSortingEnabled(False)
        changed = {}
        try:
            for file_id, rgba in color_map.items():
                entry = self._entries.get(file_id)
                if entry is None:
                    continue
                new_color = list(rgba)
                if list(entry.color) == new_color:
                    continue
                entry.color = new_color
                row = row_map.get(file_id)
                if row is not None:
                    self._update_color_swatch_for_row(row, entry.color)
                changed[file_id] = list(entry.color)
        finally:
            self._table.setSortingEnabled(sorting_enabled)

        if emit_signal and changed:
            self.colors_changed.emit(changed)
