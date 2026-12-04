"""Named live-set controls for the Data table's Sets view."""

from __future__ import annotations

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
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

from ..neuron_query import QueryContext, QueryEvaluator
from ..neuron_sets import NeuronSetStore


class NeuronSetsWidget(QWidget):
    changed = Signal()
    heatmap_requested = Signal(object)

    def __init__(self, table):
        super().__init__(table)
        self.table = table
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Sets save an immutable recipe revision: source Parquet, cohort queries, "
            "annotations, clustering and final query. Recall restores that version; "
            "Rebuild from Source reruns and verifies its computations."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Set name")
        row.addWidget(self.name_edit)
        self.create_button = QPushButton("Create Set from Query")
        self.create_button.clicked.connect(self.create_set)
        row.addWidget(self.create_button)
        layout.addLayout(row)
        self.summary_table = QTableWidget(0, 4)
        self.summary_table.setHorizontalHeaderLabels(["Set", "Neurons", "Saved query", "Verification"])
        self.summary_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.summary_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.summary_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.summary_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.Stretch
        )
        self.summary_table.setMaximumHeight(180)
        self.summary_table.itemSelectionChanged.connect(self._selection_changed)
        layout.addWidget(self.summary_table)
        self.revision_combo = QComboBox()
        layout.addWidget(self.revision_combo)
        recipe_row = QHBoxLayout()
        for title, callback in (
            ("Recall Set", self.recall_set),
            ("View Provenance", self.view_provenance),
            ("Rebuild from Source", self.rebuild_set),
        ):
            button = QPushButton(title)
            button.clicked.connect(callback)
            recipe_row.addWidget(button)
        layout.addLayout(recipe_row)
        actions = (
            ("Show Members", self.show_members),
            ("Load Query", self.load_rule),
            ("Create Set Heatmap", self.create_heatmap),
            ("Update Set from Query", self.update_set),
            ("Delete Set", self.delete_set),
        )
        for group in (actions[:3], actions[3:]):
            row = QHBoxLayout()
            for text, callback in group:
                button = QPushButton(text)
                button.clicked.connect(callback)
                row.addWidget(button)
            layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def selected_id(self):
        row = self.summary_table.currentRow()
        item = self.summary_table.item(row, 0) if row >= 0 else None
        return item.data(Qt.UserRole) if item else None

    def _selection_changed(self):
        item = self._definition(self.selected_id())
        if item:
            self.name_edit.setText(item.name)
            self.revision_combo.clear()
            self.revision_combo.addItem(
                "Current saved revision"
                if item.recipe
                else "Legacy live set (history incomplete)",
                None,
            )
            for index, revision in reversed(list(enumerate(item.revisions, 1))):
                self.revision_combo.addItem(
                    f"Revision {index}: {revision['name']}", revision
                )

    def refresh(self):
        selected = self.selected_id()
        items = self._definitions().sets()
        blocked = self.summary_table.blockSignals(True)
        try:
            self.summary_table.setRowCount(len(items))
            for row, item in enumerate(items):
                workflow = self.table.__dict__.get("_workflow")
                status = "Legacy live set" if item.recipe is None else "Not verified"
                if item.recipe and not item.recipe.get("history_complete", True):
                    status = "Incomplete history"
                elif item.recipe and workflow and workflow.store:
                    status = workflow.store.recipe_status(item.recipe["operation_id"]).replace("_", " ").capitalize()
                self.summary_table.setItem(row, 3, QTableWidgetItem(status))
                name = QTableWidgetItem(item.name)
                name.setToolTip(item.name)
                name.setData(Qt.UserRole, item.set_id)
                self.summary_table.setItem(row, 0, name)
                try:
                    count = str(
                        len(item.members)
                        if item.members is not None
                        else len(self.table.set_members(item.set_id))
                    )
                except ValueError as exc:
                    count = "Invalid query"
                    self.status.setText(str(exc))
                self.summary_table.setItem(row, 1, QTableWidgetItem(count))
                self.summary_table.setItem(
                    row,
                    2,
                    QTableWidgetItem(
                        item.query.description(self.table.query_context())
                    ),
                )
                if selected == item.set_id:
                    self.summary_table.selectRow(row)
        finally:
            self.summary_table.blockSignals(blocked)

    def _save(self, set_id=None):
        try:
            self.table.flush_query_edits()
            workflow = self.table.__dict__.get("_workflow")
            save = (
                workflow.save_set
                if workflow
                else lambda sets, *args, **kwargs: sets.save(*args, **kwargs)
            )
            item = save(
                self.table.neuron_sets,
                self.name_edit.text(),
                self.table.query(),
                set_id=set_id,
                context=self.table.query_context(),
            )
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.changed.emit()
        for row in range(self.summary_table.rowCount()):
            if self.summary_table.item(row, 0).data(Qt.UserRole) == item.set_id:
                self.summary_table.selectRow(row)
        self.status.setText(
            f"Saved {'recipe revision' if item.recipe else 'legacy live set'} {item.name!r}."
        )
        self._selection_changed()

    def _definitions(self):
        """Show the latest catalog without replacing historical query inputs."""
        workflow = self.table.__dict__.get("_workflow")
        if workflow is None or workflow.store is None:
            return self.table.neuron_sets
        definitions = NeuronSetStore()
        definitions.load_state(workflow.store.data["saved_sets"])
        for item in self.table.neuron_sets.sets():
            if item.recipe is None and definitions.get(item.set_id) is None:
                definitions._sets[item.set_id] = item
        return definitions

    def _definition(self, set_id):
        return self._definitions().get(set_id)

    def create_set(self):
        self._save()

    def update_set(self):
        if self.selected_id():
            self._save(self.selected_id())
        else:
            self.status.setText("Select a set to update.")

    def delete_set(self):
        if self.selected_id():
            workflow = self.table.__dict__.get("_workflow")
            if workflow:
                try:
                    with workflow.change("set.delete", {"set_id": self.selected_id()}):
                        self.table.neuron_sets.remove(self.selected_id())
                except ValueError as exc:
                    self.status.setText(str(exc))
                    return
            else:
                self.table.neuron_sets.remove(self.selected_id())
            self.changed.emit()

    def _recipe_action(self, action):
        item = self._definition(self.selected_id())
        owner = self.table.__dict__.get("_recipe_owner")
        if item is None or owner is None:
            self.status.setText("Select a set in an open recipe project first.")
            return
        revision = self.revision_combo.currentData()
        if action == "history":
            binding = revision["recipe"] if revision else item.recipe
            if not binding:
                self.status.setText(
                    "This legacy live set has incomplete history. Save a new revision first."
                )
                return
            owner._show_provenance(binding)
        else:
            owner._recall_recipe_set(
                item, rebuild=action == "rebuild", revision=revision
            )

    def recall_set(self):
        self._recipe_action("recall")

    def rebuild_set(self):
        self._recipe_action("rebuild")

    def view_provenance(self):
        self._recipe_action("history")

    def load_rule(self):
        item = self._definition(self.selected_id())
        if item:
            self.table.set_annotation_rule(item.rule)

    def show_members(self):
        item = self._definition(self.selected_id())
        if item:
            workflow = self.table.__dict__.get("_workflow")
            if workflow:
                try:
                    with workflow.change(
                        "data.set_reference", {"set": item.to_state()}
                    ):
                        self.table.neuron_sets._sets[item.set_id] = item
                        self.table.show_set_members(item.set_id)
                except ValueError as exc:
                    self.status.setText(str(exc))
            else:
                self.table.show_set_members(item.set_id)

    def create_heatmap(self):
        item = self._definition(self.selected_id())
        if item is None:
            self.status.setText("Select a set first.")
            return
        try:
            context = self.table.query_context()
            candidates = {
                entry.set_id: entry for entry in self.table.neuron_sets.sets()
            }
            candidates[item.set_id] = item
            members = tuple(
                sorted(
                    QueryEvaluator(
                        QueryContext(
                            context.entries,
                            context.assignments,
                            candidates,
                            context.metadata,
                            context.source_id,
                        )
                    ).set_members(item.set_id)
                )
            )
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        if not members:
            self.status.setText("The selected set has no neurons in Data.")
            return
        self.heatmap_requested.emit({**item.to_state(), "file_ids": list(members)})
