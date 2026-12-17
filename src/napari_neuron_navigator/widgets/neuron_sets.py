"""Named live-set controls for the Data table's Sets view."""

from __future__ import annotations

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..neuron_query import QueryContext, QueryEvaluator
from ..neuron_sets import NeuronSetStore
from .set_name import request_set_name


class NeuronSetsWidget(QWidget):
    changed = Signal()
    heatmap_requested = Signal(object)

    def __init__(self, table):
        super().__init__(table)
        self.table = table
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Recall Set loads its neurons and keeps current tags, notes, and clustering. "
            "Regenerate Set replays historical inputs and destructively restores historical annotations. "
            "Membership edits and set operations automatically save new sets."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        row = QHBoxLayout()
        self.name_edit = table.set_name_edit
        self.create_button = QPushButton("Create New Set")
        self.create_button.setEnabled(False)
        self.name_edit.textChanged.connect(
            lambda text: self.create_button.setEnabled(bool(text.strip()))
        )
        self.create_button.clicked.connect(self.create_set)
        row.addWidget(self.create_button)
        layout.addLayout(row)
        self.summary_table = QTableWidget(0, 4)
        self.summary_table.setHorizontalHeaderLabels(
            ["Set", "Neurons", "Saved query", "Verification"]
        )
        self.summary_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.summary_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.summary_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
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
            ("Regenerate Set — Restore Historical Annotations", self.rebuild_set),
            ("Visualize Set Lineage", self.visualize_lineage),
        ):
            button = QPushButton(title)
            button.clicked.connect(callback)
            recipe_row.addWidget(button)
        layout.addLayout(recipe_row)
        actions = (
            ("Show Members", self.show_members),
            ("Load Query", self.load_rule),
            ("Create Set Heatmap", self.create_heatmap),
            ("Rename Set…", self.rename_set),
            ("Delete Set", self.delete_set),
            ("Add Neurons / Create Child Set", self.add_neurons),
        )
        for group in (actions[:3], actions[3:]):
            row = QHBoxLayout()
            for text, callback in group:
                button = QPushButton(text)
                button.clicked.connect(callback)
                row.addWidget(button)
            layout.addLayout(row)
        row = QHBoxLayout()
        for title, callback in [
            ("Union Sets / Create Set", lambda: self.combine_sets("union")),
            ("Intersect Sets / Create Set", lambda: self.combine_sets("intersection")),
            ("Subtract Sets / Create Set", lambda: self.combine_sets("difference")),
        ]:
            button = QPushButton(title)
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
                    status = (
                        workflow.store.recipe_status(item.recipe["operation_id"])
                        .replace("_", " ")
                        .capitalize()
                    )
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
            if workflow and workflow.store:
                name = workflow.validate_set_name(self.name_edit.text())
                item = self.table.commit_filter(name)
                if item is None:
                    self.status.setText(
                        "Select a saved set and a valid metadata filter before creating a new set."
                    )
                    return
                self.changed.emit()
                self.status.setText(f"Saved new set {item.name!r}.")
                return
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

    def rename_set(self):
        from qtpy.QtWidgets import QInputDialog

        item = self._definition(self.selected_id())
        if item:
            name, accepted = QInputDialog.getText(
                self, "Rename Set", "Set name:", text=item.name
            )
            if accepted:
                try:
                    self.table._workflow.rename_saved_set(item, name)
                    self.changed.emit()
                except ValueError as exc:
                    self.status.setText(str(exc))

    def visualize_lineage(self):
        item = self._definition(self.selected_id())
        owner = self.table.__dict__.get("_recipe_owner")
        if owner:
            owner._show_provenance(
                item.recipe if item else None, history=True, lineage_set=item
            )

    def combine_sets(self, operation):
        identities = [
            self.summary_table.item(index.row(), 0).data(Qt.UserRole)
            for index in sorted(
                self.summary_table.selectionModel().selectedRows(), key=lambda i: i.row()
            )
        ]
        try:
            flow = self.table._workflow
            items = [self._definition(identity) for identity in identities]
            if operation == "difference":
                from qtpy.QtWidgets import QInputDialog

                if len(items) != 2:
                    raise ValueError("Select exactly two sets to subtract (A − B).")
                if any(item is None for item in items):
                    raise ValueError("A selected set is unavailable. Refresh the list.")
                directions = [
                    f"{items[0].name} − {items[1].name}",
                    f"{items[1].name} − {items[0].name}",
                ]
                direction, accepted = QInputDialog.getItem(
                    self,
                    "Subtract Sets",
                    "A − B keeps members of A that are absent from B.\n"
                    "Choose the subtraction direction:",
                    directions,
                    0,
                    False,
                )
                if not accepted:
                    return
                if direction == directions[1]:
                    items.reverse()
            if len(items) < 2:
                raise ValueError("Select at least two sets to combine.")
            name = request_set_name(self, flow)
            if name is None:
                return
            result = flow.combine_saved_sets(items, operation=operation, name=name)
            flow.select_saved_set(result)
            self.changed.emit()
            count = len(result.members)
            self.status.setText(
                f"Saved new set {result.name!r} with {count} neuron{'s' if count != 1 else ''}."
            )
        except (ValueError, AttributeError) as exc:
            self.status.setText(str(exc))

    def add_neurons(self):
        from ..db import NeuronDatabase
        from .neuron_picker import NeuronPickerDialog

        item = self._definition(self.selected_id())
        owner = self.table.__dict__.get("_recipe_owner")
        if item is None or owner is None:
            self.status.setText("Select a saved set first.")
            return
        flow = self.table._workflow
        name = request_set_name(self, flow)
        if name is None:
            return
        path = flow.store.data["sources"][item.recipe["source_id"]]["path"]

        def read_catalog(_progress, cancelled):
            with NeuronDatabase(path) as database:
                return database.get_neuron_catalog()

        def choose(catalog):
            dialog = NeuronPickerDialog(catalog, self)
            if dialog.exec() == dialog.Accepted:
                try:
                    result = flow.edit_set_members(
                        item, dialog.selected_file_ids(), operation="add", name=name
                    )
                    flow.select_saved_set(result)
                    self.changed.emit()
                except ValueError as exc:
                    self.status.setText(str(exc))

        owner._run_recipe_task("Reading source neuron catalog", read_catalog, choose)

    def delete_set(self):
        if self.selected_id():
            workflow = self.table.__dict__.get("_workflow")
            if workflow:
                try:
                    active = workflow.active_set()
                    if active and active.set_id == self.selected_id():
                        raise ValueError(
                            "Recall another saved set before deleting the set displayed in Data."
                        )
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
            owner = self.table.__dict__.get("_recipe_owner")
            if owner:
                owner._query_panel.editor.set_query(item.rule, emit=True)
                for index in range(owner._tabs.count()):
                    if owner._tabs.tabText(index) == "Query":
                        owner._tabs.setCurrentIndex(index)
                owner._query_panel.status.setText(
                    "Loaded query. Run Query uses current annotations and saves a new set."
                )
            else:
                self.table.set_annotation_rule(item.rule)

    def show_members(self):
        if self.table.__dict__.get("_workflow"):
            self.recall_set()
            return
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
        if item.members is not None:
            self.heatmap_requested.emit(
                {**item.to_state(), "file_ids": list(item.members)}
            )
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
