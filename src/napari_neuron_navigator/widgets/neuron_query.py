"""Structured Data queries and persistent checkable column/value pickers."""

from __future__ import annotations

from dataclasses import replace

from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ..neuron_query import SEARCH_FIELDS, NeuronQuery, QueryCondition, QueryGroup


class MultiSelect(QPushButton):
    """Check multiple values without closing the searchable dropdown."""

    selection_changed = Signal(object)
    unrestricted_requested = Signal()

    def __init__(self, title="Values", parent=None):
        super().__init__(parent)
        self.title = title
        self._selected = ()
        self._options = []
        self._aggregate = False
        self._updating = False
        self.setMinimumSize(160, 36)
        self.setStyleSheet(
            "QPushButton { font-weight: 600; padding: 6px 24px 6px 12px; }"
        )
        menu = QMenu(self)
        content = QWidget()
        layout = QVBoxLayout(content)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find values…")
        self.search.setAccessibleName(f"Find {title.lower()}")
        layout.addWidget(self.search)
        self.items = QListWidget()
        self.items.setMinimumWidth(210)
        self.items.setMaximumHeight(240)
        layout.addWidget(self.items)
        action = QWidgetAction(menu)
        action.setDefaultWidget(content)
        menu.addAction(action)
        self.all_neurons_action = menu.addAction("All neurons")
        self.all_neurons_action.setVisible(False)
        self.all_neurons_action.triggered.connect(self.unrestricted_requested)
        self.setMenu(menu)
        self.items.itemChanged.connect(self._changed)
        self.search.textChanged.connect(self._filter)
        self._display()

    def selection(self):
        return self._selected

    def set_selection(self, values, *, emit=False):
        self._selected = tuple(dict.fromkeys(map(str, values)))
        self.set_options(self._options, aggregate=self._aggregate)
        if emit:
            self.selection_changed.emit(self._selected)

    def set_options(self, options, *, aggregate=False, retain_missing=True):
        self._options = [(str(value), str(text)) for value, text in options]
        self._aggregate = aggregate
        choices = list(self._options)
        known = {value for value, _ in choices}
        if retain_missing:
            choices.extend(
                (v, f"{v} (unavailable)") for v in self._selected if v not in known
            )
        else:
            self._selected = tuple(v for v in self._selected if v in known)
        self._updating = True
        try:
            self.items.clear()
            if aggregate:
                assigned = known - {"unclustered"}
                choices.insert(0, ("__all_clusters__", "All clusters"))
            for value, text in choices:
                item = QListWidgetItem(text, self.items)
                item.setData(Qt.UserRole, value)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                selected = (
                    bool(assigned) and assigned <= set(self._selected)
                    if value == "__all_clusters__"
                    else value in self._selected
                )
                item.setCheckState(Qt.Checked if selected else Qt.Unchecked)
            self.all_neurons_action.setVisible(aggregate)
        finally:
            self._updating = False
        self._filter(self.search.text())
        self._display()

    def _changed(self, item):
        if self._updating:
            return
        value = item.data(Qt.UserRole)
        selected = set(self._selected)
        values = (
            {v for v, _ in self._options if v != "unclustered"}
            if value == "__all_clusters__"
            else {value}
        )
        if item.checkState() == Qt.Checked:
            selected.update(values)
        else:
            selected.difference_update(values)
        self._selected = tuple(sorted(selected))
        self.set_options(self._options, aggregate=self._aggregate)
        self.selection_changed.emit(self._selected)

    def _filter(self, text):
        for index in range(self.items.count()):
            item = self.items.item(index)
            item.setHidden(text.casefold() not in item.text().casefold())

    def _display(self):
        names = dict(self._options)
        if self.title == "Columns":
            text = f"Columns ({len(self._selected)})"
        else:
            text = ", ".join(names.get(v, v) for v in self._selected[:2])
            if len(self._selected) > 2:
                text += f" +{len(self._selected) - 2}"
            text = text or "Choose values"
        self.setText(text)
        self.setToolTip(
            ", ".join(names.get(v, v) for v in self._selected) or "No values selected"
        )
        self.setAccessibleName(f"{self.title}: {len(self._selected)} selected")


_FIELDS = [
    ("tags", "Tags"),
    ("tag_count", "Tag count"),
    ("cluster", "Cluster"),
    ("set", "Set"),
    ("files", "Manual heatmap membership"),
]
_OPS = {
    "tags": [
        ("any", "Has any"),
        ("all", "Has all"),
        ("exact", "Has exactly"),
        ("none", "Has none"),
        ("empty", "Is empty"),
    ],
    "tag_count": [("eq", "Equals"), ("ge", "At least"), ("le", "At most")],
    "cluster": [
        ("in", "Is one of"),
        ("not_in", "Is not one of"),
        ("assigned", "Is assigned"),
        ("unclustered", "Is unclustered"),
    ],
    "set": [("in", "Is in any"), ("not_in", "Is in none")],
    "files": [("in", "Is in"), ("not_in", "Is not in")],
}


class QueryRuleWidget(QWidget):
    changed = Signal()
    remove_requested = Signal()
    duplicate_requested = Signal()

    def __init__(self, condition, catalog, parent=None):
        super().__init__(parent)
        self.condition = condition
        self.catalog = catalog
        self._updating = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.field_combo = QComboBox()
        self.field_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.field_combo.setMinimumContentsLength(6)
        for value, title in _FIELDS:
            self.field_combo.addItem(title, value)
        if self.field_combo.findData(condition.field) < 0:
            self.field_combo.addItem(f"Unsupported: {condition.field}", condition.field)
        self.field_combo.setCurrentIndex(self.field_combo.findData(condition.field))
        self.field_combo.setAccessibleName("Query field")
        self.operator_combo = QComboBox()
        self.operator_combo.setAccessibleName("Query condition")
        self.remove_button = QPushButton("Remove")
        duplicate = QPushButton("Duplicate")
        duplicate.clicked.connect(self.duplicate_requested)
        self.remove_button.clicked.connect(self.remove_requested)
        row.addWidget(self.field_combo, 1)
        row.addWidget(self.operator_combo, 1)
        row.addWidget(self.remove_button)
        row.addWidget(duplicate)
        layout.addLayout(row)
        values = QHBoxLayout()
        self.source_combo = QComboBox()
        self.source_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.source_combo.setMinimumContentsLength(8)
        self.source_combo.setAccessibleName("Clustering run or heatmap source")
        self.value_selector = MultiSelect()
        self.count = QSpinBox()
        self.count.setRange(0, 1000000)
        values.addWidget(self.source_combo, 1)
        values.addWidget(self.value_selector, 1)
        values.addWidget(self.count, 1)
        self.snapshot_hint = QLabel()
        self.snapshot_hint.setWordWrap(True)
        values.addWidget(self.snapshot_hint, 1)
        layout.addLayout(values)
        self.field_combo.currentIndexChanged.connect(self._field_changed)
        self.operator_combo.currentIndexChanged.connect(self._operator_changed)
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        self.value_selector.selection_changed.connect(self._values_changed)
        self.value_selector.unrestricted_requested.connect(self.remove_requested)
        self.count.valueChanged.connect(self._count_changed)
        self.refresh(catalog)

    def refresh(self, catalog):
        self.catalog = catalog
        self._updating = True
        try:
            rule = self.condition
            self.operator_combo.clear()
            ops = _OPS.get(
                rule.field, [(rule.operator, f"Unsupported: {rule.operator}")]
            )
            for value, title in ops:
                self.operator_combo.addItem(title, value)
            index = self.operator_combo.findData(rule.operator)
            if index < 0:
                self.operator_combo.addItem(
                    f"Unsupported: {rule.operator}", rule.operator
                )
                index = self.operator_combo.count() - 1
            self.operator_combo.setCurrentIndex(index)
            self.source_combo.clear()
            sources = (
                catalog.get("assignments", ())
                if rule.field == "cluster"
                else catalog.get("heatmaps", ())
            )
            self.source_combo.addItem("Choose a source…", "")
            for identity, name in sources:
                self.source_combo.addItem(name, identity)
            if rule.source_id and self.source_combo.findData(rule.source_id) < 0:
                self.source_combo.addItem(
                    f"{rule.description or rule.source_id} (unavailable)",
                    rule.source_id,
                )
            self.source_combo.setCurrentIndex(
                max(0, self.source_combo.findData(rule.source_id))
            )
            options = (
                catalog.get("tags", ())
                if rule.field == "tags"
                else catalog.get("sets", ())
                if rule.field == "set"
                else catalog.get("clusters", {}).get(rule.source_id, ())
            )
            self.value_selector.set_selection(rule.values)
            self.value_selector.set_options(options, aggregate=rule.field == "cluster")
            self.source_combo.setVisible(rule.field in {"cluster", "files"})
            self.value_selector.setVisible(
                rule.field in {"tags", "set", "cluster"}
                and rule.operator not in {"empty", "assigned", "unclustered"}
            )
            self.count.setVisible(rule.field == "tag_count")
            self.count.setValue(
                int(rule.values[0])
                if rule.field == "tag_count"
                and rule.values
                and rule.values[0].isdigit()
                else 0
            )
            self.snapshot_hint.setVisible(rule.field == "files")
            self.snapshot_hint.setText(
                f"{len(rule.values):,} source neurons (snapshot)"
            )
        finally:
            self._updating = False

    def _field_changed(self):
        if self._updating:
            return
        field = self.field_combo.currentData()
        self.condition = QueryCondition(
            field, _OPS[field][0][0], ("0",) if field == "tag_count" else ()
        )
        self.refresh(self.catalog)
        self.changed.emit()

    def _operator_changed(self):
        if not self._updating:
            self.condition = replace(
                self.condition, operator=self.operator_combo.currentData()
            )
            self.refresh(self.catalog)
            self.changed.emit()

    def _source_changed(self):
        if self._updating:
            return
        source = self.source_combo.currentData()
        values = (
            self.catalog.get("heatmap_ids", {}).get(source, ())
            if self.condition.field == "files"
            else ()
        )
        self.condition = replace(
            self.condition,
            source_id=source,
            values=tuple(values),
            description=self.source_combo.currentText(),
        )
        self.refresh(self.catalog)
        self.changed.emit()

    def _values_changed(self, values):
        if not self._updating:
            self.condition = replace(self.condition, values=tuple(values))
            self.changed.emit()

    def _count_changed(self, value):
        if not self._updating:
            self.condition = replace(self.condition, values=(str(value),))
            self.changed.emit()


class QueryGroupWidget(QGroupBox):
    changed = Signal()
    remove_requested = Signal()
    duplicate_requested = Signal()

    def __init__(self, group, catalog, parent=None, *, root=False):
        super().__init__(parent)
        self.catalog = catalog
        self._root = root
        self.children_editors = []
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Match"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("All rules (AND)", "all")
        self.mode_combo.addItem("Any rule (OR)", "any")
        if self.mode_combo.findData(group.mode) < 0:
            self.mode_combo.addItem(f"Unsupported: {group.mode}", group.mode)
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(group.mode)))
        row.addWidget(self.mode_combo, 1)
        self.negated = QCheckBox("NOT group")
        self.negated.setChecked(group.negated)
        self.negated.setEnabled(bool(group.children) or not root)
        self.negated.toggled.connect(self.changed)
        row.addWidget(self.negated)
        self.add_rule_button = QPushButton("Add rule")
        self.add_group_button = QPushButton("Add group")
        row.addWidget(self.add_rule_button)
        row.addWidget(self.add_group_button)
        if not root:
            duplicate = QPushButton("Duplicate group")
            duplicate.clicked.connect(self.duplicate_requested)
            row.addWidget(duplicate)
            remove = QPushButton("Remove group")
            remove.clicked.connect(self.remove_requested)
            row.addWidget(remove)
        layout.addLayout(row)
        self.rows = QVBoxLayout()
        layout.addLayout(self.rows)
        for child in group.children:
            self.add_node(child, emit=False)
        self.mode_combo.currentIndexChanged.connect(self.changed)
        self.add_rule_button.clicked.connect(
            lambda: self.add_node(QueryCondition("tags", "any"))
        )
        self.add_group_button.clicked.connect(lambda: self.add_node(QueryGroup()))

    def add_node(self, node, *, emit=True):
        editor = (
            QueryGroupWidget(node, self.catalog, self)
            if isinstance(node, QueryGroup)
            else self.catalog.get("condition_factory", QueryRuleWidget)(
                node, self.catalog, self
            )
        )
        self.children_editors.append(editor)
        self.negated.setEnabled(True)
        self.rows.addWidget(editor)
        editor.changed.connect(self.changed)
        editor.remove_requested.connect(lambda: self._remove(editor))
        editor.duplicate_requested.connect(
            lambda: self.add_node(
                editor.node()
                if isinstance(editor, QueryGroupWidget)
                else editor.condition
            )
        )
        if emit:
            self.changed.emit()

    def _remove(self, editor):
        self.children_editors.remove(editor)
        self.rows.removeWidget(editor)
        editor.setParent(None)
        editor.deleteLater()
        if not self.children_editors and self._root:
            self.negated.setChecked(False)
            self.negated.setEnabled(False)
        self.changed.emit()

    def node(self):
        return QueryGroup(
            self.mode_combo.currentData(),
            tuple(
                e.node() if isinstance(e, QueryGroupWidget) else e.condition
                for e in self.children_editors
            ),
            self.negated.isChecked(),
        )

    def refresh(self, catalog):
        self.catalog = catalog
        for editor in self.children_editors:
            editor.refresh(catalog)


class NeuronQueryWidget(QWidget):
    query_changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.catalog = {}
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        options = QHBoxLayout()
        search_label = QLabel("Search in:")
        options.addWidget(search_label)
        self.search_field = QComboBox()
        self.search_field.setAccessibleName("Search field")
        self.search_field.setToolTip(
            "Choose an identifier or annotation to search. "
            "Use Cluster rules to filter clustering results."
        )
        search_label.setBuddy(self.search_field)
        options.addWidget(self.search_field, 1)
        self.regex_checkbox = QCheckBox("Regex")
        self.regex_checkbox.setAccessibleName("Use regular expressions")
        self.regex_checkbox.setToolTip(
            "Use a case-insensitive regular expression in the selected field. "
            "For example, ^reviewed$ matches a complete tag."
        )
        options.addWidget(self.regex_checkbox)
        self._layout.addLayout(options)
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setAccessibleName("Search Data neurons")
        row.addWidget(self.search, 1)
        self.clear_button = QPushButton("Clear query")
        row.addWidget(self.clear_button)
        self._layout.addLayout(row)
        self.group = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self._emit)
        self.search.textChanged.connect(lambda: self.timer.start())
        self.search.editingFinished.connect(self._emit)
        self.search_field.currentIndexChanged.connect(self._search_options_changed)
        self.regex_checkbox.toggled.connect(self._search_options_changed)
        self.clear_button.clicked.connect(
            lambda: self.set_query(NeuronQuery(), emit=True)
        )
        self.set_query(NeuronQuery())

    def query(self):
        return NeuronQuery(
            self.group.node(),
            self.search.text(),
            self.search_field.currentData(),
            self.regex_checkbox.isChecked(),
        )

    def _update_search_hint(self):
        field = self.search_field.currentText().lower()
        if self.regex_checkbox.isChecked():
            self.search.setPlaceholderText(f"Regular expression for {field}…")
            self.search.setToolTip(
                "Match a regular expression within the selected field. "
                "Use ^ and $ to match its beginning and end. "
                "For Tags, the pattern is matched against each tag individually."
            )
        else:
            self.search.setPlaceholderText(f"Search {field}…")
            self.search.setToolTip(
                "Case-insensitive text search in the selected field. "
                "Every space-separated word must be present."
            )

    def _search_options_changed(self):
        self._update_search_hint()
        self._emit()

    def set_query(self, query, *, emit=False):
        self.timer.stop()
        blocked = self.search.blockSignals(True)
        self.search.setText(query.text)
        self.search.blockSignals(blocked)
        blocked = self.search_field.blockSignals(True)
        self.search_field.clear()
        for value, title in SEARCH_FIELDS.items():
            self.search_field.addItem(title, value)
        if self.search_field.findData(query.search_field) < 0:
            self.search_field.addItem(
                f"Unsupported: {query.search_field}", query.search_field
            )
        self.search_field.setCurrentIndex(
            self.search_field.findData(query.search_field)
        )
        self.search_field.blockSignals(blocked)
        blocked = self.regex_checkbox.blockSignals(True)
        self.regex_checkbox.setChecked(query.search_regex)
        self.regex_checkbox.blockSignals(blocked)
        self._update_search_hint()
        if self.group is not None:
            self._layout.removeWidget(self.group)
            self.group.setParent(None)
            self.group.deleteLater()
        self.group = QueryGroupWidget(query.root, self.catalog, self, root=True)
        self._layout.addWidget(self.group)
        self.group.changed.connect(self._emit)
        if emit:
            self._emit()

    def refresh(self, catalog):
        self.catalog = catalog
        self.group.refresh(catalog)

    def _emit(self):
        self.timer.stop()
        self.query_changed.emit(self.query())
