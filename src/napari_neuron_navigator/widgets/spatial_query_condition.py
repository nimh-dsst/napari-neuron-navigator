"""Condition-specific controls for the shared expression editor."""

from __future__ import annotations

import json
from dataclasses import replace

from qtpy.QtCore import QSignalBlocker, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..neuron_query import (
    MaskMembershipCondition,
    QueryCondition,
    RegionalProfileCondition,
    RegionNodeCondition,
)
from .neuron_query import MultiSelect, QueryRuleWidget
from .node_type_selector import NodeTypeSelectorComboBox, node_type_options


class UnifiedConditionWidget(QWidget):
    changed = Signal()
    remove_requested = Signal()
    duplicate_requested = Signal()

    def __init__(self, condition, catalog, parent=None):
        super().__init__(parent)
        self.catalog = catalog
        self._condition = condition
        self._selection = None
        self._selection_atlas_identity = getattr(condition, "atlas_identity", "")
        self._selection_origin = getattr(condition, "region_origin", "atlas")
        self.layout_ = QVBoxLayout(self)
        row = QHBoxLayout()
        self.kind = QComboBox()
        for label, value in [
            ("Metadata", "metadata"),
            ("Atlas node membership", "atlas"),
            ("Custom region node membership", "custom"),
            ("Regional profile", "profile"),
            ("Mask membership", "mask"),
        ]:
            self.kind.addItem(label, value)
        value = (
            condition.origin
            if isinstance(condition, RegionNodeCondition)
            else "profile"
            if isinstance(condition, RegionalProfileCondition)
            else "mask"
            if isinstance(condition, MaskMembershipCondition)
            else "metadata"
        )
        self.kind.setCurrentIndex(self.kind.findData(value))
        row.addWidget(self.kind, 1)
        for title, signal in [
            ("Duplicate", self.duplicate_requested),
            ("Remove", self.remove_requested),
        ]:
            button = QPushButton(title)
            button.clicked.connect(signal)
            row.addWidget(button)
        self.layout_.addLayout(row)
        self.body = None
        self._build()
        self.kind.currentIndexChanged.connect(self._kind_changed)

    @property
    def owner(self):
        return self.catalog["owner"]

    def _kind_changed(self):
        value = self.kind.currentData()
        self._condition = (
            QueryCondition("tags", "any")
            if value == "metadata"
            else (
                MaskMembershipCondition()
                if value == "mask"
                else RegionalProfileCondition(
                    '{"format_version":1,"query":{"type":"unfinished"}}'
                )
                if value == "profile"
                else RegionNodeCondition(origin=value)
            )
        )
        self._selection = None
        self._selection_atlas_identity = ""
        self._selection_origin = "atlas"
        self._build()
        self.changed.emit()

    def _build(self):
        # Populating profile controls emits intermediate changes. The parent
        # query can only read this condition after every control exists.
        with QSignalBlocker(self):
            self._build_controls()

    def _build_controls(self):
        if self.body:
            self.body.setParent(None)
            self.body.deleteLater()
        self.body = QWidget()
        layout = QVBoxLayout(self.body)
        self.layout_.addWidget(self.body)
        value = self.kind.currentData()
        if value == "metadata":
            self.metadata = QueryRuleWidget(self._condition, self.catalog, self)
            self.metadata.changed.connect(self.changed)
            self.metadata.remove_requested.connect(self.remove_requested)
            self.metadata.duplicate_requested.connect(self.duplicate_requested)
            layout.addWidget(self.metadata)
            return
        if value == "mask":
            self._mask_revisions = dict(
                zip(self._condition.mask_ids, self._condition.mask_revisions)
            )
            self.masks = MultiSelect("Masks")
            self.masks._selected = self._condition.mask_ids
            self.masks.set_options(
                [(i, label) for i, label, _ in self.catalog.get("masks", ())]
            )
            self.masks.selection_changed.connect(self._masks_changed)
            layout.addWidget(self.masks)
            self.exclude = QCheckBox("Exclude neurons used to generate these masks")
            self.exclude.setChecked(self._condition.exclude_source_neurons)
            self.exclude.toggled.connect(self.changed)
            layout.addWidget(self.exclude)
            row = QHBoxLayout()
            for label, action in [
                ("Use Active Layer as Mask", self.owner._use_active_layer_as_mask),
                ("Open Mask Editor", self.owner._open_mask_editor),
            ]:
                button = QPushButton(label)
                button.clicked.connect(action)
                row.addWidget(button)
            layout.addLayout(row)
        else:
            row = QHBoxLayout()
            self.region_label = QLabel("Choose regions")
            row.addWidget(self.region_label, 1)
            for title, action in [
                ("Choose Regions…", self._pick_regions),
                ("Use Reference Selection", self._use_reference),
                ("Show Regions in Reference", self._show_reference),
            ]:
                button = QPushButton(title)
                button.clicked.connect(action)
                row.addWidget(button)
            layout.addLayout(row)
            if value in {"atlas", "custom"}:
                self._refresh_region_label()
            else:
                self._build_profile(layout)
        if value != "profile":
            row = QHBoxLayout()
            row.addWidget(QLabel("Node types:"))
            from ..swc import STANDARD_NODE_TYPE_OPTIONS

            self.types = NodeTypeSelectorComboBox(
                options=node_type_options(key for key, _ in STANDARD_NODE_TYPE_OPTIONS),
                allow_empty=True,
            )
            self.types.set_selected_node_types(self._condition.node_types)
            self.types.selection_changed.connect(self.changed)
            row.addWidget(self.types)
            layout.addLayout(row)

    def _build_profile(self, layout):
        from .compound_region_query import (
            _COMPARISON_LABELS,
            _CONDITION_LABELS,
            _SIDE_LABELS,
            _SUBJECT_LABELS,
            structured_condition_options,
        )

        raw = json.loads(self._condition.predicate).get("query", {})
        self._profile_raw = raw
        row = QHBoxLayout()
        self.subject = QComboBox()
        for key, label in _SUBJECT_LABELS.items():
            self.subject.addItem(label, key)
        subject = raw.get(
            "compartment",
            "soma" if raw.get("type") in {None, "unfinished", "soma_in"} else "neurite",
        )
        self.subject.setCurrentIndex(max(0, self.subject.findData(subject)))
        self.measurement = QComboBox()

        def update_measurement():
            selected = self.measurement.currentData()
            self.measurement.blockSignals(True)
            self.measurement.clear()
            for key in structured_condition_options(self.subject.currentData()):
                self.measurement.addItem(_CONDITION_LABELS[key], key)
            self.measurement.setCurrentIndex(
                max(0, self.measurement.findData(selected))
            )
            self.measurement.blockSignals(False)
            self.changed.emit()

        update_measurement()
        metric = raw.get(
            "measurement", "in_region" if raw.get("type") == "soma_in" else "intersects"
        )
        self.measurement.setCurrentIndex(max(0, self.measurement.findData(metric)))
        self.comparison = QComboBox()
        for key, label in _COMPARISON_LABELS.items():
            self.comparison.addItem(label, key.value)
        self.comparison.setCurrentIndex(
            max(0, self.comparison.findData(raw.get("comparison", "gt")))
        )
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 1e12)
        self.threshold.setDecimals(3)
        self.threshold.setValue(float(raw.get("value", 0)))
        self.laterality = QComboBox()
        for key, label in _SIDE_LABELS.items():
            self.laterality.addItem(label, key.value)
        self.laterality.setCurrentIndex(
            max(0, self.laterality.findData(raw.get("laterality", "either")))
        )
        for control in [
            self.subject,
            self.measurement,
            self.comparison,
            self.threshold,
            self.laterality,
        ]:
            row.addWidget(control)
        layout.addLayout(row)
        self.subject.currentIndexChanged.connect(update_measurement)
        for control in [self.measurement, self.comparison, self.laterality]:
            control.currentIndexChanged.connect(self.changed)
        self.threshold.valueChanged.connect(self.changed)
        self.measurement.currentIndexChanged.connect(self._profile_applicability)
        self.subject.currentIndexChanged.connect(self._profile_applicability)
        self._profile_applicability()
        if raw.get("region_selection"):
            from ..analysis.region_query import deserialize_query

            self._selection = deserialize_query(
                self._condition.predicate
            ).region_selection
            self._refresh_region_label()

    def _direct_region_acronyms(self, ids):
        structures = getattr(self.owner._atlas, "structures", {})
        return tuple(
            str(structures[identity]["acronym"])
            for identity in ids
            if structures.get(identity, {}).get("acronym")
        )

    def _refresh_region_label(self):
        structures = getattr(self.owner._atlas, "structures", {})
        if isinstance(self._condition, RegionNodeCondition):
            text = self._condition.selection_description(structures)
        elif self._selection:
            from ..analysis.region_query import format_region_selection

            text = format_region_selection(self._selection, structures=structures)
        else:
            text = "Choose regions"
        self.region_label.setText(text)

    def _profile_applicability(self):
        threshold = self.measurement.currentData() not in {"in_region", "intersects"}
        self.comparison.setVisible(threshold)
        self.threshold.setVisible(threshold)
        self.laterality.setEnabled(self.subject.currentData() == "neurite")

    def _pick_regions(self):
        if self.kind.currentData() == "custom":
            from .custom_region_selector import CustomRegionSelectorWidget

            hierarchy = self.owner._whole_parquet_custom_region_selector._hierarchy
            if hierarchy is None:
                return
            dialog = QDialog(self)
            layout = QVBoxLayout(dialog)
            picker = CustomRegionSelectorWidget()
            picker.set_hierarchy(hierarchy)
            picker.set_selected_region_ids(self._condition.region_ids)
            layout.addWidget(picker)
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)
            if dialog.exec() == QDialog.Accepted:
                ids = tuple(picker.get_selected_region_ids())
                self._condition = replace(
                    self._condition,
                    region_ids=ids,
                    selected_region_ids=ids,
                    include_descendants=False,
                    selected_region_acronyms=self._direct_region_acronyms(ids),
                )
                self._condition = replace(
                    self._condition,
                    atlas_identity=self.owner._query_panel.atlas_identity(),
                )
                self._refresh_region_label()
                self.changed.emit()
            return
        from .compound_region_query import RegionPickerDialog

        atlas = self.owner._atlas
        if atlas is None:
            return
        dialog = RegionPickerDialog(self)
        dialog.set_atlas(atlas)
        if self.kind.currentData() == "profile":
            dialog.set_selection(self._selection)
        else:
            dialog._selector.set_selected_ids(
                self._condition.selected_region_ids or self._condition.region_ids
            )
            dialog._selector.set_include_children_enabled(
                self._condition.include_descendants
            )
        if dialog.exec() == QDialog.Accepted:
            self._selection = dialog.selection(atlas.structures)
            self._selection_origin = "atlas"
            self._selection_atlas_identity = self.owner._query_panel.atlas_identity()
            if self.kind.currentData() == "atlas":
                self._condition = replace(
                    self._condition,
                    region_ids=tuple(
                        dialog._selector.get_selected_ids(
                            dialog._selector.include_children_enabled()
                        )
                    ),
                    selected_region_ids=tuple(dialog._selector.get_selected_ids(False)),
                    include_descendants=dialog._selector.include_children_enabled(),
                    region_acronyms=tuple(dialog._selector.get_query_acronyms()),
                    selected_region_acronyms=tuple(
                        dialog._selector.get_selected_acronyms(False)
                    ),
                )
                self._condition = replace(
                    self._condition, atlas_identity=self._selection_atlas_identity
                )
            self._refresh_region_label()
            self.changed.emit()

    def _use_reference(self):
        reference_custom = self.owner._region_query_source_combo.currentIndex() == 1
        if self.kind.currentData() != "profile" and reference_custom != (
            self.kind.currentData() == "custom"
        ):
            self.region_label.setText(
                "Choose the matching Atlas or Custom selection in Reference first."
            )
            return
        if self.owner._atlas is None:
            self.region_label.setText("Load an atlas before copying its selection.")
            return
        self._selection_atlas_identity = self.owner._query_panel.atlas_identity()
        if reference_custom and self.kind.currentData() == "profile":
            from ..analysis.region_query import RegionSelection

            ids = tuple(
                self.owner._whole_parquet_custom_region_selector.get_selected_region_ids()
            )
            self._selection = (
                RegionSelection.from_ids(ids, structures=self.owner._atlas.structures)
                if ids
                else None
            )
            self._selection_origin = "custom"
        elif self.kind.currentData() == "custom":
            ids = tuple(
                self.owner._whole_parquet_custom_region_selector.get_selected_region_ids()
            )
            self._condition = replace(
                self._condition,
                region_ids=ids,
                selected_region_ids=ids,
                include_descendants=False,
                atlas_identity=self._selection_atlas_identity,
                selected_region_acronyms=self._direct_region_acronyms(ids),
            )
        else:
            self._selection_origin = "atlas"
            selector = self.owner._whole_parquet_region_selector
            from ..analysis.region_query import RegionSelection

            ids = tuple(selector.get_selected_ids(False))
            self._selection = (
                RegionSelection.from_ids(
                    ids,
                    structures=self.owner._atlas.structures,
                    include_descendants=selector.include_children_enabled(),
                )
                if ids
                else None
            )
            if self.kind.currentData() == "atlas":
                self._condition = replace(
                    self._condition,
                    selected_region_ids=ids,
                    region_ids=tuple(
                        selector.get_selected_ids(selector.include_children_enabled())
                    ),
                    include_descendants=selector.include_children_enabled(),
                    region_acronyms=tuple(selector.get_query_acronyms()),
                    selected_region_acronyms=tuple(
                        selector.get_selected_acronyms(False)
                    ),
                )
                self._condition = replace(
                    self._condition, atlas_identity=self._selection_atlas_identity
                )
        self._refresh_region_label()
        self.changed.emit()

    def _masks_changed(self, selected):
        current = {
            identity: revision
            for identity, _, revision in self.catalog.get("masks", ())
        }
        self._mask_revisions = {
            identity: self._mask_revisions.get(
                identity, current.get(identity, "missing")
            )
            for identity in selected
        }
        self.changed.emit()

    def _show_reference(self):
        value = self.condition
        if (
            isinstance(value, RegionNodeCondition)
            and value.origin == "custom"
            or isinstance(value, RegionalProfileCondition)
            and value.region_origin == "custom"
        ):
            self.owner._region_query_source_combo.setCurrentIndex(1)
            self.owner._whole_parquet_custom_region_selector.set_selected_region_ids(
                value.region_ids
                if isinstance(value, RegionNodeCondition)
                else self._selection.region_ids
                if self._selection
                else ()
            )
        else:
            self.owner._region_query_source_combo.setCurrentIndex(0)
            selection = self._selection
            ids = (
                value.selected_region_ids or value.region_ids
                if isinstance(value, RegionNodeCondition)
                else selection.region_ids
                if selection
                else ()
            )
            self.owner._whole_parquet_region_selector.set_selected_ids(ids)
            self.owner._whole_parquet_region_selector.set_include_children_enabled(
                value.include_descendants
                if isinstance(value, RegionNodeCondition)
                else selection.include_descendants
                if selection
                else True
            )

    @property
    def condition(self):
        value = self.kind.currentData()
        if value == "metadata":
            return self.metadata.condition
        if value == "mask":
            revisions = self._mask_revisions
            ids = tuple(self.masks._selected)
            return MaskMembershipCondition(
                ids,
                tuple(revisions.get(i, "missing") for i in ids),
                self.types.selected_node_types(),
                self.exclude.isChecked(),
            )
        if value in {"atlas", "custom"}:
            return replace(self._condition, node_types=self.types.selected_node_types())
        if self._selection is None:
            return RegionalProfileCondition(
                json.dumps(
                    {
                        "format_version": 1,
                        "query": {
                            "type": "unfinished",
                            "compartment": self.subject.currentData(),
                            "measurement": self.measurement.currentData(),
                            "comparison": self.comparison.currentData(),
                            "value": self.threshold.value(),
                            "laterality": self.laterality.currentData(),
                        },
                    }
                )
            )
        from ..analysis.region_query import serialize_query
        from .compound_region_query import (
            StructuredRegionCondition,
            structured_query_from_value,
        )

        condition = StructuredRegionCondition(
            subject=self.subject.currentData(),
            condition=self.measurement.currentData(),
            region_selection=self._selection,
            comparison=self.comparison.currentData(),
            value=self.threshold.value(),
            laterality=self.laterality.currentData(),
        )
        return RegionalProfileCondition(
            serialize_query(structured_query_from_value(condition)),
            atlas_identity=self._selection_atlas_identity,
            region_origin=self._selection_origin,
        )

    def refresh(self, catalog):
        self.catalog = catalog
        if self.kind.currentData() == "metadata":
            self.metadata.refresh(catalog)
        elif self.kind.currentData() == "mask":
            blocked = self.masks.blockSignals(True)
            self.masks.set_options(
                [(identity, label) for identity, label, _ in catalog.get("masks", ())]
            )
            self.masks.blockSignals(blocked)
        else:
            self._refresh_region_label()
