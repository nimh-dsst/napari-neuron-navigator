"""One query surface producing durable saved sets before display."""

from __future__ import annotations

import logging
from collections import Counter

import numpy as np
from qtpy.QtCore import QThread, QTimer
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..analysis.compound_query import MaskQueryInput
from ..annotation_store import AnnotationStore
from ..mask_models import layer_identity
from ..neuron_provenance import atlas_description, digest
from ..neuron_query import (
    SPATIAL_CONDITIONS,
    MaskMembershipCondition,
    NeuronQuery,
    RegionalProfileCondition,
    walk_conditions,
)
from ..workers import CompoundQueryWorker
from .neuron_query import NeuronQueryWidget
from .spatial_query_condition import UnifiedConditionWidget

logger = logging.getLogger(__name__)


class UnifiedQueryWidget(QWidget):
    def __init__(self, owner, parent=None):
        super().__init__(parent)
        self.owner = owner
        self.thread = self.worker = None
        self._run = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Search scope:"))
        self.scope = QComboBox()
        self.scope.addItem("Parquet superset", "source")
        self.scope.addItem("Selected set", "set")
        row.addWidget(self.scope)
        self.scope_label = QLabel()
        row.addWidget(self.scope_label, 1)
        layout.addLayout(row)
        hint = QLabel(
            "Run Query keeps current tags, notes, and clustering annotations and automatically saves a new set. Mask conditions always create a set."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.editor = NeuronQueryWidget()
        self.editor.catalog = {
            "owner": owner,
            "condition_factory": UnifiedConditionWidget,
        }
        self.editor.set_query(NeuronQuery())
        layout.addWidget(self.editor)
        self.summary = QLabel("All neurons in scope")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.editor.query_changed.connect(self._update_summary)
        row = QHBoxLayout()
        row.addWidget(QLabel("New set name (required):"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Name the query result before running")
        row.addWidget(self.name_edit)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.run_button = QPushButton(
            "Run Query / Create Set — Keep Current Annotations"
        )
        self.run_button.clicked.connect(self.run_query)
        self.cancel_button = QPushButton("Cancel Query")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        row.addWidget(self.run_button)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.build_profile = QPushButton("Build Regional Profile")
        self.build_profile.clicked.connect(owner._start_regional_profile_build)
        self.cancel_profile = QPushButton("Cancel Profile Build")
        self.cancel_profile.clicked.connect(owner._cancel_regional_profile_build)
        row.addWidget(self.build_profile)
        row.addWidget(self.cancel_profile)
        layout.addLayout(row)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.prerequisites = QLabel()
        self.prerequisites.setWordWrap(True)
        layout.addWidget(self.prerequisites)
        layout.addStretch()
        self.scope.currentIndexChanged.connect(self.refresh_catalog)
        self.editor.query_changed.connect(self._draft_changed)
        self.scope.currentIndexChanged.connect(self._draft_changed)
        self.name_edit.textChanged.connect(self._draft_changed)
        self._validate_draft()
        self.timer = QTimer(self)
        self.timer.setInterval(1200)
        self.timer.timeout.connect(self.refresh_catalog)
        self.timer.start()

    def refresh_catalog(self):
        table = self.owner._neuron_table
        catalog = {
            **table.query_editor.catalog,
            "owner": self.owner,
            "condition_factory": UnifiedConditionWidget,
        }
        flow = getattr(self.owner, "_workflow", None)
        if flow and flow.store:
            revision = flow.store.project_id, flow.annotation_ref
            if self.__dict__.get("_tags_revision") != revision:
                annotations = AnnotationStore(flow.store).entries(flow.annotation_ref)
                counts = Counter(
                    tag for row in annotations.values() for tag in row.get("tags", ())
                )
                self._tags_options = [
                    (tag, f"{tag} ({count:,})") for tag, count in sorted(counts.items())
                ]
                self._tags_revision = revision
            catalog["tags"] = self._tags_options
            catalog["sets"] = [(s.set_id, s.name) for s in flow.saved_sets().sets()]
            active = flow.active_set()
            self.scope_label.setText(
                f"{active.name}: {len(active.members):,} members"
                if active
                else "No saved set selected"
            )
        catalog["masks"] = [
            (
                layer_identity(layer),
                layer.name,
                str(layer.metadata.get("mask_revision", 0)),
            )
            for layer in self.owner._generated_mask_layers()
        ]
        # Refresh catalogs without rebuilding widgets or touching draft state.
        if (
            catalog != self.editor.catalog
            or self.__dict__.get("_label_atlas") is not self.owner._atlas
        ):
            self.editor.refresh(catalog)
            self._label_atlas = self.owner._atlas
        self._update_summary(self.editor.query())
        self._validate_draft()

    def _update_summary(self, query):
        self.summary.setText(
            query.description(self.owner._neuron_table.query_context())
        )

    def _draft_changed(self, *_):
        self._validate_draft()
        schedule = getattr(self.owner, "_schedule_recipe_layer_save", None)
        if schedule and getattr(self.owner, "_workflow", None):
            schedule()

    def _validate_draft(self):
        from ..neuron_query import (
            QueryContext,
            QueryEvaluator,
            RegionNodeCondition,
            condition_identity,
        )

        error = ""
        try:
            flow = getattr(self.owner, "_workflow", None)
            if not flow or not flow.store or not flow.store.data["active_source"]:
                raise ValueError(
                    "Open a project and load a source Parquet to run a query."
                )
            if self.scope.currentData() == "set" and flow.active_set() is None:
                raise ValueError("Select a saved set for Selected set scope.")
            query = self.editor.query()
            conditions = tuple(walk_conditions(query.root))
            spatial = {
                condition_identity(c): ()
                for c in conditions
                if isinstance(c, SPATIAL_CONDITIONS)
            }
            QueryEvaluator(
                QueryContext(
                    {},
                    self.owner._cluster_assignment_store,
                    flow.saved_sets(),
                    source_id=flow.store.data["active_source"],
                    spatial_memberships=spatial,
                )
            ).evaluate(query)
            for condition in conditions:
                expected_atlas = getattr(condition, "atlas_identity", "")
                if expected_atlas and expected_atlas != self.atlas_identity():
                    raise ValueError(
                        "A region condition belongs to another atlas. Reselect its regions."
                    )
                if (
                    isinstance(condition, RegionNodeCondition)
                    and not condition.region_ids
                ):
                    raise ValueError("Choose regions for every new region condition.")
                if isinstance(condition, MaskMembershipCondition):
                    if not condition.mask_ids:
                        raise ValueError("Choose masks for every new mask condition.")
                    available = {
                        identity: revision
                        for identity, _, revision in self.editor.catalog.get(
                            "masks", ()
                        )
                    }
                    if any(
                        available.get(identity) != revision
                        for identity, revision in zip(
                            condition.mask_ids, condition.mask_revisions, strict=True
                        )
                    ):
                        raise ValueError(
                            "A mask revision changed. Reselect it to use its current revision."
                        )
                    if self.owner._atlas is None:
                        raise ValueError(
                            "Load the masks' registered atlas before running a mask query."
                        )
                if isinstance(condition, RegionalProfileCondition):
                    from ..analysis.region_query import deserialize_query

                    deserialize_query(condition.predicate)
                    path = self.owner._regional_profile_sidecar_path()
                    if self.owner._atlas is None or path is None or not path.is_file():
                        raise ValueError(
                            "Build a compatible regional profile to run this condition."
                        )
            flow.validate_set_name(self.name_edit.text())
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            error = str(exc)
        self.prerequisites.setText(
            error or "Ready. The cleared root means all neurons in the chosen scope."
        )
        building = getattr(self.owner, "_regional_profile_thread", None) is not None
        self.run_button.setEnabled(not error and self.thread is None and not building)
        self.build_profile.setEnabled(
            self.thread is None and not building and self.owner._atlas is not None
        )
        self.cancel_profile.setEnabled(building)

    def export_state(self):
        return {
            "version": 1,
            "query": self.editor.query().to_state(),
            "scope": self.scope.currentData(),
            "name": self.name_edit.text(),
        }

    def restore_state(self, state):
        self.name_edit.setText(state.get("name", ""))
        self.editor.set_query(NeuronQuery.from_state(state.get("query")))
        self.scope.setCurrentIndex(
            max(0, self.scope.findData(state.get("scope", "source")))
        )

    def run_query(self):
        if self.thread is not None:
            return
        operation = None
        try:
            flow = self.owner._workflow
            flow.require_project(source=True)
            if self.owner._db is None:
                raise ValueError("Load a source Parquet before running a query.")
            name = flow.validate_set_name(self.name_edit.text())
            query = self.editor.query()
            conditions = tuple(walk_conditions(query.root))
            spatial = any(isinstance(c, SPATIAL_CONDITIONS) for c in conditions)
            needs_atlas = any(
                isinstance(c, (MaskMembershipCondition, RegionalProfileCondition))
                or getattr(c, "atlas_identity", "")
                for c in conditions
            )
            masks = {}
            requested = {
                identity
                for condition in walk_conditions(query.root)
                if isinstance(condition, MaskMembershipCondition)
                for identity in condition.mask_ids
            }
            from ..mask_models import validate_native_mask

            for layer in self.owner._generated_mask_layers():
                identity = layer_identity(layer)
                if identity not in requested:
                    continue
                validate_native_mask(layer, self.owner._atlas)
                array = np.asarray(layer.data) > 0
                array.flags.writeable = False
                masks[identity] = MaskQueryInput(
                    identity,
                    str(layer.metadata.get("mask_revision", 0)),
                    array,
                    tuple(self.owner._atlas.annotation.shape),
                    tuple(map(float, self.owner._atlas.resolution)),
                    tuple(map(str, self.owner._source_file_ids_for_layers([layer]))),
                )
            bindings = {}
            if needs_atlas:
                bindings["atlas_identity"] = self.atlas_identity()
            request = flow.capture_query_request(
                query,
                selected_set=self.scope.currentData() == "set",
                bindings=bindings,
                name=name,
            )
            worker = CompoundQueryWorker(
                self.owner._db.parquet_path,
                request.to_state(),
                annotations=AnnotationStore(flow.store).entries(request.annotation_ref),
                assignment_state=request.bindings["assignments"],
                set_state=request.bindings["sets"],
                masks=masks,
                atlas=self.owner._atlas if needs_atlas else None,
                sidecar_path=self.owner._regional_profile_sidecar_path()
                if any(isinstance(c, RegionalProfileCondition) for c in conditions)
                else None,
            )
            operation = flow.begin_query_set(request, worker=worker)
            self._run = {
                "request": request,
                "operation": operation,
                "project": flow.store.project_id,
                "atlas": self.owner._atlas,
                "active_set": table_reference(self.owner),
                "spatial": spatial,
                "mask_revisions": {
                    identity: value.revision for identity, value in masks.items()
                },
            }
            thread = self.thread = QThread(self)
            self.worker = worker
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.progress.connect(self._progress)
            worker.finished.connect(self._finished)
            worker.cancelled.connect(self._failed)
            worker.error.connect(self._failed)
            for signal in (worker.finished, worker.cancelled, worker.error):
                signal.connect(thread.quit)
            thread.finished.connect(worker.deleteLater)
            thread.finished.connect(lambda: self._cleanup(thread))
            thread.finished.connect(thread.deleteLater)
            self.run_button.setEnabled(False)
            self.name_edit.setEnabled(False)
            self.cancel_button.setEnabled(True)
            self.progress.show()
            self.status.setText("Inputs recorded; evaluating query…")
            thread.start()
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            if operation:
                self.owner._workflow.store.fail(operation, str(exc))
            self.status.setText(str(exc))

    def _progress(self, message, current, total):
        self.status.setText(message)
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(current)

    def _finished(self, result):
        flow, run = self.owner._workflow, self._run
        if run is None or self.worker is None:
            return
        try:
            if self.worker._cancel_event.is_set():
                raise ValueError("Query cancelled; late completion discarded.")
            if (
                flow.store.project_id != run["project"]
                or run["spatial"]
                and self.owner._atlas is not run["atlas"]
            ):
                raise ValueError("Query inputs changed; run the query again.")
            current = {
                layer_identity(layer): str(layer.metadata.get("mask_revision", 0))
                for layer in self.owner._generated_mask_layers()
            }
            if any(
                current.get(identity) != revision
                for identity, revision in run["mask_revisions"].items()
            ):
                raise ValueError(
                    "A mask was edited or removed; query result discarded."
                )
            item = flow.publish_query_set(
                run["request"], result, operation_id=run["operation"]
            )
            message = f"Saved {item.name}: {len(item.members):,} neurons. Current annotations maintained."
            if table_reference(self.owner) == run["active_set"]:
                if run["mask_revisions"]:
                    try:
                        self.owner._apply_mask_query_set(item)
                    except Exception as exc:
                        # Publication is durable even if preparing the scene fails.
                        logger.exception("Could not display saved mask query")
                        message += f" Could not display the mask result: {exc}"
                else:
                    flow.select_saved_set(item)
            self.owner._neuron_table._refresh_set_controls()
            self.status.setText(message)
            missing = sum(
                d.get("neurons_missing_requested_types", 0)
                for d in result.diagnostics.values()
            )
            if missing:
                self.status.setText(
                    self.status.text()
                    + f" Node-type exclusions across conditions: {missing:,}. See recipe diagnostics for each condition."
                )
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self._failed(str(exc))

    def _failed(self, message):
        if self._run:
            store = self.owner._workflow.store
            operation = store.data["operations"].get(self._run["operation"], {})
            if operation.get("status") == "running":
                store.fail(
                    operation["id"],
                    str(message),
                    status="cancelled"
                    if self.worker and self.worker._cancel_event.is_set()
                    else "failed",
                )
        self.status.setText(str(message))

    def _cleanup(self, thread):
        if self.thread is thread:
            self.thread = self.worker = None
            self._run = None
            self.run_button.setEnabled(True)
            self.name_edit.setEnabled(True)
            self.cancel_button.setEnabled(False)
            self.progress.hide()
            self._validate_draft()

    def cancel(self):
        if self.worker:
            self.worker.cancel()

    def atlas_identity(self):
        atlas = self.owner._atlas
        if atlas is None:
            return ""
        if self.__dict__.get("_identity_atlas") is not atlas:
            self._identity_atlas = atlas
            self._atlas_identity = digest(atlas_description(atlas))
        return self._atlas_identity


def table_reference(owner):
    reference = getattr(owner._neuron_table, "active_set_reference", None)
    return dict(reference) if reference else None
