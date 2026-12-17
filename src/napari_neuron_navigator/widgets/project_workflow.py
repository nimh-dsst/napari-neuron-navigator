"""Required project setup, autosave status, and cancellable recipe recall."""

from __future__ import annotations

import copy
import logging
import shutil
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from qtpy.QtCore import QObject, QThread, QTimer, Signal
from qtpy.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ..neuron_provenance import ProvenanceError, file_identity
from ..provenance_replay import RecipeReplay
from ..provenance_store import ProvenanceStore
from ..provenance_workflow import ProjectWorkflow

logger = logging.getLogger(__name__)


class ProjectTask(QObject):
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(str)
    done = Signal()

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.cancelled = Event()

    def run(self):
        try:
            self.finished.emit(self.task(self.progress.emit, self.cancelled.is_set))
        except Exception as exc:
            logger.exception("Project task failed")
            self.error.emit(str(exc))
        finally:
            self.done.emit()


class ProjectWidgetMixin:
    def _setup_recipe_controls(self, layout):
        group = QGroupBox("Project")
        box = QVBoxLayout(group)
        row = QHBoxLayout()
        self._new_recipe_project_btn = QPushButton("New Project...")
        self._new_recipe_project_btn.clicked.connect(self._new_recipe_project_dialog)
        row.addWidget(self._new_recipe_project_btn)
        self._open_recipe_project_btn = QPushButton("Open Project...")
        self._open_recipe_project_btn.clicked.connect(self._open_recipe_project_dialog)
        row.addWidget(self._open_recipe_project_btn)
        self._provenance_btn = QPushButton("View Provenance")
        self._provenance_btn.clicked.connect(lambda: self._show_provenance())
        row.addWidget(self._provenance_btn)
        self._locate_recipe_source_btn = QPushButton("Locate Source...")
        self._locate_recipe_source_btn.clicked.connect(
            lambda: self._locate_recipe_source()
        )
        row.addWidget(self._locate_recipe_source_btn)
        box.addLayout(row)
        row = QHBoxLayout()
        self._recipe_history_btn = QPushButton("Project History")
        self._recipe_history_btn.clicked.connect(
            lambda: self._show_provenance(history=True)
        )
        row.addWidget(self._recipe_history_btn)
        self._rebuild_project_layers_btn = QPushButton("Rebuild Layers")
        self._rebuild_project_layers_btn.clicked.connect(self._rebuild_project_layers)
        row.addWidget(self._rebuild_project_layers_btn)
        box.addLayout(row)
        self._recipe_folder_label = QLabel(
            "Choose a project folder before loading data."
        )
        self._recipe_folder_label.setWordWrap(True)
        box.addWidget(self._recipe_folder_label)
        self._recipe_status = QLabel("Project setup required")
        self._recipe_status.setWordWrap(True)
        box.addWidget(self._recipe_status)
        self._recipe_derivation = QLabel("")
        self._recipe_derivation.setWordWrap(True)
        box.addWidget(self._recipe_derivation)
        self._recipe_layers_status = QLabel("")
        self._recipe_layers_status.setWordWrap(True)
        box.addWidget(self._recipe_layers_status)
        self._recipe_retry = QPushButton("Retry Saving")
        self._recipe_retry.clicked.connect(self._checkpoint_recipe_project)
        self._recipe_retry.setVisible(False)
        box.addWidget(self._recipe_retry)
        layout.addWidget(group)

    def _initialize_recipe_project(self):
        self._project_task = None
        self._recipe_pending_layers = []
        self._recipe_layer_array_cache = {}
        self._recipe_layer_connections = {}
        self._recipe_layer_timer = QTimer(self)
        self._recipe_layer_timer.setSingleShot(True)
        self._recipe_layer_timer.timeout.connect(self._autosave_recipe_layers)
        self._workflow = ProjectWorkflow(
            self._neuron_table.export_state,
            self._restore_recipe_state,
            notify=self._recipe_notification,
            flush_inputs=self._neuron_table.flush_query_edits,
            active_set_reference=lambda: self._neuron_table.active_set_reference,
        )
        self._neuron_table._workflow = self._workflow
        self._neuron_table._recipe_owner = self
        self._analysis_tab._workflow = self._workflow
        self._analysis_tab._recipe_owner = self
        scope = self._analysis_tab._cluster_region_scope_combo
        scope.removeItem(scope.findData("whole"))
        scope.setItemText(scope.findData("current"), "All Set Members")
        self._regional_clustering._workflow = self._workflow
        self._regional_clustering._recipe_owner = self
        self._regional_clustering.scope.setItemText(0, "All Set Members")
        self._region_report.cohort_combo.setItemText(0, "All Set Members")
        self._search_tab._workflow = self._workflow
        self._search_tab._recipe_owner = self
        self._update_recipe_gates()

    def _heatmap_rebuild_recipe(self, volume, file_ids):
        from ..neuron_provenance import atlas_description
        from ..project_layers import node_heatmap_recipe

        flow = self._workflow
        if not flow.store or not flow.store.data["active_source"]:
            return None
        worker = self.__dict__.get("_selected_heatmap_worker")
        atlas = getattr(worker, "_atlas", None) or self._atlas
        cached = self.__dict__.get("_recipe_heatmap_atlas")
        if cached is None or cached[0] is not atlas:
            cached = atlas, atlas_description(atlas)
            self._recipe_heatmap_atlas = cached
        return node_heatmap_recipe(
            flow.store.data["active_source"], cached[1], file_ids, volume
        )

    def _schedule_recipe_layer_save(self, *_args):
        flow = self.__dict__.get("_workflow")
        if (
            not flow
            or not flow.store
            or flow.suspended
            or self._project_task is not None
        ):
            return
        if flow.store._lock_stream is None or not flow.store.data["active_source"]:
            return
        from ..project_io import _is_app_created_layer

        layers = {
            id(layer): layer
            for layer in self._iter_viewer_layers()
            if _is_app_created_layer(layer)
        }
        for key, connections in list(self._recipe_layer_connections.items()):
            if key not in layers:
                for signal, callback in connections:
                    signal.disconnect(callback)
                del self._recipe_layer_connections[key]
        for key, layer in layers.items():
            if key in self._recipe_layer_connections:
                continue
            connections = []
            for name in (
                "data",
                "paint",
                "name",
                "visible",
                "opacity",
                "colormap",
                "contrast_limits",
                "gamma",
                "blending",
                "rendering",
                "scale",
                "translate",
                "rotate",
                "shear",
                "affine",
            ):
                signal = getattr(layer.events, name, None)
                if signal is None:
                    continue
                callback = (
                    self._on_recipe_layer_data_changed
                    if name in {"data", "paint"}
                    else self._schedule_recipe_layer_save
                )
                signal.connect(callback)
                connections.append((signal, callback))
            self._recipe_layer_connections[key] = connections
        self._recipe_layer_timer.start(250)

    def _on_recipe_layer_data_changed(self, event):
        layer = event.source
        self._recipe_layer_array_cache.pop(id(layer), None)
        # An edited volume is now an explicit saved input, rather than the
        # original node-count recipe's result.
        layer.metadata.pop("rebuild_recipe", None)
        self._schedule_recipe_layer_save()

    def _flush_recipe_layer_save(self):
        timer = self.__dict__.get("_recipe_layer_timer")
        if timer is not None and timer.isActive():
            timer.stop()
            self._autosave_recipe_layers()

    def _autosave_recipe_layers(self):
        flow = self.__dict__.get("_workflow")
        if (
            not flow
            or not flow.store
            or flow.store._lock_stream is None
            or flow.suspended
        ):
            return
        if self._project_task is not None or flow._pending:
            self._recipe_layer_timer.start(1000)
            return
        try:
            flow.flush()
            self._save_recipe_interface()
            state = flow.store.state() or {}
            if state.get("entries") != self._neuron_table.export_state().get("entries"):
                with flow.change("data.checkpoint", {"reason": "layer changes"}):
                    pass
            self._recipe_notification("Saved")
        except Exception as exc:
            flow.store.error = str(exc)
            logger.exception("Could not save project layers")
            self._recipe_notification(f"Could not save project layers: {exc}")

    def _clear_recipe_layers(self):
        from ..project_io import _is_app_created_layer

        for layer in list(self._iter_viewer_layers()):
            if _is_app_created_layer(layer):
                self.viewer.layers.remove(layer)
        self._recipe_pending_layers = []
        self._recipe_layers_status.setText("")

    def _rebuild_project_layers(self, _checked=False):
        from ..project_layers import prepare_project_layers

        self._flush_recipe_layer_save()
        self._workflow.require_project(source=True)
        store = self._workflow.store
        state = self._neuron_table.export_state()

        def rebuild(progress, cancelled):
            return prepare_project_layers(
                store, state, atlas=self._atlas, progress=progress, cancelled=cancelled
            )

        def publish(prepared):
            context = self._capture_recipe_context()
            try:
                with self._workflow.restoring():
                    self._clear_recipe_layers()
                    self._restore_recipe_interface(prepared)
                self._save_recipe_interface()
                with self._workflow.change(
                    "data.checkpoint", {"reason": "restored layers"}
                ):
                    pass
            except Exception:
                self._rollback_recipe_context(context)
                raise
            self._recipe_notification("Saved · Project layers restored")

        self._run_recipe_task("Rebuilding project layers", rebuild, publish)

    def _retry_recipe_layers_for_atlas(self):
        store = self._workflow.store
        if (
            not self._recipe_pending_layers
            or store is None
            or store._lock_stream is None
        ):
            return
        if self._project_task is not None:
            QTimer.singleShot(250, self._retry_recipe_layers_for_atlas)
            return
        self._rebuild_project_layers()

    def _restore_recipe_state(self, state):
        self._neuron_table.import_state(state)
        self._apply_active_cluster_assignment()

    def _recipe_notification(self, message):
        self._recipe_status.setText(str(message))
        flow = self.__dict__.get("_workflow")
        if flow and flow.store:
            from ..provenance_replay import step_title

            operations = flow.store.history()
            self._recipe_derivation.setText(
                " → ".join(step_title(item) for item in operations[-5:])
            )
        self._update_recipe_gates()

    def _update_recipe_gates(self):
        flow = self.__dict__.get("_workflow")
        store = flow.store if flow else None
        saving_error = bool(store and store.error)
        pending = bool(flow and flow._pending)
        ready = (
            store is not None
            and not saving_error
            and not pending
            and self._project_task is None
        )
        source_ready = ready and bool(store.data["active_source"])
        query_panel = getattr(self, "_query_panel", None)
        if query_panel:
            query_panel._validate_draft()
        self._rebuild_project_layers_btn.setEnabled(source_ready)
        self._source_load_btn.setEnabled(ready)
        self._neuron_table.setEnabled(source_ready)
        self._analysis_tab.setEnabled(
            bool(store and store.data["active_source"])
            and not saving_error
            and self._project_task is None
        )
        self._regional_clustering.setEnabled(
            bool(store and store.data["active_source"])
            and not saving_error
            and self._project_task is None
        )
        self._search_tab.setEnabled(
            bool(store and store.data["active_source"])
            and not saving_error
            and self._project_task is None
        )
        self._save_project_btn.setEnabled(store is not None and not pending)
        self._save_project_as_btn.setEnabled(ready)
        self._provenance_btn.setEnabled(store is not None)
        self._recipe_history_btn.setEnabled(store is not None)
        self._locate_recipe_source_btn.setEnabled(
            bool(store and store.data["active_source"])
            and not pending
            and self._project_task is None
        )
        self._recipe_retry.setVisible(saving_error)
        self._new_recipe_project_btn.setEnabled(
            not pending and self._project_task is None
        )
        self._open_recipe_project_btn.setEnabled(
            not pending and self._project_task is None
        )
        if hasattr(self, "_set_region_query_buttons_enabled"):
            self._set_region_query_buttons_enabled(
                source_ready and self._db is not None
            )

    def _new_recipe_project_dialog(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choose an empty project folder"
        )
        if folder:
            try:
                if (Path(folder) / "project.json").is_file():
                    self._open_recipe_project(folder)
                else:
                    self._create_recipe_project(folder)
            except Exception as exc:
                logger.exception("Could not create project")
                self._recipe_notification(str(exc))

    def _create_recipe_project(self, folder):
        self._flush_recipe_layer_save()
        store = ProvenanceStore.create(folder)
        context = self._capture_recipe_context()
        previous_store = self._workflow.store
        try:
            self._workflow.attach(store, close_previous=False)
            with self._workflow.restoring():
                self._clear_recipe_layers()
                self._cluster_assignment_store.load_state({})
                self._neuron_table.neuron_sets.load_state({})
                self._neuron_table.populate([])
            self._db = None
            self._analysis_tab.set_database(None)
            self._file_label.setText("No file loaded")
            self._recipe_folder_label.setText(str(store.folder))
            self._set_current_project_path(store.folder)
        except Exception:
            self._workflow.store = previous_store
            self._rollback_recipe_context(context)
            store.close()
            raise
        self._finish_recipe_context(context)
        if previous_store is not None:
            previous_store.close()
        self._recipe_notification("Saved · Load a source Parquet to begin")
        return store

    def _open_recipe_project_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Open recipe project folder")
        if folder:
            self._open_recipe_project(folder)

    def _open_recipe_project(self, folder):
        from ..project_io import is_recognized_project_bundle

        if is_recognized_project_bundle(folder):
            self._import_legacy_recipe_project(folder)
            return
        current = self._workflow.store
        if current is not None and current.folder == Path(folder).resolve():
            self._recipe_notification("This project is already open")
            return
        self._flush_recipe_layer_save()
        try:
            store = ProvenanceStore.open(folder)
        except Exception as exc:
            logger.exception("Could not open project")
            self._recipe_notification(str(exc))
            return
        source_id = store.data["active_source"]
        if source_id and not Path(store.data["sources"][source_id]["path"]).exists():
            path, _ = QFileDialog.getOpenFileName(
                self, "Locate the original Parquet source", "", "Parquet (*.parquet)"
            )
            if not path:
                store.close()
                return
            store.data["sources"][source_id]["path"] = path

        def verify(progress, cancelled):
            path = (
                store.resolve_source(
                    source_id, progress=progress, cancel_check=cancelled
                )
                if source_id
                else None
            )
            try:
                state = store.state()
            except ProvenanceError:
                binding = {
                    "version": 1,
                    "project_id": store.project_id,
                    "source_id": source_id,
                    "operation_id": store.head,
                }
                state = RecipeReplay(
                    store, atlas=self._atlas, progress=progress, cancel_check=cancelled
                ).recall(binding)
            if state:
                from ..neuron_state import decode_data_state

                decode_data_state(state)
            from ..project_layers import prepare_project_layers

            layers = prepare_project_layers(
                store, state, atlas=self._atlas, progress=progress, cancelled=cancelled
            )
            return store, path, state, layers

        def publish(result):
            opened, path, state, layers = result
            previous_store = self._workflow.store
            context = self._capture_recipe_context()
            self._hold_recipe_database = True
            try:
                self._workflow.attach(opened, close_previous=False)
                with self._workflow.restoring():
                    if path:
                        self._load_parquet_path(path)
                    else:
                        self._db = None
                        self._analysis_tab.set_database(None)
                        self._neuron_table.populate([])
                    if state:
                        self._restore_recipe_state(state)
                    self._merge_recipe_set_catalog()
                    self._clear_recipe_layers()
                    self._restore_recipe_interface(layers)
                self._save_recipe_interface()
                opened.checkpoint()
                self._recipe_folder_label.setText(str(opened.folder))
                self._set_current_project_path(opened.folder)
            except Exception:
                self._workflow.store = previous_store
                self._rollback_recipe_context(context)
                raise
            finally:
                self._hold_recipe_database = False
            self._finish_recipe_context(context)
            if previous_store is not None:
                previous_store.close()
            interrupted = sum(
                op["status"] == "interrupted"
                for op in opened.data["operations"].values()
            )
            self._recipe_notification(
                "Saved"
                + (
                    f" · {interrupted} interrupted operation(s) recovered; no incomplete result was applied"
                    if interrupted
                    else ""
                )
            )

        self._run_recipe_task(
            "Opening project", verify, publish, cleanup_error=store.close
        )

    def _import_legacy_recipe_project(self, folder):
        from ..project_io import load_project_bundle

        bundle = load_project_bundle(folder)
        destination = QFileDialog.getExistingDirectory(
            self, "Choose an empty folder for the imported recipe project"
        )
        if not destination:
            return
        original = bundle.manifest.get("source_parquet", {}).get("original_path")
        source = (
            Path(original)
            if original and Path(original).is_file()
            else bundle.source_parquet_path
        )
        self._create_recipe_project(destination)

        def publish(identity):
            self._verified_source_identity = identity
            try:
                self._load_parquet_path(source)
            finally:
                self._verified_source_identity = None
            with self._workflow.change(
                "project.legacy_import",
                {
                    "bundle": str(folder),
                    "history_incomplete": True,
                    "bundled_subset": source == bundle.source_parquet_path,
                },
            ):
                self._restore_recipe_state(bundle.table_state)
                self._restore_project_layers(bundle)
            self._recipe_notification(
                "Imported legacy state · earlier query/clustering history is unavailable. Legacy sets remain live until saved as a recipe revision."
            )

        self._run_recipe_task(
            "Importing legacy project",
            lambda progress, cancel: file_identity(
                source, progress=progress, cancel_check=cancel
            ),
            publish,
        )

    def _locate_recipe_source(self, source_id=None):
        store = self._workflow.store
        if store is None:
            return
        if source_id is None:
            selected = self._neuron_table._sets_panel._definition(
                self._neuron_table._sets_panel.selected_id()
            )
            source_id = (
                selected.recipe["source_id"]
                if selected and selected.recipe
                else store.data["active_source"]
            )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Locate the recorded source Parquet revision",
            "",
            "Parquet (*.parquet)",
        )
        if not path:
            return

        def publish(identity):
            store.update_source_location(source_id, identity)
            if store.data["active_source"] == source_id:
                state = store.state()
                with self._workflow.restoring():
                    self._load_parquet_path(path)
                    if state:
                        self._restore_recipe_state(state)
            self._recipe_notification("Saved · Source location verified and updated")

        self._run_recipe_task(
            "Verifying source location",
            lambda progress, cancel: file_identity(
                path, progress=progress, cancel_check=cancel
            ),
            publish,
        )

    def _merge_recipe_set_catalog(self):
        catalog = self._workflow.store.data["saved_sets"]
        if catalog:
            # Catalog is current; snapshots keep the exact historical references.
            self._neuron_table.neuron_sets.load_state(catalog, merge=True)
            self._neuron_table._on_sets_changed()

    def _checkpoint_recipe_project(self):
        try:
            self._recipe_layer_timer.stop()
            self._workflow.flush()
            if self._workflow._pending:
                raise ProvenanceError(
                    "Wait for the running project operation before saving a checkpoint."
                )
            if self._workflow.store.data["active_source"]:
                with self._workflow.change("data.checkpoint", {}):
                    pass
            self._save_recipe_interface()
        except Exception as exc:
            logger.exception("Project checkpoint failed")
            self._recipe_notification(str(exc))

    def _save_recipe_interface(self):
        from ..project_io import (
            _is_app_created_layer,
            _json_safe,
            _layer_display_metadata,
            _layer_kind,
        )

        store = self._workflow.store
        layers = []
        current_ids = set()
        for layer in self._iter_viewer_layers():
            if _is_app_created_layer(layer):
                current_ids.add(id(layer))
                item = {
                    "metadata": _json_safe(
                        {
                            "name": layer.name,
                            "layer_type": _layer_kind(layer),
                            "display": _layer_display_metadata(layer),
                            "metadata": dict(layer.metadata),
                        }
                    )
                }
                recipe = layer.metadata.get("rebuild_recipe")
                if recipe:
                    item["recipe"] = recipe
                else:
                    cached = self._recipe_layer_array_cache.get(id(layer))
                    cache_key = (str(store.folder), store.data["active_source"])
                    if (
                        cached is None
                        or cached[0] != cache_key
                        or cached[1] is not layer.data
                    ):
                        cached = cache_key, layer.data, store.put_array(layer.data)
                        self._recipe_layer_array_cache[id(layer)] = cached
                    item["array"] = cached[2]
                layers.append(item)
        self._recipe_layer_array_cache = {
            key: value
            for key, value in self._recipe_layer_array_cache.items()
            if key in current_ids
        }
        names = {item["metadata"]["name"] for item in layers}
        identities = {item["metadata"]["metadata"].get("layer_uuid") for item in layers}
        layers.extend(
            item
            for item in self._recipe_pending_layers
            if (
                item["metadata"]["metadata"].get("layer_uuid") not in identities
                if item["metadata"]["metadata"].get("layer_uuid")
                else item["metadata"]["name"] not in names
            )
        )
        store.save_interface(
            {
                "source_id": store.data["active_source"],
                "layers": layers,
                "region_appearance": self._region_appearance_store().to_palette_dict(),
                "comparison_board": self._comparison_state_payload(),
                "flatmap_cache": self._flatmap_tab.active_cache_reference(),
                "query_draft": self._query_panel.export_state(),
                "reference_selection": self._capture_reference_selection().to_state(),
                "set_lineage_view": getattr(self, "_set_lineage_view_state", {}),
            }
        )

    def _restore_recipe_interface(self, prepared=None):
        from ..region_appearance import RegionAppearanceStore

        store = self._workflow.store
        if prepared is None:
            from ..project_layers import prepare_project_layers

            prepared = prepare_project_layers(
                store, self._neuron_table.export_state(), atlas=self._atlas
            )
        state = prepared.interface
        if state.get("query_draft"):
            self._query_panel.restore_state(state["query_draft"])
        from ..reference_selection import ReferenceSelectionState

        self._reference_selection_state = ReferenceSelectionState.from_state(
            state.get("reference_selection")
        )
        self._restore_reference_selection()
        self._set_lineage_view_state = state.get("set_lineage_view", {})
        self._recipe_pending_layers = prepared.pending
        self._restore_project_layers(SimpleNamespace(layers=prepared.layers))
        self._refresh_selected_neuron_heatmap_dependents()
        self._recipe_layers_status.setText(
            f"Layers: {len(prepared.layers)} restored"
            + (
                f", {len(prepared.pending)} waiting for recovery. "
                + " ".join(prepared.notes)
                if prepared.pending
                else ". " + " ".join(prepared.notes)
            )
        )
        self._restore_comparison_board(state.get("comparison_board"))
        if state.get("region_appearance"):
            appearance = RegionAppearanceStore.from_palette_dict(
                state["region_appearance"]
            )
            self._region_appearance_editor.load_applied_store(appearance)
            self._on_region_appearance_applied(appearance)
        if state.get("flatmap_cache"):
            self._flatmap_tab.restore_cache_reference(state["flatmap_cache"])

    def _copy_recipe_project_dialog(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choose empty folder for project copy"
        )
        if not folder:
            return
        try:
            self._flush_recipe_layer_save()
            destination = Path(folder)
            if any(destination.iterdir()):
                raise ProvenanceError("Choose an empty folder for the project copy.")
            self._workflow.flush()
            shutil.copytree(
                self._workflow.store.folder,
                destination,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(".project.lock", ".*.tmp"),
            )
            self._recipe_notification(
                f"Project copy saved to {destination}; source Parquet remains external"
            )
        except Exception as exc:
            logger.exception("Project copy failed")
            self._recipe_notification(str(exc))

    def _load_recipe_source(self, filepath):
        self._workflow.require_project()

        def verified(identity):
            self._verified_source_identity = identity
            try:
                self._load_parquet_path(filepath)
            finally:
                self._verified_source_identity = None
            self._recipe_notification("Saved")

        self._run_recipe_task(
            "Verifying source Parquet",
            lambda progress, cancelled: file_identity(
                filepath, progress=progress, cancel_check=cancelled
            ),
            verified,
        )

    def _run_recipe_task(
        self, title, task, publish, *, cleanup_error=None, on_cancel=None
    ):
        from qtpy.QtWidgets import QProgressDialog

        if self._project_task is not None:
            raise ProvenanceError("Wait for the current project task to finish.")
        self._neuron_table.flush_query_edits()
        thread = QThread(self)
        worker = ProjectTask(task)
        dialog = QProgressDialog(title, "Cancel", 0, 0, self)
        dialog.setWindowTitle(title)
        dialog.setMinimumDuration(0)
        dialog.canceled.connect(worker.cancelled.set)
        worker.progress.connect(dialog.setLabelText)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)

        def finished(result):
            try:
                if worker.cancelled.is_set():
                    if cleanup_error:
                        cleanup_error()
                    if on_cancel:
                        on_cancel()
                    return
                publish(result)
            except Exception as exc:
                logger.exception("Could not publish project task")
                if cleanup_error and self._workflow.store is not result:
                    cleanup_error()
                self._recipe_notification(str(exc))

        def failed(message):
            if cleanup_error:
                cleanup_error()
            self._recipe_notification(message)

        worker.finished.connect(finished)
        worker.error.connect(failed)
        worker.done.connect(thread.quit)
        worker.done.connect(worker.deleteLater)

        def cleanup():
            dialog.close()
            self._project_task = None
            self._update_recipe_gates()
            self._neuron_table._sets_panel.refresh()
            self._schedule_recipe_layer_save()

        thread.finished.connect(cleanup)
        thread.finished.connect(thread.deleteLater)
        self._project_task = thread, worker, dialog
        self._update_recipe_gates()
        dialog.show()
        thread.start()

    def _recall_recipe_set(self, item, *, rebuild=False, revision=None):
        if not rebuild:
            try:
                self._workflow.select_saved_set(item)
                self._recipe_notification(
                    f"Loaded {item.name}. Current annotations maintained."
                )
            except ValueError as exc:
                self._recipe_notification(str(exc))
            return
        binding = (
            {**revision["recipe"], "members": revision["members"]}
            if revision
            else {**(item.recipe or {}), "members": list(item.members or ())}
        )
        if not binding.get("operation_id"):
            self._recipe_notification(
                "Legacy live set: save a new revision after establishing its source and cohort."
            )
            return
        store = self._workflow.store
        if not self._confirm_historical_regeneration(binding):
            return
        source = binding["source_id"]
        registered = store.data["sources"].get(source)
        if registered and not Path(registered["path"]).is_file():
            self._locate_recipe_source(source)
            return

        execution = {}

        def replay(progress, cancelled):
            engine = RecipeReplay(
                store, atlas=self._atlas, progress=progress, cancel_check=cancelled
            )
            execution["engine"] = engine
            state = engine.recall(binding, rebuild=rebuild)
            return state

        def publish(state):
            engine = execution["engine"]
            try:
                self._publish_recipe_state(state, binding, kind="project.regenerate")
            except Exception as exc:
                store.finish_replay(
                    engine.last_run_id,
                    "publication_failed",
                    error=str(exc),
                    publication={"status": "failed"},
                )
                raise
            store.finish_replay(
                engine.last_run_id,
                "verified",
                publication={"status": "completed", "head": store.head},
            )
            with self._workflow.restoring():
                self._merge_recipe_set_catalog()
            self._recipe_notification(
                "Saved · "
                + ("Rebuilt and verified" if rebuild else "Recalled and verified")
                + f" {item.name!r}"
            )

        self._run_recipe_task(
            "Rebuild from Source" if rebuild else "Recall Set",
            replay,
            publish,
            on_cancel=lambda: (
                store.finish_replay(execution["engine"].last_run_id, "cancelled")
                if execution.get("engine")
                else None
            ),
        )

    def _confirm_historical_regeneration(self, binding):
        from qtpy.QtWidgets import QMessageBox

        operation = self._workflow.store.data["operations"].get(
            binding["operation_id"], {}
        )
        source = self._workflow.store.data["sources"].get(binding["source_id"], {})
        answer = QMessageBox.warning(
            self,
            "Destructive Historical Regeneration",
            f"Regenerate to {operation.get('kind', 'recorded step')} at {operation.get('finished_at', 'the recorded time')}?\n\n"
            f"Source: {Path(source.get('path', binding['source_id'])).name}\n\n"
            "This replaces current tags, notes, and clustering assignments across this source with their historical values. "
            "Annotations added after this point will be removed from the working state.\n\n"
            "Recall Set and Run Query keep current annotations. Regeneration restores old annotations after verification.",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        return answer == QMessageBox.Yes

    def _regenerate_history_point(self, operation):
        binding = {
            "version": 1,
            "project_id": self._workflow.store.project_id,
            "source_id": operation["source_id"],
            "operation_id": operation["id"],
        }
        if operation.get("status") != "completed":
            self._recipe_notification(
                "Choose a completed recorded step; unfinished executions have no committed state to restore."
            )
            return
        if not self._confirm_historical_regeneration(binding):
            return

        def replay(progress, cancelled):
            return RecipeReplay(
                self._workflow.store,
                atlas=self._atlas,
                progress=progress,
                cancel_check=cancelled,
            ).recall(binding, rebuild=True)

        self._run_recipe_task(
            "Regenerate to Point — Replace Current Annotations",
            replay,
            lambda state: self._publish_recipe_state(
                state, binding, kind="project.regenerate"
            ),
        )

    def _prepare_set_clustering(self, widget, worker):
        from qtpy.QtWidgets import QMessageBox

        from ..provenance_workflow import bind_worker_members, worker_member_ids

        flow = self._workflow
        parent = flow.active_set()
        if parent is None:
            raise ProvenanceError("Select a saved set before clustering.")
        query = self._neuron_table.query()
        scope = getattr(widget, "_selected_cluster_region_scope", lambda: "")()
        if scope == "selected" or not query.root.children and not query.text:
            return
        choice = QMessageBox(self)
        choice.setWindowTitle("Choose Clustering Population")
        displayed = self._neuron_table.displayed_file_ids()
        choice.setText(
            f"A filter preview is active. Cluster all {len(parent.members):,} set members or the {len(displayed):,} displayed matches? Displayed matches will first be saved as a child set."
        )
        all_members = choice.addButton("All Set Members", QMessageBox.AcceptRole)
        displayed_members = choice.addButton(
            "Displayed Matches / Create Child Set", QMessageBox.ActionRole
        )
        choice.addButton(QMessageBox.Cancel)
        choice.exec()
        if choice.clickedButton() == displayed_members:
            from .set_name import request_set_name

            name = request_set_name(self, flow)
            if name is None:
                raise ProvenanceError("Clustering cancelled before computation.")
            previous = worker_member_ids(worker)
            child = self._neuron_table.commit_filter(name)
            if child is None:
                raise ProvenanceError("The filter could not be committed.")
            ids = (
                set(child.members)
                if previous is None
                else set(map(str, previous)) & set(child.members)
            )
            bind_worker_members(worker, sorted(ids))
        elif choice.clickedButton() != all_members:
            raise ProvenanceError("Clustering cancelled before computation.")

    def _capture_recipe_context(self):
        return {
            "db": self._db,
            "state": self._neuron_table.export_state(),
            "annotation_ref": self._workflow.annotation_ref,
            "project_path": self._current_project_path,
            "folder_label": self._recipe_folder_label.text(),
            "file_label": self._file_label.text(),
            "stats_label": self._stats_label.text(),
            "saved_table": copy.deepcopy(self._saved_table_state),
            "layers": list(self.viewer.layers),
            "pending_layers": copy.deepcopy(self._recipe_pending_layers),
            "layers_status": self._recipe_layers_status.text(),
        }

    def _finish_recipe_context(self, context):
        if context["db"] is not None and context["db"] is not self._db:
            context["db"].close()

    def _rollback_recipe_context(self, context):
        if self._db is not None and self._db is not context["db"]:
            self._db.close()
        self._db = context["db"]
        self._recipe_pending_layers = context["pending_layers"]
        self._recipe_layers_status.setText(context["layers_status"])
        self._saved_table_state = context["saved_table"]
        self._workflow.annotation_ref = context["annotation_ref"]
        with self._workflow.restoring():
            self._analysis_tab.set_database(self._db)
            if self._db is not None:
                self._search_tab.set_database(self._db)
                self._termini_section_widget.set_database(self._db)
            self._restore_recipe_state(context["state"])
            original = {id(layer) for layer in context["layers"]}
            for layer in list(self.viewer.layers):
                if id(layer) not in original:
                    self.viewer.layers.remove(layer)
            existing = {id(layer) for layer in self.viewer.layers}
            for index, layer in enumerate(context["layers"]):
                if id(layer) not in existing:
                    self.viewer.layers.insert(index, layer)
        self._file_label.setText(context["file_label"])
        self._stats_label.setText(context["stats_label"])
        self._recipe_folder_label.setText(context["folder_label"])
        self._set_current_project_path(context["project_path"])

    def _publish_recipe_state(self, state, binding, *, kind="project.recall"):
        context = self._capture_recipe_context()
        store = self._workflow.store
        path = store.data["sources"][binding["source_id"]]["path"]
        self._hold_recipe_database = True

        def publish(value):
            if self._db is None or str(self._db.parquet_path) != path:
                self._load_parquet_path(path)
            self._restore_recipe_state(value)

        try:
            self._workflow.restore_verified(
                state,
                binding,
                publish=publish,
                rollback=lambda _value: self._rollback_recipe_context(context),
                kind=kind,
            )
        finally:
            self._hold_recipe_database = False
        self._finish_recipe_context(context)

    def _return_to_working_table(self):
        try:
            binding, state = self._workflow.working_context()
        except ProvenanceError as exc:
            self._recipe_notification(str(exc))
            return

        def verify(progress, cancelled):
            self._workflow.store.resolve_source(
                binding["source_id"], progress=progress, cancel_check=cancelled
            )
            return state

        def publish(value):
            self._publish_recipe_state(value, binding, kind="project.return")
            with self._workflow.restoring():
                self._merge_recipe_set_catalog()
            self._recipe_notification("Saved · Working table restored")

        self._run_recipe_task("Return to Working Table", verify, publish)

    def _show_provenance(self, binding=None, *, history=False, lineage_set=None):
        import json

        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import (
            QDialog,
            QDialogButtonBox,
            QTabWidget,
            QTextEdit,
            QTreeWidget,
            QTreeWidgetItem,
            QWidget,
        )

        try:
            store = self._workflow.store
            operations = (
                list(store.data["operations"].values())
                if history
                else store.history(binding["operation_id"] if binding else None)
            )
        except Exception as exc:
            logger.exception("Could not display provenance")
            self._recipe_notification(str(exc))
            return
        dialog = QDialog(self)
        from ..provenance_replay import step_title
        from ..provenance_transitions import operation_counts

        dialog.setWindowTitle("Project History" if history else "Data provenance")
        dialog.resize(1000, 650)
        layout = QVBoxLayout(dialog)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        history_page = QWidget()
        history_layout = QVBoxLayout(history_page)
        tabs.addTab(history_page, "History / Details")
        tree = QTreeWidget()
        tree.setHeaderLabels(["Step", "Input neurons", "Output neurons", "Status"])

        def add(item, parent=None):
            input_count, output_count = operation_counts(
                item, store.data["operations"], store.data["sources"]
            )
            node = QTreeWidgetItem(
                [
                    step_title(item),
                    str(input_count) if input_count is not None else "",
                    str(output_count) if output_count is not None else "",
                    item["status"].replace("_", " "),
                ]
            )
            node.setData(0, Qt.UserRole, item)
            (parent.addChild(node) if parent else tree.addTopLevelItem(node))
            return node

        for item in operations:
            add(item)
        if history:
            for replay in store.data.get("replays", {}).values():
                parent = add({**replay, "kind": "Replay: " + replay["kind"]})
                for step in replay["steps"]:
                    node = QTreeWidgetItem(
                        [
                            step["kind"] + " · " + step.get("action", ""),
                            str(step["input_count"])
                            if step.get("input_count") is not None
                            else "",
                            str(step["output_count"])
                            if step.get("output_count") is not None
                            else "",
                            step["status"].replace("_", " "),
                        ]
                    )
                    node.setData(0, Qt.UserRole, step)
                    parent.addChild(node)
        tree.setColumnWidth(0, 380)
        history_layout.addWidget(tree, 2)
        editor = QTextEdit()
        editor.setReadOnly(True)
        tree.currentItemChanged.connect(
            lambda current, _previous: (
                editor.setPlainText(
                    json.dumps(
                        current.data(0, Qt.UserRole), indent=2, ensure_ascii=False
                    )
                )
                if current
                else None
            )
        )
        history_layout.addWidget(editor, 1)
        regenerate = QPushButton(
            "Regenerate to This Point — Replace Current Annotations"
        )
        regenerate.setToolTip(
            "Destructively restore source-wide tags, notes, and clustering assignments to the selected recorded step after verification."
        )

        def regenerate_selected():
            current = tree.currentItem()
            operation = current.data(0, Qt.UserRole) if current else None
            if operation and operation.get("id") in store.data["operations"]:
                dialog.accept()
                self._regenerate_history_point(operation)

        regenerate.clicked.connect(regenerate_selected)
        history_layout.addWidget(regenerate)
        from .set_visualizer import SetVisualizerWidget

        visualizer = SetVisualizerWidget(self, selected_set=lineage_set, parent=dialog)
        tabs.addTab(visualizer, "Set Lineage")
        if lineage_set:
            tabs.setCurrentWidget(visualizer)
        if tree.topLevelItemCount():
            tree.setCurrentItem(tree.topLevelItem(0))
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.finished.connect(visualizer.close)
        dialog.exec()
        if visualizer.thread:
            visualizer.thread.finished.connect(dialog.deleteLater)
        else:
            dialog.deleteLater()

    def _capture_reference_selection(self):
        from ..reference_selection import ReferenceSelectionState

        state = self.__dict__.setdefault(
            "_reference_selection_state", ReferenceSelectionState()
        )
        if getattr(self, "_atlas", None) is not None:
            state.remember(
                self._atlas,
                source=self._region_query_source_combo.currentIndex(),
                atlas_ids=self._whole_parquet_region_selector.get_selected_ids(False),
                include_descendants=self._whole_parquet_region_selector.include_children_enabled(),
                custom_ids=self._whole_parquet_custom_region_selector.get_selected_region_ids(),
            )
        return state

    def _restore_reference_selection(self):
        state = self.__dict__.get("_reference_selection_state")
        selection = state.selection(self._atlas) if state else {}
        self._region_query_source_combo.setCurrentIndex(selection.get("source", 0))
        self._whole_parquet_region_selector.set_selected_ids(
            selection.get("atlas_ids", ())
        )
        self._whole_parquet_region_selector.set_include_children_enabled(
            selection.get("include_descendants", True)
        )
        self._whole_parquet_custom_region_selector.set_selected_region_ids(
            selection.get("custom_ids", ())
        )
