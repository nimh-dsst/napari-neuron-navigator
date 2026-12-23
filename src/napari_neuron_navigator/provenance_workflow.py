"""Project-bound transactions shared by widgets and replayable operations."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps

from .annotation_store import AnnotationStore
from .neuron_provenance import (
    ProvenanceError,
    annotation_delta,
    atlas_description,
    json_value,
    state_members,
)
from .provenance_transitions import (
    computation_digest,
    pin_self_reference,
    record_transition,
)
from .saved_populations import SavedPopulationWorkflow, set_binding


def project_change(kind, parameters=None):
    """Record an attached widget's mutation as one durable transaction."""

    def decorate(method):
        signature = inspect.signature(method)
        accepts_args = any(
            parameter.kind
            in (
                parameter.POSITIONAL_ONLY,
                parameter.POSITIONAL_OR_KEYWORD,
                parameter.VAR_POSITIONAL,
            )
            for name, parameter in inspect.signature(method).parameters.items()
            if name != "self"
        )

        @wraps(method)
        def wrapped(self, *args, **kwargs):
            if not accepts_args:
                args = ()  # QPushButton.clicked also emits a checked flag.
            if kind.startswith("cohort."):
                bound = signature.bind(self, *args, **kwargs)
                if "file_ids" in bound.arguments:
                    bound.arguments["file_ids"] = list(bound.arguments["file_ids"])
                    args, kwargs = bound.args[1:], bound.kwargs
            workflow = self.__dict__.get("_workflow")
            if workflow is None or workflow.suspended:
                return method(self, *args, **kwargs)
            params = parameters(self, *args, **kwargs) if parameters else {}
            if kind.startswith("cohort.") and "file_ids" in bound.arguments:
                params = {
                    **params,
                    "file_ids": list(map(str, bound.arguments["file_ids"])),
                }
            try:
                with workflow.change(kind, params):
                    return method(self, *args, **kwargs)
            except ProvenanceError as exc:
                workflow.report_error(str(exc))
                return None

        return wrapped

    return decorate


def project_result(method):
    """Commit a worker result using the inputs captured before thread launch."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        workflow = self.__dict__.get("_workflow")
        identity = self.__dict__.get("_recipe_operation_id")
        if workflow is None or workflow.suspended:
            return method(self, *args, **kwargs)
        if identity is None:
            if (self.__dict__.get("_regional_query_snapshot") or {}).get("cancelled"):
                return method(self, *args, **kwargs)
            return None
        if (
            workflow.store.data["operations"].get(identity, {}).get("status")
            != "running"
        ):
            return None
        sender = self.sender() if hasattr(self, "sender") else None
        if getattr(sender, "_recipe_run_id", identity) != identity:
            return None
        snapshot = self.__dict__.get("_regional_query_snapshot") or {}
        stale = snapshot.get("cancelled") or snapshot.get("mask_changed")
        if snapshot.get("atlas_object") is not None:
            stale = stale or snapshot["atlas_object"] is not self._atlas
        if snapshot.get("result_action") == "tag":
            stale = stale or set(map(str, self._current_table_file_ids())) != set(
                snapshot.get("input_file_ids") or ()
            )
        if method.__name__ == "_finished" and args[0] != self._generation:
            stale = True
        if stale:
            fail_project_worker(
                self, "The operation was cancelled or its inputs changed."
            )
            return method(self, *args, **kwargs)
        expected_atlas = (
            workflow.store.data["operations"][identity]["parameters"]
            .get("worker", {})
            .get("inputs", {})
            .get("atlas", {})
            .get("$atlas")
        )
        if (
            expected_atlas is not None
            and atlas_description(getattr(self, "_atlas", None)) != expected_atlas
        ):
            message = "Discarded clustering result because the atlas inputs changed."
            fail_project_worker(self, message)
            if method.__name__ in {"_on_correlation_finished", "_on_search_finished"}:
                self._on_error(message)
            elif method.__name__ == "_finished":
                self._error(args[0], message)
            return None
        from .provenance_replay import assignment_map, unassigned_ids

        result = args[-1]
        operation = workflow.store.data["operations"][identity]
        try:
            extra = {}
            if operation["kind"] == "clustering.run":
                extra["result_assignments"] = assignment_map(result)
                extra["result_order"] = list(extra["result_assignments"])
                extra["result_unassigned"] = unassigned_ids(result)
                extra["result_metadata"] = json_value(getattr(result, "metadata", None))
            elif operation["kind"] == "search.run":
                result.metadata["recipe"] = captured_worker_binding(self)
                workflow.publish_search_set(identity, result)
                return method(self, *args, **kwargs)
            else:
                rows = getattr(result, "rows", result)
                extra["result_file_ids"] = list(map(str, rows["file_id"]))
            with workflow.publish_worker(identity, extra=extra):
                return method(self, *args, **kwargs)
        except (ValueError, TypeError) as exc:
            workflow.fail(identity, str(exc))
            workflow.report_error(str(exc))
            return None
        finally:
            self._recipe_operation_id = None

    return wrapped


def capture_project_worker(widget, worker, *, name, metadata=None):
    workflow = widget.__dict__.get("_workflow")
    if workflow is not None:
        identity = widget.__dict__.get("_recipe_operation_id")
        if identity and identity in workflow._pending:
            workflow.bind_analysis_worker(identity, worker)
        else:
            widget._recipe_operation_id = workflow.capture_worker(
                worker, name=name, metadata=metadata
            )
        worker._recipe_run_id = widget._recipe_operation_id


def fail_project_worker(widget, message):
    workflow = widget.__dict__.get("_workflow")
    identity = widget.__dict__.get("_recipe_operation_id")
    if workflow and identity:
        workflow.fail(identity, str(message))
        widget._recipe_operation_id = None


def captured_worker_binding(widget):
    workflow = widget.__dict__.get("_workflow")
    identity = widget.__dict__.get("_recipe_operation_id")
    if workflow is None or identity is None:
        return None
    return {
        "version": 1,
        "project_id": workflow.store.project_id,
        "operation_id": identity,
        "source_id": workflow.store.data["active_source"],
        "annotation_ref": workflow.annotation_ref,
        "input_set": workflow.store.data["operations"][identity]["parameters"].get(
            "input_set"
        ),
        "included_file_ids": workflow.store.data["operations"][identity][
            "parameters"
        ].get("included_file_ids"),
    }


def worker_member_ids(worker):
    settings = getattr(worker, "settings", None)
    if isinstance(settings, dict):
        return settings.get("file_ids")
    if settings is not None and hasattr(settings, "file_ids"):
        return settings.file_ids
    return getattr(worker, "_file_ids", None)


def bind_worker_members(worker, file_ids):
    from dataclasses import is_dataclass, replace

    settings = getattr(worker, "settings", None)
    if isinstance(settings, dict):
        worker.settings = {**settings, "file_ids": list(file_ids)}
    elif is_dataclass(settings) and hasattr(settings, "file_ids"):
        worker.settings = replace(settings, file_ids=tuple(file_ids))
    else:
        worker._file_ids = list(file_ids)


class ProjectWorkflow(SavedPopulationWorkflow):
    """The application must attach this before exposing project controls."""

    def __init__(
        self,
        snapshot,
        restore,
        *,
        notify=None,
        flush_inputs=None,
        active_set_reference=None,
        name_selection=lambda: None,
        selection_saved=lambda: None,
        query_color_preference: Callable[[], bool] = lambda: True,
    ):
        self.snapshot = snapshot
        self.restore = restore
        self.notify = notify or (lambda _message: None)
        self.flush_inputs = flush_inputs or (lambda: None)
        self.store = None
        self.suspended = False
        self.depth = 0
        self.operation_id = None
        self.annotation_ref = None
        self._pending = {}
        self._recoverable = {}
        self._active_set_reference_provider = active_set_reference
        self.name_selection = name_selection
        self.selection_saved = selection_saved
        self.query_color_preference = query_color_preference

    def report_error(self, message):
        self.notify(message)

    def require_project(self, *, source=False):
        if self.store is None:
            raise ProvenanceError(
                "Choose a project folder before starting project work."
            )
        self.store.require_writable()
        if source and not self.store.data["active_source"]:
            raise ProvenanceError("Load a source Parquet in this project first.")
        if source:
            from pathlib import Path

            identity = self.store.data["sources"][self.store.data["active_source"]]
            try:
                stat = Path(identity["path"]).stat()
            except OSError as exc:
                raise ProvenanceError(
                    "The source Parquet is unavailable. Locate its original revision before continuing."
                ) from exc
            if (stat.st_size, stat.st_mtime_ns) != (
                identity["size_bytes"],
                identity["mtime_ns"],
            ):
                raise ProvenanceError(
                    "The source Parquet changed. Load it as a new revision or locate the original file."
                )

    def attach(self, store, *, close_previous=True):
        if self.depth or self._pending or self._recoverable:
            raise ProvenanceError(
                "Finish or cancel running project operations before switching projects."
            )
        previous = self.store
        self.store = store
        source = store.data["active_source"]
        head = store.data["operations"].get(store.head, {})
        self.annotation_ref = head.get(
            "annotation_ref",
            head.get("transition", {})
            .get("provenance", {})
            .get("annotation_ref", store.data.get("annotation_heads", {}).get(source)),
        )
        self.annotation_ref = store.data.get("annotation_heads", {}).get(
            source, self.annotation_ref
        )
        if close_previous and previous is not None and previous is not store:
            previous.close()

    @contextmanager
    def restoring(self):
        was_suspended = self.suspended
        self.suspended = True
        try:
            yield
        finally:
            self.suspended = was_suspended

    def activate_source(self, identity, state, *, source_annotations=()):
        self.require_project()
        source_id = self.store.register_source(identity)
        self.annotation_ref = self.store.data.get("annotation_heads", {}).get(source_id)
        assignment_ref = self.store.data.get("assignment_heads", {}).get(source_id)
        if assignment_ref:
            state["cluster_assignments"] = self.store.get_artifact(assignment_ref)
        if (
            source_id not in self.store.data.get("annotation_heads", {})
            and source_annotations
        ):
            self.annotation_ref = AnnotationStore(self.store).update(
                None, source_annotations
            )
        operation = self.store.begin(
            "source.open", {"source_id": source_id}, parents=[], source_id=source_id
        )
        state["provenance"] = {
            "version": 1,
            "project_id": self.store.project_id,
            "head": operation,
            "source_id": source_id,
            "annotation_ref": self.annotation_ref,
        }
        state["version"] = 5
        transition, parents, components = record_transition(
            self.store,
            self.store.data["operations"][operation],
            {"entries": []},
            state,
            {
                "annotations": self.store.data.get("annotation_origins", {}).get(
                    source_id
                )
            },
        )
        self.store.complete(
            operation,
            state,
            extra={
                "transition": transition,
                "parents": parents,
                "components": components,
                "annotation_ref": self.annotation_ref,
            },
        )
        with self.restoring():
            self.restore(AnnotationStore(self.store).apply(self.annotation_ref, state))
        self.notify("Saved")

    def begin(self, kind, parameters):
        self.flush_inputs()
        self.require_project(source=True)
        if self._pending and not self.depth:
            raise ProvenanceError(
                "Finish or cancel the running project operation first."
            )
        before = self.snapshot()
        if kind.startswith("annotations.") or kind in {"data.query", "set.capture"}:
            parent = self.active_set()
            if parent and parent.recipe:
                parameters = {**parameters, "input_set": set_binding(parent)}
        parameters = {**parameters, "input_state": self.store.put_artifact(before)}
        parents = None
        if kind == "search.run":
            source = self.store.data["active_source"]
            parents = [
                p
                for p in (
                    (parameters.get("input_set") or {}).get("operation_id")
                    or self.store.data["source_roots"].get(source),
                    self.store.data.get("annotation_origins", {}).get(source),
                )
                if p
            ]
        identity = self.store.begin(kind, parameters, parents=parents)
        self._pending[identity] = {
            "project_id": self.store.project_id,
            "source_id": self.store.data["active_source"],
            "before": before,
            "components": copy.deepcopy(self.store.data.get("components", {})),
        }
        self.notify(
            "Saving"
            if not kind.startswith("clustering")
            else "Running clustering; inputs saved"
        )
        return identity

    def finish(self, identity, *, extra=None):
        pending = copy.deepcopy(self._pending.get(identity))
        raw_state = self.snapshot()
        annotation_ref = self.annotation_ref
        try:
            return self._finish_record(identity, extra=extra)
        except ProvenanceError:
            if self.store.error and pending is not None:
                self._recoverable[identity] = {
                    "state": raw_state,
                    "extra": copy.deepcopy(extra or {}),
                    "pending": pending,
                    "annotation_ref": annotation_ref,
                }
            raise

    def _finish_record(self, identity, *, extra=None):
        self.require_project(source=True)
        pending = self._pending.get(identity)
        if pending is None:
            raise ProvenanceError(
                "This operation does not belong to the active project."
            )
        if (
            pending["project_id"] != self.store.project_id
            or pending["source_id"] != self.store.data["active_source"]
        ):
            raise ProvenanceError(
                "The project/source changed while this operation was running."
            )
        before = pending["before"]
        state = self.snapshot()
        changes = annotation_delta(before, state)
        # Keep unchanged annotations for neurons outside the current Data cohort.
        annotation_ref = self.annotation_ref
        if changes:
            annotation_ref = AnnotationStore(self.store).update(
                self.annotation_ref, state.get("entries", ())
            )
        state["provenance"] = {
            "version": 1,
            "project_id": self.store.project_id,
            "head": identity,
            "source_id": self.store.data["active_source"],
            "annotation_ref": annotation_ref,
        }
        extra = {
            **(extra or {}),
            "annotation_delta": changes,
            "annotation_ref": annotation_ref,
        }
        if (
            self.store.data["operations"][identity]["kind"] == "clustering.run"
            and "result_assignments" in extra
        ):
            extra.setdefault("result_order", list(extra["result_assignments"]))
            existing = {
                a["assignment_id"]
                for a in before.get("cluster_assignments", {}).get("sets", ())
            }
            extra["assignment_bindings"] = [
                a
                for a in state.get("cluster_assignments", {}).get("sets", ())
                if a["assignment_id"] not in existing
            ]
            extra["input_set"] = self.store.data["operations"][identity][
                "parameters"
            ].get("input_set")
        state["version"] = 5
        transition, parents, components = record_transition(
            self.store,
            self.store.data["operations"][identity],
            before,
            state,
            pending["components"],
        )
        extra.update(
            transition=transition,
            parents=parents,
            components=components,
            computation_digest=computation_digest(
                self.store.data["operations"][identity], transition
            ),
        )
        self.store.complete(identity, state, extra=extra)
        self.annotation_ref = annotation_ref
        del self._pending[identity]
        self.notify("Saved")
        return state

    def fail(self, identity, message, *, status="failed"):
        if identity not in self._pending:
            operation = (
                self.store.data["operations"].get(identity) if self.store else None
            )
            if operation and operation["status"] == "running":
                self.store.fail(identity, str(message), status=status)
            return
        self._pending.pop(identity)
        if status == "failed" and "cancel" in str(message).lower():
            status = "cancelled"
        elif status == "failed" and any(
            word in str(message).lower()
            for word in ("stale", "discarded", "inputs changed")
        ):
            status = "discarded"
        try:
            self.store.fail(identity, message, status=status)
        except ProvenanceError:
            pass
        self.notify(str(message))

    @contextmanager
    def change(self, kind, parameters):
        if self.suspended or self.depth:
            self.depth += 1
            try:
                yield
            finally:
                self.depth -= 1
            return
        self.require_project(source=True)
        self.flush_inputs()
        before = self.snapshot()
        identity = self.begin(kind, parameters)
        self.depth = 1
        self.operation_id = identity
        try:
            yield
            after = self.snapshot()
            if kind.startswith(("cohort.", "region.")):
                after = AnnotationStore(self.store).apply(self.annotation_ref, after)
                with self.restoring():
                    self.restore(after)
            self.finish(identity)
        except Exception as exc:
            with self.restoring():
                self.restore(before)
            self.fail(identity, str(exc))
            raise
        finally:
            self.depth = 0
            self.operation_id = None

    def recipe_binding(self):
        self.require_project(source=True)
        return {
            "version": 1,
            "project_id": self.store.project_id,
            "operation_id": self.operation_id,
            "source_id": self.store.data["active_source"],
            "history_complete": not any(
                op["parameters"].get("history_incomplete") or not op.get("transition")
                for op in self.store.history()
            )
            and not bool(
                self.operation_id
                and self.store.data["operations"][self.operation_id]["parameters"].get(
                    "history_incomplete"
                )
            ),
        }

    def save_set(self, sets, name, query, *, set_id=None, context):
        from uuid import uuid4

        self.require_project(source=True)
        set_id = set_id or uuid4().hex
        name = self.validate_set_name(name, set_id=set_id)
        catalog = self.store.data.get("saved_sets", {}).get("sets", ())
        if any(
            item["name"].casefold() == name.strip().casefold()
            and item["set_id"] != set_id
            for item in catalog
        ):
            raise ProvenanceError("A neuron set with that name already exists.")
        latest = next((item for item in catalog if item["set_id"] == set_id), None)
        revisions = None
        if latest and latest.get("recipe"):
            revisions = [
                *latest.get("revisions", ()),
                {
                    "name": latest["name"],
                    "recipe": latest["recipe"],
                    "members": latest["members"],
                },
            ]
        with self.change(
            "set.capture", {"name": name, "query": query.to_state(), "set_id": set_id}
        ):
            members = state_members(self.snapshot())
            previous = sets.get(set_id)
            changed = False
            if previous is not None:
                from .neuron_query import QueryEvaluator

                original_members = (
                    previous.members
                    if previous.members is not None
                    else tuple(sorted(QueryEvaluator(context).set_members(set_id)))
                )
                query, changed = pin_self_reference(
                    query, set_id, original_members, previous.name
                )
                if changed:
                    self.store.amend_request(
                        self.operation_id,
                        {
                            "pinned_set_inputs": [
                                {
                                    "set_id": set_id,
                                    "recipe": previous.recipe,
                                    "members": list(original_members),
                                }
                            ],
                            "resolved_query": query.to_state(),
                            "history_incomplete": previous.recipe is None,
                        },
                    )
            item = sets.save(
                name,
                query,
                set_id=set_id,
                context=context,
                members=members,
                recipe=self.recipe_binding(),
                revisions=revisions,
            )
            if changed:
                state = self.snapshot()
                state["data_query"] = query.to_state()
                with self.restoring():
                    self.restore(state)
            return item

    def begin_search(self, request, name):
        from uuid import uuid4

        from .provenance_replay import materialize_candidates

        name = self.validate_set_name(name)
        binding = self.capture_analysis_input(
            request.candidate_scope, request.candidate_file_ids, output_name=name
        )
        if binding["input_scope"] == "whole_source":
            source = self.store.data["active_source"]
            request = materialize_candidates(
                request, self.store.data["sources"][source]["path"]
            )
            binding["included_file_ids"] = list(request.candidate_file_ids)
        identity = self.begin(
            "search.run",
            {
                "name": name,
                "request": json_value(request),
                "metadata": {"scope": request.candidate_scope},
                "input_active_set": self.snapshot().get("active_set"),
                "population": {"set_id": uuid4().hex, "name": name},
                **binding,
            },
        )
        return identity, request

    def bind_analysis_worker(self, identity, worker):
        from .provenance_replay import worker_specification

        params = self.store.data["operations"][identity]["parameters"]
        if type(worker).__name__ == "SearchWorker":
            actual = worker._request.candidate_file_ids
            if (
                list(worker._request.reference_file_ids)
                != params["request"]["reference_file_ids"]
            ):
                raise ProvenanceError("Search references changed after preflight.")
        else:
            actual = worker_member_ids(worker)
        expected = params.get("included_file_ids")
        if expected is not None and (
            actual is None or list(map(str, actual)) != expected
        ):
            raise ProvenanceError("The analysis input changed after preflight.")
        spec = worker_specification(worker, self.store)
        if params.get("input_scope") == "whole_source":
            spec["input_scope"] = "whole_source"
        self.store.amend_request(identity, {"worker": spec})

    def capture_worker(self, worker, *, name, metadata=None):
        """Direct launches use the same bindings as the two-stage UI paths."""
        from .provenance_replay import worker_specification

        self.require_project(source=True)
        worker_class = type(worker).__name__
        if worker_class == "SearchWorker":
            name = self.validate_set_name(name)
            identity, worker._request = self.begin_search(worker._request, name)
        elif "Cluster" in worker_class or "Correlation" in worker_class:
            scope = getattr(getattr(worker, "settings", None), "scope", None)
            scope = scope or (metadata or {}).get("scope", "table")
            binding = self.capture_analysis_input(scope, worker_member_ids(worker))
            if worker_member_ids(worker) is None:
                bind_worker_members(worker, binding["included_file_ids"])
            identity = self.begin(
                "clustering.run", {"name": name, "metadata": metadata or {}, **binding}
            )
        else:
            return self.begin(
                "region.worker",
                {
                    "name": name,
                    "worker": worker_specification(worker, self.store),
                    "metadata": metadata or {},
                },
            )
        try:
            self.bind_analysis_worker(identity, worker)
        except Exception as exc:
            self.fail(identity, str(exc))
            raise
        return identity

    def combine_cohorts(self, bindings, mode="union"):
        """Combine recorded cohorts with explicit, source-scoped parent edges."""
        from .neuron_state import NeuronEntry
        from .provenance_replay import RecipeReplay

        self.require_project(source=True)
        if mode not in {"union", "intersection", "difference"} or not bindings:
            raise ProvenanceError(
                "Choose union, intersection, or difference and at least one input cohort."
            )
        if any(
            binding["project_id"] != self.store.project_id
            or binding["source_id"] != self.store.data["active_source"]
            for binding in bindings
        ):
            raise ProvenanceError(
                "Cohort combinations require the same project and source revision."
            )
        states = [RecipeReplay(self.store).recall(binding) for binding in bindings]
        groups = [[str(row["file_id"]) for row in state["entries"]] for state in states]
        ids = (
            list(dict.fromkeys(fid for group in groups for fid in group))
            if mode == "union"
            else [
                fid
                for fid in groups[0]
                if all(
                    (fid in set(group)) == (mode == "intersection")
                    for group in groups[1:]
                )
            ]
        )
        with self.change(
            "cohort.combine",
            {
                "mode": mode,
                "input_heads": [binding["operation_id"] for binding in bindings],
            },
        ):
            state = self.snapshot()
            existing = {str(row["file_id"]): row for row in state["entries"]}
            state["entries"] = [
                existing.get(fid, NeuronEntry(fid).to_state()) for fid in ids
            ]
            with self.restoring():
                self.restore(state)

    @contextmanager
    def publish_worker(self, identity, *, extra=None):
        """Apply a finished worker transaction; roll back if persistence fails."""
        pending = self._pending.get(identity)
        if pending is None:
            raise ProvenanceError(
                "This result no longer has a pending project operation."
            )
        try:
            with self.restoring():
                yield
                operation = self.store.data["operations"][identity]
                if operation["kind"].startswith("region."):
                    state = AnnotationStore(self.store).apply(
                        self.annotation_ref, self.snapshot()
                    )
                    # Query-produced tag edits take precedence over the overlay.
                    changes = annotation_delta(pending["before"], self.snapshot())
                    for row in state.get("entries", ()):
                        row.update(changes.get(str(row["file_id"]), {}))
                    self.restore(state)
            self.finish(identity, extra=extra)
        except Exception as exc:
            with self.restoring():
                self.restore(pending["before"])
            self.fail(identity, str(exc))
            raise

    def restore_verified(
        self, state, binding, *, publish=None, rollback=None, kind="project.recall"
    ):
        """Publish a verified recall without changing any historical recipe."""
        self.require_project()
        self.flush_inputs()
        before = self.snapshot()
        previous_ref = self.store.put_artifact(before)
        previous_annotation = self.annotation_ref
        previous_context = {
            "version": 1,
            "project_id": self.store.project_id,
            "source_id": self.store.data["active_source"],
            "operation_id": self.store.head,
            "state_ref": previous_ref,
            "annotation_ref": self.annotation_ref,
            "components": copy.deepcopy(self.store.data.get("components", {})),
        }
        parents = [binding["operation_id"]]
        identity = self.store.begin(
            kind,
            {
                "recipe": binding,
                "previous_state": previous_ref,
                "previous_context": previous_context,
            },
            parents=parents,
            source_id=binding["source_id"],
        )
        try:
            with self.restoring():
                (publish or self.restore)(copy.deepcopy(state))
            restored = copy.deepcopy(state)
            restored["version"] = 5
            restored["provenance"] = {
                **restored.get("provenance", {}),
                "head": identity,
                "source_id": binding["source_id"],
            }
            base_components = self.store.data["operations"][
                binding["operation_id"]
            ].get("components", {})
            transition, parents, components = record_transition(
                self.store,
                self.store.data["operations"][identity],
                before,
                restored,
                base_components,
            )
            self.store.complete(
                identity,
                restored,
                extra={
                    "recalled_operation": binding["operation_id"],
                    "transition": transition,
                    "parents": parents,
                    "components": components,
                    "annotation_ref": restored["provenance"].get("annotation_ref"),
                },
            )
            self.annotation_ref = state.get("provenance", {}).get("annotation_ref")
        except Exception as exc:
            with self.restoring():
                (rollback or self.restore)(before)
            self.annotation_ref = previous_annotation
            self.store.fail(identity, str(exc))
            raise
        self.notify("Saved")

    def working_context(self):
        context = self.store.data.get("return_context") if self.store else None
        if not context:
            raise ProvenanceError("There is no earlier working table to return to.")
        return context, self.store.get_artifact(context["state_ref"])

    def flush(self):
        if self.store is None:
            raise ProvenanceError("Choose a project folder before saving.")
        self.store.checkpoint()
        for identity, recovery in list(self._recoverable.items()):
            before = self.snapshot()
            try:
                with self.restoring():
                    self.restore(recovery["state"])
                self._pending[identity] = recovery["pending"]
                self.annotation_ref = recovery["annotation_ref"]
                self._finish_record(identity, extra=recovery["extra"])
            except Exception:
                with self.restoring():
                    self.restore(before)
                self._pending.pop(identity, None)
                raise
            del self._recoverable[identity]
        self.flush_inputs()
        self.notify("Saved")
