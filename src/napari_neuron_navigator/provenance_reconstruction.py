"""Replay orchestration: preflight, cache reuse, state reconstruction and reports."""

from __future__ import annotations

import copy

from .neuron_provenance import ProvenanceError, ReplayCancelled, state_members
from .provenance_transitions import (
    KINDS,
    apply_transition,
    fingerprint,
    operation_counts,
)


class ReplayDiverged(ProvenanceError):
    """A result differs from the original scientific state."""


class ReconstructionMixin:
    def recall(self, binding, *, rebuild=False):
        if (
            binding.get("version") != 1
            or binding.get("project_id") != self.store.project_id
        ):
            raise ProvenanceError(
                "This recipe belongs to another project or has an unsupported version."
            )
        self.last_run_id = self.store.begin_replay(binding, rebuild)
        self.steps = []
        try:
            operations = self.store.history(binding["operation_id"])
            if not operations:
                raise ProvenanceError("Missing recipe operations.")
            self.preflight(operations, rebuild=rebuild)
            states = {}
            self._population_states = states
            for index, operation in enumerate(operations, 1):
                self.check_cancelled()
                self.progress(
                    f"{'Rebuilding' if rebuild else 'Verifying'} {index}/{len(operations)}: {operation['kind']}"
                )
                step = {
                    "operation_id": operation["id"],
                    "kind": operation["kind"],
                    "status": "running",
                }
                self.steps.append(step)
                self._verify_population_input(operation)
                state = None
                if not rebuild:
                    try:
                        state = self.store.get_artifact(operation["state_ref"])
                        if (
                            operation.get("transition")
                            and fingerprint(state)
                            != operation["transition"]["fingerprint"]
                        ):
                            raise ReplayDiverged(
                                "Cached Data state differs from its verification record."
                            )
                    except ProvenanceError as exc:
                        if isinstance(exc, ReplayDiverged) or not operation.get(
                            "transition"
                        ):
                            raise
                        step["cache_note"] = str(exc)
                if state is None:
                    computed_ids = self.compute(operation)
                    state = apply_transition(
                        self.store, operation, states, computed_ids=computed_ids
                    )
                    self.store.put_artifact(state)  # regenerate a reusable cache
                    step["action"] = "recomputed"
                else:
                    step["action"] = "reused"
                states[operation["id"]] = state
                input_count, output_count = operation_counts(
                    operation, self.store.data["operations"], self.store.data["sources"]
                )
                step.update(
                    status="verified",
                    input_count=input_count,
                    output_count=output_count,
                )
            result = copy.deepcopy(states[binding["operation_id"]])
            members = state_members(result)
            if (
                binding.get("members") is not None
                and tuple(sorted(binding["members"])) != members
            ):
                raise ReplayDiverged("Final saved membership changed during replay.")
            self.check_cancelled()
            self.store.finish_replay(self.last_run_id, "verified", steps=self.steps)
            return result
        except Exception as exc:
            message = str(exc).lower()
            if isinstance(exc, ReplayCancelled):
                status = "cancelled"
            elif isinstance(exc, ReplayDiverged) or any(
                word in message
                for word in (
                    "diverg",
                    "membership changed",
                    "metric changed",
                    "tags changed",
                )
            ):
                status = "diverged"
            elif "legacy" in message or "incomplete" in message:
                status = "incomplete_history"
            elif "unsupported" in message or "no replay adapter" in message:
                status = "unsupported"
            elif isinstance(exc, OSError) or any(
                word in message
                for word in (
                    "missing",
                    "corrupt",
                    "locate",
                    "unavailable",
                    "original atlas",
                )
            ):
                status = "missing_input"
            else:
                status = "failed"
            if self.steps and self.steps[-1]["status"] == "running":
                self.steps[-1].update(status=status, error=str(exc))
            try:
                self.store.finish_replay(
                    self.last_run_id, status, steps=self.steps, error=str(exc)
                )
            except ProvenanceError:
                pass  # a durable running record is recovered as interrupted
            raise

    def _verify_population_input(self, operation):
        """Check explicit bindings on cache hits and rebuilds without migrating old runs."""
        from .saved_populations import selection_query

        params = operation["parameters"]
        selection = params.get("selection_origin") == "selected_rows"
        if not selection and params.get("input_scope") not in {
            "whole_source",
            "selected_rows",
            "saved_set",
        }:
            return
        ids = params["file_ids" if selection else "included_file_ids"]
        if not selection:
            inputs = params["worker"]["inputs"]
            if operation["kind"] == "search.run":
                request = inputs["request"]["fields"]
                for field in (
                    "candidate_file_ids",
                    "reference_file_ids",
                    "candidate_scope",
                ):
                    if request[field] != params["request"][field]:
                        raise ReplayDiverged("Search inputs changed after preflight.")
                worker_ids = request["candidate_file_ids"]
            else:
                worker_ids = inputs.get(
                    "file_ids",
                    inputs.get("settings", {}).get("fields", {}).get("file_ids"),
                )
                if params.get("request", {}).get("file_ids", ids) != ids:
                    raise ReplayDiverged("Clustering inputs changed after preflight.")
            if worker_ids != ids:
                raise ReplayDiverged(
                    "Analysis input order or membership changed during replay."
                )
            if params["input_scope"] == "whole_source":
                return
        binding = params.get("parent" if selection else "input_set") or {}
        revision = binding.get("revision")
        state = self._population_states.get(revision)
        if (
            state is None
            or revision != binding.get("operation_id")
            or binding.get("source_id") != operation["source_id"]
            or binding.get("project_id") != self.store.project_id
            or revision not in operation["parents"]
            or not any(
                s["set_id"] == binding.get("set_id")
                and (s.get("recipe") or {}).get("operation_id") == revision
                for s in state.get("neuron_sets", {}).get("sets", ())
            )
        ):
            raise ReplayDiverged("Missing or divergent input set revision.")
        members = set(state_members(state))
        if selection:
            if (
                not set(ids) <= members
                or sorted(ids) != operation["result_file_ids"]
                or params["operation"] != "retain"
                or operation["transition"]["input_cohort"] != revision
                or operation["published_set"]["query"]
                != selection_query(ids).to_state()
            ):
                raise ReplayDiverged("Selected membership changed during replay.")
            return
        if sorted(ids) != sorted(members):
            raise ReplayDiverged("Analysis membership changed during replay.")

    def preflight(self, operations, *, rebuild):
        from .provenance_replay import WORKERS

        self._prepared_inputs = {}
        for operation in operations:
            self.check_cancelled()
            self.source(operation["source_id"])
            params = operation["parameters"]
            transition = operation.get("transition")
            if rebuild and (not transition or params.get("history_incomplete")):
                raise ProvenanceError(
                    "Incomplete legacy history: recall the saved snapshot or recreate the missing operations before rebuilding."
                )
            if transition:
                if transition.get("version") != 1 or operation["kind"] not in KINDS:
                    raise ProvenanceError("Unsupported state transition.")
                for key in ("context_ref", "annotation_inputs", "presentation_ref"):
                    self.store.get_artifact(transition[key])
                if "query_error" not in transition:
                    context = self.store.get_artifact(transition["context_ref"])
                    context["entries"] = [
                        {"file_id": fid} for fid in transition["presentation_order"]
                    ]
                    context["provenance"] = transition["provenance"]
                    # Validate references/regex before running any expensive
                    # upstream worker. This does not supply rebuilt membership.
                    state_members(context)
                self._check_input_artifacts(
                    {
                        key: value
                        for key, value in params.items()
                        if key != "input_state"
                    }
                )
            else:
                self.store.get_artifact(operation["state_ref"])
                self._check_input_artifacts(params)
            if "worker" in params:
                spec = params["worker"]
                if spec.get("version") != 1 or spec.get("class") not in WORKERS:
                    raise ProvenanceError("Unsupported computation recipe.")
                needs_compute = rebuild
                if not needs_compute and transition:
                    try:
                        self.store.get_artifact(operation["state_ref"])
                    except ProvenanceError:
                        needs_compute = True
                if needs_compute:
                    # Resolve all atlases, profiles, masks and value codecs before
                    # the first numerical step. No late missing-input surprise.
                    self._prepared_inputs[id(spec)] = self.worker_inputs(spec)

    def compute(self, operation):
        from .provenance_replay import assignment_map

        kind, params = operation["kind"], operation["parameters"]
        if kind in {"set.membership", "set.combine", "set.select"}:

            def members(binding):
                value = self._population_states.get(binding["operation_id"])
                if value is None:
                    raise ProvenanceError("Missing reconstructed input set revision.")
                return set(state_members(value))

            if kind == "set.select":
                return sorted(members(params["recipe"]))
            if kind == "set.combine":
                groups = [members(binding) for binding in params["inputs"]]
                return sorted(
                    {
                        "union": set.union,
                        "intersection": set.intersection,
                        "difference": set.difference,
                    }[params["operation"]](*groups)
                )
            original, requested = members(params["parent"]), set(params["file_ids"])
            mode = params["operation"]
            return sorted(
                original | requested
                if mode == "add"
                else original - requested
                if mode == "remove"
                else original & requested
            )
        if kind == "query.run" and "worker" not in params:
            from .analysis.compound_query import (
                CompoundQueryRequest,
                execute_compound_query,
            )
            from .annotation_store import AnnotationStore
            from .cluster_assignments import ClusterAssignmentStore
            from .db import NeuronDatabase
            from .neuron_sets import NeuronSetStore

            request = self.reconstructed_query_request(
                CompoundQueryRequest.from_state(params["request"])
            )
            assignments = ClusterAssignmentStore()
            assignments.load_state(request.bindings.get("assignments", {}))
            sets = NeuronSetStore()
            sets.load_state(request.bindings.get("sets") or {"version": 3, "sets": []})
            with NeuronDatabase(self.source(operation["source_id"])) as db:
                result = execute_compound_query(
                    db,
                    request,
                    annotations=AnnotationStore(self.store).entries(
                        request.annotation_ref
                    ),
                    assignments=assignments,
                    sets=sets,
                    cancel_check=self.cancel_check,
                    progress=lambda message, *_: self.progress(message),
                )
            if list(result.file_ids) != operation["result_file_ids"]:
                raise ReplayDiverged("Query membership changed during regeneration.")
            return result.file_ids
        if kind in {"region.atlas", "region.custom"}:
            from .db import NeuronDatabase

            with NeuronDatabase(str(self.source(operation["source_id"]))) as database:
                method = (
                    database.get_neurons_by_region
                    if kind == "region.atlas"
                    else database.get_neurons_by_region_id
                )
                rows = method(
                    params["regions"],
                    soma_only=params["soma_only"],
                    file_ids=params["file_ids"],
                    node_types=params["node_types"],
                )
            return list(map(str, rows["file_id"]))
        if "worker" in params:
            # Reuse the numerical verification adapter, then feed its actual
            # result into the explicit membership/annotation transition.
            self._replaying_operation = operation
            result = self.worker(params["worker"])
            computed_ids = self.verify_worker_result(operation, result)
            if kind == "clustering.run":
                actual, expected = (
                    assignment_map(result),
                    operation["result_assignments"],
                )
                if (
                    operation.get("result_order") is not None
                    and list(actual) != operation["result_order"]
                ):
                    raise ReplayDiverged(
                        "Ordered clustering inputs changed during rebuild."
                    )
                saved_groups = {
                    frozenset(
                        fid for fid, label in expected.items() if label == value
                    ): value
                    for value in set(expected.values())
                }
                remapping = {
                    value: saved_groups[
                        frozenset(
                            fid for fid, label in actual.items() if label == value
                        )
                    ]
                    for value in set(actual.values())
                }
                self.steps[-1]["label_mapping"] = {
                    str(key): value for key, value in remapping.items()
                }
                # The verified exact bijection binds all downstream saved label
                # predicates to their original groups, including cluster zero.
                mapped = {fid: remapping[value] for fid, value in actual.items()}
                if mapped != expected:
                    raise ReplayDiverged("Cluster label alignment failed.")
                return None
            return computed_ids
        if kind == "clustering.run":
            raise ProvenanceError(
                "Incomplete clustering request: no numerical computation was recorded."
            )
        if kind not in KINDS:
            raise ProvenanceError(f"Unsupported operation: {kind}")
        return None

    def reconstructed_query_request(self, request):
        """Use verified upstream results rather than saved membership caches."""
        from dataclasses import replace

        bindings = copy.deepcopy(request.bindings)
        for item in bindings.get("sets", {}).get("sets", ()):
            producer = (item.get("recipe") or {}).get("operation_id")
            rebuilt = self._population_states.get(producer)
            if rebuilt is None:
                raise ProvenanceError("Missing reconstructed set criterion revision.")
            item["members"] = list(state_members(rebuilt))
        for assignment in bindings.get("assignments", {}).get("sets", ()):
            producer = (assignment.get("run_metadata", {}).get("recipe") or {}).get(
                "operation_id"
            ) or bindings.get("assignment_dependencies", {}).get(
                assignment["assignment_id"]
            )
            rebuilt = self._population_states.get(producer)
            if rebuilt is None:
                raise ProvenanceError(
                    "Missing reconstructed clustering criterion revision."
                )
            candidate = next(
                (
                    a
                    for a in rebuilt.get("cluster_assignments", {}).get("sets", ())
                    if a["assignment_id"] == assignment["assignment_id"]
                ),
                None,
            )
            if candidate is None:
                raise ProvenanceError("Missing reconstructed clustering assignment.")
            assignment["assignments"] = copy.deepcopy(candidate["assignments"])
        scope = request.scope_file_ids
        if request.scope_revision:
            parent = self._population_states.get(request.scope_revision)
            if parent is None:
                raise ProvenanceError("Missing reconstructed scope revision.")
            scope = state_members(parent)
        return replace(request, bindings=bindings, scope_file_ids=scope)
