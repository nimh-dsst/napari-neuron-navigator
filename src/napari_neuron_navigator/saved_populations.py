"""Explicit-result publication and immutable population recipes."""

from __future__ import annotations

import copy
from uuid import uuid4

from .annotation_store import AnnotationStore
from .neuron_provenance import ProvenanceError, digest
from .neuron_query import (
    NeuronQuery,
    QueryCondition,
    QueryGroup,
)
from .neuron_sets import NeuronSet, NeuronSetStore, require_set_name
from .neuron_state import NeuronEntry
from .neuron_table_ops import GRAY_RGBA, distinct_colors_for_file_ids
from .provenance_transitions import query_inputs, record_transition


def set_binding(item):
    """Pin identity separately from the display name and the mutable catalog."""
    return {
        **item.recipe,
        "set_id": item.set_id,
        "revision": item.recipe["operation_id"],
        "name": item.name,
    }


def selection_query(ids):
    """The saved condition must still work if the parent changes or is deleted."""
    condition = QueryCondition("files", "in", tuple(ids), description="Selected rows")
    return NeuronQuery(QueryGroup("all", (condition,)))


def _population_entries(entries, members, *, color_query_results: bool | None):
    """Apply a query's initial colors consistently at publication and selection.

    Other set operations and older projects keep the current row colors.
    """
    existing = {str(row["file_id"]): row for row in entries}
    colors = distinct_colors_for_file_ids(members) if color_query_results else {}
    rows = []
    for fid in members:
        row = dict(existing[fid]) if fid in existing else NeuronEntry(fid).to_state()
        if color_query_results is not None:
            row["color"] = colors[fid] if color_query_results else list(GRAY_RGBA)
        rows.append(row)
    return rows


class SavedPopulationWorkflow:
    """Mixin using a ProjectWorkflow's transaction authority and state adapters."""

    def saved_sets(self):
        catalog = self.store.data.get("saved_sets")
        key = self.store.project_id, id(catalog)
        if (
            self.__dict__.get("_population_cache_key") == key
            and self.__dict__.get("_population_cache_catalog") is catalog
        ):
            return self._population_cache
        result = NeuronSetStore()
        result.load_state(catalog or {"version": 3, "sets": []})
        self._population_cache_key, self._population_cache = key, result
        self._population_cache_catalog = catalog
        return result

    def active_set(self):
        provider = self.__dict__.get("_active_set_reference_provider")
        reference = provider() if provider else self.snapshot().get("active_set")
        if not reference:
            return None
        identity, revision = reference["set_id"], reference.get("revision")
        current = self.saved_sets().get(identity)
        if current and (current.recipe or {}).get("operation_id") == revision:
            return current
        # A regenerated Data table may display an earlier catalog revision.
        producer = self.store.data["operations"].get(revision, {})
        saved = producer.get("published_set")
        if saved and saved["set_id"] == identity:
            return NeuronSet(
                saved["name"],
                NeuronQuery.from_state(saved["query"]),
                identity,
                tuple(saved["members"]),
                saved["recipe"],
            )
        if current:
            for old in current.revisions:
                if old["recipe"]["operation_id"] == revision:
                    query = producer.get("parameters", {}).get("query")
                    return NeuronSet(
                        old["name"],
                        NeuronQuery.from_state(query),
                        identity,
                        tuple(old["members"]),
                        old["recipe"],
                    )
        return None

    def capture_analysis_input(self, scope, file_ids, *, output_name=None):
        """Resolve the population once, before starting asynchronous work."""
        self.require_project(source=True)
        if self._pending:
            raise ProvenanceError("Finish the running project operation first.")
        if scope == "whole_parquet" and file_ids is None:
            return {"input_scope": "whole_source"}
        parent = self.active_set()
        if parent is None or not parent.recipe or parent.members is None:
            raise ProvenanceError("Select a saved set before running the analysis.")
        if parent.recipe["source_id"] != self.store.data["active_source"]:
            raise ProvenanceError("The set belongs to another source revision.")
        ids = list(map(str, file_ids if file_ids is not None else parent.members))
        selected = scope in {"selected", "selected_rows"}
        if len(set(ids)) != len(ids) or not set(ids) <= set(parent.members):
            raise ProvenanceError(
                "Analysis requires distinct members of the selected set."
            )
        if selected:
            if not ids or file_ids is None:
                raise ProvenanceError("Select rows before running the analysis.")
            name = self.name_selection()
            if name is None:
                raise ProvenanceError("Analysis cancelled before saving the selection.")
            if (
                output_name
                and name.strip().casefold() == output_name.strip().casefold()
            ):
                raise ProvenanceError(
                    "Choose different names for the selection and Search result."
                )
            item = self._save_selection(parent, ids, name)
            self.selection_saved()
        else:
            if set(ids) != set(parent.members):
                raise ProvenanceError(
                    "The table no longer matches the saved set revision."
                )
            item = parent
        return {
            "input_scope": "selected_rows" if selected else "saved_set",
            "input_set": set_binding(item),
            "included_file_ids": ids,
        }

    def _save_selection(self, parent, ids, name):
        """Keep the explicit human input, independently of the preview or exclusions."""
        state = self.snapshot()
        preview = state.get("data_query") or {}
        assignments, sets, uses_annotations = query_inputs(preview)
        components = self.store.data.get("components", {})
        bindings = {
            "assignments": {
                "sets": [
                    {"assignment_id": a["assignment_id"], "name": a["name"]}
                    for a in state.get("cluster_assignments", {}).get("sets", ())
                    if a["assignment_id"] in assignments
                ]
            },
            "sets": {
                "sets": [
                    {"set_id": s["set_id"], "recipe": s["recipe"], "name": s["name"]}
                    for s in state.get("neuron_sets", {}).get("sets", ())
                    if s["set_id"] in sets
                ]
            },
            "assignment_dependencies": {
                key: value
                for key, value in components.get("assignments", {}).items()
                if key in assignments
            },
        }
        parents = [parent.recipe["operation_id"]]
        parents.extend(
            (s["recipe"] or {}).get("operation_id") for s in bindings["sets"]["sets"]
        )
        parents.extend(bindings["assignment_dependencies"].values())
        if uses_annotations:
            parents.append(components.get("annotations"))
        return self._publish_population(
            ids,
            name=name,
            kind="set.membership",
            query=selection_query(ids),
            parameters={
                "operation": "retain",
                "selection_origin": "selected_rows",
                "parent": set_binding(parent),
                "file_ids": ids,
                "preview": {
                    "query": preview,
                    "bindings": bindings,
                    "annotation_ref": self.annotation_ref,
                },
            },
            parents=[p for p in parents if p],
        )

    def capture_query_request(
        self, query, *, selected_set=False, bindings=None, name=""
    ):
        from .analysis.compound_query import CompoundQueryRequest

        self.flush_inputs()
        self.require_project(source=True)
        name = self.validate_set_name(name)
        parent = self.active_set() if selected_set else None
        if selected_set and parent is None:
            raise ProvenanceError("Select a saved set before using Selected set scope.")
        state = self.snapshot()
        from .neuron_query import walk_conditions

        conditions = tuple(walk_conditions(query.root))
        set_ids = {
            identity
            for c in conditions
            if isinstance(c, QueryCondition) and c.field == "set"
            for identity in c.values
        }
        assignment_ids = {
            c.source_id
            for c in conditions
            if isinstance(c, QueryCondition) and c.field == "cluster"
        }
        pinned_sets = {
            "version": 3,
            "sets": [
                item.to_state()
                for item in self.saved_sets().sets()
                if item.set_id in set_ids
            ],
        }
        assignment_state = state.get("cluster_assignments", {})
        pinned_assignments = {
            **assignment_state,
            "sets": [
                item
                for item in assignment_state.get("sets", ())
                if item["assignment_id"] in assignment_ids
            ],
        }
        inputs = {
            "sets": pinned_sets,
            "assignments": copy.deepcopy(pinned_assignments),
            "assignment_dependencies": {
                identity: producer
                for identity, producer in self.store.data.get("components", {})
                .get("assignments", {})
                .items()
                if identity in assignment_ids
            },
            **copy.deepcopy(bindings or {}),
        }
        return CompoundQueryRequest(
            query,
            self.store.data["active_source"],
            self.annotation_ref,
            scope_file_ids=parent.members if parent else None,
            scope_set_id=parent.set_id if parent else "",
            scope_revision=parent.recipe["operation_id"] if parent else "",
            bindings=inputs,
            output_name=name,
        )

    def validate_set_name(self, name, *, set_id=None):
        """Require a user name, including conflicts with computations in progress."""
        name = require_set_name(name)
        if any(
            item.name.casefold() == name.casefold() and item.set_id != set_id
            for item in self.saved_sets().sets()
        ):
            raise ProvenanceError("A neuron set with that name already exists.")
        for operation in self.store.data.get("operations", {}).values():
            if operation.get("status") != "running":
                continue
            params = operation.get("parameters", {})
            request = params.get("request", {})
            pending_name = request.get("output_name")
            pending_id = request.get("output_set_id")
            if not pending_name:
                pending_name = params.get("population", {}).get("name")
                pending_id = params.get("population", {}).get("set_id")
            if (
                pending_name
                and pending_name.casefold() == name.casefold()
                and (set_id is None or pending_id != set_id)
            ):
                raise ProvenanceError(
                    "A set with that name is already being generated."
                )
        return name

    def begin_query_set(self, request, *, worker=None):
        """Record inputs durably before computation without locking Data selection."""
        self.require_project(source=True)
        self.validate_set_name(request.output_name, set_id=request.output_set_id)
        parameters = {"request": request.to_state(), "run_id": request.run_id}
        if worker is not None:
            from .provenance_replay import worker_specification

            parameters["worker"] = worker_specification(worker, self.store)
        return self.store.begin(
            "query.run",
            parameters,
            parents=self._population_parents(request.to_state()),
            source_id=request.source_id,
        )

    def _population_parents(self, request):
        source = request.get("source_id", self.store.data["active_source"])
        parents = [self.store.data.get("source_roots", {}).get(source)]
        if request.get("scope_revision"):
            parents.append(request["scope_revision"])
        # Pinned catalog dependencies retain their exact producing operations.
        bindings = request.get("bindings", {})
        query = NeuronQuery.from_state(request.get("query"))
        from .neuron_query import walk_conditions

        referenced = {
            value
            for condition in walk_conditions(query.root)
            if isinstance(condition, QueryCondition) and condition.field == "set"
            for value in condition.values
        }
        cluster_ids = {
            condition.source_id
            for condition in walk_conditions(query.root)
            if isinstance(condition, QueryCondition) and condition.field == "cluster"
        }
        for item in bindings.get("sets", {}).get("sets", ()):
            if item["set_id"] in referenced:
                parents.append((item.get("recipe") or {}).get("operation_id"))
        for assignment in bindings.get("assignments", {}).get("sets", ()):
            if assignment["assignment_id"] in cluster_ids:
                parents.append(
                    assignment.get("run_metadata", {})
                    .get("recipe", {})
                    .get("operation_id")
                    or bindings.get("assignment_dependencies", {}).get(
                        assignment["assignment_id"]
                    )
                )
        origin = self.store.data.get("annotation_origins", {}).get(source)
        if origin:
            parents.append(origin)
        return list(dict.fromkeys(p for p in parents if p))

    def publish_query_set(self, request, result, *, operation_id=None):
        if result.request != request.to_state():
            raise ProvenanceError(
                "Query completion does not match its captured request."
            )
        return self._publish_population(
            result.file_ids,
            query=request.query,
            name=request.output_name,
            set_id=request.output_set_id,
            run_id=request.run_id,
            operation_id=operation_id,
            parameters={"request": request.to_state(), "run_id": request.run_id},
            extra={
                "diagnostics": result.diagnostics,
                "runtime_seconds": result.runtime_seconds,
                "color_query_results": self.query_color_preference(),
            },
            source_id=request.source_id,
            parents=self._population_parents(request.to_state()),
            display_metadata=result.rows.to_dict("records")
            if result.rows is not None
            else (),
        )

    def _publish_population(
        self,
        members,
        *,
        query=None,
        name="",
        set_id=None,
        run_id=None,
        operation_id=None,
        kind="query.run",
        parameters=None,
        extra=None,
        source_id=None,
        parents=None,
        annotation_updates=None,
        display_metadata=(),
    ):
        self.require_project(source=True)
        source_id = source_id or self.store.data["active_source"]
        if source_id != self.store.data["active_source"]:
            raise ProvenanceError(
                "The source changed while this population was being computed."
            )
        run_id = run_id or uuid4().hex
        existing = self.store.data.get("query_runs", {}).get(run_id)
        if existing:
            item = self.saved_sets().get(existing)
            if item is None or tuple(item.members or ()) != tuple(
                sorted(set(map(str, members)))
            ):
                raise ProvenanceError(
                    "A repeated completion differs from the saved result."
                )
            return item
        members = tuple(sorted(set(map(str, members))))
        set_id = set_id or uuid4().hex
        definitions = NeuronSetStore()
        definitions.load_state(self.saved_sets().to_state())
        if definitions.get(set_id):
            raise ProvenanceError(
                "Create a new set; existing set membership is immutable."
            )
        name = self.validate_set_name(name, set_id=set_id)
        parameters = {**(parameters or {}), "run_id": run_id, "set_id": set_id}
        identity = operation_id or self.store.begin(
            kind, parameters, parents=parents, source_id=source_id
        )
        if operation_id:
            self.store.amend_request(identity, parameters)
        before = copy.deepcopy(self.snapshot())
        annotation_ref = self.annotation_ref
        annotations = AnnotationStore(self.store)
        if annotation_updates:
            annotation_ref = annotations.update(annotation_ref, annotation_updates)
        recipe = {
            "version": 1,
            "project_id": self.store.project_id,
            "operation_id": identity,
            "source_id": source_id,
            "revision": identity,
            "history_complete": True,
            "member_count": len(members),
            "membership_digest": digest(members),
        }
        item = definitions.save(
            name, query or NeuronQuery(), set_id=set_id, members=members, recipe=recipe
        )
        state = copy.deepcopy(before)
        metadata = state.setdefault("neuron_metadata", {})
        for row in display_metadata:
            metadata[str(row["file_id"])] = {
                k: row[k] for k in ("neuron_id", "subject") if k in row
            }
        state["entries"] = _population_entries(
            state.get("entries", ()),
            members,
            color_query_results=(extra or {}).get("color_query_results"),
        )
        state = annotations.apply(annotation_ref, state)
        state.update(
            neuron_sets=definitions.to_state(),
            data_query=NeuronQuery().to_state(),
            selected_file_ids=[],
            active_set={"set_id": set_id, "revision": identity},
        )
        state["provenance"] = {
            "version": 1,
            "project_id": self.store.project_id,
            "head": identity,
            "source_id": source_id,
            "annotation_ref": annotation_ref,
        }
        try:
            transition, _, components = record_transition(
                self.store,
                self.store.data["operations"][identity],
                before,
                state,
                self.store.data.get("components", {}),
            )
            self.store.complete(
                identity,
                state,
                advance=False,
                extra={
                    **(extra or {}),
                    "published_set": item.to_state(),
                    "result_file_ids": list(members),
                    "membership_digest": digest(members),
                    "annotation_ref": annotation_ref,
                    "transition": transition,
                    "components": components,
                    "parents": list(
                        dict.fromkeys(
                            [
                                *(parents or []),
                                *self.store.data["operations"][identity]["parents"],
                            ]
                        )
                    ),
                    **(
                        {"published_annotation_ref": annotation_ref}
                        if annotation_updates
                        else {}
                    ),
                },
            )
        except Exception as exc:
            if not self.store.error:
                self.store.fail(identity, str(exc))
            raise
        if annotation_updates:
            self.annotation_ref = annotation_ref
            with self.restoring():
                displayed = annotations.apply(annotation_ref, self.snapshot())
                displayed["neuron_sets"] = definitions.to_state()
                self.restore(displayed)
        if kind == "search.run":
            # The saved result may leave its parent displayed. Release the
            # project controls even when no subsequent set selection occurs.
            self._pending.pop(identity, None)
        self.notify(f"Saved set {item.name}: {len(members):,} neurons")
        return item

    def saved_query_color_preference(self, revision) -> bool | None:
        """Return None for non-query sets and sets saved before this preference."""
        if not revision or self.store is None:
            return None
        operation = self.store.data["operations"].get(revision, {})
        return operation.get("color_query_results")

    def select_saved_set(self, item):
        """Change population while retaining current source-wide annotations."""
        self.require_project(source=True)
        if item.recipe["source_id"] != self.store.data["active_source"]:
            raise ProvenanceError("Load this set's source before recalling it.")
        with self.change("set.select", {"set_id": item.set_id, "recipe": item.recipe}):
            state = copy.deepcopy(self.snapshot())
            revision = item.recipe["operation_id"]
            state["entries"] = _population_entries(
                state.get("entries", ()),
                item.members,
                color_query_results=self.saved_query_color_preference(revision),
            )
            state = AnnotationStore(self.store).apply(self.annotation_ref, state)
            state.update(
                active_set={"set_id": item.set_id, "revision": revision},
                neuron_sets=self.saved_sets().to_state(),
                data_query=NeuronQuery().to_state(),
                selected_file_ids=[],
            )
            with self.restoring():
                self.restore(state)

    def edit_set_members(self, parent, file_ids, *, operation="remove", name=""):
        self.require_project(source=True)
        if operation not in {"add", "remove", "retain"}:
            raise ProvenanceError("Choose add, remove, or retain.")
        if parent.recipe["source_id"] != self.store.data["active_source"]:
            raise ProvenanceError("The set belongs to another source revision.")
        name = self.validate_set_name(name)
        requested = set(map(str, file_ids))
        if operation == "add":
            from .db import NeuronDatabase

            with NeuronDatabase(
                self.store.data["sources"][parent.recipe["source_id"]]["path"]
            ) as db:
                available = set(map(str, db.get_neuron_catalog().file_id))
            invalid = requested - available
            if invalid:
                raise ProvenanceError(
                    "Unknown file_id values: " + ", ".join(sorted(invalid)[:8])
                )
        original = set(parent.members)
        if operation == "retain":
            requested, operation = original - requested, "remove"
        members = (
            original | requested
            if operation == "add"
            else original - requested
            if operation == "remove"
            else original & requested
        )
        query = NeuronQuery(
            QueryGroup(
                "any" if operation == "add" else "all",
                (
                    QueryCondition("set", "in", (parent.set_id,)),
                    QueryCondition(
                        "files",
                        "not_in" if operation == "remove" else "in",
                        tuple(sorted(requested)),
                        description="Manual neuron membership",
                    ),
                ),
            )
        )
        return self._publish_population(
            members,
            kind="set.membership",
            query=query,
            name=name,
            parameters={
                "operation": operation,
                "file_ids": sorted(requested),
                "parent": parent.recipe,
            },
            parents=[parent.recipe["operation_id"]],
        )

    def combine_saved_sets(self, items, *, operation="union", name=""):
        """Save a combination; difference keeps the first set minus the second."""
        self.require_project(source=True)
        if operation not in {"union", "intersection", "difference"}:
            raise ProvenanceError("Choose union, intersection, or difference.")
        if operation == "difference" and len(items) != 2:
            raise ProvenanceError("Choose exactly two sets to subtract (A − B).")
        if len(items) < 2:
            raise ProvenanceError("Choose at least two sets for union or intersection.")
        if any(item is None for item in items):
            raise ProvenanceError(
                "A selected set is unavailable. Refresh the list and choose its inputs again."
            )
        if any(item.recipe is None or item.members is None for item in items):
            raise ProvenanceError(
                "Set operations require saved sets with recorded membership."
            )
        source = self.store.data["active_source"]
        if any(item.recipe["source_id"] != source for item in items):
            raise ProvenanceError("Set operations require the same source revision.")
        name = self.validate_set_name(name)
        groups = [set(item.members) for item in items]
        members = {
            "union": set.union,
            "intersection": set.intersection,
            "difference": set.difference,
        }[operation](*groups)
        return self._publish_population(
            members,
            kind="set.combine",
            query=NeuronQuery(
                QueryGroup(
                    "any" if operation == "union" else "all",
                    tuple(
                        QueryCondition(
                            "set",
                            "not_in"
                            if operation == "difference" and index > 0
                            else "in",
                            (item.set_id,),
                        )
                        for index, item in enumerate(items)
                    ),
                )
            ),
            name=name,
            parameters={
                "operation": operation,
                "inputs": [item.recipe for item in items],
            },
            parents=[item.recipe["operation_id"] for item in items],
        )

    def publish_search_set(self, operation_id, result):
        """Save references, hits, rankings and per-run annotations atomically."""
        operation = self.store.data["operations"][operation_id]
        specification = operation["parameters"].get("population", {})
        name = self.validate_set_name(
            specification.get("name", ""), set_id=specification.get("set_id")
        )
        references = tuple(map(str, result.reference_file_ids))
        hits = tuple(map(str, result.hits["file_id"]))
        current = AnnotationStore(self.store).entries(self.annotation_ref)
        prefix_length = 10
        while any(
            identity != operation_id
            and identity.startswith(operation_id[:prefix_length])
            for identity in self.store.data["operations"]
        ):
            prefix_length += 2
        qualifier = f"Search {operation_id[:prefix_length]}"
        updates = []
        roles = {fid: [f"{qualifier}: reference"] for fid in references}
        ranked = []
        for index, row in enumerate(result.hits.to_dict("records"), 1):
            fid, rank = str(row["file_id"]), int(row.get("rank", index))
            ranked.append({"file_id": fid, "rank": rank})
            roles.setdefault(fid, []).append(f"{qualifier}: rank {rank}")
        for fid, tags in roles.items():
            original = current.get(fid, {"tags": [], "notes": ""})
            updates.append(
                {
                    "file_id": fid,
                    "tags": list(dict.fromkeys([*original.get("tags", ()), *tags])),
                    "notes": original.get("notes", ""),
                }
            )
        artifact = self.store.put_artifact(
            {
                "run_id": operation_id,
                "references": references,
                "ranked_hits": ranked,
                "metadata": result.metadata,
            }
        )
        item = self._publish_population(
            [*references, *hits],
            operation_id=operation_id,
            kind="search.run",
            name=name,
            set_id=specification.get("set_id"),
            run_id=operation_id,
            parameters={
                "search_roles": {"references": references, "ranked_hits": ranked}
            },
            extra={
                "search_tag_qualifier": qualifier,
                "ranking_artifact": artifact,
                "result_ranked_file_ids": list(hits),
                "search_reference_file_ids": list(references),
            },
            annotation_updates=updates,
            parents=operation["parents"],
            display_metadata=[
                *result.reference_rows.to_dict("records"),
                *result.hits.to_dict("records"),
            ],
        )
        result.metadata["saved_set"] = {
            "set_id": item.set_id,
            "revision": item.recipe["operation_id"],
        }
        return item

    def rename_saved_set(self, item, name):
        definitions = NeuronSetStore()
        definitions.load_state(self.saved_sets().to_state())
        updated = definitions.save(
            name,
            item.query,
            set_id=item.set_id,
            members=item.members,
            recipe=item.recipe,
            revisions=item.revisions,
        )
        with self.change("set.rename", {"set_id": item.set_id, "name": name}):
            state = self.snapshot()
            state["neuron_sets"] = definitions.to_state()
            with self.restoring():
                self.restore(state)
        return updated
