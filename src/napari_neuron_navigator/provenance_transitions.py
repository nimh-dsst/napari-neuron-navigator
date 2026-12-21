"""Explicit state transitions and dependency bindings for reproducible recipes.

Data snapshots are caches. These records retain user inputs separately from
computed cohort memberships, so a rebuild never reads a cached Data result.
"""

from __future__ import annotations

import copy

from .neuron_provenance import ProvenanceError, annotation_delta, digest, state_members
from .neuron_state import NeuronEntry


def pin_self_reference(query, set_id, members, name):
    """An updated set can consume its previous revision, including its complement."""
    from dataclasses import replace

    from .neuron_query import QueryCondition, QueryGroup

    changed = False

    def visit(node):
        nonlocal changed
        if isinstance(node, QueryGroup):
            return replace(
                node, children=tuple(visit(child) for child in node.children)
            )
        if node.field != "set" or set_id not in node.values:
            return node
        changed = True
        fixed = QueryCondition(
            "files",
            node.operator,
            tuple(members),
            description=f"Saved revision of {name}",
            key=node.key,
        )
        remaining = tuple(value for value in node.values if value != set_id)
        if not remaining:
            return fixed
        return QueryGroup(
            "any" if node.operator == "in" else "all",
            (fixed, replace(node, values=remaining)),
        )

    root = visit(query.root)
    return replace(query, root=root), changed


KINDS = {
    "query.run",
    "set.membership",
    "set.combine",
    "set.select",
    "set.rename",
    "project.regenerate",
    "search.run",
    "source.open",
    "region.atlas",
    "region.custom",
    "region.worker",
    "cohort.replace",
    "cohort.append",
    "cohort.retain",
    "cohort.remove",
    "cohort.combine",
    "annotations.edit",
    "annotations.update",
    "annotations.delete_tags",
    "annotations.undo",
    "annotations.cluster_tags",
    "annotations.search",
    "annotations.region_tags",
    "clustering.run",
    "data.query",
    "data.checkpoint",
    "data.set_reference",
    "data.clustering.rename",
    "data.clustering.delete",
    "set.capture",
    "set.delete",
    "project.recall",
    "project.return",
    "project.legacy_import",
}


def query_inputs(query):
    assignments, sets = set(), set()
    annotations = bool(
        query.get("text")
        and query.get("search_field") in {"tags", "notes", "annotations"}
    )
    stack = [query.get("root", {})]
    while stack:
        node = stack.pop()
        if node.get("kind") == "group":
            stack.extend(node.get("children", ()))
        elif node.get("field") == "cluster":
            assignments.add(node.get("source_id"))
        elif node.get("field") == "set":
            sets.update(node.get("values", ()))
        elif node.get("field") in {"tags", "tag_count"}:
            annotations = True
    return assignments, sets, annotations


def row_annotations(state):
    return {
        str(row["file_id"]): {
            "tags": list(row.get("tags", ())),
            "notes": row.get("notes", ""),
        }
        for row in state.get("entries", ())
    }


def fingerprint(state):
    """Membership and annotations are scientific state; display order is separate."""
    return digest(
        {
            "cohort": sorted(str(row["file_id"]) for row in state.get("entries", ())),
            "annotations": row_annotations(state),
            "assignments": state.get("cluster_assignments", {}),
            "sets": state.get("neuron_sets", {}),
            "query": state.get("data_query"),
        }
    )


def computation_digest(operation, transition):
    """Numerical identity excludes locators, UI names, times and Data caches."""

    def canonical_input(value):
        if isinstance(value, list):
            return [canonical_input(item) for item in value]
        if isinstance(value, dict):
            if "$external" in value:
                return {"$external": value["$external"]["sha256"]}
            return {
                key: canonical_input(item)
                for key, item in value.items()
                if key not in {"path", "mtime_ns", "description"}
            }
        return value

    params = operation["parameters"]
    inputs = (
        {"worker": params["worker"]}
        if "worker" in params
        else {
            key: value
            for key, value in params.items()
            if key not in {"name", "input_state", "previous_state", "previous_context"}
        }
    )
    return digest(
        {
            "kind": operation["kind"],
            "source_id": operation["source_id"],
            "inputs": canonical_input(inputs),
            "human_edits": transition["edits"],
        }
    )


def dependencies(operation, before, after, components, source_root):
    """Select actual inputs rather than attaching all preceding analyses."""
    kind, params = operation["kind"], operation["parameters"]
    parents = []

    def add(value):
        if value and value != operation["id"] and value not in parents:
            parents.append(value)

    cohort = components.get("cohort") or source_root
    add((params.get("input_set") or {}).get("operation_id"))
    if kind == "set.select":
        add(params["recipe"]["operation_id"])
    elif kind == "set.membership":
        add(params["parent"]["operation_id"])
    elif kind == "set.combine":
        for binding in params["inputs"]:
            add(binding["operation_id"])
    if kind == "source.open":
        return []
    if kind == "cohort.combine":
        for parent in params["input_heads"]:
            add(parent)
    elif (
        kind in {"region.atlas", "region.custom"}
        and params.get("file_ids") is None
        or kind == "region.worker"
        and params.get("worker", {}).get("inputs", {}).get("file_ids", "scoped") is None
        or kind in {"clustering.run", "search.run"}
        and params.get("worker", {}).get("input_scope") == "whole_source"
    ):
        add(source_root)
    else:
        add(cohort)
    query = after.get("data_query", {})
    request = params.get("request", {})
    reads_query = (
        kind
        in {
            "data.query",
            "data.set_reference",
            "data.checkpoint",
            "set.capture",
            "cohort.retain",
            "cohort.remove",
        }
        or kind in {"clustering.run", "search.run"}
        and "selected"
        in str(request.get("scope", params.get("metadata", {}).get("scope")))
    )
    if reads_query:
        runs, sets, annotations = query_inputs(query)
        for run in sorted(runs):
            add(components.get("assignments", {}).get(run))
        definitions = {
            item["set_id"]: item
            for item in after.get("neuron_sets", {}).get("sets", ())
        }
        definitions.update(
            {
                item["set_id"]: item
                for item in before.get("neuron_sets", {}).get("sets", ())
            }
        )
        for identity in sorted(sets):
            item = definitions.get(identity, {})
            add((item.get("recipe") or {}).get("operation_id"))
        if annotations:
            add(components.get("annotations"))
        if kind != "data.query":
            add(components.get("query"))
    origin = params.get("origin", {})
    for revision in params.get("pinned_set_inputs", ()):
        add((revision.get("recipe") or {}).get("operation_id"))
    source_recipe = origin.get("request", {}).get("source_recipe")
    if source_recipe:
        add(source_recipe["operation_id"])
    if origin.get("assignment_id"):
        add(components.get("assignments", {}).get(origin["assignment_id"]))
    if kind.startswith("annotations."):
        add(components.get("annotations"))
    if kind in {"project.recall", "project.return", "project.regenerate"}:
        parents = [params["recipe"]["operation_id"]]
    return parents


def operation_counts(operation, operations, sources):
    """Report the scientific input/output scope rather than the whole Data table."""
    kind = operation["kind"]
    transition = operation.get("transition", {})
    previous = operations.get(transition.get("input_cohort"), {}).get("transition", {})
    input_order = previous.get("presentation_order")
    output_order = transition.get("presentation_order")
    input_count = len(input_order) if input_order is not None else None
    output_count = len(output_order) if output_order is not None else None
    source_count = sources.get(operation.get("source_id"), {}).get("neuron_count")
    params = operation.get("parameters", {})
    inputs = params.get("worker", {}).get("inputs", {})
    if kind == "source.open":
        return 0, source_count if source_count is not None else output_count
    if kind in {"clustering.run", "region.worker"}:
        settings = inputs.get("settings", {})
        scope = params.get("included_file_ids")
        if scope is None:
            scope = inputs.get(
                "file_ids", settings.get("fields", settings).get("file_ids")
            )
        input_count = (
            len(scope)
            if scope is not None
            else (
                source_count
                if params.get("worker", {}).get("input_scope") == "whole_source"
                else None
            )
        )
        if kind == "clustering.run":
            assignments = operation.get("result_assignments")
            output_count = len(assignments) if assignments is not None else None
        else:
            result = operation.get("result_file_ids")
            output_count = len(result) if result is not None else None
    elif kind == "query.run":
        request = params.get("request", {})
        scope = request.get("scope_file_ids")
        input_count = (
            len(scope)
            if scope is not None
            else (source_count if "scope_file_ids" in request else None)
        )
        result = operation.get("result_file_ids")
        output_count = len(result) if result is not None else None
    elif kind == "search.run":
        scope = params.get("included_file_ids")
        if scope is None:
            scope = (
                inputs.get("request", {}).get("fields", {}).get("candidate_file_ids")
            )
        input_count = (
            len(scope)
            if scope is not None
            else (source_count if params.get("input_scope") == "whole_source" else None)
        )
        result = operation.get("result_file_ids")
        output_count = len(result) if result is not None else None
    elif kind in {"region.atlas", "region.custom"}:
        scope = params.get("file_ids")
        input_count = len(scope) if scope is not None else source_count
    elif kind in {"data.query", "set.capture"}:
        output_count = transition.get("members_count")
    elif kind.startswith("annotations."):
        edits = operation.get("annotation_delta", transition.get("edits"))
        output_count = len(edits) if edits is not None else None
    return input_count, output_count


def record_transition(store, operation, before, after, components):
    kind, params, identity = operation["kind"], operation["parameters"], operation["id"]
    if kind not in KINDS:
        raise ProvenanceError(f"No state transition adapter for {kind}.")
    source_recipe = params.get("origin", {}).get("request", {}).get("source_recipe")
    if source_recipe and (
        source_recipe.get("project_id") != store.project_id
        or source_recipe.get("source_id") != operation["source_id"]
    ):
        raise ProvenanceError(
            "Search origin belongs to another project or source revision."
        )
    components = copy.deepcopy(components or {})
    source_root = store.data.get("source_roots", {}).get(operation["source_id"])
    input_cohort = components.get("cohort") or source_root
    if kind == "source.open":
        input_cohort = None
    if kind == "set.select":
        input_cohort = params["recipe"]["operation_id"]
    elif kind == "set.membership":
        input_cohort = params["parent"]["operation_id"]
    elif kind == "set.combine":
        input_cohort = params["inputs"][0]["operation_id"]
    elif kind == "query.run":
        input_cohort = params.get("request", {}).get("scope_revision") or source_root
    elif kind == "search.run" and params.get("input_scope"):
        input_cohort = (params.get("input_set") or {}).get(
            "operation_id"
        ) or source_root
    if kind in {"project.recall", "project.return", "project.regenerate"}:
        input_cohort = params["recipe"]["operation_id"]
    ids_before = [str(row["file_id"]) for row in before.get("entries", ())]
    ids_after = [str(row["file_id"]) for row in after.get("entries", ())]
    cohort = {"action": "keep"}
    if kind == "source.open":
        cohort = {"action": "replace", "file_ids": ids_after}
    elif kind in {
        "query.run",
        "set.membership",
        "set.combine",
        "set.select",
        "search.run",
    }:
        cohort = {"action": "computed"}
    elif kind in {"region.atlas", "region.custom", "region.worker"}:
        action = params.get("metadata", {}).get("action", "replace")
        if action != "tag":
            cohort = {"action": "computed"}
    elif kind == "annotations.search":
        cohort = {
            "action": "append",
            "file_ids": [fid for fid in ids_after if fid not in set(ids_before)],
        }
    elif kind.startswith("cohort."):
        action = kind.split(".", 1)[1]
        requested = params.get("file_ids")
        if requested is None:
            # Library callers can provide an explicit human selection by output;
            # computed region/worker results always use the adapter above.
            requested = (
                ids_after
                if action in {"replace", "retain"}
                else [fid for fid in ids_after if fid not in set(ids_before)]
                if action == "append"
                else [fid for fid in ids_before if fid not in set(ids_after)]
            )
        cohort = {"action": action, "file_ids": list(map(str, requested))}
        if action == "combine":
            cohort.update(mode=params["mode"], input_heads=params["input_heads"])
    elif set(ids_after) != set(ids_before) and kind not in {
        "project.recall",
        "project.return",
        "project.regenerate",
        "project.legacy_import",
    }:
        raise ProvenanceError(f"Unexpected cohort mutation during {kind}.")
    elif kind == "project.legacy_import":
        cohort = {"action": "replace", "file_ids": ids_after}
    context = {
        key: copy.deepcopy(value)
        for key, value in after.items()
        if key not in {"entries", "provenance"}
    }
    presentation = {
        str(row["file_id"]): {
            key: value
            for key, value in row.items()
            if key not in {"file_id", "tags", "notes", "cluster_id"}
        }
        for row in after.get("entries", ())
    }
    edits = annotation_delta(before, after)
    # Source bootstrap/imports are explicit inputs, never invented history.
    if kind in {"source.open", "project.legacy_import"}:
        edits = row_annotations(after)
    transition = {
        "version": 1,
        "input_cohort": input_cohort,
        "cohort": cohort,
        "context_ref": store.put_artifact(context),
        "annotation_inputs": store.put_artifact(row_annotations(before)),
        "edits": edits,
        "presentation_ref": store.put_artifact(presentation),
        "presentation_order": ids_after,
        "provenance": copy.deepcopy(after.get("provenance", {})),
        "fingerprint": fingerprint(after),
        "cohort_digest": digest(sorted(ids_after)),
    }
    try:
        members = state_members(after)
        transition["members_digest"] = digest(members)
        transition["members_count"] = len(members)
    except ValueError as exc:
        transition["query_error"] = str(exc)  # invalid drafts are retained for repair
    parents = dependencies(operation, before, after, components, source_root)
    if cohort["action"] != "keep" or kind in {
        "project.recall",
        "project.return",
        "project.regenerate",
    }:
        components["cohort"] = identity
    if edits and (
        kind.startswith("annotations.")
        or kind in {"source.open", "project.legacy_import"}
        or params.get("metadata", {}).get("action") == "tag"
    ):
        components["annotations"] = identity
    if kind == "data.query" or before.get("data_query") != after.get("data_query"):
        components["query"] = identity
    known = components.setdefault("assignments", {})
    previous = {
        item["assignment_id"]
        for item in before.get("cluster_assignments", {}).get("sets", ())
    }
    for item in after.get("cluster_assignments", {}).get("sets", ()):
        if item["assignment_id"] not in previous:
            known[item["assignment_id"]] = identity
    # A keep transition reads its cohort producer even if that dependency was
    # already selected indirectly through an annotation/query step.
    if cohort["action"] == "keep" and input_cohort and input_cohort not in parents:
        parents.insert(0, input_cohort)
    if (
        cohort["action"] == "computed"
        and kind in {"region.atlas", "region.custom"}
        and params.get("file_ids") is None
    ):
        transition["input_cohort"] = source_root
    return transition, parents, components


def apply_transition(store, operation, states, *, computed_ids=None):
    """Execute a recorded membership/edit/query transition in an isolated context."""
    record = operation["transition"]
    if record.get("version") != 1:
        raise ProvenanceError("Unsupported state transition version.")
    base = states.get(record["input_cohort"], {})
    ids = [str(row["file_id"]) for row in base.get("entries", ())]
    action = record["cohort"]["action"]
    requested = record["cohort"].get("file_ids", ())
    if action == "computed":
        if computed_ids is None:
            raise ProvenanceError("The computation did not supply a cohort.")
        ids = list(dict.fromkeys(map(str, computed_ids)))
    elif action == "replace":
        ids = list(requested)
    elif action == "retain":
        ids = [fid for fid in ids if fid in set(requested)]
    elif action == "remove":
        ids = [fid for fid in ids if fid not in set(requested)]
    elif action == "append":
        ids = list(dict.fromkeys([*ids, *requested]))
    elif action == "combine":
        groups = [
            [str(row["file_id"]) for row in states[head]["entries"]]
            for head in record["cohort"]["input_heads"]
        ]
        mode = record["cohort"]["mode"]
        if mode == "union":
            ids = list(dict.fromkeys(fid for group in groups for fid in group))
        elif mode == "intersection":
            ids = [
                fid
                for fid in groups[0]
                if all(fid in set(group) for group in groups[1:])
            ]
        elif mode == "difference":
            ids = [
                fid
                for fid in groups[0]
                if all(fid not in set(group) for group in groups[1:])
            ]
        else:
            raise ProvenanceError("Unsupported cohort combination.")
    elif action != "keep":
        raise ProvenanceError(f"Unsupported cohort transition: {action}")
    if digest(sorted(ids)) != record["cohort_digest"]:
        raise ProvenanceError(f"Cohort membership changed at {operation['kind']}.")
    state = copy.deepcopy(store.get_artifact(record["context_ref"]))
    state["version"] = 5
    annotations = store.get_artifact(record["annotation_inputs"])
    for fid, edit in record["edits"].items():
        annotations.setdefault(fid, {"tags": [], "notes": ""}).update(edit)
    origin = operation["parameters"].get("origin", {})
    if origin.get("kind") == "search" and origin["request"].get("source_recipe"):
        request = origin["request"]
        producer = store.data["operations"][request["source_recipe"]["operation_id"]]
        ranked = {fid: rank for rank, fid in enumerate(producer["result_file_ids"], 1)}
        if any(ranked.get(fid) != rank for fid, rank in request["ranked_hits"]):
            raise ProvenanceError(
                "Search ranking membership changed during annotation replay."
            )
        references = set(request["reference_file_ids"])
        unavailable = set(request["unavailable_file_ids"])
        original = store.get_artifact(record["annotation_inputs"])
        actions = [
            (fid, ("Search role: reference",))
            for fid in references
            if fid not in unavailable
        ]
        actions += [
            (fid, ("Search role: result", f"Search rank: {rank}"))
            for fid, rank in request["ranked_hits"]
            if fid not in references | unavailable
        ]
        for fid, role in actions:
            tags = [
                tag
                for tag in original.get(fid, {}).get("tags", ())
                if not tag.startswith("Search ")
            ]
            tags = list(dict.fromkeys([*tags, *request["filter_tags"], *role]))
            if tags != annotations.get(fid, {}).get("tags", []):
                raise ProvenanceError("Search-derived tags changed during rebuild.")
            annotations.setdefault(fid, {})["tags"] = tags
    if origin.get("kind") == "cluster_tags":
        assignment = next(
            item
            for item in state["cluster_assignments"]["sets"]
            if item["assignment_id"] == origin["assignment_id"]
        )
        original = store.get_artifact(record["annotation_inputs"])
        for fid in origin["file_ids"]:
            label = assignment["assignments"].get(fid)
            if label is not None and int(label) in origin["cluster_ids"]:
                tags = list(original.get(fid, {}).get("tags", ()))
                tag = origin["template"].format(name=origin["run_name"], cluster=label)
                if tag not in tags:
                    tags.append(tag)
                if tags != annotations.get(fid, {}).get("tags", []):
                    raise ProvenanceError(
                        "Derived cluster tags do not match their recorded origin."
                    )
                annotations.setdefault(fid, {})["tags"] = tags
    if (
        operation["kind"] == "region.worker"
        and operation["parameters"].get("metadata", {}).get("action") == "tag"
    ):
        original = store.get_artifact(record["annotation_inputs"])
        tag = operation["parameters"]["metadata"]["annotation"]
        for fid in set(map(str, computed_ids or ())) & set(ids):
            tags = list(original.get(fid, {}).get("tags", ()))
            if tag not in tags:
                tags.append(tag)
            if tags != annotations.get(fid, {}).get("tags", []):
                raise ProvenanceError("Region-derived tags changed during rebuild.")
            annotations.setdefault(fid, {})["tags"] = tags
    display = store.get_artifact(record["presentation_ref"])
    active = state.get("cluster_assignments", {}).get("active_assignment_id")
    assignment = next(
        (
            item
            for item in state.get("cluster_assignments", {}).get("sets", ())
            if item["assignment_id"] == active
        ),
        {},
    )
    ordered = record["presentation_order"]
    if set(ordered) != set(ids):
        raise ProvenanceError("Presentation order does not match the rebuilt cohort.")
    state["entries"] = []
    for fid in ordered:
        row = NeuronEntry(fid).to_state()
        row.update(display.get(fid, {}))
        row.update(annotations.get(fid, {}))
        row["cluster_id"] = assignment.get("assignments", {}).get(fid)
        state["entries"].append(row)
    state["provenance"] = copy.deepcopy(record["provenance"])
    if fingerprint(state) != record["fingerprint"]:
        raise ProvenanceError(f"Reconstructed state diverged at {operation['kind']}.")
    if (
        "members_digest" in record
        and digest(state_members(state)) != record["members_digest"]
    ):
        raise ProvenanceError(f"Query membership changed at {operation['kind']}.")
    return state
