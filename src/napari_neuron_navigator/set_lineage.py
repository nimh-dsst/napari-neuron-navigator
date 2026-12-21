"""Project saved populations into an acyclic graph without reading Parquet."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .neuron_query import NeuronQuery, QueryCondition, QueryGroup
from .provenance_history import (
    describe_step,
    legacy_selection,
    population_inputs,
    query_description,
    step_title,
    whole_source,
)


@dataclass(frozen=True)
class LineageNode:
    id: str
    kind: str
    label: str
    details: dict
    count: int | None = None
    status: str = "completed"


@dataclass(frozen=True)
class LineageEdge:
    source: str
    target: str
    role: str = "scope"
    label: str = ""
    negated: bool = False


@dataclass(frozen=True)
class LineageGraph:
    nodes: tuple[LineageNode, ...]
    edges: tuple[LineageEdge, ...]

    def to_state(self):
        return {
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
        }

    def without_deleted_sets(self):
        """Keep current populations and their visible inputs, stopping at deletions."""
        deleted = {n.id for n in self.nodes if n.details.get("deleted")}
        if not deleted:
            return self
        parents = {}
        for edge in self.edges:
            parents.setdefault(edge.target, []).append(edge.source)
        kept = {
            n.id
            for n in self.nodes
            if (n.kind in {"set", "assignment"} or n.details.get("annotation"))
            and n.id not in deleted
        }
        pending = list(kept)
        while pending:
            for identity in parents.get(pending.pop(), ()):
                if identity not in deleted and identity not in kept:
                    kept.add(identity)
                    pending.append(identity)
        return LineageGraph(
            tuple(n for n in self.nodes if n.id in kept),
            tuple(e for e in self.edges if e.source in kept and e.target in kept),
        )

    def neighborhood(
        self, selected, *, ancestors=True, descendants=False, immediate_children=True
    ):
        """Induced subgraph; shared inputs keep their original stable keys."""
        kept = {selected}

        def expand(reverse):
            while True:
                extra = {
                    e.source if reverse else e.target
                    for e in self.edges
                    if (e.target if reverse else e.source) in kept
                }
                if extra <= kept:
                    break
                kept.update(extra)

        if ancestors:
            expand(True)
        if descendants:
            expand(False)
        elif immediate_children:
            operations = {e.target for e in self.edges if e.source == selected}
            kept.update(operations)
            kept.update(e.target for e in self.edges if e.source in operations)
        return LineageGraph(
            tuple(n for n in self.nodes if n.id in kept),
            tuple(e for e in self.edges if e.source in kept and e.target in kept),
        )


def set_node_id(set_id, revision):
    return f"set:{set_id}:{revision}"


def build_set_lineage(project, *, region_structures=None):
    """Read all catalog roots and published operations, independent of head."""
    nodes, edges = {}, set()
    operations = project.get("operations", {})
    current = {
        item["set_id"]: (item.get("recipe") or {}).get("operation_id")
        for item in project.get("saved_sets", {}).get("sets", ())
    }
    sets = {}
    for operation in operations.values():
        item = operation.get("published_set")
        if item:
            recipe = item.get("recipe") or {}
            sets[
                item["set_id"],
                recipe.get("revision", recipe.get("operation_id", "missing")),
            ] = item
    for item in project.get("saved_sets", {}).get("sets", ()):
        for prior in item.get("revisions", ()):
            revision = (prior.get("recipe") or {}).get("operation_id")
            if revision:
                sets.setdefault(
                    (item["set_id"], revision),
                    {
                        **prior,
                        "set_id": item["set_id"],
                        "query": operations.get(revision, {})
                        .get("parameters", {})
                        .get("query"),
                    },
                )
        recipe = item.get("recipe") or {}
        sets[
            item["set_id"],
            recipe.get("revision", recipe.get("operation_id", "missing")),
        ] = item
    by_revision = {revision: item for (_, revision), item in sets.items()}
    latest_attempts = {
        run.get("binding", {}).get("operation_id"): run
        for run in project.get("replays", {}).values()
    }
    assignment_producers = {
        item["assignment_id"]: operation["id"]
        for operation in operations.values()
        for item in operation.get("assignment_bindings", ())
    }

    def assignment_key(identity, request=None):
        producer = (request or {}).get("bindings", {}).get(
            "assignment_dependencies", {}
        ).get(identity) or assignment_producers.get(identity, "missing")
        return f"assignment:{identity}:{producer}"

    def source_node(identity):
        key = f"source:{identity}"
        if key not in nodes:
            value = project.get("sources", {}).get(identity)
            nodes[key] = LineageNode(
                key,
                "source" if value else "missing",
                Path(value.get("path", identity)).name
                if value
                else f"Unavailable source {identity}",
                dict(value or {"source_id": identity}),
                (value or {}).get("neuron_count"),
                "available" if value else "missing",
            )
        return key

    def set_reference(binding, set_id=None):
        revision = binding.get("revision", binding.get("operation_id", "missing"))
        if set_id is None:
            item = by_revision.get(revision)
            set_id = item["set_id"] if item else binding.get("set_id", revision)
        key = set_node_id(set_id, revision)
        if key not in nodes:
            nodes[key] = LineageNode(
                key,
                "missing",
                f"Unavailable set {set_id}",
                {"set_id": set_id, "revision": revision},
                status="missing",
            )
        return key

    def scope_nodes(operation):
        inputs = population_inputs(operation, operations)
        if inputs:
            parents = [set_reference(b, b.get("set_id")) for b in inputs]
            if legacy_selection(operation):
                key = f"selection:{operation['id']}"
                nodes[key] = LineageNode(
                    key,
                    "operation",
                    "Selected rows (legacy)",
                    {"summary": "The original run did not publish a selection set."},
                )
                for parent in parents:
                    edges.add(LineageEdge(parent, key, "scope", "selected rows"))
                return [key]
            return parents
        if whole_source(operation):
            return [source_node(operation.get("source_id"))]
        key = f"missing:input:{operation['id']}"
        nodes[key] = LineageNode(
            key,
            "missing",
            "Historical input unavailable",
            {"operation_id": operation["id"]},
            status="missing",
        )
        return [key]

    for (identity, revision), item in sorted(sets.items()):
        recipe = item.get("recipe") or {}
        operation = operations.get(recipe.get("operation_id"), {})
        attempt = latest_attempts.get(recipe.get("operation_id"))
        status = attempt["status"] if attempt else "saved"
        nodes[set_node_id(identity, revision)] = LineageNode(
            set_node_id(identity, revision),
            "set",
            item["name"],
            {
                "set_id": identity,
                "deleted": identity not in current,
                "revision": revision,
                "historical": identity in current and current[identity] != revision,
                "recipe": recipe,
                "source_id": recipe.get("source_id"),
                "expression": NeuronQuery.from_state(item.get("query")).description(
                    region_structures=region_structures
                ),
                "membership_digest": operation.get("membership_digest"),
            },
            len(item["members"])
            if item.get("members") is not None
            else recipe.get("member_count"),
            status if operation else "missing_origin",
        )

    def criteria(node, negated=False):
        if isinstance(node, QueryGroup):
            for child in node.children:
                yield from criteria(child, negated != node.negated)
        elif isinstance(node, QueryCondition) and node.field in {"set", "cluster"}:
            yield node, negated != (node.operator == "not_in")

    for (identity, revision), item in sorted(sets.items()):
        recipe = item.get("recipe") or {}
        operation_id = recipe.get("operation_id")
        operation = operations.get(operation_id)
        if not operation:
            continue
        key = f"operation:{operation_id}"
        params = operation.get("parameters", {})
        request = params.get("request", {})
        summary = step_title(operation)
        if request.get("query"):
            summary = query_description(request, region_structures)
            if request.get("bindings", {}).get("origin") == "data_filter":
                summary = "Filter · " + summary
        elif params.get("selection_origin") == "selected_rows":
            summary = f"Select {len(params['file_ids']):,} rows"
        elif params.get("operation"):
            summary = params["operation"].title()
        details = {
            name: operation.get(name)
            for name in (
                "id",
                "kind",
                "source_id",
                "started_at",
                "finished_at",
                "runtime_seconds",
            )
        }
        details.update(
            expression=summary,
            summary=describe_step(
                operation, project, region_structures=region_structures
            ),
            parameters={
                "operation": params.get("operation", operation["kind"]),
                "scope_set_id": request.get("scope_set_id"),
                "scope_revision": request.get("scope_revision"),
                "scope_count": len(request["scope_file_ids"])
                if request.get("scope_file_ids") is not None
                else None,
                "manual_edit_count": len(params.get("file_ids", ())),
                "input_revisions": params.get("inputs")
                or ([params["parent"]] if "parent" in params else []),
                "diagnostics": operation.get("diagnostics", {}),
            },
        )
        nodes[key] = LineageNode(
            key,
            "operation",
            summary,
            details,
            status=operation.get("status", "completed"),
        )
        edges.add(LineageEdge(key, set_node_id(identity, revision), "output", "result"))
        subtracting = params.get("operation") == "difference"
        for index, parent in enumerate(scope_nodes(operation)):
            edges.add(
                LineageEdge(
                    parent,
                    key,
                    "scope",
                    ("subtract (B)" if index else "keep (A)")
                    if subtracting
                    else params.get("operation", "scope"),
                    negated=subtracting and index > 0,
                )
            )
        request = params.get("preview", request)
        query = NeuronQuery.from_state(request.get("query"))
        pinned = {
            s["set_id"]: s
            for s in request.get("bindings", {}).get("sets", {}).get("sets", ())
        }
        for condition, negated in criteria(query.root):
            if condition.field == "set":
                for dependency in condition.values:
                    referenced = pinned.get(dependency, {})
                    binding = referenced.get("recipe") or {"operation_id": "missing"}
                    edges.add(
                        LineageEdge(
                            set_reference(binding, dependency),
                            key,
                            "criterion",
                            "preview set"
                            if "preview" in params
                            else "NOT set"
                            if negated
                            else "set criterion",
                            negated,
                        )
                    )
            else:
                assignment = assignment_key(condition.source_id, request)
                if assignment not in nodes:
                    nodes[assignment] = LineageNode(
                        assignment,
                        "assignment",
                        condition.description or condition.source_id,
                        {"assignment_id": condition.source_id},
                        status="recorded",
                    )
                edges.add(
                    LineageEdge(
                        assignment,
                        key,
                        "criterion",
                        "preview cluster"
                        if "preview" in params
                        else "cluster criterion",
                        negated,
                    )
                )

    for operation in operations.values():
        if operation.get("status", "completed") != "completed":
            continue
        if operation.get("kind", "").startswith("annotations."):
            edits = operation.get(
                "annotation_delta", operation.get("transition", {}).get("edits", {})
            )
            if not edits:
                continue
            key = f"operation:{operation['id']}"
            nodes[key] = LineageNode(
                key,
                "operation",
                step_title(operation),
                {
                    "annotation": True,
                    "id": operation["id"],
                    "summary": describe_step(operation, project),
                },
                len(edits),
            )
            for parent in scope_nodes(operation):
                edges.add(LineageEdge(parent, key, "scope", "annotate"))
            origin = operation.get("parameters", {}).get("origin", {})
            if origin.get("assignment_id"):
                producer = assignment_key(origin["assignment_id"])
                if producer in nodes or origin["assignment_id"] in assignment_producers:
                    edges.add(LineageEdge(producer, key, "criterion", "cluster tags"))
        for assignment in operation.get("assignment_bindings", ()):
            key = f"assignment:{assignment['assignment_id']}:{operation['id']}"
            details = {
                name: value
                for name, value in assignment.items()
                if name
                not in {
                    "assignments",
                    "input_file_ids",
                    "unassigned_neuron_ids",
                    "label_colors",
                }
            }
            details["summary"] = describe_step(
                {"kind": "clustering.run", **operation}, project
            )
            nodes[key] = LineageNode(
                key,
                "assignment",
                assignment["name"],
                details,
                len(assignment["input_file_ids"])
                if "input_file_ids" in assignment
                else None,
            )
            for parent in scope_nodes(operation):
                edges.add(LineageEdge(parent, key, "scope", "cluster input"))
    ordered_edges = tuple(
        sorted(edges, key=lambda e: (e.source, e.target, e.role, e.label))
    )
    # Kahn's algorithm detects dependency cycles without recursion limits.
    incoming = {key: 0 for key in nodes}
    children = {key: [] for key in nodes}
    for edge in ordered_edges:
        incoming[edge.target] += 1
        children[edge.source].append(edge.target)
    ready = sorted(key for key, count in incoming.items() if count == 0)
    visited = 0
    while ready:
        key = ready.pop()
        visited += 1
        for child in children[key]:
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
    if visited != len(nodes):
        raise ValueError("Saved-set lineage contains a cycle.")
    return LineageGraph(tuple(nodes[key] for key in sorted(nodes)), ordered_edges)
