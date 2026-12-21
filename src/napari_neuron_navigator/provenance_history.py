"""Read-only descriptions of committed inputs shared by History and Set Lineage."""

from pathlib import Path
from types import SimpleNamespace

from .neuron_query import NeuronQuery
from .provenance_transitions import operation_counts


def current_history(store, assignments):
    """Include the producers of visible state without changing any replay recipe."""
    components = store.data.get("components", {})
    heads = [store.head, components.get("annotations"), components.get("query")]
    heads.extend(
        components.get("assignments", {}).get(a.assignment_id) for a in assignments
    )
    needed = {op["id"] for head in heads if head for op in store.history(head)}
    return [op for key, op in store.data["operations"].items() if key in needed]


def population_inputs(operation, operations):
    """Return exact scope bindings, never generic replay dependencies."""
    params = operation.get("parameters", {})
    request = params.get("request", {})
    if request.get("scope_set_id") or request.get("scope_revision"):
        return [
            {
                "set_id": request.get("scope_set_id"),
                "revision": request.get("scope_revision") or "missing",
            }
        ]
    if params.get("inputs"):
        return params["inputs"]
    if params.get("parent"):
        return [params["parent"]]
    binding = params.get("input_set") or operation.get("input_set")
    if binding:
        return [binding]
    kind = operation.get("kind", "")
    if kind == "set.select":
        return [{**params["recipe"], "set_id": params["set_id"]}]
    if (
        kind == "search.run"
        and request.get("candidate_scope") == "current_table"
        and params.get("input_active_set")
    ):
        return [params["input_active_set"]]
    # Before explicit bindings, only a recorded table read can use its
    # transition's set selection. A source root alone proves no such scope.
    if (
        kind.startswith("annotations.")
        or kind in {"data.query", "set.capture"}
        or kind == "clustering.run"
        and request.get("scope") in {"current", "selected"}
    ):
        producer = operations.get(
            operation.get("transition", {}).get("input_cohort"), {}
        )
        if producer.get("kind") == "set.select":
            return population_inputs(producer, operations)
    return []


def whole_source(operation):
    params = operation.get("parameters", {})
    request = params.get("request", {})
    if operation.get("kind") == "query.run":
        return (
            "scope_file_ids" in request
            and request["scope_file_ids"] is None
            and not request.get("scope_set_id")
            and not request.get("scope_revision")
        )
    if params.get("input_scope"):
        return params["input_scope"] == "whole_source"
    if operation.get("kind") in {"region.atlas", "region.custom"}:
        return "file_ids" in params and params["file_ids"] is None
    if request.get("scope") in {"selected", "current"} or request.get(
        "candidate_scope"
    ) in {"selected_rows", "current_table"}:
        return False
    return params.get("worker", {}).get("input_scope") == "whole_source" or (
        request.get("candidate_scope") == "whole_parquet"
        and request.get("candidate_file_ids") is None
    )


def legacy_selection(operation):
    """Prior runs may identify rows without having published a reusable child."""
    params = operation.get("parameters", {})
    request = params.get("request", {})
    settings = params.get("worker", {}).get("inputs", {}).get("settings", {})
    scope = (
        request.get("scope")
        or request.get("candidate_scope")
        or params.get("metadata", {}).get("scope")
        or settings.get("fields", {}).get("scope")
    )
    return not params.get("input_scope") and scope in {"selected", "selected_rows"}


def query_description(request, region_structures=None):
    bindings = request.get("bindings", {})
    context = SimpleNamespace(
        sets={
            s["set_id"]: SimpleNamespace(name=s["name"])
            for s in bindings.get("sets", {}).get("sets", ())
        },
        assignments={
            s["assignment_id"]: SimpleNamespace(name=s["name"])
            for s in bindings.get("assignments", {}).get("sets", ())
        },
    )
    return NeuronQuery.from_state(request.get("query")).description(
        context, region_structures=region_structures
    )


def step_title(operation):
    kind = operation["kind"]
    params = operation.get("parameters", {})
    if params.get("selection_origin") == "selected_rows":
        action = "Save selected rows"
    elif params.get("request", {}).get("bindings", {}).get("origin") == "data_filter":
        action = "Apply Data filter"
    elif kind == "annotations.edit":
        action = {"tags": "Edit tags", "notes": "Edit note"}.get(
            params.get("field"), "Edit tags or notes"
        )
    else:
        action = {
            "query.run": "Run query",
            "search.run": "Search for similar neurons",
            "source.open": "Open source Parquet",
            "region.atlas": "Query atlas regions",
            "region.custom": "Query custom regions",
            "region.worker": "Run regional query",
            "data.query": "Preview Data filter",
            "data.checkpoint": "Save project state",
            "data.set_reference": "Set reference",
            "data.clustering.rename": "Rename clustering",
            "data.clustering.delete": "Delete clustering",
            "clustering.run": "Run clustering",
            "set.capture": "Save set revision",
            "set.select": "Load saved set",
            "set.rename": "Rename set",
            "set.delete": "Delete set",
            "set.membership": "Change set membership",
            "set.combine": "Combine sets",
            "project.recall": "Recall saved set",
            "project.return": "Return to working table",
            "project.regenerate": "Restore historical annotations",
            "project.legacy_import": "Import legacy project",
            "annotations.cluster_tags": "Convert clusters to tags",
            "annotations.search": "Annotate Search results",
            "annotations.region_tags": "Apply region tags",
            "annotations.update": "Update tags and notes",
            "annotations.delete_tags": "Delete tags",
            "annotations.undo": "Undo tag deletion",
        }.get(kind, kind.replace(".", " ").replace("_", " ").capitalize())
    name = (operation.get("published_set") or {}).get("name") or params.get("name")
    return f"{action} — {name}" if name else action


def _settings(params):
    worker = params.get("worker", {})
    inputs = worker.get("inputs", {})
    fields = inputs.get("settings", {}).get("fields", {})
    settings = {
        **inputs.get("request", {}).get("fields", {}),
        **params.get("request", {}),
        **fields,
        **inputs,
    }
    values = []
    for key, label in (
        ("clustering_method", "Method"),
        ("mode", "Measurement"),
        ("coordinate_space", "Coordinates"),
        ("algorithm", "Algorithm"),
        ("laterality", "Laterality"),
        ("linkage_method", "Linkage"),
        ("n_clusters", "Requested clusters"),
        ("eps", "DBSCAN radius"),
        ("min_samples", "Minimum samples"),
        ("top_n", "Requested hits"),
        ("flatmap_style", "Map"),
        ("depth_scale", "Depth scale"),
        ("random_seed", "Random seed"),
    ):
        value = settings.get(key)
        if value is None:
            continue
        if key in {"eps", "min_samples"} and settings.get("algorithm") != "dbscan":
            continue
        if (
            key == "linkage_method"
            and settings.get("algorithm", "hierarchical") != "hierarchical"
        ):
            continue
        if key == "random_seed" and settings.get("algorithm") != "kmeans":
            continue
        values.append(f"{label} {str(value).replace('_', ' ')}")
    if (
        worker.get("class") in {"CorrelationWorker", "SearchWorker"}
        and "use_corrected_pearson" in settings
    ):
        values.append(
            "Corrected Pearson" if settings["use_corrected_pearson"] else "Pearson"
        )
    if settings.get("excluded_region_ids"):
        values.append(
            "Excluded regions " + ", ".join(map(str, settings["excluded_region_ids"]))
        )
    region_filter = params.get("request", {}).get("region_filter") or {}
    for key, label in (("include_rules", "Include"), ("exclude_rules", "Exclude")):
        names = [
            r.get("acronym") for r in region_filter.get(key, ()) if r.get("acronym")
        ]
        if names:
            values.append(f"{label} {', '.join(names)}")
    return " · ".join(values)


def describe_step(operation, project, *, region_structures=None):
    """Never execute a query, read a state cache, or consult the live Data table."""
    kind = operation["kind"]
    params = operation.get("parameters", {})
    operations = project["operations"]
    sources = project.get("sources", {})
    source = sources.get(operation.get("source_id"), {})
    inputs = population_inputs(operation, operations)
    count, output = operation_counts(operation, operations, sources)
    lines = [step_title(operation)]
    if inputs:
        names = []
        for binding in inputs:
            revision = binding.get("revision") or binding.get("operation_id", "")
            origin = operations.get(revision, {})
            name = (
                binding.get("name")
                or origin.get("published_set", {}).get("name")
                or origin.get("parameters", {}).get("name")
                or "Unavailable set"
            )
            names.append(f"{name} (revision {revision[:10]})")
        lines.append("Input — " + ", ".join(names))
    elif kind == "source.open" or whole_source(operation):
        lines.append("Whole Parquet — " + Path(source.get("path", "unavailable")).name)
    elif kind in {
        "query.run",
        "clustering.run",
        "search.run",
        "set.capture",
    } or kind.startswith("annotations."):
        lines.append("Historical input unavailable")
    if count is not None and kind != "source.open":
        lines.append(f"Input neurons — {count:,}")
    if legacy_selection(operation):
        lines.append("Selected rows · no saved selection revision")
    request = params.get("request", {})
    if request.get("query") or params.get("query"):
        lines.append(
            "Criteria — "
            + query_description(
                request if request.get("query") else params, region_structures
            )
        )
    if params.get("preview", {}).get("query"):
        lines.append(
            "Preview when selected — "
            + query_description(params["preview"], region_structures)
        )
    if params.get("operation"):
        lines.append("Membership — " + params["operation"].capitalize())
    if kind in {"set.rename", "set.delete"} and params.get("set_id"):
        producer = next(
            (
                op
                for op in operations.values()
                if op.get("published_set", {}).get("set_id") == params["set_id"]
            ),
            None,
        )
        if producer:
            lines.append("Original set — " + producer["published_set"]["name"])
    if kind in {
        "project.regenerate",
        "project.recall",
        "project.return",
        "recall",
        "rebuild",
    }:
        target = params.get("recipe") or operation.get("binding", {})
        producer = operations.get(target.get("operation_id"))
        if producer:
            lines.append("Recorded step — " + step_title(producer))
    diagnostics = operation.get("diagnostics", {})
    for details in diagnostics.values():
        if isinstance(details, dict) and details.get("neurons_missing_requested_types"):
            lines.append(
                f"Missing requested node types — {details['neurons_missing_requested_types']:,} neurons"
            )
    if kind in {"clustering.run", "search.run"}:
        if settings := _settings(params):
            lines.append(settings)
        if kind == "search.run":
            refs = request.get("reference_file_ids") or operation.get(
                "search_reference_file_ids"
            )
            if refs:
                lines.append(f"References ({len(refs):,}) — " + ", ".join(refs))
            hits = operation.get("result_ranked_file_ids")
            if hits is not None:
                lines.append(f"Ranked hits — {len(hits):,}")
    if kind.startswith("annotations."):
        edits = operation.get(
            "annotation_delta", operation.get("transition", {}).get("edits", {})
        )
        fields = {key for row in edits.values() for key in row}
        if fields:
            lines.append("Edited — " + ", ".join(sorted(fields)))
        origin = params.get("origin", {})
        if origin.get("run_name"):
            lines.append(
                f"From {origin['run_name']} · clusters "
                + ", ".join(map(str, origin.get("cluster_ids", ())))
            )
    if kind == "clustering.run" and output is not None:
        lines.append(
            f"Assigned — {output:,} neurons in {len(set(operation['result_assignments'].values())):,} clusters"
        )
        if "result_unassigned" in operation:
            lines.append(f"Unassigned — {len(operation['result_unassigned']):,}")
        if count is not None and count > output:
            lines.append(f"Outside the assigned result — {count - output:,}")
    elif output is not None:
        label = (
            "Affected neurons" if kind.startswith("annotations.") else "Output neurons"
        )
        lines.append(f"{label} — {output:,}")
    if operation.get("action"):
        lines.append("Replay — " + operation["action"])
    lines.append(operation.get("status", "unknown").replace("_", " ").capitalize())
    if operation.get("error"):
        lines.append(operation["error"])
    return "\n".join(lines)
