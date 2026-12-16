"""Mixed queries evaluated against one explicit universe, independent of Qt."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

from ..neuron_query import (
    SPATIAL_CONDITIONS,
    NeuronQuery,
    NeuronQueryError,
    QueryContext,
    QueryEvaluator,
    RegionalProfileCondition,
    RegionNodeCondition,
    condition_identity,
    walk_conditions,
)
from ..neuron_state import NeuronEntry


class CompoundQueryCancelled(RuntimeError):
    """A cancelled run must never publish a partially evaluated population."""


@dataclass(frozen=True)
class CompoundQueryRequest:
    query: NeuronQuery
    source_id: str
    annotation_ref: str | None = None
    scope_file_ids: tuple[str, ...] | None = None
    scope_set_id: str = ""
    scope_revision: str = ""
    bindings: dict = field(default_factory=dict)
    run_id: str = field(default_factory=lambda: uuid4().hex)
    output_set_id: str = field(default_factory=lambda: uuid4().hex)
    output_name: str = ""

    def __post_init__(self):
        if not self.source_id or not self.run_id or not self.output_set_id:
            raise NeuronQueryError(
                "A query requires source, run, and output identities."
            )
        object.__setattr__(
            self, "query", NeuronQuery.from_state(copy.deepcopy(self.query.to_state()))
        )
        if self.scope_file_ids is not None:
            object.__setattr__(
                self,
                "scope_file_ids",
                tuple(sorted(set(map(str, self.scope_file_ids)))),
            )
            if not self.scope_set_id or not self.scope_revision:
                raise NeuronQueryError(
                    "Selected-set scope requires a pinned set revision."
                )
        elif self.scope_set_id or self.scope_revision:
            raise NeuronQueryError(
                "A set scope must capture its member IDs, including an empty set."
            )
        object.__setattr__(self, "bindings", copy.deepcopy(self.bindings))

    def to_state(self):
        return {
            "version": 1,
            "query": self.query.to_state(),
            "source_id": self.source_id,
            "annotation_ref": self.annotation_ref,
            "scope_file_ids": None
            if self.scope_file_ids is None
            else list(self.scope_file_ids),
            "scope_set_id": self.scope_set_id,
            "scope_revision": self.scope_revision,
            "bindings": copy.deepcopy(self.bindings),
            "run_id": self.run_id,
            "output_set_id": self.output_set_id,
            "output_name": self.output_name,
        }

    @classmethod
    def from_state(cls, raw):
        if raw.get("version") != 1:
            raise NeuronQueryError("Unsupported compound query request version.")
        return cls(
            **{
                **{k: v for k, v in raw.items() if k != "version"},
                "query": NeuronQuery.from_state(raw["query"]),
            }
        )


@dataclass(frozen=True)
class CompoundQueryResult:
    file_ids: tuple[str, ...]
    rows: object
    request: dict
    diagnostics: dict
    runtime_seconds: float


@dataclass(frozen=True)
class MaskQueryInput:
    mask_id: str
    revision: str
    array: object
    atlas_shape: tuple[int, int, int]
    resolution_um: tuple[float, float, float]
    source_file_ids: tuple[str, ...] = ()


def execute_compound_query(
    database,
    request,
    *,
    annotations=None,
    assignments=None,
    sets=None,
    profile_engine=None,
    masks=None,
    cancel_check=None,
    progress=None,
    catalog=None,
):
    """Preflight every branch, resolve spatial memberships once, then combine.

    Every predicate sees the same original scope. Node scans are restricted by
    file_id only; the existing regional engine retains full-tree topology.
    """
    started = perf_counter()
    progress = progress or (lambda *_: None)

    def check():
        if cancel_check and cancel_check():
            raise CompoundQueryCancelled("Query cancelled; no set was created.")

    check()
    progress("Reading source catalog", 0, 1)
    catalog = database.get_neuron_catalog() if catalog is None else catalog
    catalog_ids = frozenset(map(str, catalog["file_id"]))
    universe = (
        catalog_ids
        if request.scope_file_ids is None
        else frozenset(request.scope_file_ids)
    )
    missing = universe - catalog_ids
    if missing:
        raise NeuronQueryError(
            f"The selected set references {len(missing)} unavailable source neurons."
        )
    entries = {
        fid: NeuronEntry.from_state(
            {"file_id": fid, **(annotations or {}).get(fid, {})}
        )
        for fid in universe
    }
    metadata = {str(row["file_id"]): row for row in catalog.to_dict("records")}
    conditions = {
        condition_identity(c): c
        for c in walk_conditions(request.query.root)
        if isinstance(c, SPATIAL_CONDITIONS)
    }
    resolved = {key: frozenset() for key in conditions}
    context = QueryContext(
        entries, assignments, sets, metadata, request.source_id, resolved
    )
    # Eager validation includes invalid metadata/regex in branches that cannot
    # change the result. No expensive scan precedes this validation.
    QueryEvaluator(context).evaluate(request.query)
    masks = masks or {}
    prepared_masks = {}
    for key, condition in conditions.items():
        check()
        selected_atlas = getattr(condition, "atlas_identity", "")
        if selected_atlas and selected_atlas != request.bindings.get(
            "atlas_identity", ""
        ):
            raise NeuronQueryError(
                "The condition belongs to another atlas revision. Reselect its regions."
            )
        if isinstance(condition, RegionalProfileCondition):
            from .region_query import deserialize_query

            if profile_engine is None:
                raise NeuronQueryError(
                    "Build a compatible regional profile before running this condition."
                )
            if (
                condition.profile_identity
                and condition.profile_identity != profile_engine.sidecar_identity
            ):
                raise NeuronQueryError("The regional profile revision changed.")
            predicate = deserialize_query(condition.predicate)
            profile_engine.explain(predicate)
        elif isinstance(condition, RegionNodeCondition):
            if not condition.region_ids:
                raise NeuronQueryError(
                    "Choose at least one region for every region-membership condition."
                )
            if condition.origin not in {"atlas", "custom"}:
                raise NeuronQueryError("Unknown region selection origin.")
            atlas_id = request.bindings.get("atlas_identity", "")
            if condition.atlas_identity and condition.atlas_identity != atlas_id:
                raise NeuronQueryError(
                    "The condition belongs to another atlas revision."
                )
        else:
            if not condition.mask_ids or len(condition.mask_ids) != len(
                condition.mask_revisions
            ):
                raise NeuronQueryError(
                    "Choose a valid pinned mask for every mask condition."
                )
            inputs = []
            for identity, revision in zip(
                condition.mask_ids, condition.mask_revisions, strict=True
            ):
                value = masks.get(identity)
                if value is None or value.revision != revision:
                    raise NeuronQueryError(
                        f"Missing or changed mask revision: {identity}"
                    )
                if tuple(value.array.shape) != tuple(value.atlas_shape):
                    raise NeuronQueryError(
                        "A mask array differs from its registered atlas grid."
                    )
                inputs.append(value)
            if any(
                (v.atlas_shape, v.resolution_um)
                != (inputs[0].atlas_shape, inputs[0].resolution_um)
                for v in inputs
            ):
                raise NeuronQueryError(
                    "Masks in one condition require the same validated grid."
                )
            prepared_masks[key] = inputs

    diagnostics = {}
    coverage_cache = {}
    for index, (key, condition) in enumerate(conditions.items(), 1):
        check()
        progress(
            f"Evaluating condition {index}/{len(conditions)}",
            index - 1,
            len(conditions),
        )
        excluded = frozenset()
        if isinstance(condition, RegionNodeCondition):
            if database.has_column("region_id"):
                method, regions = (
                    database.get_neurons_by_region_id,
                    condition.region_ids,
                )
            elif condition.origin == "atlas" and condition.region_acronyms:
                method, regions = (
                    database.get_neurons_by_region,
                    condition.region_acronyms,
                )
            else:
                raise NeuronQueryError(
                    "This region condition requires region_id annotations in the source."
                )
            rows = method(
                list(regions),
                node_types=condition.node_types,
                file_ids=tuple(sorted(universe)),
            )
        elif isinstance(condition, RegionalProfileCondition):
            from .region_query import QueryScope, deserialize_query

            rows = profile_engine.execute(
                deserialize_query(condition.predicate),
                scope=QueryScope.explicit(tuple(sorted(universe))),
            ).rows
        else:
            from .mask_query import query_neurons_in_masks

            inputs = prepared_masks[key]
            if condition.exclude_source_neurons:
                excluded = (
                    frozenset(fid for v in inputs for fid in v.source_file_ids)
                    & universe
                )
            rows = query_neurons_in_masks(
                database.parquet_path,
                [v.array for v in inputs],
                atlas_shape=inputs[0].atlas_shape,
                resolution_um=inputs[0].resolution_um,
                node_types=condition.node_types,
                file_ids=tuple(sorted(universe)),
                exclude_file_ids=tuple(excluded),
                cancel_check=cancel_check,
                progress_callback=progress,
            )
        check()
        resolved[key] = frozenset(map(str, rows["file_id"])) & universe
        detail = {
            "scope_count": len(universe),
            "matched_count": len(resolved[key]),
            "excluded_source_count": len(excluded),
            "evaluations": 1,
        }
        types = getattr(condition, "node_types", None)
        if types is not None:
            if types not in coverage_cache:
                if not types:
                    present = frozenset()
                else:
                    placeholders = ",".join("?" for _ in types)
                    present = frozenset(
                        str(r[0])
                        for r in database.conn.execute(
                            f"SELECT DISTINCT CAST(file_id AS VARCHAR) FROM neurons WHERE type IN ({placeholders})",
                            list(types),
                        ).fetchall()
                    )
                coverage_cache[types] = present & universe
            detail.update(
                requested_node_types=list(types),
                neurons_with_requested_types=len(coverage_cache[types]),
                neurons_missing_requested_types=len(universe - coverage_cache[types]),
                node_type_labels=["axon-typed" if t == 2 else str(t) for t in types],
            )
        diagnostics[key] = detail
    check()
    matched = tuple(sorted(QueryEvaluator(context).evaluate(request.query)))
    rows = (
        catalog.loc[catalog["file_id"].astype(str).isin(matched)]
        .sort_values("file_id")
        .reset_index(drop=True)
    )
    progress("Query complete; saving set", 1, 1)
    return CompoundQueryResult(
        matched, rows, request.to_state(), diagnostics, perf_counter() - started
    )
