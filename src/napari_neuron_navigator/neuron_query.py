"""Serializable queries over a Data cohort, independent of Qt and source storage."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any


class NeuronQueryError(ValueError):
    """A query cannot be evaluated without losing its meaning."""


SEARCH_FIELDS = {
    "file_id": "Neuron name / File ID",
    "neuron_id": "Neuron ID",
    "tags": "Tags",
    "notes": "Notes",
    "annotations": "Identifiers and annotations",
}


@dataclass(frozen=True)
class QueryCondition:
    field: str
    operator: str = "in"
    values: tuple[str, ...] = ()
    source_id: str = ""
    description: str = ""
    key: str = ""

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(dict.fromkeys(map(str, self.values))))

    def to_state(self):
        return {
            "kind": "condition",
            "field": self.field,
            "operator": self.operator,
            "values": list(self.values),
            "source_id": self.source_id,
            "description": self.description,
            "key": self.key,
        }


@dataclass(frozen=True)
class RegionNodeCondition:
    """Direct node membership; resolved numeric IDs are the authority."""

    region_ids: tuple[int, ...] = ()
    node_types: tuple[int, ...] | None = (1,)
    origin: str = "atlas"
    selected_region_ids: tuple[int, ...] = ()
    include_descendants: bool = True
    atlas_identity: str = ""
    key: str = ""
    region_acronyms: tuple[str, ...] = ()
    selected_region_acronyms: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(
            self, "region_ids", tuple(sorted(set(map(int, self.region_ids))))
        )
        object.__setattr__(
            self,
            "selected_region_ids",
            tuple(sorted(set(map(int, self.selected_region_ids)))),
        )
        object.__setattr__(
            self, "region_acronyms", tuple(sorted(set(map(str, self.region_acronyms))))
        )
        object.__setattr__(
            self,
            "selected_region_acronyms",
            tuple(sorted(set(map(str, self.selected_region_acronyms)))),
        )
        if self.node_types is not None:
            object.__setattr__(
                self, "node_types", tuple(sorted(set(map(int, self.node_types))))
            )

    def to_state(self):
        return {
            "kind": "region_nodes",
            "region_ids": list(self.region_ids),
            "node_types": None if self.node_types is None else list(self.node_types),
            "origin": self.origin,
            "selected_region_ids": list(self.selected_region_ids),
            "include_descendants": self.include_descendants,
            "atlas_identity": self.atlas_identity,
            "key": self.key,
            "region_acronyms": list(self.region_acronyms),
            **(
                {"selected_region_acronyms": list(self.selected_region_acronyms)}
                if self.selected_region_acronyms
                else {}
            ),
        }

    def selection_description(self, structures=None):
        """Describe direct selections; expanded IDs remain execution inputs."""
        selected = self.selected_region_ids or self.region_ids
        if not selected:
            return "Choose regions"
        labels = self.selected_region_acronyms
        if not labels and structures:
            labels = tuple(
                str(structures.get(identity, {}).get("acronym") or identity)
                for identity in selected
            )
        if (
            not labels
            and self.region_acronyms
            and (
                not self.selected_region_ids
                or self.selected_region_ids == self.region_ids
            )
        ):
            labels = self.region_acronyms
        labels = labels or tuple(map(str, selected))
        text = labels[0] if len(labels) == 1 else f"ANY({', '.join(labels)})"
        return text + (" + descendants" if self.include_descendants else "")


@dataclass(frozen=True)
class RegionalProfileCondition:
    """One regional-profile predicate, encoded by the regional query codec."""

    predicate: str
    profile_identity: str = ""
    key: str = ""
    atlas_identity: str = ""
    region_origin: str = "atlas"

    def __post_init__(self):
        object.__setattr__(
            self,
            "predicate",
            json.dumps(
                json.loads(self.predicate),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ),
        )

    def to_state(self):
        return {
            "kind": "regional_profile",
            "predicate": json.loads(self.predicate),
            "profile_identity": self.profile_identity,
            "key": self.key,
            "atlas_identity": self.atlas_identity,
            "region_origin": self.region_origin,
        }


@dataclass(frozen=True)
class MaskMembershipCondition:
    """Positive-voxel membership in a union of pinned mask revisions."""

    mask_ids: tuple[str, ...] = ()
    mask_revisions: tuple[str, ...] = ()
    node_types: tuple[int, ...] | None = (1,)
    exclude_source_neurons: bool = True
    key: str = ""

    def __post_init__(self):
        object.__setattr__(self, "mask_ids", tuple(map(str, self.mask_ids)))
        object.__setattr__(self, "mask_revisions", tuple(map(str, self.mask_revisions)))
        if self.node_types is not None:
            object.__setattr__(
                self, "node_types", tuple(sorted(set(map(int, self.node_types))))
            )

    def to_state(self):
        return {
            "kind": "mask",
            "mask_ids": list(self.mask_ids),
            "mask_revisions": list(self.mask_revisions),
            "node_types": None if self.node_types is None else list(self.node_types),
            "exclude_source_neurons": self.exclude_source_neurons,
            "key": self.key,
        }


SPATIAL_CONDITIONS = (
    RegionNodeCondition,
    RegionalProfileCondition,
    MaskMembershipCondition,
)


def condition_identity(condition):
    """Canonical definition, independent of editor placement and labels."""
    raw = condition.to_state()
    raw.pop("key", None)
    raw.pop("selected_region_acronyms", None)
    return hashlib.sha256(
        json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def walk_conditions(node):
    if isinstance(node, QueryGroup):
        for child in node.children:
            yield from walk_conditions(child)
    else:
        yield node


@dataclass(frozen=True)
class QueryGroup:
    mode: str = "all"
    children: tuple[
        QueryCondition
        | RegionNodeCondition
        | RegionalProfileCondition
        | MaskMembershipCondition
        | QueryGroup,
        ...,
    ] = ()
    negated: bool = False

    def to_state(self):
        return {
            "kind": "group",
            "mode": self.mode,
            "children": [child.to_state() for child in self.children],
            "negated": self.negated,
        }


def _boolean(raw, name, default=False):
    value = raw.get(name, default)
    if not isinstance(value, bool):
        raise NeuronQueryError(f"{name} must be true or false.")
    return value


def _node_from_state(raw, depth=0):
    if depth > 32 or not isinstance(raw, Mapping):
        raise NeuronQueryError("Invalid or excessively nested query.")
    if raw.get("kind") == "group":
        children = raw.get("children", ())
        if not isinstance(children, (list, tuple)):
            raise NeuronQueryError("Query group children must be a list.")
        return QueryGroup(
            str(raw.get("mode", "all")),
            tuple(_node_from_state(child, depth + 1) for child in children),
            _boolean(raw, "negated"),
        )
    kind = raw.get("kind")
    if kind == "region_nodes":
        return RegionNodeCondition(
            tuple(raw.get("region_ids", ())),
            None if raw.get("node_types") is None else tuple(raw["node_types"]),
            str(raw.get("origin", "atlas")),
            tuple(raw.get("selected_region_ids", ())),
            _boolean(raw, "include_descendants", True),
            str(raw.get("atlas_identity", "")),
            str(raw.get("key", "")),
            tuple(raw.get("region_acronyms", ())),
            tuple(raw.get("selected_region_acronyms", ())),
        )
    if kind == "regional_profile":
        return RegionalProfileCondition(
            json.dumps(raw["predicate"], sort_keys=True),
            str(raw.get("profile_identity", "")),
            str(raw.get("key", "")),
            str(raw.get("atlas_identity", "")),
            str(raw.get("region_origin", "atlas")),
        )
    if kind == "mask":
        return MaskMembershipCondition(
            tuple(raw.get("mask_ids", ())),
            tuple(raw.get("mask_revisions", ())),
            None if raw.get("node_types") is None else tuple(raw["node_types"]),
            _boolean(raw, "exclude_source_neurons", True),
            str(raw.get("key", "")),
        )
    if raw.get("kind") != "condition":
        raise NeuronQueryError("Unsupported query node.")
    values = raw.get("values", ())
    if not isinstance(values, (list, tuple)):
        raise NeuronQueryError("Query values must be a list.")
    # Unknown fields/operators are retained, then reported by validation. Saving
    # an unresolved query must never silently erase one of its conditions.
    return QueryCondition(
        field=str(raw.get("field", "")),
        operator=str(raw.get("operator", "")),
        values=tuple(values),
        source_id=str(raw.get("source_id", "")),
        description=str(raw.get("description", "")),
        key=str(raw.get("key", "")),
    )


@dataclass(frozen=True)
class NeuronQuery:
    root: QueryGroup = field(default_factory=QueryGroup)
    text: str = ""
    search_field: str = "file_id"
    search_regex: bool = False

    def to_state(self):
        return {
            "version": 3,
            "root": self.root.to_state(),
            "text": self.text,
            "search_field": self.search_field,
            "search_regex": self.search_regex,
        }

    @classmethod
    def from_state(cls, raw):
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping) or raw.get("version") not in (1, 2, 3):
            raise NeuronQueryError("Unsupported neuron query version.")
        root = _node_from_state(raw.get("root"))
        if not isinstance(root, QueryGroup):
            raise NeuronQueryError("A query needs a root group.")
        if raw["version"] == 1:
            # Preserve the identifier/annotation scope of earlier broad searches.
            # Cluster names and numbers are intentionally excluded in all modes.
            return cls(root, str(raw.get("text", "")), "annotations")
        regex = raw.get("search_regex", False)
        if not isinstance(regex, bool):
            raise NeuronQueryError("The regex search setting must be true or false.")
        return cls(
            root,
            str(raw.get("text", "")),
            str(raw.get("search_field", "file_id")),
            regex,
        )

    def with_condition(self, key, condition=None):
        """Replace a named integration condition without hidden filter state."""

        def remove(node):
            if not isinstance(node, QueryGroup):
                return None if node.key == key else node
            return QueryGroup(
                node.mode,
                tuple(
                    updated
                    for child in node.children
                    if (updated := remove(child)) is not None
                ),
                node.negated,
            )

        root = remove(self.root)
        if condition is not None:
            # Integration restrictions always intersect the user's expression.
            root = (
                QueryGroup("all", (root, condition))
                if root.children
                else QueryGroup("all", (condition,))
            )
        return replace(self, root=root)

    def description(self, context=None, *, region_structures=None):
        if region_structures is None:
            region_structures = getattr(context, "region_structures", {})

        def describe(node):
            if isinstance(node, QueryGroup):
                description = (
                    "("
                    + (" AND " if node.mode == "all" else " OR ").join(
                        describe(c) for c in node.children
                    )
                    + ")"
                    if node.children
                    else "All neurons in scope"
                )
                return f"NOT {description}" if node.negated else description
            if isinstance(node, RegionNodeCondition):
                types = (
                    "all node types"
                    if node.node_types is None
                    else ", ".join(
                        "axon-typed" if t == 2 else "soma" if t == 1 else str(t)
                        for t in node.node_types
                    )
                    or "no node types"
                )
                return f"{node.origin.title()} regions {node.selection_description(region_structures)} ({types})"
            if isinstance(node, MaskMembershipCondition):
                return f"Mask membership {list(node.mask_ids)}" + (
                    " (exclude source neurons)" if node.exclude_source_neurons else ""
                )
            if isinstance(node, RegionalProfileCondition):
                from .analysis.region_query import (
                    deserialize_query,
                    format_region_query,
                )

                try:
                    return format_region_query(
                        deserialize_query(node.predicate), structures=region_structures
                    )
                except (ValueError, TypeError, KeyError):
                    return "Unfinished regional-profile condition"
            source_name = node.description or node.source_id
            if context is not None and node.field == "cluster":
                assignment = _get(context.assignments, node.source_id)
                if assignment is not None:
                    source_name = assignment.name
            source = f" [{source_name}]" if node.source_id else ""
            fields = {
                "tags": "Tags",
                "cluster": "Cluster",
                "set": "Set",
                "tag_count": "Tag count",
                "files": "Heatmap membership",
            }
            operations = {
                "any": "has any",
                "all": "has all",
                "exact": "has exactly",
                "none": "has none",
                "empty": "is empty",
                "in": "is in",
                "not_in": "is not in",
                "assigned": "is assigned",
                "unclustered": "is unclustered",
                "eq": "equals",
                "ge": "at least",
                "le": "at most",
            }
            values = list(node.values[:3])
            if context is not None and node.field == "set":
                values = [
                    getattr(_get(context.sets, value), "name", value)
                    for value in values
                ]
            if node.field == "files":
                if node.description == "Selected rows":
                    return f"Selected rows ({len(node.values):,} neurons)"
                detail = f"{len(node.values):,} neurons"
            else:
                detail = ", ".join(values)
                if len(node.values) > 3:
                    detail += f" (+{len(node.values) - 3} more)"
            return (
                f"{fields.get(node.field, node.field)}{source} {operations.get(node.operator, node.operator)}"
                + (f" [{detail}]" if detail else "")
            )

        description = describe(self.root)
        if self.text:
            target = SEARCH_FIELDS.get(self.search_field, self.search_field)
            mode = "regex" if self.search_regex else "text"
            description += f" AND {target} {mode} {self.text!r}"
        return description

    def members(self, entries):
        """Evaluate a standalone tag query; complete sets use a QueryContext."""
        return tuple(sorted(QueryEvaluator(QueryContext(entries)).evaluate(self)))


@dataclass
class QueryContext:
    entries: Mapping
    assignments: Any = None
    sets: Any = None
    metadata: Mapping = field(default_factory=dict)
    source_id: str | None = None
    spatial_memberships: Mapping = field(default_factory=dict)
    region_structures: Mapping = field(default_factory=dict)


_OPERATORS = {
    "tags": {"any", "all", "exact", "none", "empty"},
    "tag_count": {"eq", "ge", "le"},
    "cluster": {"in", "not_in", "assigned", "unclustered"},
    "set": {"in", "not_in"},
    "files": {"in", "not_in"},
}


def _get(store, identity):
    return None if store is None else store.get(identity)


class QueryEvaluator:
    """Evaluate each referenced set once against the complete cohort."""

    def __init__(self, context: QueryContext):
        self.context = context
        self.entries = {str(key): value for key, value in context.entries.items()}
        if len(self.entries) != len(context.entries):
            raise NeuronQueryError("Ambiguous file_id values in the Data cohort.")
        self.universe = frozenset(self.entries)
        self._sets: dict[str, frozenset[str]] = {}
        self._stack: set[str] = set()
        self._search: dict[str, dict[str, tuple[str, ...]]] = {}

    def _search_values(self, search_field):
        """Cache only the explicitly supported identifier/annotation fields."""
        if search_field not in self._search:
            values_by_file = {}
            for fid, entry in self.entries.items():
                metadata = self.context.metadata.get(fid, {})
                if search_field == "file_id":
                    values = (fid,)
                elif search_field == "neuron_id":
                    value = metadata.get(search_field)
                    values = ("" if value is None else str(value),)
                elif search_field == "tags":
                    values = tuple(map(str, entry.tags)) or ("",)
                elif search_field == "annotations":
                    values = (
                        fid,
                        ""
                        if metadata.get("neuron_id") is None
                        else str(metadata["neuron_id"]),
                        entry.notes,
                        *entry.tags,
                    )
                else:
                    values = (str(getattr(entry, search_field)),)
                values_by_file[fid] = values
            self._search[search_field] = values_by_file
        return self._search[search_field]

    def set_members(self, identity):
        if identity in self._stack:
            raise NeuronQueryError(
                "Neuron sets cannot reference themselves or form a cycle."
            )
        if identity not in self._sets:
            item = _get(self.context.sets, identity)
            if item is None:
                raise NeuronQueryError(f"Missing neuron set: {identity}")
            recipe = getattr(item, "recipe", None)
            if (
                recipe
                and self.context.source_id
                and recipe["source_id"] != self.context.source_id
            ):
                raise NeuronQueryError(
                    "This set belongs to another Parquet source. Recall it to restore its original context."
                )
            self._stack.add(identity)
            try:
                pinned = getattr(item, "members", None)
                self._sets[identity] = (
                    frozenset(pinned) & self.universe
                    if pinned is not None
                    else self.evaluate(item.query)
                )
            finally:
                self._stack.remove(identity)
        return self._sets[identity]

    def _condition(self, rule):
        if rule.field not in _OPERATORS or rule.operator not in _OPERATORS[rule.field]:
            raise NeuronQueryError(
                f"Unsupported query condition: {rule.field} {rule.operator}"
            )
        values = set(rule.values)
        op = rule.operator
        if rule.field == "tags":

            def matches(entry):
                tags = set(entry.tags)
                if op == "empty":
                    return not tags
                if op == "none":
                    return not bool(tags & values)
                if not values:
                    return False
                return (
                    bool(tags & values)
                    if op == "any"
                    else values <= tags
                    if op == "all"
                    else values == tags
                )

            return frozenset(
                fid for fid, entry in self.entries.items() if matches(entry)
            )
        if rule.field == "tag_count":
            try:
                if len(rule.values) != 1 or int(rule.values[0]) < 0:
                    raise ValueError
                count = int(rule.values[0])
            except (ValueError, IndexError):
                raise NeuronQueryError(
                    "Tag count needs one nonnegative integer."
                ) from None
            return frozenset(
                fid
                for fid, entry in self.entries.items()
                if (
                    len(set(entry.tags)) == count
                    if op == "eq"
                    else len(set(entry.tags)) >= count
                    if op == "ge"
                    else len(set(entry.tags)) <= count
                )
            )
        if rule.field == "cluster":
            assignment = _get(self.context.assignments, rule.source_id)
            if assignment is None:
                raise NeuronQueryError(
                    f"Missing clustering run: {rule.description or rule.source_id}"
                )
            try:
                labels = {int(v) for v in values if v != "unclustered"}
            except ValueError:
                raise NeuronQueryError("Cluster values must be integers.") from None
            matched = set()
            for fid in self.universe:
                label = assignment.label_for(fid)
                if (
                    op == "assigned"
                    and label is not None
                    or op == "unclustered"
                    and label is None
                    or op in {"in", "not_in"}
                    and (
                        label in labels
                        if label is not None
                        else "unclustered" in values
                    )
                ):
                    matched.add(fid)
        elif rule.field == "set":
            matched = set()
            for identity in values:
                matched.update(self.set_members(identity))
        else:
            matched = values & self.universe
        return self.universe - matched if op == "not_in" else frozenset(matched)

    def _node(self, node, *, root=False):
        if isinstance(node, SPATIAL_CONDITIONS):
            identity = condition_identity(node)
            if identity not in self.context.spatial_memberships:
                raise NeuronQueryError(
                    "Spatial conditions must be run in Query before filtering Data."
                )
            return frozenset(self.context.spatial_memberships[identity]) & self.universe
        if isinstance(node, QueryCondition):
            return self._condition(node)
        if node.mode not in {"all", "any"}:
            raise NeuronQueryError(f"Unsupported query group: {node.mode}")
        # Evaluate all branches, including branches whose result cannot change
        # membership, so an OR never hides an unresolved saved reference.
        if not node.children:
            if root:
                return self.universe
            raise NeuronQueryError("An empty nested query group is unfinished.")
        children = [self._node(c) for c in node.children]
        matched = (
            frozenset.intersection(self.universe, *children)
            if node.mode == "all"
            else frozenset().union(*children)
        )
        return self.universe - matched if node.negated else matched

    def evaluate(self, query):
        if query.search_field not in SEARCH_FIELDS:
            raise NeuronQueryError(f"Unsupported search field: {query.search_field}")
        pattern = None
        if query.search_regex:
            try:
                pattern = re.compile(query.text, re.IGNORECASE)
            except (re.error, OverflowError) as exc:
                raise NeuronQueryError(f"Invalid regular expression: {exc}") from exc
        matched = self._node(query.root, root=True)
        if not query.root.children and query.root.mode in {"all", "any"}:
            matched = self.universe
        if not query.text or (not query.search_regex and not query.text.strip()):
            return matched
        search = self._search_values(query.search_field)
        if pattern is not None:
            return frozenset(
                fid
                for fid in matched
                if any(pattern.search(value) for value in search[fid])
            )
        tokens = query.text.casefold().split()
        return frozenset(
            fid
            for fid in matched
            if all(
                any(token in value.casefold() for value in search[fid])
                for token in tokens
            )
        )


@dataclass
class NeuronQueryController:
    """Own the complete active query and its current validated result."""

    query: NeuronQuery = field(default_factory=NeuronQuery)
    matching_file_ids: frozenset[str] = frozenset()
    error: str = ""
    _context_key: object = field(default=None, init=False, repr=False)
    _evaluator: QueryEvaluator | None = field(default=None, init=False, repr=False)

    def evaluate(self, context, *, revision=None):
        try:
            key = (
                revision,
                id(context.entries),
                id(context.assignments),
                id(context.sets),
                id(context.metadata),
            )
            if revision is None or key != self._context_key or self._evaluator is None:
                self._evaluator = QueryEvaluator(context)
                self._context_key = key
            self.matching_file_ids = self._evaluator.evaluate(self.query)
            self.error = ""
        except NeuronQueryError as exc:
            self.error = str(exc)
            self.matching_file_ids = frozenset()
        return self.matching_file_ids


def annotation_query(raw):
    """Read supported tag-only rules from existing table state."""
    children = []
    if raw.get("label_filter") is not None:
        children.append(
            QueryCondition("label", "unsupported", (str(raw["label_filter"]),))
        )
    tags = raw.get("tag_filter")
    if tags == "":
        children.append(QueryCondition("tags", "empty"))
    elif tags is not None:
        children.append(
            QueryCondition(
                "tags",
                str(raw.get("tag_match", "all")),
                (tags,) if isinstance(tags, str) else tuple(tags),
            )
        )
    if raw.get("excluded_tags"):
        children.append(QueryCondition("tags", "none", tuple(raw["excluded_tags"])))
    count = raw.get("tag_count", "any")
    if count != "any":
        children.append(
            QueryCondition(
                "tag_count",
                {"single": "eq", "multiple": "ge"}.get(count, str(count)),
                ("1" if count == "single" else "2",),
            )
        )
    return NeuronQuery(QueryGroup("all", tuple(children)))
