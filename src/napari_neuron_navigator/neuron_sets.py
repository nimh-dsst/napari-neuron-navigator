"""Named live queries over the complete Data cohort, keyed by file_id."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from .neuron_query import NeuronQuery, QueryContext, QueryEvaluator, annotation_query


def require_set_name(name):
    """Normalize an explicitly supplied population name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Enter a set name before generating a set.")
    return name.strip()


def AnnotationRule(
    *, tag_filter=None, tag_match="all", tag_count="any", excluded_tags=()
):
    """Read a tag-only rule through the shared query model."""
    if tag_match not in {"all", "any", "exact"} or tag_count not in {
        "any",
        "single",
        "multiple",
    }:
        raise ValueError("Unsupported tag matching mode.")
    return annotation_query(
        {
            "tag_filter": tag_filter,
            "tag_match": tag_match,
            "tag_count": tag_count,
            "excluded_tags": excluded_tags,
        }
    )


@dataclass(frozen=True)
class NeuronSet:
    name: str
    query: NeuronQuery
    set_id: str = field(default_factory=lambda: uuid4().hex)
    members: tuple[str, ...] | None = None
    recipe: dict | None = None
    revisions: tuple[dict, ...] = ()

    def __post_init__(self):
        if not self.name.strip() or not self.set_id.strip():
            raise ValueError("Neuron sets need a nonempty name and identifier.")
        object.__setattr__(self, "name", self.name.strip())
        if self.members is not None:
            object.__setattr__(self, "members", tuple(sorted(set(map(str, self.members)))))

    @property
    def rule(self):
        return self.query

    def to_state(self):
        return {
            "name": self.name,
            "query": self.query.to_state(),
            "set_id": self.set_id,
            "members": list(self.members) if self.members is not None else None,
            "recipe": self.recipe,
            "revisions": list(self.revisions),
        }


class NeuronSetStore:
    def __init__(self):
        self._sets = {}

    def sets(self):
        return tuple(self._sets.values())

    def get(self, set_id):
        return self._sets.get(set_id)

    def save(self, name, rule, *, set_id=None, context=None, members=None, recipe=None, revisions=None):
        previous = self.get(set_id)
        if revisions is None:
            revisions = previous.revisions if previous else ()
            if previous and previous.recipe:
                revisions = (*revisions, {"name": previous.name, "recipe": previous.recipe,
                                          "members": list(previous.members or ())})
        item = NeuronSet(
            name=name, query=rule, members=members, recipe=recipe,
            revisions=tuple(revisions), **({"set_id": set_id} if set_id else {})
        )
        if any(
            s.name.casefold() == item.name.casefold() and s.set_id != item.set_id
            for s in self.sets()
        ):
            raise ValueError("A neuron set with that name already exists.")
        candidates = {**self._sets, item.set_id: item}
        if context is not None:
            QueryEvaluator(
                QueryContext(
                    context.entries, context.assignments, candidates, context.metadata, context.source_id
                )
            ).set_members(item.set_id)
        self._sets[item.set_id] = item
        return item

    def remove(self, set_id):
        self._sets.pop(set_id, None)

    def to_state(self):
        return {"version": 3, "sets": [item.to_state() for item in self.sets()]}

    def load_state(self, state, *, merge=False):
        if state.get("version", 1) not in (1, 2, 3):
            raise ValueError("Unsupported neuron set version.")
        incoming = NeuronSetStore()
        for raw in state.get("sets", []):
            query = (
                NeuronQuery.from_state(raw["query"])
                if "query" in raw
                else annotation_query(raw.get("rule", {}))
            )
            incoming.save(raw["name"], query, set_id=raw["set_id"],
                          members=raw.get("members"), recipe=raw.get("recipe"),
                          revisions=raw.get("revisions", ()))
        if merge:
            for item in incoming.sets():
                if self.get(item.set_id) is None:
                    self._sets[item.set_id] = item
        else:
            self._sets = incoming._sets


def membership_overlap(a, b):
    """Compare full file_id identity, including genuinely empty sets."""
    left, right = set(map(str, a)), set(map(str, b))
    shared = len(left & right)
    union = len(left | right)
    return {
        "a": len(left),
        "b": len(right),
        "intersection": shared,
        "union": union,
        "a_only": len(left - right),
        "b_only": len(right - left),
        "jaccard": shared / union if union else None,
        "dice": 2 * shared / (len(left) + len(right)) if left or right else None,
        "fraction_a": shared / len(left) if left else None,
        "fraction_b": shared / len(right) if right else None,
    }
