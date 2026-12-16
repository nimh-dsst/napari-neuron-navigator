"""Interface-only anatomical selections, kept independently for each atlas."""

import json
from dataclasses import dataclass, field


def atlas_selection_key(atlas):
    if atlas is None:
        return ""
    return json.dumps(
        [
            getattr(atlas, "atlas_name", ""),
            str(getattr(atlas, "version", getattr(atlas, "atlas_version", ""))),
            list(map(float, getattr(atlas, "resolution", ()))),
        ],
        separators=(",", ":"),
    )


@dataclass
class ReferenceSelectionState:
    selections: dict = field(default_factory=dict)

    def remember(self, atlas, *, source, atlas_ids, include_descendants, custom_ids):
        key = atlas_selection_key(atlas)
        if key:
            self.selections[key] = {
                "source": int(source),
                "atlas_ids": list(atlas_ids),
                "include_descendants": bool(include_descendants),
                "custom_ids": list(custom_ids),
            }

    def selection(self, atlas):
        return self.selections.get(atlas_selection_key(atlas), {})

    def to_state(self):
        return {"version": 1, "atlases": self.selections}

    @classmethod
    def from_state(cls, state):
        if state and state.get("version") != 1:
            raise ValueError("Unsupported Reference selection state.")
        return cls(dict((state or {}).get("atlases", {})))
