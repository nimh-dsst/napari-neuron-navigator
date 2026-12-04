"""Immutable annotation revisions independent of the visible Data cohort."""

from __future__ import annotations

import copy


class AnnotationStore:
    def __init__(self, artifacts):
        self.artifacts = artifacts

    def entries(self, revision):
        return self.artifacts.get_artifact(revision)["annotations"] if revision else {}

    def update(self, revision, rows):
        annotations = copy.deepcopy(self.entries(revision))
        changed = False
        for row in rows:
            fid = str(row["file_id"])
            value = {
                "tags": list(row.get("tags", ())),
                "notes": str(row.get("notes", "")),
            }
            if value != annotations.get(fid, {"tags": [], "notes": ""}):
                annotations[fid] = value
                changed = True
        if not changed and revision:
            return revision
        return self.artifacts.put_artifact(
            {"version": 1, "parent": revision, "annotations": annotations}
        )

    def apply(self, revision, state):
        annotations = self.entries(revision)
        state = copy.deepcopy(state)
        for row in state.get("entries", ()):
            saved = annotations.get(str(row["file_id"]))
            if saved is not None:
                row.update(saved)
        return state
