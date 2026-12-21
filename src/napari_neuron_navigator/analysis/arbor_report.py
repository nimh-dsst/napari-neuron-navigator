"""Optional region report contract v1. No detector or sidecar dependency.

The #190 panel calls host.install_arbor_panel(panel), listens to
host.arbor_snapshot_changed(snapshot_or_none) and reads host.arbor_snapshot
for the initial value. Open a provider off the GUI thread. On success call
host.set_arbor_result(result) on the GUI thread. False means stale. Clear
with host.set_arbor_result(None) when changing detector settings. A result
must support independent streaming reads for the panel and background export.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol

import numpy as np

from .region_profile import AtlasIdentity, RegionalProfileAtlas, SourceFingerprint
from .region_report import RegionReportSelection

ARBOR_REPORT_VERSION = 1
CancelCheck = Callable[[], bool]


@dataclass(frozen=True)
class ArborSnapshot:
    source_path: Path
    source: SourceFingerprint
    atlas_identity: AtlasIdentity
    atlas: RegionalProfileAtlas = field(compare=False, repr=False)
    generation: int
    cohort_file_ids: tuple[str, ...]
    retained_region_ids: frozenset[int]
    split_laterality: bool
    selections: tuple[RegionReportSelection, ...] = ()

    def __post_init__(self):
        # Give providers a read-only view without copying the full atlas volume
        # on each tree selection. Copy only hierarchy paths and display fields.
        if isinstance(self.atlas.structures, MappingProxyType):
            return
        labels = {}
        for region_id, structure in self.atlas.structures.items():
            path = structure.get("structure_id_path") or ()
            labels[region_id] = MappingProxyType(
                {
                    "id": region_id,
                    "name": structure.get("name", f"Region {region_id}"),
                    "acronym": structure.get("acronym", ""),
                    "structure_id_path": path if isinstance(path, str) else tuple(path),
                }
            )
        frozen = replace(
            self.atlas,
            annotation=np.asarray(memoryview(self.atlas.annotation).toreadonly()),
            structures=labels,
        )
        object.__setattr__(frozen, "structures", MappingProxyType(frozen.structures))
        object.__setattr__(self, "atlas", frozen)

    def selected_buckets(self) -> frozenset[tuple[int, str]]:
        """Union of direct region/side keys, including cable-only intersections.

        Intersect these keys with the cohort, even when the cohort is empty.
        In combined mode aggregate over sides before returning regional rows.
        """
        from .region_profile import build_hierarchy_closure
        from .region_report import COMBINED_LATERALITY, REPORT_LATERALITIES

        if not self.selections:
            sides = (
                REPORT_LATERALITIES if self.split_laterality else (COMBINED_LATERALITY,)
            )
            return frozenset(
                (r, side) for r in self.retained_region_ids for side in sides
            )
        closure = build_hierarchy_closure(self.atlas.structures)
        keys = set()
        for selection in self.selections:
            ids = (selection.region_id,)
            if selection.include_descendants and selection.region_id:
                ids = closure.represented_direct_ids(selection.region_id)
            keys.update(
                (r, selection.laterality) for r in ids if r in self.retained_region_ids
            )
        return frozenset(keys)


@dataclass(frozen=True)
class ArborRun:
    source_sha256: str
    atlas_identity: AtlasIdentity
    method_version: str
    parameters_json: str
    interface_version: int = ARBOR_REPORT_VERSION

    def validate(
        self, snapshot: ArborSnapshot, method_version: str, parameters_json: str
    ) -> None:
        """Provider checks full-source sidecar metadata against requested settings."""
        if (
            self.interface_version != ARBOR_REPORT_VERSION
            or self.source_sha256 != snapshot.source.content_sha256
            or self.atlas_identity != snapshot.atlas_identity
            or not self.method_version
            or self.method_version != method_version
            or not isinstance(json.loads(self.parameters_json), dict)
            or json.loads(self.parameters_json) != json.loads(parameters_json)
        ):
            raise ValueError(
                "Incompatible arbor source, atlas, method, parameters or interface."
            )


@dataclass(frozen=True)
class Arbor:
    """Whole neurite metrics, once per selected (file_id, arbor_id)."""

    file_id: str
    arbor_id: str
    cable_length_um: float
    node_count: int
    terminus_count: int
    contains_soma: bool


@dataclass(frozen=True)
class ArborRegion:
    """Neurite-only metrics, once per selected direct bucket per arbor."""

    file_id: str
    arbor_id: str
    region_id: int
    laterality: str
    cable_length_um: float
    node_count: int
    terminus_count: int


@dataclass(frozen=True)
class Coverage:
    """Exactly one row per cohort member, including unresolved files."""

    file_id: str
    status: Literal["resolved", "zero", "unresolved", "unavailable"]
    reason: str | None = None


class ArborResult(Protocol):
    snapshot: ArborSnapshot
    run: ArborRun

    def arbors(self, cancelled: CancelCheck) -> Iterator[Arbor]: ...
    def arbor_regions(self, cancelled: CancelCheck) -> Iterator[ArborRegion]: ...
    def coverage(self, cancelled: CancelCheck) -> Iterator[Coverage]: ...
    def node_ids(
        self, file_id: str, arbor_id: str, cancelled: CancelCheck
    ) -> Iterator[int]: ...


class ArborProvider(Protocol):
    """#190 validates its sidecar, retaining compartments and reading nodes lazily."""

    def open(self, snapshot: ArborSnapshot, cancelled: CancelCheck) -> ArborResult: ...
