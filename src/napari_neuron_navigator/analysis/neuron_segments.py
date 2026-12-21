"""Reconstruct connected neurite portions, retaining profile v1 node labels."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa

from .region_profile import (
    RegionalProfileAtlas,
    _node_axis_side,
    _relative_laterality,
    _soma_axis_side,
)
from .region_profile_traversal import AtlasVoxelTraverser
from .region_report import COMBINED_LATERALITY


class ReportCancelled(Exception):
    """A cancelled job must not publish any output."""


def check_cancel(cancelled):
    if cancelled():
        raise ReportCancelled("Report cancelled.")


@dataclass(frozen=True)
class NeuronSegment:
    file_id: str
    region_id: int
    laterality: str
    segment_id: int
    cable_length_um: float
    node_count: int
    terminus_count: int
    allocation: str
    mismatched_node_count: int


@dataclass
class _Component:
    cable: float = 0.0
    nodes: int = 0
    termini: int = 0
    mismatches: int = 0


def connected_segments(
    file_id: str,
    rows: Iterable[tuple],
    atlas: RegionalProfileAtlas,
    split: bool,
    cancelled: Callable[[], bool] = lambda: False,
) -> Iterator[NeuronSegment]:
    """Input columns are node_id, parent_id, type, region_id, x, y, z.

    Each vertex has one incident component per bucket. Follow the unique
    parent path, sharing these components across siblings. A change of bucket
    inside an edge always starts a fresh component, even on re-entry. The
    traversal order depends only on node IDs and topology, never row order.
    """
    nodes = {}
    children = defaultdict(list)
    somas = []
    for i, (node, parent, kind, label, x, y, z) in enumerate(rows):
        if i % 512 == 0:
            check_cancel(cancelled)
        if node in nodes or node == -1:
            raise ValueError(f"{file_id}: duplicate or invalid node ID {node}")
        nodes[node] = (parent, label, np.array([x, y, z], dtype=float))
        children[parent].append(node)
        if kind == 1:
            somas.append(node)
    if len(somas) != 1 or children[-1] != somas:
        raise ValueError(f"{file_id}: expected a single soma root")
    axis = atlas.left_right_axis
    soma = somas[0]
    soma_side = _soma_axis_side(
        nodes[soma][2][axis],
        midline_um=atlas.midline_um,
        extent_um=atlas.left_right_extent_um,
    )
    traverse = AtlasVoxelTraverser(
        atlas.annotation, atlas.resolution_um, axis, atlas.midline_um
    )
    components = defaultdict(list)

    def bucket(region, side):
        return (
            region,
            _relative_laterality(side, soma_side).value
            if split
            else COMBINED_LATERALITY,
        )

    def component_at(ports, key):
        if key not in ports:
            ports[key] = _Component()
            components[key].append(ports[key])
        return ports[key]

    # A collapsed, zero-length edge shares ports without contributing cable.
    pending = [(soma, {})]
    visited = 0
    while pending:
        check_cancel(cancelled)
        node, ports = pending.pop()
        visited += 1
        parent, label, coords = nodes[node]
        if node != soma:
            portions = traverse.traverse_validated(coords, nodes[parent][2])
            previous = None
            for portion in reversed(portions):
                key = bucket(portion.region_id, portion.axis_side)
                if previous is not None and previous != key:
                    ports = {}
                part = component_at(ports, key)
                part.cable += portion.length_um
                previous = key
            if portions:
                # Only the final portion is incident at the child's end.
                ports = {previous: part}
            key = bucket(label, _node_axis_side(coords[axis], atlas.midline_um))
            assigned = component_at(ports, key)
            assigned.nodes += 1
            assigned.termini += int(not children[node])
            voxel = np.floor(coords / atlas.resolution_um).astype(int)
            inside = np.all((voxel >= 0) & (voxel < atlas.shape))
            actual = int(atlas.annotation[tuple(voxel)]) if inside else 0
            assigned.mismatches += int(label != actual)
        for child in sorted(children[node], reverse=True):
            pending.append((child, ports))
    if visited != len(nodes):
        raise ValueError(f"{file_id}: disconnected nodes, cycle or dangling parent")

    for (region, side), parts in sorted(components.items()):
        for ordinal, part in enumerate(parts, 1):
            allocation = (
                "node_only"
                if not part.cable
                else ("cable_only" if not part.nodes else "mixed")
            )
            yield NeuronSegment(
                file_id,
                region,
                side,
                ordinal,
                part.cable,
                part.nodes,
                part.termini,
                allocation,
                part.mismatches,
            )


def stream_segments(
    connection: duckdb.DuckDBPyConnection,
    source: Path,
    atlas: RegionalProfileAtlas,
    split: bool,
    totals: pa.Table,
    cancelled: Callable[[], bool],
    *,
    file_id: str | None = None,
) -> Iterator[NeuronSegment]:
    """Stream ordered complete trees and reconcile every retained direct bucket."""
    if file_id is not None:
        import pyarrow.compute as pc

        totals = totals.filter(pc.equal(totals["file_id"], file_id))
    if not len(totals):
        return
    ids = totals.column("file_id").unique()
    connection.register("_segment_files", pa.table({"file_id": ids}))
    try:
        cursor = connection.sql(
            """
            SELECT file_id, node_id, parent_id, type, region_id, x, y, z
            FROM read_parquet(?) JOIN _segment_files USING (file_id)
            ORDER BY file_id
        """,
            params=[str(source)],
        )

        def rows(reader):
            for batch in reader:
                check_cancel(cancelled)
                yield from zip(
                    *(column.to_pylist() for column in batch.columns), strict=True
                )

        def expected_rows():
            columns = [
                "file_id",
                "region_id",
                "laterality",
                "cable_length_um",
                "node_count",
                "terminus_count",
            ]
            for batch in totals.select(columns).to_batches(max_chunksize=4096):
                yield from batch.to_pylist()

        with cursor.to_arrow_reader(8192) as reader:
            expected = groupby(expected_rows(), key=lambda r: r["file_id"])
            for file, source_rows in groupby(rows(reader), key=lambda r: r[0]):
                expected_file, regional = next(expected, (None, ()))
                if expected_file != file:
                    raise ValueError("Segment source and profile file IDs differ.")
                targets = {(r["region_id"], r["laterality"]): r for r in regional}
                observed = defaultdict(lambda: [0.0, 0, 0])
                for part in connected_segments(
                    file, (r[1:] for r in source_rows), atlas, split, cancelled
                ):
                    key = (part.region_id, part.laterality)
                    if key not in targets:
                        continue
                    values = observed[key]
                    values[0] += part.cable_length_um
                    values[1] += part.node_count
                    values[2] += part.terminus_count
                    yield part
                for key, row in targets.items():
                    length, nodes, termini = observed[key]
                    if (
                        not math.isclose(
                            length, row["cable_length_um"], rel_tol=1e-10, abs_tol=1e-9
                        )
                        or nodes != row["node_count"]
                        or termini != row["terminus_count"]
                    ):
                        raise ValueError(
                            f"Unallocated or inconsistent measurements for {file}, {key}."
                        )
            if next(expected, None) is not None:
                raise ValueError("Missing source trees for segment reconstruction.")
    finally:
        connection.unregister("_segment_files")
