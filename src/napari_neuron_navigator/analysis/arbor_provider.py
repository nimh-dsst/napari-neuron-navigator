"""Read-only adapter from the full-source sidecar to the v1 report protocol."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pyarrow as pa

from .arbor_detection import METHOD, PARAMETERS
from .arbor_profile import (
    default_arbor_profile_path,
    inspect_arbor_profile,
    register_arbor_profile,
)
from .arbor_report import Arbor, ArborRegion, ArborRun, ArborSnapshot, Coverage

# Every read uses an independent connection. Only the membership query projects
# the potentially much larger nested node_ids column.
_SELECTED = """
    WITH cohort AS (
        SELECT p.file_id, p.arbor_id, p.is_soma_arbor, p.region_id,
               {side} AS laterality, p.cable_length_um, p.node_count, p.terminus_count
        FROM arbor_profile p SEMI JOIN members USING(file_id)
        WHERE p.detection_status='resolved' AND p.compartment='neurite'
    ), selected AS (
        SELECT * FROM cohort SEMI JOIN buckets USING(region_id, laterality)
    )
"""
_ARBOR = """
    SELECT file_id, CAST(arbor_id AS VARCHAR), sum(cable_length_um),
           sum(node_count)::BIGINT, sum(terminus_count)::BIGINT, bool_or(is_soma_arbor)
    FROM cohort SEMI JOIN selected USING(file_id, arbor_id)
    GROUP BY file_id, arbor_id ORDER BY file_id, arbor_id
"""
_REGION = """
    SELECT file_id, CAST(arbor_id AS VARCHAR), region_id, laterality,
           sum(cable_length_um), sum(node_count)::BIGINT, sum(terminus_count)::BIGINT
    FROM selected GROUP BY file_id, arbor_id, region_id, laterality
    ORDER BY file_id, arbor_id, region_id, laterality
"""
_COVERAGE = """
    SELECT m.file_id,
           CASE WHEN count(p.file_id)=0 THEN 'unavailable'
                WHEN bool_or(p.detection_status='unresolved') THEN 'unresolved'
                WHEN count(*) FILTER (WHERE p.compartment='neurite'
                    AND p.arbor_id IS NOT NULL) = 0 THEN 'zero'
                ELSE 'resolved' END,
           CASE WHEN count(p.file_id)=0 THEN 'Missing from arbor profile'
                ELSE any_value(p.reason) END
    FROM members m LEFT JOIN arbor_profile p USING(file_id)
    GROUP BY m.file_id, m.ordinal ORDER BY m.ordinal
"""
_NODES = """
    SELECT unnest(node_ids) AS node_id FROM arbor_profile
    SEMI JOIN selected USING(file_id, arbor_id)
    WHERE file_id=? AND CAST(arbor_id AS VARCHAR)=? ORDER BY node_id
"""


@dataclass(frozen=True)
class ProfileResult:
    snapshot: ArborSnapshot
    run: ArborRun
    path: Path
    created_utc: str

    def _rows(self, query, row_type, cancelled, params=()):
        snapshot = self.snapshot
        if cancelled() or not snapshot.cohort_file_ids:
            return
        with duckdb.connect() as db:
            info = register_arbor_profile(
                db,
                self.path,
                source_path=snapshot.source_path,
                atlas=snapshot.atlas_identity,
                cancel_check=cancelled,
            )
            if (
                info["created_utc"] != self.created_utc
                or info["source"]["content_sha256"] != self.run.source_sha256
            ):
                raise ValueError("The arbor profile changed. Refresh the report.")
            ids = tuple(dict.fromkeys(snapshot.cohort_file_ids))
            db.register(
                "members", pa.table({"file_id": ids, "ordinal": list(range(len(ids)))})
            )
            if row_type is not Coverage:
                keys = snapshot.selected_buckets()
                if not keys:
                    return
                db.register(
                    "buckets",
                    pa.table(
                        {
                            "region_id": [key[0] for key in keys],
                            "laterality": [key[1] for key in keys],
                        }
                    ),
                )
                query = (
                    _SELECTED.format(
                        side="p.laterality"
                        if snapshot.split_laterality
                        else "'combined'"
                    )
                    + query
                )
            if cancelled():
                return
            cursor = db.execute(query, params)
            while rows := cursor.fetchmany(512):
                for row in rows:
                    if cancelled():
                        return
                    yield row_type(*row)

    def arbors(self, cancelled):
        return self._rows(_ARBOR, Arbor, cancelled)

    def arbor_regions(self, cancelled):
        return self._rows(_REGION, ArborRegion, cancelled)

    def coverage(self, cancelled):
        return self._rows(_COVERAGE, Coverage, cancelled)

    def node_ids(self, file_id, arbor_id, cancelled):
        return self._rows(_NODES, int, cancelled, (file_id, arbor_id))

    def page(self, view, offset, size, cancelled):
        query, row_type = {
            "Arbors": (_ARBOR, Arbor),
            "Arbor regions": (_REGION, ArborRegion),
            "Coverage": (_COVERAGE, Coverage),
        }[view]
        return list(
            self._rows(
                query + " LIMIT ? OFFSET ?", row_type, cancelled, (size + 1, offset)
            )
        )


class ArborProfileProvider:
    """Open a validated profile without creating one or changing the report."""

    def open(self, snapshot: ArborSnapshot, cancelled) -> ProfileResult:
        path = default_arbor_profile_path(snapshot.source_path)
        info = inspect_arbor_profile(
            path,
            source_path=snapshot.source_path,
            atlas=snapshot.atlas_identity,
            cancel_check=cancelled,
        )
        run = ArborRun(
            info["source"]["content_sha256"],
            snapshot.atlas_identity,
            info["method"],
            json.dumps(info["parameters"], sort_keys=True),
        )
        run.validate(snapshot, METHOD, json.dumps(PARAMETERS))
        return ProfileResult(snapshot, run, path, info["created_utc"])
