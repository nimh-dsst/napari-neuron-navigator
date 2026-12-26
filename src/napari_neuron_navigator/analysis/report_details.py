"""Columnar tables shared by the Region Report views and exporters."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from .region_profile import (
    RegionalProfileAtlas,
    RegionProfileMetadata,
    build_hierarchy_closure,
)
from .region_report import RegionReport


def stamp(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class ReportDetails:
    source: Path
    sidecar: Path
    stamps: tuple
    atlas: RegionalProfileAtlas
    somas: pa.Table
    soma_regions: pa.Table
    exclusions: tuple[int, ...]
    metadata: RegionProfileMetadata | None = None
    regions: pa.Table | None = None
    whole: pa.Table | None = None
    unavailable: str = ""

    def check_inputs(self):
        if (stamp(self.source), stamp(self.sidecar)) != self.stamps:
            raise ValueError("Report inputs changed. Refresh Report before continuing.")


def soma_membership(somas, atlas):
    """One anatomical tally independent of process exclusions and laterality."""
    direct = Counter(i for i in somas["region_id"].to_pylist() if i is not None)
    aggregate = Counter()
    for link in build_hierarchy_closure(atlas.structures).links:
        if link.direct_region_id in direct:
            aggregate[link.ancestor_region_id] += direct[link.direct_region_id]
    if 0 in direct:
        aggregate[0] = direct[0]
    rows = []
    for scope, counts in (("direct", direct), ("aggregate", aggregate)):
        for region_id, count in sorted(counts.items()):
            structure = atlas.structures.get(region_id, {})
            rows.append(
                {
                    "scope": scope,
                    "region_id": region_id,
                    "acronym": structure.get(
                        "acronym", "unmapped" if not region_id else ""
                    ),
                    "region_name": structure.get(
                        "name",
                        "Outside / unmapped"
                        if not region_id
                        else f"Region {region_id}",
                    ),
                    "soma_count": count,
                    "cohort_somas_percent": 100 * count / len(somas),
                }
            )
    return pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("scope", pa.string()),
                ("region_id", pa.int64()),
                ("acronym", pa.string()),
                ("region_name", pa.string()),
                ("soma_count", pa.int64()),
                ("cohort_somas_percent", pa.float64()),
            ]
        ),
    )


def projection_tables(con, report: RegionReport, somas: pa.Table):
    """All direct contributions before filtering form the stable denominators."""
    labels = pa.table(
        {
            "region_id": pa.array(
                [node.region_id for node in report.nodes if node.direct], pa.int32()
            ),
            "region_name": pa.array(
                [node.name for node in report.nodes if node.direct], pa.string()
            ),
            "acronym": pa.array(
                [node.acronym for node in report.nodes if node.direct], pa.string()
            ),
        }
    )
    con.register("_retained", labels)
    con.register("_somas", somas)
    side = "p.laterality" if report.split_laterality else "'combined'"
    try:
        con.execute("""
            CREATE TEMP TABLE _whole AS
            SELECT s.file_id, any_value(s.subject) AS subject, any_value(s.neuron_id) AS neuron_id, s.region_id AS soma_region_id,
                s.soma_status, s.soma_node_count,
                coalesce(sum(p.node_count),0)::BIGINT AS neurite_node_count,
                (s.soma_node_count + coalesce(sum(p.node_count),0))::BIGINT AS total_node_count,
                coalesce(sum(p.cable_length_um),0) AS cable_length_um,
                coalesce(sum(p.terminus_count),0)::BIGINT AS terminus_count,
                count(DISTINCT p.region_id) FILTER (WHERE p.region_id <> 0) AS mapped_region_count,
                coalesce(sum(p.cable_length_um) FILTER (WHERE p.region_id=0),0) AS unmapped_cable_um,
                coalesce(sum(p.cable_length_um) FILTER (WHERE r.region_id IS NOT NULL),0) AS retained_cable_um,
                100.0 * retained_cable_um / nullif(sum(p.cable_length_um),0) AS retained_cable_percent,
                CASE WHEN coalesce(sum(p.cable_length_um),0)=0 THEN 'No whole-neuron cable' END AS percent_unavailable
            FROM _somas s
            LEFT JOIN region_profile p ON s.file_id=p.file_id AND p.compartment='neurite'
                AND (p.node_count>0 OR p.cable_length_um>0)
            LEFT JOIN _retained r ON p.region_id=r.region_id
            GROUP BY s.file_id, s.region_id, s.soma_status, s.soma_node_count
        """)
        whole = con.sql("SELECT * FROM _whole ORDER BY file_id").to_arrow_table()
        regions = con.sql(f"""
            WITH totals AS (
                SELECT p.file_id, p.region_id, {side} AS laterality,
                    sum(p.cable_length_um) AS cable_length_um,
                    sum(p.node_count)::BIGINT AS node_count,
                    sum(p.terminus_count)::BIGINT AS terminus_count
                FROM region_profile p JOIN _retained USING (region_id)
                JOIN _whole USING (file_id)
                WHERE p.compartment='neurite' AND (p.node_count>0 OR p.cable_length_um>0)
                GROUP BY 1,2,3
            )
            SELECT t.file_id, w.subject, w.neuron_id, t.region_id, r.acronym, r.region_name,
                t.laterality, t.cable_length_um, t.node_count, t.terminus_count,
                w.cable_length_um AS whole_cable_length_um,
                w.neurite_node_count AS whole_neurite_node_count,
                w.terminus_count AS whole_terminus_count,
                100.0*t.cable_length_um/nullif(w.cable_length_um,0) AS cable_percent_of_neuron,
                100.0*t.terminus_count/nullif(w.terminus_count,0) AS termini_percent_of_neuron,
                w.percent_unavailable AS cable_percent_unavailable,
                CASE WHEN w.terminus_count=0 THEN 'No whole-neuron termini' END AS termini_percent_unavailable
            FROM totals t JOIN _whole w USING (file_id) JOIN _retained r USING (region_id)
            ORDER BY t.file_id,t.region_id,t.laterality
        """).to_arrow_table()
        return whole, regions
    finally:
        con.execute("DROP TABLE IF EXISTS _whole")
        con.unregister("_retained")
        con.unregister("_somas")


def build_report(
    connection,
    source,
    sidecar,
    atlas,
    file_ids,
    split,
    exclusions,
    cancelled=lambda: False,
):
    """Keep soma inspection usable independently of strict profile validation."""
    from dataclasses import replace

    from ..soma_summary import cohort_somas
    from .neuron_segments import check_cancel
    from .region_profile import RegionProfileValidationError, register_region_profile
    from .region_report import aggregate_region_report

    source, sidecar = Path(source), Path(sidecar)
    if any(value is None or not str(value).strip() for value in file_ids):
        raise ValueError("The report cohort contains an empty file_id.")
    cohort = tuple(sorted({str(value) for value in file_ids}))
    if not cohort:
        return RegionReport((), (), frozenset(), split)
    inputs = (stamp(source), stamp(sidecar))
    somas = cohort_somas(connection, source, cohort, atlas, cancelled)
    check_cancel(cancelled)
    details = ReportDetails(
        source,
        sidecar,
        inputs,
        atlas,
        somas,
        soma_membership(somas, atlas),
        tuple(exclusions),
    )
    try:
        if inputs[1] is None:
            raise RegionProfileValidationError(
                "No regional profile is available. Click Build Regional Profile first."
            )
        inspection = register_region_profile(
            connection, sidecar, source_path=source, atlas=atlas
        )
        check_cancel(cancelled)
        report = aggregate_region_report(
            connection,
            structures=atlas.structures,
            file_ids=cohort,
            split_laterality=split,
            excluded_region_ids=exclusions,
        )
        whole, regions = projection_tables(connection, report, somas)
        details = replace(
            details, metadata=inspection.metadata, whole=whole, regions=regions
        )
    except RegionProfileValidationError as exc:
        report = RegionReport(cohort, (), frozenset(), split)
        details = replace(details, unavailable=str(exc))
    details.check_inputs()
    return replace(report, details=details)
