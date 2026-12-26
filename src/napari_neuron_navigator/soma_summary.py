"""Summarize hemisphere locations for soma nodes stored in Parquet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb

DEFAULT_COORD_AXIS = 2
DEFAULT_MIDLINE = 5695.0
DEFAULT_TOLERANCE = 1.0

_COORD_COLUMNS = {
    0: "x",
    1: "y",
    2: "z",
}


@dataclass(frozen=True)
class SomaHemisphereSummary:
    """Node-level hemisphere summary for soma rows in a Parquet file."""

    parquet_path: Path
    coord_axis: int
    coord_column: str
    midline: float
    tolerance: float
    total_soma_nodes: int
    neurons_with_soma: int
    left_count: int
    midline_count: int
    right_count: int
    coord_min: float | None
    coord_mean: float | None
    coord_max: float | None


def _coord_column(coord_axis: int) -> str:
    """Return the parquet column name for the selected coordinate axis."""
    try:
        return _COORD_COLUMNS[coord_axis]
    except KeyError as exc:
        raise ValueError("coord_axis must be one of 0, 1, or 2") from exc


def summarize_soma_hemispheres(
    parquet_path: Path | str,
    *,
    coord_axis: int = DEFAULT_COORD_AXIS,
    midline: float = DEFAULT_MIDLINE,
    tolerance: float = DEFAULT_TOLERANCE,
) -> SomaHemisphereSummary:
    """Summarize hemisphere counts for all soma rows in a Parquet file."""
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")

    coord_column = _coord_column(coord_axis)
    parquet_sql_path = str(path.resolve()).replace("\\", "/").replace("'", "''")

    query = f"""
        SELECT
            COUNT(*) AS total_soma_nodes,
            COUNT(DISTINCT file_id) AS neurons_with_soma,
            COALESCE(SUM(CASE WHEN hemisphere = 'left' THEN 1 ELSE 0 END), 0) AS left_count,
            COALESCE(SUM(CASE WHEN hemisphere = 'midline' THEN 1 ELSE 0 END), 0) AS midline_count,
            COALESCE(SUM(CASE WHEN hemisphere = 'right' THEN 1 ELSE 0 END), 0) AS right_count,
            MIN(coord) AS coord_min,
            AVG(coord) AS coord_mean,
            MAX(coord) AS coord_max
        FROM (
            SELECT
                file_id,
                {coord_column} AS coord,
                CASE
                    WHEN ABS({coord_column} - ?) < ? THEN 'midline'
                    WHEN {coord_column} < ? THEN 'left'
                    ELSE 'right'
                END AS hemisphere
            FROM read_parquet('{parquet_sql_path}')
            WHERE type = 1
        )
    """

    with duckdb.connect() as conn:
        row = conn.execute(query, [midline, tolerance, midline]).fetchone()

    return SomaHemisphereSummary(
        parquet_path=path.resolve(),
        coord_axis=coord_axis,
        coord_column=coord_column,
        midline=midline,
        tolerance=tolerance,
        total_soma_nodes=int(row[0]),
        neurons_with_soma=int(row[1]),
        left_count=int(row[2]),
        midline_count=int(row[3]),
        right_count=int(row[4]),
        coord_min=row[5],
        coord_mean=row[6],
        coord_max=row[7],
    )


def format_soma_hemisphere_summary(summary: SomaHemisphereSummary) -> str:
    """Render a compact human-readable summary."""

    def _line(label: str, count: int) -> str:
        total = summary.total_soma_nodes
        pct = 0.0 if total == 0 else (100.0 * count / total)
        return f"  {label}: {count} ({pct:.2f}%)"

    lines = [
        f"Parquet: {summary.parquet_path}",
        f"Soma node rows: {summary.total_soma_nodes}",
        f"Neurons with soma: {summary.neurons_with_soma}",
        f"Axis: {summary.coord_column} ({summary.coord_axis})",
        f"Midline: {summary.midline:.2f} um",
        f"Tolerance: {summary.tolerance:.2f} um",
        "",
        "Hemisphere summary:",
        _line("left", summary.left_count),
        _line("midline", summary.midline_count),
        _line("right", summary.right_count),
    ]

    if summary.coord_min is not None:
        lines.extend(
            [
                "",
                f"{summary.coord_column.upper()} coordinate summary:",
                f"  min: {summary.coord_min:.2f} um",
                f"  mean: {summary.coord_mean:.2f} um",
                f"  max: {summary.coord_max:.2f} um",
            ]
        )

    return "\n".join(lines)


def cohort_somas(connection, source_path, file_ids, atlas, cancelled=lambda: False):
    """Report anatomical soma lookup separately from the stored node assignment.

    Count attachments against every child in the file. Multiple soma records
    have no unique position, size or number of primary neurites.
    """
    import math

    import pyarrow as pa
    import pyarrow.parquet as pq

    from .analysis.neuron_segments import check_cancel

    columns = pq.read_schema(source_path).names
    display = ", ".join(
        f"min(cast({name} as varchar)) as {name}"
        if name in columns
        else f"NULL::VARCHAR AS {name}"
        for name in ("subject", "neuron_id")
    )
    radius = "try_cast(radius AS DOUBLE)" if "radius" in columns else "NULL::DOUBLE"
    region = "region_id" if "region_id" in columns else "NULL::INTEGER"
    # A soma-only input can lack parent references. Keep its position
    # available, and leave attachment counts undefined in that case.
    node = "node_id" if "node_id" in columns else "NULL::BIGINT"
    parent_column = "parent_id" if "parent_id" in columns else "NULL::BIGINT"
    child_parent = "p.parent_id" if "parent_id" in columns else "NULL::BIGINT"
    connection.register(
        "_soma_ids", pa.table({"file_id": pa.array(file_ids, pa.string())})
    )
    try:
        data = (
            connection.sql(
                f"""
            WITH summary AS (
                SELECT file_id, {display}, count(*) AS source_rows,
                    count(*) FILTER (WHERE type=1) AS soma_node_count,
                    min({node}) FILTER (WHERE type=1) AS soma_node_id,
                    min({parent_column}) FILTER (WHERE type=1) AS soma_parent,
                    min({region}) FILTER (WHERE type=1) AS source_region_id,
                    min(x) FILTER (WHERE type=1) AS x_um,
                    min(y) FILTER (WHERE type=1) AS y_um,
                    min(z) FILTER (WHERE type=1) AS z_um,
                    min({radius}) FILTER (WHERE type=1) AS radius_raw
                FROM read_parquet(?) JOIN _soma_ids USING (file_id)
                GROUP BY file_id
            ), attachments AS (
                SELECT p.file_id, count(*) AS primary_neurite_count
                FROM read_parquet(?) p JOIN summary s
                    ON s.file_id=p.file_id AND s.soma_node_id={child_parent}
                WHERE s.soma_node_count=1 AND p.type<>1
                GROUP BY p.file_id
            )
            SELECT * FROM _soma_ids LEFT JOIN summary USING (file_id)
                LEFT JOIN attachments USING (file_id) ORDER BY file_id
        """,
                params=[str(source_path), str(source_path)],
            )
            .to_arrow_table()
            .to_pylist()
        )
    finally:
        connection.unregister("_soma_ids")

    for row in data:
        check_cancel(cancelled)
        count = row["soma_node_count"] or 0
        row["soma_node_count"] = count
        exists = row.pop("source_rows")
        parent = row.pop("soma_parent")
        row.update(
            region_id=None,
            acronym=None,
            region_name=None,
            hemisphere="unknown",
            mapping_status="unavailable",
            diameter_raw=None,
            radius_reason=None,
            topology_reason=None,
        )
        if count != 1:
            row["soma_status"] = (
                ("multiple" if count else "missing") if exists else "file missing"
            )
            for key in (
                "soma_node_id",
                "source_region_id",
                "radius_raw",
                "primary_neurite_count",
                "x_um",
                "y_um",
                "z_um",
            ):
                row[key] = None
            row["radius_reason"] = row["topology_reason"] = "No unique soma"
            continue
        if row["soma_node_id"] is None or parent is None:
            row["topology_reason"] = "Missing node or parent ID"
            row["primary_neurite_count"] = None
        else:
            row["primary_neurite_count"] = row["primary_neurite_count"] or 0
        radius_value = row["radius_raw"]
        if radius_value is None or not math.isfinite(radius_value) or radius_value < 0:
            row["radius_reason"] = "Missing or invalid source radius"
            row["radius_raw"] = None
        else:
            row["diameter_raw"] = 2 * radius_value
        coords = tuple(row[key] for key in ("x_um", "y_um", "z_um"))
        if any(v is None or not math.isfinite(v) for v in coords):
            row["soma_status"] = "invalid coordinates"
            for key in ("x_um", "y_um", "z_um"):
                row[key] = None
            continue
        voxel = tuple(
            math.floor(v / spacing)
            for v, spacing in zip(coords, atlas.resolution_um, strict=True)
        )
        inside = all(0 <= i < n for i, n in zip(voxel, atlas.shape, strict=True))
        label = int(atlas.annotation[voxel]) if inside else 0
        row["region_id"] = label
        entry = atlas.structures.get(label)
        if label and entry is not None:
            row["acronym"] = entry.get("acronym", "")
            row["region_name"] = entry.get("name", f"Region {label}")
            row["soma_status"] = "mapped"
        else:
            row["soma_status"] = "unmapped"
            row["region_name"] = (
                "Outside / unmapped" if not label else "Unknown atlas ID"
            )
        if parent is not None and parent != -1:
            row["soma_status"] = "invalid soma root"
        if row["source_region_id"] is not None:
            row["mapping_status"] = (
                "agrees" if label == row["source_region_id"] else "discrepancy"
            )
        if inside:
            lr = coords[atlas.left_right_axis]
            code = (
                atlas.lower_hemisphere_code
                if lr < atlas.midline_um
                else atlas.upper_hemisphere_code
            )
            row["hemisphere"] = (
                "midline"
                if lr == atlas.midline_um
                else {1: "left", 2: "right"}.get(code, "unknown")
            )
    table = pa.Table.from_pylist(data)
    first = [
        "file_id",
        "soma_status",
        "region_id",
        "acronym",
        "region_name",
        "source_region_id",
        "mapping_status",
        "hemisphere",
    ]
    return table.select(first + [key for key in table.column_names if key not in first])
