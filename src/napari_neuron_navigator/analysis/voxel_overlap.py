"""Atlas-grid overlap of the node-count vectors used by CCF correlation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .correlation import (
    _cleanup_region_nodes_view,
    _prepare_pearson_count_tables,
    _prepare_region_nodes_view,
)
from .pearson_policy import ccf_pearson_policy_metadata

if TYPE_CHECKING:
    import duckdb
    from brainglobe_atlasapi import BrainGlobeAtlas

    from .region_filter import PreparedClusterRegionFilter
    from .voxel_filter import PreparedVoxelNodeFilter, VoxelNodeFilter


@dataclass(frozen=True)
class VoxelOverlapResult:
    """Two unsmoothed volumes with identical shared-voxel support."""

    node_counts: np.ndarray
    neuron_counts: np.ndarray
    metadata: dict[str, object]


def overlap_filters_from_correlation_run(metadata: dict) -> dict:
    """Restore the anatomical, node and Pearson policies recorded by a run."""
    from .clustering import (
        ClusterExclusionRule,
        ClusterRegionFilter,
        ClusterRegionRule,
        ClusterRegionSelection,
    )
    from .voxel_filter import VoxelNodeFilter

    if metadata.get("analysis_method") != "voxel_correlation":
        raise ValueError("Select a CCFv3 voxel-correlation assignment.")
    payload = metadata.get("region_filter")
    region_filter = None
    selection = None
    if payload is not None:
        rule_keys = (
            "region_id",
            "acronym",
            "represented_region_ids",
            "represented_region_acronyms",
            "dilation_fraction",
        )
        region_filter = ClusterRegionFilter(
            include_rules=tuple(
                ClusterRegionRule(
                    **{key: rule[key] for key in rule_keys if key in rule}
                )
                for rule in payload["include_rules"]
            ),
            exclude_rules=tuple(
                ClusterExclusionRule(
                    **{
                        key: rule[key]
                        for key in (*rule_keys, "node_types", "minimum_node_count")
                        if key in rule
                    }
                )
                for rule in payload["exclude_rules"]
            ),
        )
    elif metadata.get("selected_region_ids"):
        selection = ClusterRegionSelection(
            **{
                key: list(metadata.get(key) or [])
                for key in (
                    "selected_region_ids",
                    "selected_region_acronyms",
                    "represented_region_ids",
                    "represented_region_acronyms",
                )
            }
        )
    extra = metadata.get("extra_metadata") or {}
    node_payload = extra.get("voxel_node_filter")
    node_filter = (
        None
        if node_payload is None
        else VoxelNodeFilter(
            **{
                key: node_payload[key]
                for key in (
                    "node_type_mode",
                    "node_types",
                    "require_dendrite_labels",
                    "exclude_within_soma_um",
                    "dendrite_node_types",
                )
                if key in node_payload
            }
        )
    )
    policy = extra.get("correlation") or {}
    corrected = policy.get("use_corrected_pearson")
    if not isinstance(corrected, bool):
        implementation = policy.get("implementation")
        if implementation not in {
            "ccf_pearson_complete_pairs_v2",
            "ccf_pearson_legacy_v1",
        }:
            raise ValueError(
                "The active run has no recorded CCF Pearson policy. Rerun voxel correlation or use current settings."
            )
        corrected = implementation == "ccf_pearson_complete_pairs_v2"
    return {
        "region_filter": region_filter,
        "region_selection": selection,
        "dilation_fraction": float(metadata.get("dilation_fraction") or 0.0),
        "voxel_node_filter": node_filter,
        "use_corrected_pearson": corrected,
    }


def build_voxel_overlap_volumes(
    conn: duckdb.DuckDBPyConnection,
    parquet_path: str,
    atlas: BrainGlobeAtlas,
    *,
    file_ids: list[str] | tuple[str, ...] | None = None,
    minimum_neurons: int = 2,
    voxel_id_map: np.ndarray | None = None,
    prepared_region_filter: PreparedClusterRegionFilter | None = None,
    voxel_node_filter: VoxelNodeFilter | None = None,
    prepared_voxel_filter: PreparedVoxelNodeFilter | None = None,
    use_corrected_pearson: bool = True,
    correlation_eligible_file_ids: tuple[str, ...] | None = None,
) -> VoxelOverlapResult:
    """Sum nodes and count distinct files in voxels shared by enough neurons.

    Reuse correlation's source view so scope, region rules, soma-distance and
    node-type restrictions, coordinate order, and floor binning agree. Count
    every retained node once; a neuron contributes only once to coverage,
    however many nodes it has in that voxel. Values outside the native atlas
    grid are excluded from display. No depth merging or smoothing is applied.
    Corrected Pearson's zero-variance neurons contribute neither nodes nor
    coverage. When replaying a completed run, its recorded eligible file IDs
    preserve that decision even for a smaller displayed cohort. This shows
    shared support, not the full occupied-union Pearson domain.
    """
    if int(minimum_neurons) != minimum_neurons or minimum_neurons < 2:
        raise ValueError("Minimum neurons must be an integer of at least 2.")
    shape = tuple(atlas.annotation.shape)
    if voxel_id_map is not None and voxel_id_map.shape != shape:
        raise ValueError("Voxel ID map must match the native atlas shape.")
    source = str(parquet_path).replace("\\", "/").replace("'", "''")
    input_ids = (
        list(dict.fromkeys(map(str, file_ids)))
        if file_ids is not None
        else [
            str(row[0])
            for row in conn.execute(
                f"SELECT DISTINCT file_id FROM read_parquet('{source}') ORDER BY file_id"
            ).fetchall()
        ]
    )
    node_counts = np.zeros(shape, dtype=np.float32)
    neuron_counts = np.zeros(shape, dtype=np.float32)
    registration = _prepare_region_nodes_view(
        conn,
        parquet_path,
        voxel_id_map,
        float(atlas.resolution[0]),
        input_ids,
        prepared_region_filter,
        voxel_node_filter,
        prepared_voxel_filter,
    )
    eligible_registered = False
    try:
        voxel_count = None
        zero_variance_ids = None
        if correlation_eligible_file_ids is None:
            voxel_count, zero_variance_ids = _prepare_pearson_count_tables(conn)
            eligibility = (
                "SELECT swc_id FROM per_neuron WHERE variance_term > 0"
                if use_corrected_pearson
                else "SELECT swc_id FROM per_neuron"
            )
        else:
            import pyarrow as pa

            conn.register(
                "overlap_eligible_ids",
                pa.table(
                    {
                        "swc_id": pa.array(
                            list(dict.fromkeys(correlation_eligible_file_ids)),
                            type=pa.string(),
                        ),
                    }
                ),
            )
            eligible_registered = True
            eligibility = "SELECT swc_id FROM overlap_eligible_ids"
        conn.execute(f"""
            CREATE OR REPLACE TEMP VIEW overlap_nodes AS
            SELECT n.* FROM region_nodes n
            SEMI JOIN ({eligibility}) eligible USING (swc_id)
        """)
        bounds = (
            f"zi >= 0 AND zi < {shape[0]} AND "
            f"yi >= 0 AND yi < {shape[1]} AND "
            f"xi >= 0 AND xi < {shape[2]}"
        )
        represented_ids = [
            str(row[0])
            for row in conn.execute(
                f"SELECT DISTINCT swc_id FROM overlap_nodes WHERE {bounds} ORDER BY swc_id"
            ).fetchall()
        ]
        sparse = conn.execute(
            f"""
            SELECT zi, yi, xi, COUNT(*) AS node_count,
                   COUNT(DISTINCT swc_id) AS neuron_count
            FROM overlap_nodes
            WHERE {bounds}
            GROUP BY zi, yi, xi
            HAVING COUNT(DISTINCT swc_id) >= ?
        """,
            [int(minimum_neurons)],
        ).fetchnumpy()
        indices = tuple(sparse[axis].astype(np.intp) for axis in ("zi", "yi", "xi"))
        node_counts[indices] = sparse["node_count"].astype(np.float32)
        neuron_counts[indices] = sparse["neuron_count"].astype(np.float32)
    finally:
        conn.execute("DROP VIEW IF EXISTS overlap_nodes")
        if eligible_registered:
            conn.unregister("overlap_eligible_ids")
        for table in ("per_neuron", "voxel_universe", "counts_by_voxel"):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        _cleanup_region_nodes_view(
            conn,
            lut_registered=registration[0],
            scope_registered=registration[1],
            filter_view_name=registration[2],
            filter_relations=registration[3],
            voxel_filter_view_name=registration[4],
            voxel_filter_relations=registration[5],
        )
    represented = set(represented_ids)
    return VoxelOverlapResult(
        node_counts,
        neuron_counts,
        {
            **ccf_pearson_policy_metadata(use_corrected_pearson),
            "eligibility_source": (
                "active_voxel_correlation_run"
                if correlation_eligible_file_ids is not None
                else "current_clustering_settings"
            ),
            "input_voxel_count": voxel_count,
            "zero_variance_file_ids": zero_variance_ids,
            "minimum_neurons": int(minimum_neurons),
            "input_neuron_count": len(input_ids),
            "represented_neuron_count": len(represented_ids),
            "represented_file_ids": represented_ids,
            "excluded_neuron_count": len(set(input_ids) - represented),
            "excluded_file_ids": [
                value for value in input_ids if value not in represented
            ],
            "source_file_ids": input_ids,
            "file_ids": input_ids,
            "overlap_voxel_count": len(sparse["node_count"]),
            "overlap_definition": "at_least_minimum_distinct_file_ids",
            "correlation_voxel_universe": "occupied_union_after_filtering",
            "voxel_node_filter": (
                prepared_voxel_filter.metadata()
                if prepared_voxel_filter is not None
                else voxel_node_filter.to_dict()
                if voxel_node_filter is not None
                else None
            ),
        },
    )
