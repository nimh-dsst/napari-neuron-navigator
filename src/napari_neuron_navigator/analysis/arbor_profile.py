"""Versioned whole-source arbor sidecar. Independent of Qt and the report host."""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from . import region_profile as rp
from .arbor_detection import METHOD, PARAMETERS, detect_arbors
from .region_profile_traversal import AtlasVoxelTraverser

FORMAT_VERSION = 1
METADATA_KEY = b"napari_neuron_navigator.arbor_profile_json"
SCHEMA = pa.schema(
    [
        pa.field("file_id", pa.string(), False),
        pa.field("arbor_id", pa.int32()),
        pa.field("is_soma_arbor", pa.bool_()),
        pa.field("region_id", pa.int32(), False),
        pa.field("laterality", pa.string(), False),
        pa.field("compartment", pa.string(), False),
        pa.field("node_ids", pa.list_(pa.int64()), False),
        pa.field("node_count", pa.int64(), False),
        pa.field("terminus_count", pa.int64(), False),
        pa.field("cable_length_um", pa.float64(), False),
        pa.field("selected_k", pa.int32()),
        pa.field("partition_score", pa.float64()),
        pa.field("detection_status", pa.string(), False),
        pa.field("reason", pa.string()),
    ]
)


def default_arbor_profile_path(source_path: str | Path) -> Path:
    return Path(source_path).with_suffix(".arbor_profile.parquet")


@dataclass
class _Bucket:
    ids: list[int] = field(default_factory=list)
    lengths: list[float] = field(default_factory=list)
    termini: int = 0


def _allocate(neuron, atlas, traverser, cancel_check):
    """Use the regional v1 allocation path and additionally group by arbor."""
    result = detect_arbors(neuron, cancel_check=cancel_check)
    winner = result.winner
    membership = dict(zip(result.node_ids, result.arbor_ids)) if winner else {}
    buckets = defaultdict(_Bucket)

    def record(index, key, length, terminal):
        node = int(neuron.node_ids[index])
        bucket = buckets[(membership.get(node), *key)]
        if length is None:
            bucket.ids.append(node)
            bucket.termini += terminal
        else:
            bucket.lengths.append(length)

    profile = rp._process_neuron(
        neuron,
        atlas,
        traverser,
        absolute_tolerance_um=rp.DEFAULT_LENGTH_ABSOLUTE_TOLERANCE_UM,
        relative_tolerance=rp.DEFAULT_LENGTH_RELATIVE_TOLERANCE,
        on_allocation=record,
    )
    reason = result.reason
    if winner and winner.disconnected:
        reason = "noncontiguous_labels"
    rows = []
    for (arbor, region, side, compartment), bucket in sorted(buckets.items()):
        rows.append(
            {
                "file_id": neuron.file_id,
                "arbor_id": arbor,
                "is_soma_arbor": (arbor == 1) if winner else None,
                "region_id": region,
                "laterality": side,
                "compartment": compartment,
                "node_ids": sorted(bucket.ids),
                "node_count": len(bucket.ids),
                "terminus_count": bucket.termini,
                "cable_length_um": math.fsum(bucket.lengths),
                "selected_k": winner.k if winner else None,
                "partition_score": winner.score if winner else None,
                "detection_status": "resolved" if winner else "unresolved",
                "reason": reason,
            }
        )
    if (
        sorted(i for row in rows for i in row["node_ids"]) != list(result.node_ids)
        or sum(row["terminus_count"] for row in rows) != profile.terminus_count
        or not math.isclose(
            math.fsum(row["cable_length_um"] for row in rows),
            profile.cable_length_um,
            rel_tol=1e-12,
            abs_tol=1e-9,
        )
    ):
        raise ValueError(f"Arbor allocation failed conservation for {neuron.file_id}")
    return rows


def _json_form(value):
    return json.loads(json.dumps(value))


def _profile_atlas(atlas):
    if isinstance(atlas, rp.RegionalProfileAtlas):
        return atlas
    return rp.RegionalProfileAtlas.from_atlas(atlas)


def inspect_arbor_profile(path, *, source_path, atlas, cancel_check=None) -> dict:
    """Validate a sidecar footer. Unchanged source files require no node scan."""
    with pq.ParquetFile(path) as parquet:
        if not parquet.schema_arrow.equals(SCHEMA, check_metadata=False):
            raise ValueError("Invalid arbor profile schema")
        try:
            info = json.loads(parquet.metadata.metadata[METADATA_KEY])
            if (
                info["format_version"] != FORMAT_VERSION
                or info["method"] != METHOD
                or info["parameters"] != PARAMETERS
                or info["length_method"] != rp.LENGTH_METHOD
            ):
                raise ValueError(
                    "Unsupported arbor profile version or method parameters"
                )
            if info["rows"] != parquet.metadata.num_rows or info["rows"] < 1:
                raise ValueError("Invalid arbor profile row count")
            identity = (
                atlas
                if isinstance(atlas, rp.AtlasIdentity)
                else rp.AtlasIdentity.from_profile_atlas(_profile_atlas(atlas))
            )
            if info["atlas"] != _json_form(asdict(identity)):
                raise ValueError("Arbor profile atlas mismatch")
            token, required = rp.source_fast_token(source_path)
            if info["source"]["required_columns"] != _json_form(required):
                raise ValueError("Arbor profile source schema mismatch")
            if info["source"]["fast_token"] != asdict(token):
                actual = rp.source_fingerprint(source_path, cancel_check=cancel_check)
                if actual.content_sha256 != info["source"]["content_sha256"]:
                    raise ValueError("Arbor profile source content mismatch")
            return info
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid arbor profile metadata") from exc


def register_arbor_profile(connection, path, *, source_path, atlas, cancel_check=None):
    """Register a lazy connection-local view. Scalar queries skip node lists."""
    info = inspect_arbor_profile(
        path, source_path=source_path, atlas=atlas, cancel_check=cancel_check
    )
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW arbor_profile AS "
        f"SELECT * FROM read_parquet('{rp._escape_path(path)}')"
    )
    return info


def build_arbor_profile(
    source_path,
    atlas,
    *,
    output_path=None,
    max_batch_neurons=rp.DEFAULT_MAX_BATCH_NEURONS,
    max_batch_rows=rp.DEFAULT_MAX_BATCH_ROWS,
    cancel_check=None,
    progress_callback=None,
) -> dict:
    """Build all file_ids once, validating before replacing any previous result."""
    source = Path(source_path)
    path = (
        Path(output_path)
        if output_path is not None
        else default_arbor_profile_path(source)
    )
    if path.resolve() in {
        source.resolve(),
        rp.default_region_profile_path(source).resolve(),
    }:
        raise ValueError("Arbor output cannot replace source or regional profile")
    path.parent.mkdir(parents=True, exist_ok=True)
    atlas = _profile_atlas(atlas)
    rp._check_cancelled(cancel_check)
    rp._emit_progress(progress_callback, "Fingerprinting arbor inputs", 0, 1)
    fingerprint = rp.source_fingerprint(source, cancel_check=cancel_check)
    identity = rp.AtlasIdentity.from_profile_atlas(atlas)
    traverser = AtlasVoxelTraverser(
        atlas.annotation, atlas.resolution_um, atlas.left_right_axis, atlas.midline_um
    )
    source_info = asdict(fingerprint)
    source_info.pop("resolved_path")
    info = {
        "format_version": FORMAT_VERSION,
        "method": METHOD,
        "parameters": PARAMETERS,
        "source": source_info,
        "atlas": asdict(identity),
        "length_method": rp.LENGTH_METHOD,
        "created_utc": datetime.now(UTC).isoformat(),
        "rows": 0,
        "neurons": 0,
        "nodes": 0,
        "selected_k": Counter(),
        "unresolved": Counter(),
        "disconnected": 0,
    }
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as tmp:
        pending = Path(tmp) / "pending.parquet"
        with duckdb.connect() as connection:
            counts = rp._neuron_row_counts(connection, source)
            expected = dict(counts)
            batches = rp._complete_neuron_batches(
                counts, max_neurons=max_batch_neurons, max_rows=max_batch_rows
            )
            stage = Path(tmp) / "partitions"
            if len(batches) > 1:
                rp._stage_complete_batches(
                    source,
                    stage,
                    batches,
                    row_group_size=rp.DEFAULT_ROW_GROUP_SIZE,
                    max_batch_rows=max_batch_rows,
                    cancel_check=cancel_check,
                    progress_callback=lambda i, n: rp._emit_progress(
                        progress_callback, "Staging source rows", i, n
                    ),
                )
            with pq.ParquetWriter(
                pending,
                SCHEMA,
                compression="zstd",
                use_dictionary=[
                    "file_id",
                    "laterality",
                    "compartment",
                    "detection_status",
                ],
            ) as writer:
                for index, ids in enumerate(batches):
                    rp._check_cancelled(cancel_check)
                    frame = (
                        rp._read_complete_batch(connection, source, ids)
                        if len(batches) == 1
                        else rp._read_staged_batch(connection, stage, index, ids)
                    )
                    rows = []
                    for neuron in sorted(
                        rp._frame_neurons(frame), key=lambda n: n.file_id
                    ):
                        if len(neuron.node_ids) != expected[neuron.file_id]:
                            raise ValueError("Incomplete arbor input tree")
                        allocated = _allocate(neuron, atlas, traverser, cancel_check)
                        first = allocated[0]
                        if first["arbor_id"] is None:
                            info["unresolved"][first["reason"]] += 1
                        else:
                            info["selected_k"][first["selected_k"]] += 1
                            info["disconnected"] += int(
                                first["reason"] == "noncontiguous_labels"
                            )
                        rows.extend(allocated)
                        info["neurons"] += 1
                        info["nodes"] += len(neuron.node_ids)
                        rp._emit_progress(
                            progress_callback,
                            "Detecting arbors",
                            info["neurons"],
                            len(counts),
                        )
                    writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                    info["rows"] += len(rows)
                if info["nodes"] != fingerprint.fast_token.parquet_row_count or info[
                    "neurons"
                ] != len(counts):
                    raise ValueError("Arbor profile source coverage mismatch")
                writer.add_key_value_metadata(
                    {METADATA_KEY: json.dumps(info, sort_keys=True)}
                )
        rp._check_cancelled(cancel_check)
        rp._fsync_file(pending)
        checked = inspect_arbor_profile(
            pending, source_path=source, atlas=atlas, cancel_check=cancel_check
        )
        rp._check_cancelled(cancel_check)
        os.replace(pending, path)
        rp._fsync_directory(path.parent)
        return checked
