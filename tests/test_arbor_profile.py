"""Full-source sidecar conservation, compatibility and publication safety."""

import json
from dataclasses import replace

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import pytest

from napari_neuron_navigator.analysis import arbor_profile as ap
from napari_neuron_navigator.analysis import region_profile as rp
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414


@pytest.fixture
def arbor_source(tmp_path):
    rows = []
    for file_id in ("a", "b", "tiny"):
        for node, parent, kind, x, y, region in [
            (80, -1, 1, 5, 6, 11),
            (7, 80, 0, 5, 5, 11),
            (900, 80, 2, 5, 7, 11),
            (31, 80, 0, 35, 6, 33),
            (2, 31, 3, 35, 7, 33),
            (101, 31, 2, 35, 5, 33),
            (22, 101, 0, 41, 5, 0),
        ]:
            if file_id == "tiny" and node not in (80, 7):
                continue
            rows.append(
                {
                    "file_id": file_id,
                    "neuron_id": "same",
                    "node_id": node,
                    "type": kind,
                    "parent_id": parent,
                    "x": float(x),
                    "y": float(y),
                    "z": 15.0,
                    "region_id": region,
                }
            )
    source = tmp_path / "source.parquet"
    pd.DataFrame(rows).sample(frac=1, random_state=5).to_parquet(source, index=False)
    return source


def test_profile_parity_and_exact_membership(arbor_source, profile_atlas):
    source = arbor_source
    dest = ap.default_arbor_profile_path(source)
    assert dest.name == "source.arbor_profile.parquet"
    rp.build_region_profile(source, profile_atlas)
    summary = ap.build_arbor_profile(source, profile_atlas, max_batch_neurons=1)
    assert summary["neurons"] == 3 and summary["unresolved"] == {"too_few_nodes": 1}
    with duckdb.connect() as con:
        assert (
            ap.register_arbor_profile(
                con, dest, source_path=source, atlas=profile_atlas
            )
            == summary
        )
        rp.register_region_profile(
            con,
            rp.default_region_profile_path(source),
            source_path=source,
            atlas=profile_atlas,
        )
        actual = con.execute("""
            SELECT file_id,region_id,laterality,compartment,sum(cable_length_um),
                   sum(node_count),sum(terminus_count) FROM arbor_profile
            GROUP BY ALL ORDER BY ALL""").fetchall()
        assert (
            actual
            == con.execute("SELECT * FROM region_profile ORDER BY ALL").fetchall()
        )
        assert {r[1] for r in actual} == {0, 11, 22, 33}
        for file_id in ("a", "b"):
            membership = con.execute(
                """
                SELECT unnest(node_ids), arbor_id, is_soma_arbor
                FROM arbor_profile WHERE file_id=? ORDER BY 1""",
                [file_id],
            ).fetchall()
            assert membership == [
                (2, 2, False),
                (7, 1, True),
                (22, 2, False),
                (31, 2, False),
                (80, 1, True),
                (101, 2, False),
                (900, 1, True),
            ]
            assert con.execute(
                """
                SELECT arbor_id, node_ids, cable_length_um FROM arbor_profile
                WHERE file_id=? AND region_id=22""",
                [file_id],
            ).fetchall() == [(2, [], pytest.approx(20))]
        assert con.execute("""
            SELECT distinct arbor_id, reason, detection_status FROM arbor_profile
            WHERE file_id='tiny'""").fetchall() == [
            (None, "too_few_nodes", "unresolved")
        ]
    first = pq.read_table(dest)
    ap.build_arbor_profile(source, profile_atlas)
    assert first.equals(pq.read_table(dest))


def test_preserve_old_on_cancel_and_failure(arbor_source, profile_atlas, monkeypatch):
    path = ap.default_arbor_profile_path(arbor_source)
    ap.build_arbor_profile(arbor_source, profile_atlas)
    saved = path.read_bytes()
    cancelled = []

    def on_progress(stage, i, n):
        if stage == "Detecting arbors":
            cancelled.append(True)

    with pytest.raises(rp.RegionProfileBuildCancelled):
        ap.build_arbor_profile(
            arbor_source,
            profile_atlas,
            cancel_check=lambda: bool(cancelled),
            progress_callback=on_progress,
        )
    assert path.read_bytes() == saved

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(rp, "_fsync_file", fail)
    with pytest.raises(OSError, match="disk full"):
        ap.build_arbor_profile(arbor_source, profile_atlas)
    assert path.read_bytes() == saved
    assert not list(path.parent.glob(".*.parquet.*"))


def test_relocation_stale_and_unsupported(arbor_source, profile_atlas, tmp_path):
    dest = ap.default_arbor_profile_path(arbor_source)
    summary = ap.build_arbor_profile(arbor_source, profile_atlas)
    moved = arbor_source.rename(tmp_path / "other.parquet")
    assert (
        ap.inspect_arbor_profile(dest, source_path=moved, atlas=profile_atlas)
        == summary
    )
    with pytest.raises(ValueError, match="atlas"):
        ap.inspect_arbor_profile(
            dest, source_path=moved, atlas=replace(profile_atlas, atlas_version="20")
        )
    old = pq.read_table(dest)
    for key in ["format_version", "parameters", "method"]:
        pq.write_table(
            old.replace_schema_metadata(
                {ap.METADATA_KEY: json.dumps({**summary, key: 99}).encode()}
            ),
            dest,
        )
        with pytest.raises(ValueError, match="Unsupported"):
            ap.inspect_arbor_profile(dest, source_path=moved, atlas=profile_atlas)
    ap.build_arbor_profile(moved, profile_atlas, output_path=dest)
    frame = pd.read_parquet(moved)
    frame["x"] += 1
    frame.to_parquet(moved, index=False)
    with pytest.raises(ValueError, match="source content"):
        ap.inspect_arbor_profile(dest, source_path=moved, atlas=profile_atlas)
    for protected in [moved, rp.default_region_profile_path(moved)]:
        with pytest.raises(ValueError, match="cannot replace"):
            ap.build_arbor_profile(moved, profile_atlas, output_path=protected)


def test_split_laterality_reconciles_outside_and_midline(arbor_source, profile_atlas):
    frame = pd.read_parquet(arbor_source)
    # Both cells include the same childless nodes and cross the midline.
    frame.loc[frame.node_id.isin([2, 31, 101, 22]), "z"] = 75.0
    frame.loc[frame.node_id == 900, "z"] = 60.0
    frame.to_parquet(arbor_source, index=False)
    ap.build_arbor_profile(arbor_source, profile_atlas)
    rp.build_region_profile(arbor_source, profile_atlas)
    with duckdb.connect() as con:
        ap.register_arbor_profile(
            con,
            ap.default_arbor_profile_path(arbor_source),
            source_path=arbor_source,
            atlas=profile_atlas,
        )
        rp.register_region_profile(
            con,
            rp.default_region_profile_path(arbor_source),
            source_path=arbor_source,
            atlas=profile_atlas,
        )
        assert con.execute("""
            SELECT DISTINCT laterality FROM arbor_profile ORDER BY laterality
        """).fetchall() == [("contralateral",), ("ipsilateral",), ("midline",)]
        assert not con.execute("""
            WITH a AS (SELECT file_id,region_id,laterality,compartment,
                    sum(node_count) n,sum(cable_length_um) c,sum(terminus_count) t
                FROM arbor_profile GROUP BY ALL)
            SELECT * FROM a FULL OUTER JOIN region_profile r
            USING(file_id,region_id,laterality,compartment)
            WHERE n IS DISTINCT FROM node_count OR t IS DISTINCT FROM terminus_count
               OR abs(c - cable_length_um)>1e-9
        """).fetchall()
