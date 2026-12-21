"""Cross-check profile totals, connected pieces and both actual export formats."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import replace
from zipfile import ZipFile

import duckdb
import openpyxl
import pandas as pd
import pytest

from napari_neuron_navigator.analysis import region_report_export as exporter
from napari_neuron_navigator.analysis.arbor_report import ArborSnapshot
from napari_neuron_navigator.analysis.neuron_segments import (
    ReportCancelled,
    connected_segments,
    stream_segments,
)
from napari_neuron_navigator.analysis.region_profile import (
    build_region_profile,
    default_region_profile_path,
)
from napari_neuron_navigator.analysis.region_report import aggregate_region_report
from napari_neuron_navigator.analysis.report_details import build_report
from tests.arbor_report_fixture import ExampleArbors
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414
from tests.test_region_report import report_context as report_context  # noqa: PLC0414


def _reentry(profile_atlas):
    annotation = profile_atlas.annotation.copy()
    annotation[3, :, :] = 11
    return replace(profile_atlas, annotation=annotation)


def _cohort(tmp_path, atlas):
    # A crosses 11 -> 22 -> 11. Its terminal's stored label deliberately
    # differs from the annotation. B starts outside. C has just a soma.
    frame = pd.DataFrame(
        [
            ("a", 2, 90, 0, 33, 35),
            ("b", 2, 90, 2, 11, 35),
            ("a", 90, -1, 1, 22, 5),
            ("c", 90, -1, 1, 22, 15),
            ("b", 90, -1, 1, 0, 45),
        ],
        columns=["file_id", "node_id", "parent_id", "type", "region_id", "x"],
    ).assign(y=10.0, z=15.0, neuron_id="same", radius=1.5)
    source = tmp_path / "cohort.parquet"
    frame.to_parquet(source, index=False)
    build_region_profile(source, atlas)
    return source


def _report(connection, source, atlas, split=False, excluded=()):
    return build_report(
        connection,
        source,
        default_region_profile_path(source),
        atlas,
        ("b", "a", "c"),
        split,
        excluded,
    )


def test_cable_only_must_be_classified_after_union(report_context):
    con, structures, ids = report_context
    report = aggregate_region_report(con, structures=structures, file_ids=ids)
    parent = next(n for n in report.nodes if n.region_id == 10)
    direct = next(n for n in report.nodes if n.region_id == 11).direct[0]
    assert parent.aggregate[0].cable_only_neurons == 0
    assert direct.cable_only_neurons == 1
    assert direct.node_count == 4
    assert direct.neurons_with_termini == 1
    assert direct.mean_cable_per_contributing_neuron_mm == pytest.approx(3.5 / 2)
    assert direct.mean_cable_per_cohort_neuron_mm == pytest.approx(3.5 / 3)


def test_true_branch_connectivity_and_coincident_unconnected_arcs(profile_atlas):
    # Two separate descendants overlap perfectly in 22. Their shared
    # branch point is in 11. A zero-length attachment cannot erase it.
    rows = [
        (10, -1, 1, 11, 3, 10, 15),
        (7, 10, 2, 11, 5, 10, 15),
        (6, 7, 0, 11, 5, 10, 15),
        (4, 6, 2, 22, 15, 10, 15),
        (9, 7, 0, 22, 15, 10, 15),
    ]
    parts = list(connected_segments("a", rows, profile_atlas, False))
    assert parts == list(connected_segments("a", reversed(rows), profile_atlas, False))
    assert [p.region_id for p in parts] == [11, 22, 22]
    assert [p.segment_id for p in parts] == [1, 1, 2]
    assert [p.node_count for p in parts] == [2, 1, 1]
    assert [p.terminus_count for p in parts] == [0, 1, 1]
    assert [p.cable_length_um for p in parts] == pytest.approx([12, 5, 5])
    with pytest.raises(ReportCancelled):
        list(connected_segments("a", rows, profile_atlas, False, lambda: True))
    with pytest.raises(ValueError, match="disconnected"):
        list(
            connected_segments(
                "a", rows + [(5, 999, 0, 22, 5, 10, 15)], profile_atlas, False
            )
        )


def test_split_midline_does_not_create_termini(profile_atlas):
    rows = [(11, -1, 1, 11, 5, 10, 45), (31, 11, 0, 11, 5, 10, 75)]
    combined = list(connected_segments("a", rows, profile_atlas, False))
    assert len(combined) == 1 and combined[0].cable_length_um == pytest.approx(30.0)
    split = {
        s.laterality: s for s in connected_segments("a", rows, profile_atlas, True)
    }
    assert split["ipsilateral"].allocation == "cable_only"
    assert split["ipsilateral"].terminus_count == 0
    assert split["contralateral"].terminus_count == 1
    assert split["ipsilateral"].cable_length_um == pytest.approx(15.0)


@pytest.mark.parametrize("excluded", [(), (22,), (1, 0)])
def test_anchors_reentry_unmapped_and_whole_denominators(
    tmp_path, profile_atlas, excluded
):
    atlas = _reentry(profile_atlas)
    source = _cohort(tmp_path, atlas)
    with duckdb.connect() as con:
        report = _report(con, source, atlas, True, excluded)
        details = report.details
        parts = list(
            stream_segments(con, source, atlas, True, details.regions, lambda: False)
        )
    whole = details.whole.to_pylist()
    assert [r["cable_length_um"] for r in whole] == pytest.approx([30, 10, 0])
    assert whole[2]["retained_cable_percent"] is None
    assert whole[1]["unmapped_cable_um"] == pytest.approx(5)
    a, b, c = details.somas.to_pylist()
    assert a["mapping_status"] == "discrepancy" and a["region_id"] == 11
    assert a["source_region_id"] == 22 and a["diameter_raw"] == 3
    assert a["primary_neurite_count"] == 1 and c["primary_neurite_count"] == 0
    assert a["hemisphere"] == "right"
    assert b["soma_status"] == "unmapped" and b["region_id"] == 0
    assert (
        sum(
            r["soma_count"]
            for r in details.soma_regions.to_pylist()
            if r["scope"] == "direct"
        )
        == 3
    )
    if 1 in excluded:
        assert not report.nodes and not parts and whole[0]["retained_cable_um"] == 0
        return
    visits = [r for r in parts if r.file_id == "a" and r.region_id == 11]
    assert [r.segment_id for r in visits] == [1, 2]
    assert [r.cable_length_um for r in visits] == pytest.approx([5, 5])
    assert all(r.allocation == "cable_only" and not r.terminus_count for r in visits)
    node = next(r for r in parts if r.region_id == 33)
    assert (
        node.allocation == "node_only"
        and node.mismatched_node_count == node.terminus_count == 1
    )
    assert any(r.region_id == 0 for r in parts)
    assert whole[0]["retained_cable_um"] == pytest.approx(10 if excluded else 30)
    row = details.regions.to_pylist()[0]
    assert row["region_id"] == 11 and row["cable_percent_of_neuron"] == pytest.approx(
        100 / 3
    )
    assert sum(r.cable_length_um for r in parts) == pytest.approx(
        sum(r["retained_cable_um"] for r in whole)
    )


def test_export_roundtrip_and_sheet_limits(tmp_path, profile_atlas, monkeypatch):
    atlas = _reentry(profile_atlas)
    source = _cohort(tmp_path, atlas)
    paths = [tmp_path / "data.xlsx", tmp_path / "data.zip"]
    monkeypatch.setattr(exporter, "EXCEL_ROWS", 4)
    with duckdb.connect() as con:
        report = _report(con, source, atlas)
        meta = report.details.metadata
        snapshot = ArborSnapshot(
            source,
            meta.source,
            meta.atlas,
            atlas,
            5,
            report.cohort_file_ids,
            frozenset({0, 11, 22, 33}),
            False,
        )
        for path in paths:
            staged = exporter.stage_export(
                con, report, path, "Selected rows", ExampleArbors(snapshot)
            )
            assert exporter.publish_export(staged, path, report, True)
    book = openpyxl.load_workbook(paths[0], read_only=True)
    try:
        assert "NeuronSegments_2" in book.sheetnames
        with ZipFile(paths[1]) as archive:
            metadata = json.loads(archive.read("Metadata.json"))
            assert metadata["arbor_run"]["method_version"] == "fixture-v1"
            assert metadata["cohort_scope"] == "Selected rows"
            assert metadata["source_sha256"] == meta.source.content_sha256
            assert str(tmp_path) not in str(metadata)
            for name in (
                "Somas",
                "SomaRegions",
                "RegionSummary",
                "NeuronRegions",
                "WholeNeurons",
                "NeuronSegments",
                "Arbors",
                "ArborRegions",
                "Coverage",
            ):
                csv_rows = list(
                    csv.reader(io.StringIO(archive.read(name + ".csv").decode()))
                )
                excel_rows = []
                for sheet in book:
                    if sheet.title.split("_")[0] == name:
                        header, *rows = list(sheet.values)
                        assert list(header) == csv_rows[0]
                        excel_rows.extend(rows)
                assert len(excel_rows) == len(csv_rows) - 1
                for expected, actual in zip(csv_rows[1:], excel_rows, strict=True):
                    for a, b in zip(expected, actual, strict=True):
                        if type(b) in (float, int):
                            assert float(a) == pytest.approx(b)
                        else:
                            assert a == ("" if b is None else str(b))
            segments = list(
                csv.DictReader(io.StringIO(archive.read("NeuronSegments.csv").decode()))
            )
            assert sum(float(r["cable_length_um"]) for r in segments) == pytest.approx(
                40.0
            )
    finally:
        book.close()


def test_cancelled_stale_and_changed_inputs_preserve_destination(
    tmp_path, profile_atlas
):
    source = _cohort(tmp_path, profile_atlas)
    destination = tmp_path / "report.zip"
    destination.write_bytes(b"previous")
    with duckdb.connect() as con:
        report = _report(con, source, profile_atlas)
        count = 0

        def stop():
            nonlocal count
            count += 1
            return count > 5

        with pytest.raises(ReportCancelled):
            exporter.stage_export(con, report, destination, "table", cancelled=stop)
        assert not list(tmp_path.glob(".region-report-*"))
        staged = exporter.stage_export(con, report, destination, "table")
        assert not exporter.publish_export(staged, destination, report, False)
        staged = exporter.stage_export(con, report, destination, "table")
        source.write_bytes(b"changed")
        with pytest.raises(ValueError, match="inputs changed"):
            exporter.publish_export(staged, destination, report, True)
    assert not staged.exists() and destination.read_bytes() == b"previous"


def test_soma_only_source_without_topology_or_radius(tmp_path, profile_atlas):
    source = tmp_path / "somas.parquet"
    pd.DataFrame(
        [{"file_id": "a", "type": 1, "x": 5.0, "y": 10.0, "z": 60.0}]
    ).to_parquet(source)
    with duckdb.connect() as con:
        report = build_report(
            con,
            source,
            default_region_profile_path(source),
            profile_atlas,
            ("a",),
            True,
            (),
        )
        assert report.details.unavailable
        soma = report.details.somas.to_pylist()[0]
        assert soma["region_id"] == 11 and soma["hemisphere"] == "midline"
        assert soma["radius_raw"] is None and soma["radius_reason"]
        assert soma["primary_neurite_count"] is None and soma["topology_reason"]
        assert not build_report(
            con,
            source,
            default_region_profile_path(source),
            profile_atlas,
            (),
            True,
            (),
        ).nodes


def test_fail_closed_on_segment_disagreement(tmp_path, profile_atlas):
    source = _cohort(tmp_path, profile_atlas)
    with duckdb.connect() as con:
        report = _report(con, source, profile_atlas)
        data = report.details.regions
        import pyarrow as pa

        modified = data.set_column(
            data.column_names.index("node_count"),
            "node_count",
            pa.array([99] * len(data)),
        )
        destination = tmp_path / "wrong.xlsx"
        destination.write_bytes(b"previous")
        broken = replace(report, details=replace(report.details, regions=modified))
        with pytest.raises(ValueError, match="Unallocated"):
            exporter.stage_export(con, broken, destination, "Selected rows")
        assert destination.read_bytes() == b"previous" and not list(
            tmp_path.glob(".region-report-*")
        )
        with pytest.raises(ValueError, match="Unallocated"):
            list(
                stream_segments(
                    con, source, profile_atlas, False, modified, lambda: False
                )
            )
