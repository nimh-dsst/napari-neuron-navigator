"""Export a single report snapshot, including streamed connected segments."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import asdict, astuple, fields
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import xlsxwriter

from .. import __version__
from .arbor_report import Arbor, ArborRegion, Coverage
from .neuron_segments import NeuronSegment, check_cancel, stream_segments
from .region_profile import AtlasIdentity, _streaming_sha256
from .region_report import RegionReportMeasurements

EXCEL_ROWS = 1_048_576


def _metadata(report, scope, arbors, cancelled):
    details = report.details
    profile = details.metadata
    result = {
        "schema_version": 1,
        "plugin_version": __version__,
        "exported_utc": datetime.now(UTC).isoformat(),
        "source_sha256": profile.source.content_sha256
        if profile
        else _streaming_sha256(details.source, cancel_check=cancelled),
        "atlas": asdict(
            profile.atlas
            if profile
            else AtlasIdentity.from_profile_atlas(details.atlas)
        ),
        "profile_format_version": profile.profile_format_version if profile else None,
        "builder": profile.builder_algorithm_version if profile else None,
        "regional_unavailable": details.unavailable or None,
        "length_method": profile.length_method if profile else None,
        "cohort_scope": scope,
        "cohort_count": report.cohort_count,
        "cohort_membership": "Somas.file_id",
        "excluded_region_ids": list(details.exclusions),
        "split_laterality": report.split_laterality,
        "soma_status_counts": dict(Counter(details.somas["soma_status"].to_pylist())),
        "mapping_status_counts": dict(
            Counter(details.somas["mapping_status"].to_pylist())
        ),
        "soma": "Coordinate lookup in atlas micrometres. Source region retained separately. Radius and diameter use raw SWC units.",
        "soma_regions": "Direct and subtree soma membership across all sides, independent of process exclusions.",
        "lateralities": "Soma-relative process side. Soma hemisphere is physical.",
        "neurites": "All non-soma types including 0. Stored node labels and atlas-traversed cable. Region 0 is outside or unmapped.",
        "termini": "Childless non-soma nodes on the complete file_id tree before cuts or exclusions.",
        "summary": "Aggregate includes retained descendants and self. Sum only direct rows. Cohort percentages use all cohort files. Contributor mean uses files with nodes or cable.",
        "segments": "Connected portions within file, direct region and side. Segment IDs are local. Node-only includes unmatched stored labels. Never add segments to regional totals.",
        "whole": "Whole neurons include excluded regions and region 0. Percentage denominators use whole cable or termini, blank if zero.",
        "missing": "Blank measurements are unavailable. See status and reason columns. Empty regional tables with a regional_unavailable message indicate a missing or incompatible profile.",
    }
    if arbors is not None:
        snapshot = arbors.snapshot
        if (
            profile is None
            or snapshot.source.content_sha256 != profile.source.content_sha256
            or snapshot.atlas_identity != profile.atlas
            or snapshot.cohort_file_ids != report.cohort_file_ids
            or snapshot.retained_region_ids
            != frozenset(node.region_id for node in report.nodes if node.direct)
            or snapshot.split_laterality != report.split_laterality
        ):
            raise ValueError("Arbor measurements do not match this report snapshot.")
        arbors.run.validate(
            snapshot, arbors.run.method_version, arbors.run.parameters_json
        )
        result.update(
            arbor_run=asdict(arbors.run),
            arbor_generation=snapshot.generation,
            arbor_selections=[asdict(s) for s in snapshot.selections],
            arbor_metrics="Neurite-only, whole per (file_id, arbor_id) and direct per selected bucket. See Coverage.",
        )
    return result


def _summary_rows(report):
    for node in report.nodes:
        for scope in ("direct", "aggregate"):
            for row in getattr(node, scope):
                yield (
                    node.region_id,
                    node.parent_id,
                    node.name,
                    node.acronym,
                    scope,
                    *astuple(row),
                )


def _arrow_rows(table):
    for batch in table.to_batches(max_chunksize=2048):
        yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)


def _fields(record):
    return tuple(f.name for f in fields(record))


def _tables(con, report, arbors, cancelled):
    details = report.details
    yield "Somas", details.somas.column_names, _arrow_rows(details.somas)
    yield (
        "SomaRegions",
        details.soma_regions.column_names,
        _arrow_rows(details.soma_regions),
    )
    if details.metadata is None:
        return
    yield (
        "RegionSummary",
        (
            "region_id",
            "parent_id",
            "region_name",
            "acronym",
            "scope",
            *_fields(RegionReportMeasurements),
        ),
        _summary_rows(report),
    )
    yield "WholeNeurons", details.whole.column_names, _arrow_rows(details.whole)
    yield "NeuronRegions", details.regions.column_names, _arrow_rows(details.regions)
    segments = stream_segments(
        con,
        details.source,
        details.atlas,
        report.split_laterality,
        details.regions,
        cancelled,
    )
    with closing(segments):
        yield "NeuronSegments", _fields(NeuronSegment), map(astuple, segments)
    if arbors is not None:
        yield "Arbors", _fields(Arbor), map(astuple, arbors.arbors(cancelled))
        yield (
            "ArborRegions",
            _fields(ArborRegion),
            map(astuple, arbors.arbor_regions(cancelled)),
        )
        yield "Coverage", _fields(Coverage), map(astuple, arbors.coverage(cancelled))


def _write_zip(path, metadata, tables, cancelled):
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "Metadata.json", json.dumps(metadata, indent=2, allow_nan=False)
        )
        for name, columns, rows in tables:
            with (
                archive.open(name + ".csv", "w", force_zip64=True) as binary,
                io.TextIOWrapper(binary, encoding="utf-8", newline="") as stream,
            ):
                writer = csv.writer(stream)
                writer.writerow(columns)
                for row in rows:
                    check_cancel(cancelled)
                    writer.writerow(row)


def _write_excel(path, metadata, tables, cancelled):
    from itertools import chain

    options = {
        "constant_memory": True,
        "strings_to_formulas": False,
        "strings_to_urls": False,
        "use_zip64": True,
    }
    with xlsxwriter.Workbook(str(path), options) as workbook:
        header = workbook.add_format(
            {"bold": True, "font_color": "white", "bg_color": "#245069"}
        )
        meta_rows = (
            (key, json.dumps(value) if not isinstance(value, str) else value)
            for key, value in metadata.items()
        )
        for name, columns, rows in chain(
            [("Metadata", ("field", "value"), meta_rows)], tables
        ):

            def sheet(number, name=name, columns=columns):
                tab = workbook.add_worksheet(
                    name if number == 1 else f"{name}_{number}"
                )
                tab.freeze_panes(1, 1)
                tab.set_column(0, len(columns) - 1, 25)
                if name == "Metadata":
                    tab.set_column(1, 1, 90)
                tab.write_row(0, 0, columns, header)
                return tab

            page = 1
            tab = sheet(page)
            row_index = 1
            for row in rows:
                check_cancel(cancelled)
                if row_index == EXCEL_ROWS:
                    tab.autofilter(0, 0, row_index - 1, len(columns) - 1)
                    page += 1
                    tab = sheet(page)
                    row_index = 1
                if tab.write_row(row_index, 0, row) != 0:
                    raise ValueError("Excel cell limit exceeded. Use the ZIP export.")
                row_index += 1
            if row_index > 1:
                tab.autofilter(0, 0, row_index - 1, len(columns) - 1)


def stage_export(
    connection, report, destination, scope, arbors=None, cancelled=lambda: False
):
    """Return a private sibling file. The GUI checks freshness before publication."""
    details = report.details
    details.check_inputs()
    check_cancel(cancelled)
    destination = Path(destination)
    if destination.resolve() in (details.source.resolve(), details.sidecar.resolve()):
        raise ValueError(
            "Choose an output separate from the source and regional profile."
        )
    writer = {".xlsx": _write_excel, ".zip": _write_zip}.get(destination.suffix.lower())
    if writer is None:
        raise ValueError("Choose an .xlsx or .zip destination.")
    metadata = _metadata(report, scope, arbors, cancelled)
    descriptor, temp = tempfile.mkstemp(
        dir=destination.parent, prefix=".region-report-", suffix=".tmp"
    )
    os.close(descriptor)
    staged = Path(temp)
    try:
        with closing(_tables(connection, report, arbors, cancelled)) as tables:
            writer(staged, metadata, tables, cancelled)
        check_cancel(cancelled)
        details.check_inputs()
        return staged
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def publish_export(staged, destination, report, current):
    """Called synchronously on the UI thread so invalidation cannot race the rename."""
    try:
        if not current:
            return False
        report.details.check_inputs()
        os.replace(staged, destination)
        return True
    finally:
        staged.unlink(missing_ok=True)
