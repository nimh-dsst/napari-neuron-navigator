"""Exercise the actual #189 consumer example and the independent writer."""

import json
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from napari_neuron_navigator.analysis.arbor_report import ArborSnapshot

from napari_neuron_navigator.analysis import arbor_profile as ap
from napari_neuron_navigator.analysis.arbor_provider import ArborProfileProvider
from napari_neuron_navigator.analysis.region_profile import (
    AtlasIdentity,
    source_fingerprint,
)
from napari_neuron_navigator.analysis.region_report import RegionReportSelection
from tests.arbor_report_fixture import ExampleArbors
from tests.test_arbor_profile import arbor_source as arbor_source  # noqa: PLC0414
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414


def active():
    return False


@pytest.fixture
def snapshot(arbor_source, profile_atlas):
    ap.build_arbor_profile(arbor_source, profile_atlas)
    return ArborSnapshot(
        arbor_source,
        source_fingerprint(arbor_source),
        AtlasIdentity.from_profile_atlas(profile_atlas),
        profile_atlas,
        1,
        ("a", "b", "tiny"),
        frozenset({11, 22, 33, 0}),
        False,
    )


def test_real_sidecar_views(snapshot):
    provider = ArborProfileProvider()
    result = provider.open(snapshot, active)
    assert [r.status for r in result.coverage(active)] == [
        "resolved",
        "resolved",
        "unresolved",
    ]
    assert [
        (a.file_id, a.arbor_id, a.contains_soma) for a in result.arbors(active)
    ] == [("a", "1", True), ("a", "2", False), ("b", "1", True), ("b", "2", False)]
    assert list(result.node_ids("a", "1", active)) == [7, 80, 900]
    assert list(result.node_ids("a", "2", active)) == [2, 22, 31, 101]
    assert not list(result.arbors(lambda: True))
    assert [a.node_count for a in result.arbors(active)] == [2, 4, 2, 4]
    assert result.page("Arbors", 1, 2, active) == list(result.arbors(active))[1:4]
    assert result.page("Coverage", 0, 1, active) == list(result.coverage(active))[:2]
    crossing = provider.open(
        replace(
            snapshot, cohort_file_ids=("a",), selections=(RegionReportSelection(22),)
        ),
        active,
    )
    assert list(crossing.arbors(active)) == [list(result.arbors(active))[1]]
    (region,) = crossing.arbor_regions(active)
    assert region.cable_length_um == pytest.approx(20) and region.node_count == 0
    assert not list(crossing.node_ids("a", "1", active))
    assert not list(crossing.node_ids("b", "2", active))
    assert list(crossing.node_ids("a", "2", active)) == [2, 22, 31, 101]
    assert not list(
        provider.open(
            replace(snapshot, retained_region_ids=frozenset()), active
        ).arbors(active)
    )
    missing = provider.open(replace(snapshot, cohort_file_ids=("unknown",)), active)
    assert next(missing.coverage(active)).status == "unavailable"


def test_reference_fixture(snapshot):
    # Encode the example's scalar measurements as sidecar rows. No dependency
    # on the solver producing a particular numbering for these artificial IDs.
    snapshot = replace(
        snapshot,
        cohort_file_ids=("a", "b", "c", "d"),
        retained_region_ids=frozenset({11, 22}),
    )
    example = ExampleArbors(snapshot)
    path = ap.default_arbor_profile_path(snapshot.source_path)
    metadata = ap.inspect_arbor_profile(
        path, source_path=snapshot.source_path, atlas=snapshot.atlas
    )
    rows = []
    for row in example.arbor_regions(active):
        rows.append(
            {
                "file_id": row.file_id,
                "arbor_id": 1,
                "is_soma_arbor": row.file_id == "a",
                "region_id": row.region_id,
                "laterality": "ipsilateral",
                "compartment": "neurite",
                "node_ids": [7] if row.node_count else [],
                "node_count": row.node_count,
                "terminus_count": row.terminus_count,
                "cable_length_um": row.cable_length_um,
                "selected_k": 2,
                "partition_score": 0.1,
                "detection_status": "resolved",
            }
        )
    rows.append(
        {
            **rows[0],
            "file_id": "c",
            "arbor_id": None,
            "is_soma_arbor": None,
            "detection_status": "unresolved",
            "reason": "Unassigned nodes",
        }
    )
    rows.append(
        {
            **rows[0],
            "file_id": "d",
            "compartment": "soma",
            "cable_length_um": 0,
            "terminus_count": 0,
        }
    )
    metadata["rows"] = len(rows)
    pq.write_table(
        pa.Table.from_pylist(rows, schema=ap.SCHEMA).replace_schema_metadata(
            {ap.METADATA_KEY: json.dumps(metadata).encode()}
        ),
        path,
    )
    changed = replace(
        snapshot,
        generation=2,
        cohort_file_ids=("a",),
        selections=(RegionReportSelection(1), RegionReportSelection(11)),
    )
    for current in (
        snapshot,
        changed,
        replace(snapshot, split_laterality=True),
        replace(changed, cohort_file_ids=()),
    ):
        expected = ExampleArbors(current)
        actual = ArborProfileProvider().open(current, active)
        assert list(actual.arbors(active)) == list(expected.arbors(active))
        assert list(actual.arbor_regions(active)) == list(
            expected.arbor_regions(active)
        )
        assert list(actual.coverage(active)) == list(expected.coverage(active))
        for a in actual.arbors(active):
            assert list(actual.node_ids(a.file_id, a.arbor_id, active)) == [7]


def test_reject_changed_snapshot_or_replaced_sidecar(snapshot):
    provider = ArborProfileProvider()
    result = provider.open(snapshot, active)
    with pytest.raises(ValueError):
        provider.open(
            replace(
                snapshot, source=replace(snapshot.source, content_sha256="different")
            ),
            active,
        )
    ap.build_arbor_profile(snapshot.source_path, snapshot.atlas)
    with pytest.raises(ValueError, match="changed"):
        list(result.arbors(active))
