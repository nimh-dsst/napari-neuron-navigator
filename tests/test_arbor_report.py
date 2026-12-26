from dataclasses import replace

import pytest

from napari_neuron_navigator.analysis.arbor_report import ArborSnapshot
from napari_neuron_navigator.analysis.region_profile import (
    AtlasIdentity,
    source_fingerprint,
)
from napari_neuron_navigator.analysis.region_report import RegionReportSelection
from tests.arbor_report_fixture import ExampleArbors
from tests.test_region_profile_stage1 import _write_source
from tests.test_region_profile_stage1 import profile_atlas as profile_atlas  # noqa: PLC0414


@pytest.fixture
def arbor_snapshot(tmp_path, profile_atlas):
    path = tmp_path / "nodes.parquet"
    _write_source(path)
    return ArborSnapshot(
        path,
        source_fingerprint(path),
        AtlasIdentity.from_profile_atlas(profile_atlas),
        profile_atlas,
        1,
        ("a", "b", "c", "d"),
        frozenset({11, 22}),
        False,
    )


def test_arbor_contract(arbor_snapshot):
    def active():
        return False

    result = ExampleArbors(arbor_snapshot)
    assert [(r.file_id, r.arbor_id) for r in result.arbors(active)] == [
        ("a", "1"),
        ("b", "1"),
    ]
    assert [r.status for r in result.coverage(active)] == [
        "resolved",
        "resolved",
        "unresolved",
        "zero",
    ]
    assert list(result.arbor_regions(active))[1].node_count == 0
    assert list(result.arbor_regions(active))[1].cable_length_um == 20
    changed = replace(
        arbor_snapshot,
        generation=2,
        cohort_file_ids=("a",),
        selections=(RegionReportSelection(1), RegionReportSelection(11)),
    )
    assert len(list(ExampleArbors(changed).arbors(active))) == 1
    assert len(list(ExampleArbors(changed).arbor_regions(active))) == 2
    assert not list(ExampleArbors(replace(changed, cohort_file_ids=())).arbors(active))
    assert not list(result.arbors(lambda: True))
    result.run.validate(changed, "fixture-v1", '{"threshold":1}')
    for run in (
        replace(result.run, source_sha256="bad"),
        replace(result.run, method_version="bad"),
        replace(result.run, parameters_json="{}"),
        replace(result.run, interface_version=2),
    ):
        with pytest.raises(ValueError):
            run.validate(changed, "fixture-v1", '{"threshold":1}')


def test_read_only_atlas_and_split_selection(arbor_snapshot):
    selected = replace(
        arbor_snapshot,
        split_laterality=True,
        selections=(
            RegionReportSelection(1, "ipsilateral"),
            RegionReportSelection(11, "ipsilateral"),
            RegionReportSelection(22, "contralateral"),
        ),
    )
    assert selected.selected_buckets() == {
        (11, "ipsilateral"),
        (22, "ipsilateral"),
        (22, "contralateral"),
    }
    with pytest.raises(TypeError):
        selected.atlas.structures[11]["name"] = "mutated"
    with pytest.raises(ValueError):
        selected.atlas.annotation[0, 0, 0] = 0
