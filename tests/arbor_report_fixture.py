"""Small reference consumer input for #189 and #190. Arbor IDs are local."""

from dataclasses import dataclass

from napari_neuron_navigator.analysis.arbor_report import (
    Arbor,
    ArborRegion,
    ArborRun,
    ArborSnapshot,
    Coverage,
)


@dataclass(frozen=True)
class ExampleArbors:
    snapshot: ArborSnapshot

    @property
    def run(self):
        return ArborRun(
            self.snapshot.source.content_sha256,
            self.snapshot.atlas_identity,
            "fixture-v1",
            '{"threshold": 1}',
        )

    def arbor_regions(self, cancelled):
        keys = self.snapshot.selected_buckets()
        for file_id, region_id, cable, nodes in (
            ("a", 11, 5.0, 1),
            ("a", 22, 20.0, 0),
            ("b", 11, 7.0, 1),
        ):
            side = "ipsilateral" if self.snapshot.split_laterality else "combined"
            if (
                not cancelled()
                and file_id in self.snapshot.cohort_file_ids
                and (region_id, side) in keys
            ):
                yield ArborRegion(file_id, "1", region_id, side, cable, nodes, nodes)

    def arbors(self, cancelled):
        for file_id in sorted({row.file_id for row in self.arbor_regions(cancelled)}):
            yield Arbor(
                file_id, "1", 25.0 if file_id == "a" else 7.0, 1, 1, file_id == "a"
            )

    def coverage(self, cancelled):
        for file_id in self.snapshot.cohort_file_ids:
            if cancelled():
                return
            if file_id == "c":
                yield Coverage(file_id, "unresolved", "Unassigned nodes")
            elif file_id in {"a", "b"}:
                yield Coverage(file_id, "resolved")
            else:
                yield Coverage(file_id, "zero")

    def node_ids(self, file_id, arbor_id, cancelled):
        if (
            not cancelled()
            and file_id in self.snapshot.cohort_file_ids
            and arbor_id == "1"
        ):
            yield 7
