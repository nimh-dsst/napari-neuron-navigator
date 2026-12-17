"""Measure fixed-scope queries and offline lineage using external source data.

Run with pixi run python scripts/benchmark_compound_query.py --source PATH
--output REPORT.json. This reads the source and installed atlas without changing
them. Annotation categories are synthetic benchmark inputs, not biological labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
from brainglobe_atlasapi import BrainGlobeAtlas

from napari_neuron_navigator.analysis.compound_query import (
    CompoundQueryRequest,
    MaskQueryInput,
    execute_compound_query,
)
from napari_neuron_navigator.analysis.mask_query import query_neurons_in_masks
from napari_neuron_navigator.db import NeuronDatabase
from napari_neuron_navigator.neuron_provenance import (
    atlas_description,
    digest,
    file_identity,
)
from napari_neuron_navigator.neuron_query import (
    MaskMembershipCondition,
    NeuronQuery,
    QueryCondition,
    QueryGroup,
    RegionNodeCondition,
)
from napari_neuron_navigator.set_lineage import build_set_lineage
from napari_neuron_navigator.set_lineage_html import render_set_lineage


def measured(function):
    process, stopped = psutil.Process(), Event()
    samples = [process.memory_info().rss]

    def sample():
        while not stopped.wait(0.02):
            samples.append(process.memory_info().rss)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    start = perf_counter()
    try:
        result = function()
        return result, {
            "seconds": perf_counter() - start,
            "peak_rss_mib": max([*samples, process.memory_info().rss]) / 2**20,
        }
    finally:
        stopped.set()
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atlas", default="allen_mouse_25um")
    args = parser.parse_args()
    atlas = BrainGlobeAtlas(args.atlas, check_latest=False)
    identity = file_identity(args.source)
    report = {
        "source": identity,
        "atlas": atlas_description(atlas),
        "memory": "20 ms process RSS samples; includes resident atlas and warmed caches",
        "queries": {},
        "lineage": {},
    }
    with NeuronDatabase(args.source) as database:
        catalog, report["catalog"] = measured(database.get_neuron_catalog)
        report["neurons"] = len(catalog)
        identifier = next(
            int(key)
            for key, region in atlas.structures.items()
            if region["acronym"] == "MOs"
        )
        regions = tuple(
            int(key)
            for key, region in atlas.structures.items()
            if identifier in region["structure_id_path"]
        )
        region = RegionNodeCondition(regions, (1,))
        volume = np.asarray(atlas.get_structure_mask("MOs"), dtype=bool)
        masks = {
            "MOs": MaskQueryInput(
                "MOs", "0", volume, volume.shape, tuple(map(float, atlas.resolution))
            )
        }
        mask = MaskMembershipCondition(("MOs",), ("0",), (1,), False)
        annotations = {
            str(fid): {"tags": ["benchmark"]} for fid in catalog.file_id[::7]
        }
        metadata = QueryCondition("tags", "all", ("benchmark",))
        queries = {
            "metadata": QueryGroup("all", (metadata,)),
            "region": QueryGroup("all", (region,)),
            "mask": QueryGroup("all", (mask,)),
            "mixed": QueryGroup("all", (region, QueryGroup("any", (mask, metadata)))),
            "repeated_region": QueryGroup("all", (region, region)),
        }
        results = {}
        for name, root in queries.items():
            print(f"Measuring {name}", flush=True)
            request = CompoundQueryRequest(NeuronQuery(root), identity["sha256"])
            result, measurements = measured(
                lambda request=request: execute_compound_query(
                    database,
                    request,
                    annotations=annotations,
                    masks=masks,
                    catalog=catalog,
                )
            )
            results[name] = result.file_ids
            report["queries"][name] = {
                **measurements,
                "members": len(result.file_ids),
                "membership_digest": digest(result.file_ids),
                "diagnostics": result.diagnostics,
            }
        baseline, timing = measured(
            lambda: database.get_neurons_by_region_id(list(regions), node_types=(1,))
        )
        assert tuple(sorted(map(str, baseline.file_id))) == results["region"]
        report["direct_region_baseline"] = timing
        baseline, timing = measured(
            lambda: query_neurons_in_masks(
                args.source,
                [volume],
                atlas_shape=volume.shape,
                resolution_um=atlas.resolution,
                node_types=(1,),
            )
        )
        assert tuple(sorted(map(str, baseline.file_id))) == results["mask"]
        report["direct_mask_baseline"] = timing
        assert results["mixed"] == tuple(
            sorted(
                set(results["region"])
                & (set(results["mask"]) | set(results["metadata"]))
            )
        )
        assert results["repeated_region"] == results["region"]
    for size in (100, 1000):
        project = {
            "sources": {
                "source": {"path": "external.parquet", "neuron_count": len(catalog)}
            },
            "operations": {},
            "saved_sets": {"sets": []},
        }
        for index in range(size):
            identity = str(index)
            parent = str((index - 1) // 5) if index else None
            recipe = {
                "operation_id": identity,
                "source_id": "source",
                "revision": identity,
            }
            item = {
                "name": f"Population {index}",
                "set_id": identity,
                "recipe": recipe,
                "query": NeuronQuery().to_state(),
                "members": ["a", "b"],
            }
            project["saved_sets"]["sets"].append(item)
            project["operations"][identity] = {
                "id": identity,
                "kind": "set.membership" if parent else "query.run",
                "source_id": "source",
                "status": "completed",
                "published_set": item,
                "parameters": {
                    "operation": "remove",
                    "parent": {"operation_id": parent},
                }
                if parent
                else {},
            }
        graph, build = measured(lambda project=project: build_set_lineage(project))
        html, render = measured(
            lambda graph=graph: render_set_lineage(graph, focus_id="set:0:0")
        )
        report["lineage"][size] = {
            "build": build,
            "render": render,
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "html_bytes": len(html.encode()),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
