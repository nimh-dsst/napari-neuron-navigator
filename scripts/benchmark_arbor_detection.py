"""Small reproducible detector benchmark. No source data or sidecars required."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from time import perf_counter

import numpy as np

from napari_neuron_navigator.analysis.arbor_detection import (
    METHOD,
    PARAMETERS,
    detect_arbors,
)
from napari_neuron_navigator.analysis.region_profile import _NeuronData


def example(name, coordinates, parents):
    n = len(parents)
    return _NeuronData(
        name,
        np.arange(n),
        np.r_[1, np.zeros(n - 1, dtype=int)],
        np.array(coordinates, dtype=float),
        np.array(parents),
        np.zeros(n, dtype=int),
    )


def examples():
    for gap in (5, 1000, 80):
        yield example(
            f"bridge-{gap}",
            [
                [0, 0, 0],
                [0, -1, 0],
                [0, 1, 0],
                [gap, 0, 0],
                [gap, 1, 0],
                [gap, -1, 0],
            ],
            [-1, 0, 0, 0, 3, 3],
        )
    # Two almost identical competing cuts.
    x = np.cumsum([0, 1, 1, 5, 1, 1, 5 + 1e-8, 1, 1])
    yield example("near-tie", [(v, 0, 0) for v in x], np.arange(-1, len(x) - 1))
    # Same branched cable with every interval subdivided fourfold.
    for density in (1, 4):
        coords = [(0, 0, 0)]
        parents = [-1]
        for arm in range(3):
            parent = 0
            for j in range(1, 16 * density + 1):
                distance = (
                    j + min(density, max(0, j - 6 * density)) * (arm + 1)
                ) / density
                coords.append(np.eye(3)[arm] * distance)
                parents.append(parent)
                parent = len(coords) - 1
        yield example(f"sampling-{density}", coords, parents)
    yield from branches((127, 1023, 4095))


def branches(sizes):
    rng = np.random.default_rng(190)
    for n in sizes:
        coords = np.zeros((n, 3))
        parents = [-1]
        for i in range(1, n):
            p = i - 1 if rng.random() < 0.97 else int(rng.integers(i))
            parents.append(p)
            coords[i] = coords[p] + rng.normal(size=3) * 2
        yield example(f"branch-{n}", coords, parents)


def run(*, representative=False):
    print(json.dumps({"method": METHOD, **PARAMETERS}))
    reference = {}
    for reuse in (False, True):
        counts, reasons = Counter(), Counter()
        disconnected = 0
        start = perf_counter()
        for tree in branches((39000,)) if representative else examples():
            lengths = np.linalg.norm(
                tree.coordinates[1:] - tree.coordinates[tree.parent_ids[1:]], axis=1
            )
            t = perf_counter()
            detection = detect_arbors(tree, reuse_embedding=reuse)
            winner = detection.winner
            if not reuse:
                reference[tree.file_id] = detection
            excluded = (
                sorted(
                    set(range(2, min(9, len(tree.node_ids))))
                    - {c.k for c in detection.candidates}
                )
                if winner
                else []
            )
            print(
                json.dumps(
                    {
                        "excluded_zero_internal": excluded,
                        "same_partition": reference[tree.file_id].arbor_ids
                        == detection.arbor_ids,
                        "same_candidates": reference[tree.file_id].candidates
                        == detection.candidates,
                        "file": tree.file_id,
                        "nodes": len(tree.node_ids),
                        "reuse": reuse,
                        "time_s": round(perf_counter() - t, 5),
                        "um": [lengths.min(), lengths.max()],
                        "weights": [math.exp(-lengths.max()), math.exp(-lengths.min())],
                        "scores": {c.k: c.score for c in detection.candidates},
                        "disconnected_k": [
                            c.k for c in detection.candidates if c.disconnected
                        ],
                        "winner": winner.k if winner else None,
                        "reason": detection.reason,
                        "cut_children": [
                            i
                            for i, p in enumerate(tree.parent_ids)
                            if p >= 0
                            and detection.arbor_ids[i] != detection.arbor_ids[p]
                        ][:20]
                        if winner
                        else [],
                    }
                )
            )
            if winner:
                counts[winner.k] += 1
                disconnected += winner.disconnected
            else:
                reasons[detection.reason] += 1
        print(
            json.dumps(
                {
                    "reuse": reuse,
                    "selected": counts,
                    "unresolved": reasons,
                    "disconnected": disconnected,
                    "seconds": perf_counter() - start,
                }
            )
        )
    if sys.platform != "win32":
        import resource

        scale = 1 if sys.platform == "darwin" else 1024
        print(
            "process peak bytes",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--representative",
        action="store_true",
        help="Time a single synthetic tree of 39,000 nodes instead of the small fixtures.",
    )
    run(**vars(parser.parse_args()))
