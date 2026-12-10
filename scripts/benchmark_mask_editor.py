"""Measure synthetic mask operations, including cooperative cancellation.

Run through pixi; no atlas download or scientific dataset is required.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
from threading import Event, Timer
from time import perf_counter

import numpy as np

from napari_neuron_navigator.analysis.mask_operations import (
    MaskOperationCancelled,
    detect_objects,
    morphology,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, default=(132, 80, 114))
    parser.add_argument(
        "--operation",
        choices=("objects", "dilate", "physical-erode"),
        default="objects",
    )
    parser.add_argument("--cancel-after-ms", type=float)
    args = parser.parse_args()
    data = np.zeros(args.shape, dtype=np.uint8)
    data[tuple(slice(size // 4, 3 * size // 4) for size in args.shape)] = 1
    cancel = Event()
    requested = []

    def request_cancel():
        requested.append(perf_counter())
        cancel.set()

    timer = (
        Timer(args.cancel_after_ms / 1000, request_cancel)
        if args.cancel_after_ms is not None
        else None
    )
    started = perf_counter()
    if timer:
        timer.start()
    try:
        if args.operation == "objects":
            _components, objects = detect_objects(data, cancel=cancel.is_set)
            result = {"objects": len(objects)}
        else:
            result_data = morphology(
                data,
                "erode" if args.operation == "physical-erode" else "dilate",
                radius_um=25 if args.operation == "physical-erode" else None,
                spacing=(25, 25, 25),
                cancel=cancel.is_set,
            )
            result = {"foreground_voxels": int(result_data.sum())}
    except MaskOperationCancelled:
        result = {
            "cancelled": True,
            "cancel_delay_seconds": perf_counter() - requested[0]
            if requested
            else None,
        }
    finally:
        if timer:
            timer.cancel()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "shape": args.shape,
                "operation": args.operation,
                "elapsed_seconds": perf_counter() - started,
                "peak_process_mib": peak
                / (1024**2 if sys.platform == "darwin" else 1024),
                **result,
            }
        )
    )


if __name__ == "__main__":
    main()
