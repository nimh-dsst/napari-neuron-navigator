"""Sparse whole-tree partitioning following Peng et al. (2021), Methods.

Use registered coordinates in micrometres. No resampling, compartment selection,
spatial neighbours or post-hoc splitting of disconnected labels. See
docs/arbor_detection.md for the scientific assumptions and benchmark.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import ArpackError
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.manifold import spectral_embedding

from .region_profile import _check_cancelled, _NeuronData, _validate_neuron

METHOD = "peng_2021_normalized_cut_v1"
MIN_K, MAX_K = 2, 8
SEED, N_INIT = 0, 10
PARAMETERS = {
    "distance_unit": "um",
    "distance_scale_um": 1.0,
    "nodes": "all_registered",
    "edges": "parent_child",
    "kernel": "exp(-d)",
    "score": "sum_crossing/sum_internal",
    "k_min": MIN_K,
    "k_max": MAX_K,
    "solver": "arpack",
    "assign_labels": "kmeans",
    "seed": SEED,
    "n_init": N_INIT,
    "edge_owner": "child",
    "reuse_embedding": True,
}


@dataclass(frozen=True)
class Candidate:
    k: int
    score: float
    cut_edges: int

    @property
    def disconnected(self) -> bool:
        # Cutting c edges of a tree gives exactly c+1 connected components.
        return self.cut_edges + 1 > self.k


@dataclass(frozen=True)
class ArborDetection:
    file_id: str
    # Both sequences are in increasing source node_id order.
    node_ids: tuple[int, ...]
    arbor_ids: tuple[int, ...]
    candidates: tuple[Candidate, ...]
    reason: str | None = None

    @property
    def winner(self) -> Candidate | None:
        if self.reason is not None:
            return None
        return min(self.candidates, key=lambda item: (item.score, item.k))


def _candidate(labels, child, parent, weights, k: int) -> Candidate | None:
    crossing = labels[child] != labels[parent]
    # Direct summation avoids cancellation in W-C at very small internal weight.
    internal = math.fsum(weights[~crossing])
    if internal == 0:
        return None
    score = math.fsum(weights[crossing]) / internal
    if not math.isfinite(score) or score == 0:
        raise FloatingPointError("unrepresentable cut score")
    return Candidate(k, score, int(crossing.sum()))


def _embedding(graph: csr_matrix, k: int) -> np.ndarray:
    return spectral_embedding(
        graph,
        n_components=k,
        eigen_solver="arpack",
        random_state=SEED,
        norm_laplacian=True,
        drop_first=False,
    )


def _canonical(labels: np.ndarray, soma: int) -> tuple[int, ...]:
    # Input is sorted. First occurrence gives each label's minimum node id.
    ids = {int(labels[soma]): 1}
    return tuple(ids.setdefault(int(label), len(ids) + 1) for label in labels)


def detect_arbors(
    neuron: _NeuronData,
    *,
    cancel_check: Callable[[], bool] | None = None,
    reuse_embedding: bool = True,
) -> ArborDetection:
    """Partition one complete file_id. Invalid input is a hard validation error.

    Use one embedding per tree. Benchmark independently fitted candidates
    because degenerate eigenspaces need not yield equivalent assignments.
    """
    _check_cancelled(cancel_check)
    _validate_neuron(neuron)
    order = np.argsort(neuron.node_ids, kind="stable")
    ids = neuron.node_ids[order]
    parents = neuron.parent_ids[order]
    node_ids = tuple(map(int, ids))
    candidates: list[Candidate] = []

    def unresolved(reason):
        return ArborDetection(neuron.file_id, node_ids, (), tuple(candidates), reason)

    # k == n has no internal edge and would trigger a dense eigensolver.
    limit = min(MAX_K, len(ids) - 1)
    if limit < MIN_K:
        return unresolved("too_few_nodes")
    soma = int(np.flatnonzero(parents == -1)[0])
    child = np.flatnonzero(parents != -1)
    parent = np.searchsorted(ids, parents[child])
    coords = neuron.coordinates[order]
    with np.errstate(under="ignore", over="ignore"):
        distances = np.linalg.norm(coords[child] - coords[parent], axis=1)
        weights = np.exp(-distances)
    if np.any(weights == 0):
        return unresolved("edge_weight_underflow")
    graph = csr_matrix((weights, (child, parent)), shape=(len(ids), len(ids)))
    graph = graph + graph.T
    best = None
    membership = ()
    try:
        with (
            warnings.catch_warnings(),
            np.errstate(invalid="raise", divide="raise", over="raise"),
        ):
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            shared = _embedding(graph, limit) if reuse_embedding else None
            for k in range(MIN_K, limit + 1):
                _check_cancelled(cancel_check)
                vectors = _embedding(graph, k) if shared is None else shared[:, :k]
                labels = KMeans(
                    n_clusters=k, random_state=SEED, n_init=N_INIT
                ).fit_predict(vectors)
                if len(np.unique(labels)) != k:
                    return unresolved("degenerate_partition")
                candidate = _candidate(labels, child, parent, weights, k)
                if candidate is None:
                    continue
                candidates.append(candidate)
                if best is None or candidate.score < best.score:
                    best = candidate
                    membership = _canonical(labels, soma)
    except (ArpackError, np.linalg.LinAlgError, ConvergenceWarning):
        return unresolved("solver_failed")
    except (FloatingPointError, RuntimeWarning):
        return unresolved("numerical_failure")
    if best is None:
        return unresolved("no_internal_weight")
    return ArborDetection(neuron.file_id, node_ids, membership, tuple(candidates))
