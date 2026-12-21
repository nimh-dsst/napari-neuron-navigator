"""Analytical references for the published graph and the k-selection score."""

import math
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from napari_neuron_navigator.analysis import arbor_detection as ad
from napari_neuron_navigator.analysis.region_profile import (
    RegionProfileBuildCancelled,
    RegionProfileValidationError,
    _NeuronData,
)


def tree(file_id="a", gap=5.0):
    return _NeuronData(
        file_id,
        np.array([80, 7, 900, 31, 2, 101]),
        np.array([1, 2, 0, 0, 3, 2]),
        np.array(
            [[0, 0, 0], [0, -1, 0], [0, 1, 0], [gap, 0, 0], [gap, 1, 0], [gap, -1, 0]],
            float,
        ),
        np.array([-1, 80, 80, 80, 31, 31]),
        np.full(6, 11),
    )


def test_bridge_reference_and_exhaustive_score_bound():
    result = ad.detect_arbors(tree())
    assert result.winner.k == 2
    assert result.winner.score == pytest.approx(math.exp(-4) / 4)
    assert dict(zip(result.node_ids, result.arbor_ids)) == {
        80: 1,
        7: 1,
        900: 1,
        31: 2,
        2: 2,
        101: 2,
    }
    assert not result.winner.disconnected
    assert [c.k for c in result.candidates] == [2, 3, 4, 5]
    # Enumerate all cuts independently of spectral labels.
    w = [math.exp(-1)] * 4 + [math.exp(-5)]
    for candidate in result.candidates:
        scores = [
            sum(cut) / (sum(w) - sum(cut)) for cut in combinations(w, candidate.k - 1)
        ]
        assert candidate.score >= min(scores) - 1e-12
    assert ad.detect_arbors(tree(), reuse_embedding=False).arbor_ids == result.arbor_ids


def test_canonical_ids_are_independent_of_row_order():
    source = tree()
    order = [3, 1, 2, 5, 0, 4]
    shuffled = _NeuronData(
        "a",
        *[
            getattr(source, key)[order]
            for key in (
                "node_ids",
                "node_types",
                "coordinates",
                "parent_ids",
                "region_ids",
            )
        ],
    )
    assert ad.detect_arbors(source) == ad.detect_arbors(shuffled)
    assert ad.detect_arbors(tree("b")).file_id == "b"


@pytest.mark.parametrize("n", [1, 2])
def test_tiny_trees_do_not_call_solver(monkeypatch, n):
    monkeypatch.setattr(ad, "_embedding", lambda *_: pytest.fail("no solver"))
    source = tree()
    tiny = _NeuronData(
        "a",
        *[
            getattr(source, key)[:n]
            for key in (
                "node_ids",
                "node_types",
                "coordinates",
                "parent_ids",
                "region_ids",
            )
        ],
    )
    assert ad.detect_arbors(tiny).reason == "too_few_nodes"


def test_disconnected_labels_and_zero_denominator():
    args = (np.array([1, 2, 3]), np.array([0, 1, 2]), np.ones(3))
    assert ad._candidate(np.arange(4), *args, 4) is None
    split = ad._candidate(np.array([1, 1, 0, 1]), *args, 2)
    assert split.disconnected and split.score == 2


def test_guard_numerics_and_cancellation(monkeypatch):
    assert ad.detect_arbors(tree(gap=1000)).reason == "edge_weight_underflow"
    with pytest.raises(RegionProfileBuildCancelled):
        ad.detect_arbors(tree(), cancel_check=lambda: True)

    def failed(*_):
        raise np.linalg.LinAlgError()

    monkeypatch.setattr(ad, "_embedding", failed)
    assert ad.detect_arbors(tree()).reason == "solver_failed"


@pytest.mark.parametrize(
    "parents",
    [
        [-1, 80, 80, -1, 31, 31],
        [-1, 80, 80, 123, 31, 31],
        [-1, 80, 80, 2, 31, 31],
    ],
)
def test_malformed_tree_is_not_an_unresolved_partition(parents):
    with pytest.raises(RegionProfileValidationError):
        ad.detect_arbors(replace(tree(), parent_ids=np.array(parents)))


def test_three_node_tree_with_zero_length_edge_uses_only_sparse_k2(monkeypatch):
    source = _NeuronData(
        "three",
        np.array([700, 20, 5]),
        np.array([0, 2, 1]),
        np.array([[4, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=float),
        np.array([20, 5, -1]),
        np.zeros(3, dtype=int),
    )
    real = ad._embedding

    def checked(graph, k):
        assert graph.shape == (3, 3) and graph.nnz == 4 and k == 2
        assert graph[0, 1] == 1
        return real(graph, k)

    monkeypatch.setattr(ad, "_embedding", checked)
    detection = ad.detect_arbors(source)
    assert detection.winner.k == 2
    assert detection.arbor_ids == (1, 1, 2)
    assert detection.winner.score == pytest.approx(math.exp(-4))


def test_nested_cuts_and_near_tie():
    # Use explicit candidate partitions so no arbitrary eigenvector rotation
    # can affect the independent check of the score.
    w = np.exp(-np.array([1.0, 5.0, 1.0, 5.0 + 1e-8, 1.0]))
    children = np.arange(1, 6)
    parents = children - 1

    def score(labels):
        return ad._candidate(
            np.array(labels), children, parents, w, len(set(labels))
        ).score

    first = score([0, 0, 1, 1, 1, 1])
    second = score([0, 0, 0, 0, 1, 1])
    assert 0 < first - second < 1e-9
    assert score([0, 0, 1, 1, 2, 2]) > first
    tied = ad.ArborDetection(
        "a", (), (), (ad.Candidate(3, 0.5, 2), ad.Candidate(2, 0.5, 1))
    )
    assert tied.winner.k == 2


def test_no_skipped_invalid_trees():
    source = tree()
    for invalid in (
        replace(source, node_ids=np.array([80, 7, 7, 31, 2, 101])),
        replace(source, node_types=np.array([1, 1, 0, 0, 3, 2])),
        replace(source, coordinates=np.full_like(source.coordinates, np.nan)),
    ):
        with pytest.raises(RegionProfileValidationError):
            ad.detect_arbors(invalid)
