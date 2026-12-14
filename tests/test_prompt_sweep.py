"""Check analytical variances by enumerating the full assignment space."""

import itertools
import math
import statistics

import pytest

from genrec.core.prompt_sweep import compare_ranks

BASE = [[1, 0, 6], [0, 1, 0]]
NEXT = [[2, 1, 1], [0, 6, 1]]


def test_variance_matches_exact_distribution_not_seed_monte_carlo():
    result = compare_ranks(BASE, NEXT, [0, 1, 0])
    orders = list(itertools.product(range(2), repeat=3))

    def ndcg(matrix, order):
        ranks = [matrix[t][i] for i, t in enumerate(order)]
        return 100 * statistics.fmean(
            [0 if rank == 0 else 1 / math.log2(rank + 1) for rank in ranks]
        )

    a = [ndcg(BASE, order) for order in orders]
    b = [ndcg(NEXT, order) for order in orders]
    independent = [y - x for x in a for y in b]
    paired = [y - x for x, y in zip(a, b)]
    redraw = [x2 - x1 for x1 in a for x2 in a]
    actual = result["metrics"]["NDCG@10"]
    assert actual["delta_pp"] == pytest.approx(statistics.mean(paired))
    assert actual["paired_draw_sd_pp"] == pytest.approx(statistics.pstdev(paired))
    assert actual["independent_draw_sd_pp"] == pytest.approx(statistics.pstdev(independent))
    assert actual["baseline_redraw_sd_pp"] == pytest.approx(statistics.pstdev(redraw))
    assert actual["assigned_delta_pp"] == pytest.approx(paired[2])
    assert actual["by_template_delta_pp"] == pytest.approx([paired[0], paired[-1]])


def test_replaying_same_policy_cancels_draw_noise():
    metrics = compare_ranks(BASE, BASE, [1, 0, 1])["metrics"]
    for row in metrics.values():
        assert row["paired_draw_sd_pp"] == 0
        assert row["independent_draw_sd_pp"] == pytest.approx(row["baseline_redraw_sd_pp"])
        assert row["assigned_delta_pp"] == row["delta_pp"] == 0
    assert metrics["Recall@10"]["sensitive_baseline_queries"] == 3
    assert metrics["Recall@1"]["sensitive_baseline_queries"] == 2
    assert metrics["Recall@10"]["baseline_redraw_sd_pp"] > 0


def test_negative_covariance_can_make_pairing_noisier():
    row = compare_ranks([[0], [1]], [[1], [0]], [0])["metrics"]["Recall@10"]
    assert row["paired_draw_sd_pp"] == 100 > row["independent_draw_sd_pp"]
    assert row["delta_pp"] == 0 and row["assigned_delta_pp"] == 100


@pytest.mark.parametrize(
    "a,b,assigned",
    [
        ([], [], []),
        (BASE, NEXT, [0]),
        (BASE, NEXT, [0, 0, 2]),
        (BASE, NEXT[:1], [0, 0, 0]),
        ([[0]], [[-1]], [0]),
        ([[0]], [[True]], [0]),
        ([[1]], [[1]], [False]),
    ],
)
def test_alignment_checks(a, b, assigned):
    with pytest.raises(ValueError):
        compare_ranks(a, b, assigned)
