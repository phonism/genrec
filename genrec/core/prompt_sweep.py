"""Conditional prompt-randomization quantities for an exhaustive validation sweep.

Inputs are template-major matrices of 1-based *item* ranks, with zero for a miss.
No data sampling assumptions beyond a uniform independent template per query.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _moment(values):
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
    return mean, variance


def compare_ranks(
    baseline: Sequence[Sequence[int]],
    candidate: Sequence[Sequence[int]],
    assigned: Sequence[int],
) -> dict:
    """Integrate over the actual finite template bank, conditional on these queries.

    The randomization unit is a user query. SDs describe possible reruns on
    this same population. They are neither statistical significance tests nor
    standard errors over training seeds or users sampled from the wild.
    """
    n, k = len(assigned), len(baseline)
    if k < 1 or n < 1 or len(candidate) != k:
        raise ValueError("expected two nonempty rank matrices with identical template counts")
    if any(type(t) is not int or not 0 <= t < k for t in assigned):
        raise ValueError("invalid assigned template index")
    for matrix in (baseline, candidate):
        for row in matrix:
            if len(row) != n or any(type(r) is not int or r < 0 for r in row):
                raise ValueError("invalid ranks or unequal query counts")

    metrics = {}
    for metric, cutoff in (
        ("Recall", 1),
        ("Recall", 5),
        ("Recall", 10),
        ("NDCG", 5),
        ("NDCG", 10),
    ):
        values = [0.0] + [
            1.0 if metric == "Recall" else 1.0 / math.log2(rank + 1)
            for rank in range(1, cutoff + 1)
        ]
        a_sum, b_sum = [0.0] * k, [0.0] * k
        va = vb = vd = matched = 0.0
        variable_a = variable_b = 0
        for i, template in enumerate(assigned):
            a = [values[row[i]] if row[i] <= cutoff else 0.0 for row in baseline]
            b = [values[row[i]] if row[i] <= cutoff else 0.0 for row in candidate]
            d = [y - x for x, y in zip(a, b)]
            for t in range(k):
                a_sum[t] += a[t]
                b_sum[t] += b[t]
            va += _moment(a)[1]
            vb += _moment(b)[1]
            vd += _moment(d)[1]
            variable_a += min(a) != max(a)
            variable_b += min(b) != max(b)
            matched += d[template]

        a_mean, b_mean = math.fsum(a_sum) / (n * k), math.fsum(b_sum) / (n * k)
        metrics[f"{metric}@{cutoff}"] = {
            "baseline_mean": a_mean,
            "candidate_mean": b_mean,
            "delta_pp": (b_mean - a_mean) * 100,
            "assigned_delta_pp": matched / n * 100,
            "by_template_delta_pp": [(y - x) / n * 100 for x, y in zip(a_sum, b_sum)],
            "sensitive_baseline_queries": variable_a,
            "sensitive_candidate_queries": variable_b,
            "baseline_redraw_sd_pp": math.sqrt(2 * va) / n * 100,
            "independent_draw_sd_pp": math.sqrt(va + vb) / n * 100,
            "paired_draw_sd_pp": math.sqrt(vd) / n * 100,
        }
    return {"templates": k, "queries": n, "metrics": metrics}
