"""Controls for zero reward, prefix contrast, injected rows and SID collisions."""

import itertools
from dataclasses import asdict

import pytest

from genrec.core.grpo_diagnostics import RolloutCounts

TARGET = [3, 4, 5]
PREFIX = [3, 4, 1]
MISS = [2, 4, 5]


def observe(counter, group, rewards, item=1, injected=False):
    counter.observe(group, TARGET, rewards, item=item, injected=injected, resolver={(3, 4, 5): 1})


def test_sum_zero_is_not_all_zero_and_exact_sid_can_miss_item():
    counts = RolloutCounts()
    observe(counts, [TARGET, MISS], [1.0, -1.0], item=2)
    assert counts.zero_reward == counts.uniform_reward == 0
    assert counts.generated_sid_hit == counts.known_target_item == 1
    assert counts.generated_item_hit == counts.target_item_resolvable == 0
    observe(counts, [MISS, MISS], [0.0, 0.0])
    observe(counts, [TARGET, TARGET], [1.0, 1.0])
    assert counts.groups == 3 and counts.zero_reward == 1 and counts.uniform_reward == 2
    assert counts.exact_or_rank_contrast == counts.hierarchical_contrast == 1
    assert counts.target_item_resolvable == 2 and counts.generated_item_hit == 1


def test_hierarchy_can_have_only_partial_matches_or_no_contrast():
    counts = RolloutCounts()
    observe(counts, [PREFIX, MISS], [10.0, 0.0], item=-1)
    assert counts.hierarchical_contrast == 1 and counts.exact_or_rank_contrast == 0
    assert counts.generated_prefix_hit == 1 and counts.known_target_item == 0
    observe(counts, [MISS, MISS], [0.0, 0.0])
    observe(counts, [PREFIX, PREFIX], [10.0, 10.0])
    assert counts.hierarchical_contrast == 1 and counts.uniform_reward == 2
    assert counts.generated_sid_hit == 0 and counts.zero_reward == 1


def test_injected_row_counts_toward_contrast_only():
    counts = RolloutCounts()
    observe(counts, [MISS, TARGET], [0.0, 100.0], injected=True)
    assert counts.hierarchical_contrast == counts.exact_or_rank_contrast == 1
    assert counts.generated_sid_hit == counts.generated_prefix_hit == counts.generated_item_hit == 0
    with pytest.raises(ValueError, match="at least"):
        observe(counts, [TARGET], [1.0])
    with pytest.raises(ValueError, match="length"):
        observe(counts, [[3], TARGET], [0.0, 1.0])


def test_all_counted_contrasts_match_trainer_rewards():
    pytest.importorskip("torch")
    from genrec.trainers.onerec_grpo_trainer import (
        compute_hierarchical_reward,
        compute_rank_reward,
        compute_rule_reward,
    )

    for group in itertools.product([MISS, PREFIX, TARGET], repeat=4):
        counts = RolloutCounts()
        rank = compute_rank_reward(group, TARGET, 3)
        exact = compute_rule_reward(group, TARGET)
        hierarchy = compute_hierarchical_reward(group, TARGET, 3)
        observe(counts, group, rank)
        assert counts.exact_or_rank_contrast == int(len(set(rank)) > 1)
        assert counts.exact_or_rank_contrast == int(len(set(exact)) > 1)
        assert counts.hierarchical_contrast == int(len(set(hierarchy)) > 1)


def test_diagnostics_sum_all_microbatches_and_ranks():
    pytest.importorskip("torch")

    class TwoRanks:
        device = "cpu"

        def reduce(self, values, reduction):
            assert reduction == "sum"
            return values * 2

    counts = RolloutCounts()
    observe(counts, [TARGET, MISS], [1.0, -1.0])
    observe(counts, [MISS, MISS], [0.0, 0.0])
    assert counts.distributed_summary(TwoRanks()) == {k: v * 2 for k, v in asdict(counts).items()}
