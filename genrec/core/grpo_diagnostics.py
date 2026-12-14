"""Group-level reward checks shared by CPU audits and the GRPO trainer."""

from __future__ import annotations

from dataclasses import asdict, astuple, dataclass


def _prefix(candidate, target):
    for position, (value, truth) in enumerate(zip(candidate, target)):
        if value != truth:
            return position
    return min(len(candidate), len(target))


@dataclass
class RolloutCounts:
    """Sufficient statistics, counted once per prompt presented to the trainer.

    Contrast uses the actual group after any injection. Generated hit counts
    exclude the injected row. Only integer sums are reduced across ranks.
    """

    groups: int = 0
    zero_reward: int = 0
    uniform_reward: int = 0
    exact_or_rank_contrast: int = 0
    hierarchical_contrast: int = 0
    generated_prefix_hit: int = 0
    generated_sid_hit: int = 0
    known_target_item: int = 0
    target_item_resolvable: int = 0
    generated_item_hit: int = 0

    def observe(self, candidates, target, rewards, *, injected, item, resolver):
        if len(candidates) < 2 or len(candidates) != len(rewards):
            raise ValueError("GRPO requires at least two rewards, one per candidate")
        if not target or any(len(candidate) != len(target) for candidate in candidates):
            raise ValueError("candidate and target code lengths must agree")
        lengths = [_prefix(candidate, target) for candidate in candidates]
        shortest, longest = min(lengths), max(lengths)
        generated_best = max(lengths[:-1]) if injected else longest
        generated_hit = generated_best == len(target)
        self.groups += 1
        self.zero_reward += all(reward == 0 for reward in rewards)
        self.uniform_reward += min(rewards) == max(rewards)
        # With these specific rules rank has contrast iff exact does, including
        # the zero-on-no-match branch. Hierarchical is strictly increasing in
        # the number of matching leading codes.
        self.exact_or_rank_contrast += shortest < longest == len(target)
        self.hierarchical_contrast += shortest < longest
        self.generated_prefix_hit += generated_best > 0
        self.generated_sid_hit += generated_hit
        if item >= 0:
            self.known_target_item += 1
            if resolver.get(tuple(target)) == item:
                self.target_item_resolvable += 1
                self.generated_item_hit += generated_hit

    def distributed_summary(self, accelerator):
        """Include all ranks and microbatches, even for gradient accumulation."""
        import torch

        values = torch.tensor(astuple(self), device=accelerator.device, dtype=torch.int64)
        totals = accelerator.reduce(values, reduction="sum")
        return asdict(RolloutCounts(*totals.cpu().tolist()))
