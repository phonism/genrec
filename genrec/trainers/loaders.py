"""Training DataLoader defaults and lazy evaluation over a shared catalog."""

import os
import sys
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable

from torch.utils.data import DataLoader, Subset


def _init_darwin_worker(worker_id):
    """Keep torch_shm_manager from retaining a spawned worker's tracker pipe."""
    from multiprocessing import get_start_method, resource_tracker

    if get_start_method() == "spawn":
        # The tracker waits for EOF at interpreter exit. PyTorch's shared-memory
        # helper outlives the workers, so it must not inherit this descriptor.
        os.set_inheritable(resource_tracker.getfd(), False)


def make_dataloader(dataset, **options):
    if sys.platform == "darwin" and options.get("num_workers", 0):
        options.setdefault("worker_init_fn", _init_darwin_worker)
    return DataLoader(dataset, **options)


@dataclass
class SequenceEvalLoaders:
    """Build validation independently. Pass the bound test method to TrainerEngine."""

    source: Any
    dataset_factory: Callable
    dataset_kwargs: dict
    collate_fn: Callable
    batch_size: int
    num_workers: int
    accelerator: Any = None
    max_samples: int = 0

    def _dataset(self, phase):
        if hasattr(self.source, "for_split"):
            dataset = self.source.for_split(phase)
        else:
            dataset = self.dataset_factory(train_test_split=phase, **self.dataset_kwargs)
            if self.source is None:
                # GRPO evaluates with SFT prompts, separate from its train-only RL dataset.
                self.source = dataset
        if 0 < self.max_samples < len(dataset):
            return Subset(dataset, range(self.max_samples))
        return dataset

    def _loader(self, dataset, batch_size):
        loader = make_dataloader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=self.collate_fn,
        )
        return self.accelerator.prepare(loader) if self.accelerator is not None else loader

    def valid(self):
        return self._loader(self._dataset("valid"), self.batch_size)

    @cached_property
    def _test_dataset(self):
        # RPG can evaluate the selected model twice with different batch sizes.
        return self._dataset("test")

    def test(self, *, batch_size=None):
        return self._loader(
            self._test_dataset, self.batch_size if batch_size is None else batch_size
        )
