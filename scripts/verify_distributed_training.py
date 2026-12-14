"""Check two CPU ranks with synthetic data via python -m scripts.verify_distributed_training.

Requires the ranking extras (PyArrow and scikit-learn). The process group uses
a temporary file for rendezvous and loopback for communication.
"""

import logging
import os
import random
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset

from genrec.core.engine import TrainConfig, TrainerEngine
from genrec.core.evaluation import BinaryCTREvaluator, TopKEvaluator
from genrec.data.streaming_ranking import StreamingParquetRankingDataset
from genrec.trainers.ranking_trainer import streaming_loss
from genrec.trainers.trainer_utils import setup_accelerator

WORLD_SIZE = 2


def check_topk(split_batches):
    acc = setup_accelerator(split_batches=split_batches)
    assert acc.num_processes == WORLD_SIZE and acc.split_batches == split_batches
    for size in range(1, 26):
        indices = torch.arange(size)
        targets = indices % 7
        predictions = torch.stack([indices % k for k in (4, 6, 3)], dim=1)
        loader = acc.prepare(DataLoader(TensorDataset(targets, predictions), batch_size=4))
        reference = TopKEvaluator(ks=(1, 3, 10), compute_mrr=True)
        reference.update(targets, predictions)
        actual = TopKEvaluator(ks=reference.ks, compute_mrr=True)
        for target, prediction in loader:
            actual.update(target, prediction, accelerator=acc)
        actual.sync(acc)
        assert actual.total == size
        torch.testing.assert_close(actual.compute(), reference.compute(), atol=1e-6, rtol=0)


class _Regression(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, features, labels):
        scores = features["idx"].float() * self.weight
        return scores, (scores - labels).square().mean() + self.weight.square()


def check_streaming(path):
    acc = setup_accelerator()
    model = acc.prepare(_Regression())
    schema = {"features": {"idx": {"type": "categorical", "vocab_size": 32}}}
    for size in range(1, 32):
        stream = StreamingParquetRankingDataset(
            path,
            schema,
            batch_size=3,
            max_rows=size,
            rank=acc.process_index,
            world_size=WORLD_SIZE,
            even_batches=True,
        )
        evaluator = BinaryCTREvaluator()
        for batch in stream:
            model.zero_grad(set_to_none=True)
            acc.backward(streaming_loss(model, batch, acc))
            valid = batch["valid_rows"]
            idx = batch["features"]["idx"].float()
            ids, mask = acc.gather((idx, valid))
            ids = ids[mask]
            assert len(ids) == batch["global_rows"]
            # Analytic derivative of the unsharded mean square plus L2 penalty.
            expected = (2 * (2 * ids - ids % 2) * ids).mean() + 4
            torch.testing.assert_close(acc.unwrap_model(model).weight.grad, expected)
            evaluator.update(batch["labels"], idx / 20, accelerator=acc, valid_rows=valid)

        # AUC requires both classes. The one-row case still checks a zero-weight rank.
        if size > 1:
            rows = torch.arange(size)
            reference = BinaryCTREvaluator()
            reference.update(rows % 2, rows / 20)
            torch.testing.assert_close(evaluator.compute(), reference.compute(), atol=1e-6, rtol=0)


def train(directory, source=None):
    """Exercise a shuffled loader, dropout, a short accumulation window and a mid-epoch best."""
    torch.manual_seed(89)
    acc = setup_accelerator(gradient_accumulate_every=2, step_scheduler_with_optimizer=False)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 4), torch.nn.Dropout(0.25), torch.nn.Linear(4, 1)
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.7)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.9)
    data = TensorDataset(torch.arange(108, dtype=torch.float32).reshape(36, 3) / 50)
    loader = DataLoader(
        data, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(21)
    )
    model, optimizer, loader, scheduler = acc.prepare(model, optimizer, loader, scheduler)
    random.seed(102 + acc.process_index)
    torch.manual_seed(11 + acc.process_index)
    np.random.seed(42 + acc.process_index)
    config = TrainConfig(
        save_dir=str(directory),
        epochs=2,
        batch_size=4,
        eval_every_steps=2,
        gradient_accumulation_steps=2,
        scheduler_step_on="step",
        save_final=True,
        max_train_batches=7,
        resume_from=str(source) if source else None,
    )
    visits = []
    scores = iter([0.7, 0.6, 0.5] if source else [0.8, 0.7, 0.6, 0.5])

    def step(prepared, batch):
        visits.append((batch[0].tolist(), random.random(), np.random.rand()))
        return prepared(batch[0]).square().mean()

    def evaluate(prepared, phase, accelerator):
        prepared.eval()
        if phase == "valid":
            return {"Recall@10": next(scores)}
        return {"weight": accelerator.unwrap_model(prepared)[0].weight[0, 0].item()}

    result = TrainerEngine(config, acc, logging.getLogger(__name__)).fit(
        model,
        optimizer,
        loader,
        step,
        valid_loader="valid",
        test_loader="test",
        eval_fn=evaluate,
        scheduler=scheduler,
        save_results=False,
    )
    assert result.best_step == 2 and result.global_step == 8
    assert acc.gradient_state.active_dataloader is None
    final = torch.load(directory / "checkpoint_final.pt", weights_only=True, map_location="cpu")
    return result, final, visits


def worker(rank, root):
    os.environ.update(
        LOCAL_RANK=str(rank),
        RANK=str(rank),
        WORLD_SIZE=str(WORLD_SIZE),
        LOCAL_WORLD_SIZE=str(WORLD_SIZE),
        MASTER_ADDR="127.0.0.1",
    )
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=120),
    )
    try:
        check_topk(False)
        check_topk(True)
        check_streaming(root / "examples.parquet")
        first, full, visits = train(root / "original")
        resumed, final, tail = train(root / "continued", first.best_checkpoint)
        assert visits[4:] == tail
        assert full["scheduler"] == final["scheduler"]
        assert full["scheduler"]["last_epoch"] == 8
        assert len(full["rank_rng"]) == WORLD_SIZE
        assert first.test_metrics == resumed.test_metrics
        torch.testing.assert_close(full["model"], final["model"], atol=0, rtol=0)
        torch.testing.assert_close(full["optimizer"], final["optimizer"], atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.environ.update(
        ACCELERATE_USE_CPU="true",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
    )
    with tempfile.TemporaryDirectory() as workdir:
        root = Path(workdir).resolve()
        pq.write_table(
            pa.table({"idx": list(range(31)), "label": [i % 2 for i in range(31)]}),
            root / "examples.parquet",
            row_group_size=5,
        )
        torch.multiprocessing.spawn(worker, args=(root,), nprocs=WORLD_SIZE, join=True)
    print("PASS  Two CPU ranks matched 50 Top-K layouts, 31 CTR layouts and checkpoint replay.")
