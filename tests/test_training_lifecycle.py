"""Selection, recovery and scheduling contracts of the shared training loop."""

import logging
from types import SimpleNamespace

import pytest

from genrec.core.engine import TrainConfig, TrainerEngine, training_events, updates_per_epoch
from genrec.core.evaluation import local_eval_rows


def test_update_schedule_uses_actual_step_and_deduplicates_final():
    cfg = TrainConfig(eval_every_steps=3, save_every_steps=4, save_every_epoch=2)
    skipped = training_events(cfg, 0, 0, epoch_end=True, final=False, has_selection=False)
    assert not skipped.validate and not skipped.save_latest
    events = [
        training_events(cfg, 1, step, epoch_end=step == 9, final=step == 9, has_selection=False)
        for step in range(1, 10)
    ]
    assert [i for i, e in enumerate(events, 1) if e.validate] == [3, 6, 9]
    assert [i for i, e in enumerate(events, 1) if e.save_latest] == [4, 8, 9]
    assert [i for i, e in enumerate(events, 1) if e.save_epoch] == [9]


def test_eval_tail_before_filtering_is_counted_exactly_once():
    for ranks in (2, 3, 4):
        for remainder in range(ranks * 4):
            state = SimpleNamespace(end_of_dataloader=True, remainder=remainder)
            counts = [
                local_eval_rows(
                    SimpleNamespace(
                        num_processes=ranks,
                        process_index=rank,
                        gradient_state=state,
                    ),
                    4,
                )
                for rank in range(ranks)
            ]
            assert sum(counts) == (remainder or ranks * 4)
            assert counts == sorted(counts, reverse=True)


def test_overwritten_selection_with_same_score_and_step_is_rejected(tmp_path):
    _run(tmp_path, scores=[0.9, 0.7], epochs=2, save_every_epoch=1)
    _run(tmp_path, scores=[0.9], initial=100)
    with pytest.raises(RuntimeError, match="does not match"):
        _run(tmp_path / "new", scores=[0.8], epochs=3, resume=tmp_path / "checkpoint_epoch_1.pt")


def test_legacy_epoch_checkpoint_recovers_verified_sibling(tmp_path):
    torch = pytest.importorskip("torch")
    base = tmp_path / "base"
    _run(base, scores=[0.9, 0.7], epochs=2, save_every_epoch=1)
    for tag in ["best", "epoch_1"]:
        path = base / f"checkpoint_{tag}.pt"
        data = torch.load(path, weights_only=False)
        keys = ["model", "optimizer", "epoch", "best_metric", "wait"]
        if tag == "best":
            keys.append("valid_metrics")
        torch.save({k: data[k] for k in keys}, path)

    resumed, calls = _run(
        tmp_path / "new", scores=[0.4], epochs=3, resume=base / "checkpoint_epoch_1.pt"
    )
    assert calls == [("valid", 12), ("test", 4)]
    assert (resumed.best_epoch, resumed.best_step, resumed.global_step) == (0, 4, 12)


def test_resume_rejects_mixed_training_semantics(tmp_path):
    result, _ = _run(tmp_path, scores=[0.9], training_variant="real_pairs_v1")
    with pytest.raises(ValueError, match="training_variant"):
        _run(tmp_path / "next", resume=result.best_checkpoint)


def test_resume_rejects_another_training_objective(tmp_path):
    result, _ = _run(tmp_path, scores=[0.9], loss_type="ce")
    with pytest.raises(ValueError, match="loss_type"):
        _run(tmp_path / "next", resume=result.best_checkpoint, loss_type="bce")


def test_resuming_an_already_completed_budget_only_reloads_best(tmp_path):
    first, _ = _run(tmp_path, scores=[0.9], max_steps=4)
    result, calls = _run(tmp_path / "finished", resume=first.best_checkpoint, max_steps=4)
    assert result.history == []
    assert result.global_step == 4
    assert calls == [("test", 4)]


def test_nonfinite_validation_is_never_used_for_selection(tmp_path):
    with pytest.raises(FloatingPointError, match="validation"):
        _run(tmp_path, scores=[float("nan")])


@pytest.mark.parametrize("cap", [None, 7])
def test_gradient_accumulation_dispatches_at_updates_including_short_tail(tmp_path, cap):
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator
    from torch.utils.data import DataLoader, TensorDataset

    acc = Accelerator(cpu=True, gradient_accumulation_steps=2)
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(torch.ones(10 if cap else 7, 1)), batch_size=1)
    model, opt, loader = acc.prepare(model, opt, loader)
    visited, validations = [], []

    def step(m, batch):
        visited.append(1)
        return m(batch[0]).square().mean()

    def validate(_m, _loader, _acc):
        validations.append(len(visited))
        return {"Recall@10": len(visited) / 10}

    cfg = TrainConfig(
        save_dir=str(tmp_path),
        epochs=2,
        gradient_accumulation_steps=2,
        eval_every_steps=2,
        max_train_batches=cap,
    )
    result = TrainerEngine(cfg, acc, logging.getLogger(__name__)).fit(
        model,
        opt,
        loader,
        step,
        valid_loader=[1],
        eval_fn=validate,
        save_results=False,
    )
    assert validations == [4, 7, 11, 14]
    assert result.global_step == result.best_step == updates_per_epoch(7, 2) * 2 == 8
    assert acc.gradient_state.active_dataloader is not loader


@pytest.mark.parametrize("split_batches", [True, False])
def test_accelerator_honors_loader_and_schedule_settings(split_batches):
    pytest.importorskip("torch")
    from genrec.trainers.trainer_utils import setup_accelerator

    acc = setup_accelerator(split_batches=split_batches, step_scheduler_with_optimizer=False)
    assert acc.split_batches is split_batches
    assert not acc.step_scheduler_with_optimizer


def test_two_rank_padded_metrics_match_the_unsharded_batch():
    torch = pytest.importorskip("torch")
    from genrec.core.evaluation import TopKEvaluator
    from genrec.modules.metrics import TopKAccumulator

    targets = torch.tensor([4, 1, 4, 0, 1])
    predictions = torch.tensor([[4, 2], [3, 1], [4, 4], [3, 1], [0, 2]])
    expected = TopKEvaluator(ks=(1, 2, 5))
    expected.update(targets, predictions)
    ranks = [TopKEvaluator(ks=(1, 2, 5)) for _ in range(2)]
    for rank, evaluator in enumerate(ranks):
        for batch, indices in enumerate(([[0, 1], [2, 3]], [[4, 0], [1, 2]])):
            acc = SimpleNamespace(
                num_processes=2,
                process_index=rank,
                gradient_state=SimpleNamespace(end_of_dataloader=batch == 1, remainder=1),
            )
            idx = indices[rank]
            evaluator.update(targets[idx], predictions[idx], accelerator=acc)
    assert sum(r.total for r in ranks) == expected.total == 5
    for key, value in expected.compute().items():
        actual = sum(r.compute()[key] * r.total for r in ranks) / expected.total
        assert actual == pytest.approx(value)
    vector = TopKAccumulator(ks=(1, 2, 5))
    vector.accumulate(targets[:, None], predictions[:, :, None])
    assert vector.reduce() == expected.compute()


def _run(
    path,
    *,
    scores=(),
    resume=None,
    batches=4,
    epochs=1,
    initial=0,
    evaluate=True,
    test=True,
    callbacks=None,
    **settings,
):
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator

    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(model.weight, initial)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    acc = Accelerator(cpu=True)
    calls = []
    scores = iter(scores)

    def eval_fn(m, phase, _):
        calls.append((phase, m.weight.item()))
        return {"Recall@10": next(scores)} if phase == "valid" else {"weight": m.weight.item()}

    config = TrainConfig(
        save_dir=str(path),
        epochs=epochs,
        do_eval=evaluate,
        resume_from=str(resume) if resume else None,
        **settings,
    )
    result = TrainerEngine(config, acc, logging.getLogger(__name__)).fit(
        model,
        opt,
        list(range(batches)),
        lambda m, _: -m.weight.sum(),
        valid_loader="valid" if evaluate else None,
        test_loader="test" if test else None,
        eval_fn=eval_fn,
        save_results=False,
        **(callbacks or {}),
    )
    return result, calls


@pytest.mark.parametrize("new_directory", [False, True])
@pytest.mark.parametrize("resume_best", [False, True])
def test_no_improvement_keeps_previous_selection_and_step(tmp_path, new_directory, resume_best):
    base = tmp_path / "base"
    first, _ = _run(base, scores=[0.9, 0.8], epochs=2, save_every_epoch=1)
    path = tmp_path / "new" if new_directory else base
    ckpt = first.best_checkpoint if resume_best else base / "checkpoint_epoch_1.pt"
    resumed, calls = _run(path, scores=[0.7, 0.6], resume=ckpt, epochs=3)
    assert calls[-1] == ("test", 4)
    assert resumed.best_epoch == 0 and resumed.best_step == 4
    assert resumed.best_valid_metric == 0.9
    assert resumed.valid_metrics == {"Recall@10": 0.9}
    assert resumed.best_checkpoint.is_file()
    assert resumed.history[-1]["step"] == 12


def test_never_tests_stale_best_from_another_run(tmp_path):
    _run(tmp_path, scores=[0.9])
    fresh, calls = _run(tmp_path, scores=[0.1], initial=100, eval_every_epoch=10)
    assert calls == [("valid", 104), ("test", 104)]
    assert fresh.best_step == 4
    no_eval, calls = _run(tmp_path, evaluate=False, initial=200)
    assert calls == []
    assert no_eval.best_checkpoint is None and no_eval.test_metrics is None


def test_final_only_mode_does_not_require_validation(tmp_path):
    result, calls = _run(tmp_path, evaluate=False, monitor_mode="final", epochs=2)
    assert calls == [("test", 8)]
    assert result.best_epoch == 1 and result.best_step == 8
    assert result.best_valid_metric is None


def test_missing_best_prevents_test_factory(tmp_path):
    first, _ = _run(tmp_path, scores=[0.9, 0.7], epochs=2, save_every_epoch=1)
    first.best_checkpoint.unlink()
    with pytest.raises((RuntimeError, FileNotFoundError), match="best|selected"):
        _run(
            tmp_path / "next",
            scores=[0.6],
            epochs=3,
            resume=tmp_path / "checkpoint_epoch_1.pt",
            callbacks={"test_loader_factory": lambda: pytest.fail("test accessed too early")},
        )


def test_step_evaluation_and_save_fire_per_update_including_last(tmp_path):
    torch = pytest.importorskip("torch")
    events = []

    def save(tag, epoch, model, meta):
        events.append((tag, meta["global_step"]))
        path = tmp_path / (tag + ".pt")
        torch.save(model.state_dict(), path)
        return path

    result, calls = _run(
        tmp_path,
        scores=[0.1, 0.9, 0.2],
        batches=8,
        eval_every_steps=3,
        save_every_steps=3,
        max_steps=8,
        callbacks={
            "save_checkpoint_fn": save,
            "load_best_fn": lambda m: m.load_state_dict(
                torch.load(tmp_path / "best.pt", weights_only=True)
            ),
        },
    )
    assert calls == [("valid", 3), ("valid", 6), ("valid", 8), ("test", 6)]
    assert events == [("best", 3), ("latest", 3), ("best", 6), ("latest", 6), ("latest", 8)]
    assert result.best_step == 6
    assert [entry["step"] for entry in result.history[0]["validations"]] == [3, 6, 8]


def test_early_stopping_can_stop_inside_epoch(tmp_path):
    res, calls = _run(tmp_path, batches=20, scores=[0.6, 0.5], eval_every_steps=3, patience=1)
    assert calls == [("valid", 3), ("valid", 6), ("test", 3)]
    assert res.history[-1]["step"] == 6


@pytest.mark.parametrize("prepared", [False, True])
def test_mid_epoch_resume_matches_uninterrupted_training(tmp_path, prepared):
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator
    from torch.utils.data import DataLoader, TensorDataset

    def fit(path, resume=None):
        torch.manual_seed(101)
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 4), torch.nn.Dropout(0.2), torch.nn.Linear(4, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.8)
        data = TensorDataset(torch.arange(36, dtype=torch.float32).reshape(12, 3))
        accelerator = Accelerator(cpu=True)
        generator = torch.Generator().manual_seed(177) if prepared else None
        loader = DataLoader(data, batch_size=2, shuffle=True, generator=generator)
        if prepared:
            model, opt, loader, scheduler = accelerator.prepare(model, opt, loader, scheduler)
        cfg = TrainConfig(
            save_dir=str(path),
            epochs=2,
            max_steps=12,
            eval_every_steps=4,
            save_every_steps=4,
            save_final=True,
            scheduler_step_on="step",
            resume_from=str(resume) if resume else None,
        )
        visited = []

        def step(m, b):
            visited.extend(b[0][:, 0].tolist())
            return m(b[0]).square().mean()

        engine = TrainerEngine(cfg, accelerator, logging.getLogger(__name__))
        result = engine.fit(
            model,
            opt,
            loader,
            step,
            valid_loader=[1],
            eval_fn=lambda *_: {"Recall@10": 0.9},
            scheduler=scheduler,
            save_results=False,
        )
        return result, torch.load(path / "checkpoint_final.pt", weights_only=False), visited

    baseline, expected, all_samples = fit(tmp_path / "first")
    assert baseline.best_step == 4
    resumed, actual, samples = fit(tmp_path / "next", baseline.best_checkpoint)
    assert samples == all_samples[8:]
    assert actual["global_step"] == expected["global_step"] == 12
    assert actual["scheduler"] == expected["scheduler"]
    assert resumed.best_step == 4
    for key, tensor in expected["model"].items():
        torch.testing.assert_close(actual["model"][key], tensor, atol=0, rtol=0)


def test_invalid_epoch_intervals_are_rejected():
    with pytest.raises(ValueError, match="eval_every_epoch"):
        TrainConfig(eval_every_epoch=0)
    with pytest.raises(ValueError, match="save_every_epoch"):
        TrainConfig(save_every_epoch=-1)


def test_min_mode_ties_do_not_reset_early_stopping(tmp_path):
    cfg = TrainConfig(monitor_mode="min", min_delta=0.0)
    assert cfg.is_better(0.5, cfg.initial_best()) is True
    assert cfg.is_better(0.5, 0.5) is False
    assert cfg.is_better(0.49, 0.5) is True

    res, calls = _run(
        tmp_path,
        batches=4,
        epochs=5,
        scores=[0.5, 0.5, 0.5],
        monitor_mode="min",
        patience=1,
    )
    assert res.best_epoch == 0
    assert len(res.history) == 2
    assert calls == [("valid", 4), ("valid", 8), ("test", 4)]
