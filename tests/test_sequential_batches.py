"""Regression checks for sequence shifts, scoring and shared Amazon splits."""

# ruff: noqa: E402
# The model and dataset imports depend on the module-level torch availability check.
import gzip
import json
import random

import pytest

torch = pytest.importorskip("torch")

from genrec.data.amazon_hstu import AmazonHSTUDataset, hstu_collate_fn, hstu_eval_collate_fn
from genrec.data.amazon_sasrec import AmazonSASRecDataset, sasrec_collate_fn, sasrec_eval_collate_fn
from genrec.models.hstu import HSTU
from genrec.models.sasrec import SASRec

SHORT = {"history": [11, 12], "timestamps": [1, 2], "target": 13}
LONG = {"history": [21, 22, 23, 24], "timestamps": [1, 2, 3, 4], "target": 25}


@pytest.mark.parametrize("collate", [sasrec_collate_fn, hstu_collate_fn])
def test_padding_never_supervises_first_item(collate):
    batch = collate([SHORT, LONG], max_seq_len=3)
    assert batch["input_ids"].tolist() == [[0, 11, 12], [22, 23, 24]]
    assert batch["targets"].tolist() == [[0, 12, 13], [23, 24, 25]]
    solo = collate([SHORT], max_seq_len=3)
    assert torch.equal(batch["targets"][0, -2:], solo["targets"][0])
    if "timestamps" in batch:
        assert batch["timestamps"].tolist() == [[0, 1, 2], [2, 3, 4]]


def test_negatives_only_on_real_inputs():
    batch = sasrec_collate_fn([SHORT, LONG], num_items=30)
    valid = batch["input_ids"].ne(0)
    assert batch["negatives"][~valid].eq(0).all()
    assert batch["negatives"][valid].ne(batch["targets"][valid]).all()


def test_bce_sampling_covers_both_ends_of_the_vocabulary():
    batch = [{"history": [2, 1, 2], "target": 1}, {"history": [1], "target": 2}]
    negatives = sasrec_collate_fn(batch, num_items=2)["negatives"]
    assert negatives.tolist() == [[2, 1, 2], [0, 0, 1]]
    with pytest.raises(ValueError, match="at least two"):
        sasrec_collate_fn(batch, num_items=1)


def test_legacy_bce_preserves_rejection_sampling_and_zero_padding(monkeypatch):
    draws = iter([11, 8, 12, 9, 1, 2, 3, 4, 5])
    monkeypatch.setattr(random, "randint", lambda a, b: next(draws))
    batch = sasrec_collate_fn([SHORT, LONG], num_items=30, legacy_padding=True)
    assert batch["negatives"].tolist() == [[0, 8, 9, 1], [2, 3, 4, 5]]


@pytest.mark.parametrize("collate", [sasrec_collate_fn, hstu_collate_fn])
def test_legacy_padding_can_reproduce_published_label_shift(collate):
    batch = collate([SHORT, LONG], max_seq_len=4, legacy_padding=True)
    assert batch["input_ids"][0].tolist() == [0, 0, 11, 12]
    assert batch["targets"][0].tolist() == [0, 11, 12, 13]


@pytest.mark.parametrize(
    "model_cls,collate",
    [
        (SASRec, sasrec_eval_collate_fn),
        (HSTU, hstu_eval_collate_fn),
    ],
)
def test_last_only_matches_full_and_is_batch_invariant(model_cls, collate):
    torch.manual_seed(123)
    options = {"loss_type": "ce"} if model_cls is SASRec else {}
    model = model_cls(
        num_items=30, max_seq_len=6, embed_dim=8, num_heads=2, num_blocks=1, dropout=0.0, **options
    )
    model.eval()
    outputs = []
    for samples in ([SHORT], [SHORT, LONG]):
        batch = collate(samples, max_seq_len=6)
        batch.pop("targets")
        full, _ = model(**batch)
        last, _ = model(**batch, last_only=True)
        torch.testing.assert_close(last, full[:, -1])
        outputs.append(last[0])
    torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-5)


def test_sasrec_ce_returns_projected_logits_used_in_loss():
    model = SASRec(30, max_seq_len=6, embed_dim=8, num_heads=2, num_blocks=1, loss_type="ce")
    batch = sasrec_collate_fn([SHORT, LONG])
    logits, loss = model(**batch)
    loss.backward(inputs=[logits])
    assert logits.grad is not None
    assert logits.grad[batch["input_ids"] == 0].eq(0).all()


def test_sasrec_rejects_unknown_loss_instead_of_reporting_it_as_ce():
    with pytest.raises(ValueError, match="loss_type"):
        SASRec(30, loss_type="sampled_softmax")


@pytest.mark.parametrize("legacy", [True, False])
def test_sasrec_position_ids_match_the_selected_protocol(legacy):
    model = SASRec(
        30,
        max_seq_len=6,
        embed_dim=8,
        num_heads=2,
        num_blocks=1,
        loss_type="ce",
        legacy_padding=legacy,
    )
    recorded = []
    handle = model.position_embedding.register_forward_pre_hook(
        lambda _m, args: recorded.append(args[0].tolist())
    )
    model(sasrec_eval_collate_fn([SHORT])["input_ids"], last_only=True)
    handle.remove()
    assert recorded == [[0, 1] if legacy else [4, 5]]


@pytest.mark.parametrize("cls", [AmazonSASRecDataset, AmazonHSTUDataset])
@pytest.mark.parametrize("protocol", ["leave_one_out", "global_temporal"])
def test_shared_splits_match_standalone_dataset(tmp_path, cls, protocol):
    raw = tmp_path / "raw" / "beauty"
    raw.mkdir(parents=True)
    path = raw / "reviews_Beauty_5.json.gz"
    with gzip.open(path, "wt") as out:
        for i in range(12):
            out.write(
                json.dumps({"asin": f"a{i}", "reviewerID": f"u{i % 2}", "unixReviewTime": i}) + "\n"
            )
    options = dict(
        root=str(tmp_path),
        split="beauty",
        evaluation_protocol=protocol,
        temporal_train_ratio=0.5,
        temporal_valid_ratio=0.25,
        max_seq_len=3,
    )
    train = cls(train_test_split="train", **options)
    expected = [cls(train_test_split=s, **options) for s in ["valid", "test"]]
    path.unlink()
    for phase, other in zip(["valid", "test"], expected):
        view = train.for_split(phase)
        assert view.item_id_mapping is train.item_id_mapping
        assert view.samples == other.samples
        assert view.protocol_info == other.protocol_info
        assert view[0]["target"] == other[0]["target"]
    assert train.train_test_split == "train"
    assert train[0]["history"][0] > 0


@pytest.mark.parametrize("protocol", ["leave_one_out", "global_temporal"])
def test_onerec_uses_one_catalog_for_all_splits(tmp_path, monkeypatch, protocol):
    from types import SimpleNamespace

    import numpy as np

    from genrec.data import amazon_onerec
    from genrec.models.rqkmeans import RqKmeans
    from genrec.modules.metrics import SemanticIdItemMapper

    raw = tmp_path / "raw" / "beauty"
    raw.mkdir(parents=True)
    reviews = raw / "reviews_Beauty_5.json.gz"
    with gzip.open(reviews, "wt") as out:
        for i in range(12):
            out.write(
                json.dumps({"asin": f"a{i}", "reviewerID": f"u{i % 2}", "unixReviewTime": i}) + "\n"
            )
    with gzip.open(raw / "meta_Beauty.json.gz", "wt") as out:
        for i in range(12):
            out.write(json.dumps({"asin": f"a{i}", "title": f"item {i}"}) + "\n")

    calls = []

    class Quantizer:
        def assign(self, embeddings):
            calls.append("assign")
            return SimpleNamespace(sem_ids=np.arange(len(embeddings)).reshape(-1, 1) % 3)

    monkeypatch.setattr(
        amazon_onerec,
        "AmazonItemDataset",
        lambda **kwargs: SimpleNamespace(embeddings=np.zeros((12, 2))),
    )
    monkeypatch.setattr(RqKmeans, "load", lambda _: Quantizer())
    train = amazon_onerec.AmazonOneRecSFTDataset(
        root=str(tmp_path),
        split="beauty",
        max_seq_len=2,
        evaluation_protocol=protocol,
        temporal_train_ratio=0.5,
        temporal_valid_ratio=0.25,
        tokenizer_type="rqkmeans",
        rqkmeans_n_layers=1,
        enabled_tasks=["sidsft"],
    )
    legacy = train.sequences
    reviews.unlink()
    valid, test = train.for_split("valid"), train.for_split("test")
    assert calls == ["assign"]
    assert train.sem_ids_list is valid.sem_ids_list is test.sem_ids_list
    assert train.item_embeddings is valid.item_embeddings is test.item_embeddings
    assert train.samples is not valid.samples and valid.samples is not test.samples
    assert train.item_id_mapping["a0"] == 0
    assert train.training_sequences() == [row[:-2] for row in legacy]
    assert SemanticIdItemMapper.from_dataset(train).sid_to_item == (
        SemanticIdItemMapper.from_sequences(train.sem_ids_list, legacy).sid_to_item
    )
    for ds, held_out in [(valid, 1), (test, 0)]:
        expected = [seq[:-held_out] if held_out else seq for seq in ds.sequences]
        assert [(s["history"], s["target"]) for s in ds.samples] == [
            (seq[-3:-1], seq[-1]) for seq in expected
        ]
    assert [(s["history"], s["target"]) for s in train.samples] == [
        (seq[max(i - 2, 0) : i], seq[i])
        for seq in train.training_sequences()
        for i in range(1, len(seq))
    ]


def test_prompt_datasets_keep_model_specific_task_order_and_isolate_rng():
    from genrec.data.amazon_lcrec import AmazonLCRecDataset
    from genrec.data.amazon_onerec import AmazonOneRecSFTDataset
    from genrec.data.evaluation_protocol import prepare_protocol_sequences

    interactions = prepare_protocol_sequences({"u": [(i, i) for i in range(6)]})
    for cls, task, order in [
        (AmazonLCRecDataset, "seqrec", ["seqrec"] * 3 + ["fusionseqrec"] * 3),
        (AmazonOneRecSFTDataset, "sidsft", ["sidsft", "fusionseqrec"] * 3),
    ]:
        dataset = object.__new__(cls)
        dataset.interactions = interactions
        dataset.evaluation_protocol = interactions.info.protocol
        dataset._max_seq_len = 2
        dataset.enabled_tasks = {task, "fusionseqrec"}
        dataset.task_sample_weights = {"fusionseqrec": 1.0}
        dataset.sem_ids_list = [[i, 1] for i in range(6)]
        before = random.getstate()
        train = dataset.for_split("train")
        valid = train.for_split("valid")
        assert random.getstate() == before
        assert [row["task"] for row in train.samples] == order
        assert valid.samples == [{"task": task, "history": [2, 3], "target": 4}]
        assert valid._history_to_tokens([2, 3]) == "1. <C0_2><C1_1>, 2. <C0_3><C1_1>"


def test_lazy_eval_loaders_reuse_test_view_across_batch_sizes():
    from genrec.trainers.loaders import SequenceEvalLoaders

    opened = []

    class Source:
        def for_split(self, phase):
            opened.append(phase)
            return list(range(5))

    factory = SequenceEvalLoaders(Source(), None, {}, list, 2, 0, max_samples=3)
    assert not opened
    assert len(factory.valid().dataset) == 3
    assert opened == ["valid"]
    standard = factory.test()
    graph = factory.test(batch_size=1)
    assert standard.dataset is graph.dataset
    assert (len(standard), len(graph)) == (2, 3)
    assert opened == ["valid", "test"]


@pytest.mark.parametrize(
    "model,objective,legacy",
    [
        ("sasrec", "ce", False),
        ("sasrec", "bce", True),
        ("hstu", "ce", True),
        ("hstu", "sampled_softmax", False),
    ],
)
def test_sequence_trainer_selects_before_test_and_reports_protocol(
    tmp_path,
    monkeypatch,
    model,
    objective,
    legacy,
):
    from accelerate import Accelerator

    from genrec.trainers import hstu_trainer, sasrec_trainer

    raw = tmp_path / "raw" / "beauty"
    raw.mkdir(parents=True)
    with gzip.open(raw / "reviews_Beauty_5.json.gz", "wt") as stream:
        for user, length in enumerate((5, 7)):
            for i in range(length):
                row = {"asin": f"{user}_{i}", "reviewerID": f"u{user}", "unixReviewTime": i}
                stream.write(json.dumps(row) + "\n")

    trainer, dataset = {
        "sasrec": (sasrec_trainer, AmazonSASRecDataset),
        "hstu": (hstu_trainer, AmazonHSTUDataset),
    }[model]
    out = tmp_path / "run"
    opened = []
    original = dataset.for_split

    def record(self, phase):
        if phase == "test":
            assert (out / "checkpoint_best.pt").is_file()
        opened.append(phase)
        return original(self, phase)

    monkeypatch.setattr(dataset, "for_split", record)
    monkeypatch.setattr(trainer, "setup_accelerator", lambda **kw: Accelerator(cpu=True))
    trainer.train(
        dataset_folder=str(tmp_path),
        save_dir_root=str(out),
        loss_type=objective,
        legacy_padding=legacy,
        max_seq_len=5,
        embed_dim=8,
        num_heads=2,
        num_blocks=1,
        batch_size=2,
        epochs=1,
        eval_every_epoch=4,
        eval_batch_size=2,
        save_every_epoch=1,
        amp=False,
        num_workers=0,
        wandb_logging=False,
    )
    assert opened == ["valid", "test"]
    result = json.loads((out / "results.json").read_text())
    assert result["config"]["sequence_supervision"] == (
        "legacy_padding" if legacy else "real_pairs_v1"
    )
    assert result["config"]["loss_type"] == objective
    assert result["extra"]["best_epoch"] == 0
    assert result["extra"]["best_step"] == 1
    assert 0 <= result["metrics"]["Recall@10"] <= 1
