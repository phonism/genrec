"""Streaming coverage, exact IDs and the public CTR training entry point."""

import json
import pickle

import pytest

from genrec.core.data import partition_rows


def test_balanced_rank_ranges_cover_the_global_prefix_once():
    for count in range(35):
        for size in range(1, 9):
            intervals = [partition_rows(count, rank, size) for rank in range(size)]
            assert [i for lo, hi in intervals for i in range(lo, hi)] == list(range(count))
            lengths = [hi - lo for lo, hi in intervals]
            assert max(lengths) - min(lengths) <= 1


@pytest.fixture
def parquet_files(tmp_path):
    pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    feature_map = {
        "labels": ["label"],
        "features": [
            {"I1": {"type": "numeric"}},
            {"C1": {"type": "categorical", "vocab_size": 50, "padding_idx": 0}},
            {"C2": {"type": "categorical", "vocab_size": 5, "padding_idx": 0}},
        ],
    }
    (tmp_path / "feature_map.json").write_text(json.dumps(feature_map))
    paths = []
    for part, phase in enumerate(("train", "valid", "test")):
        indices = list(range(part * 11, part * 11 + 11))
        path = tmp_path / f"{phase}.parquet"
        paths.append(path)
        pq.write_table(
            pa.table(
                {
                    "I1": [i / 100 for i in indices],
                    "C1": indices,
                    "C2": [i % 4 for i in indices],
                    "label": [i % 2 for i in indices],
                }
            ),
            path,
            row_group_size=3,
        )
    return paths, feature_map


def test_spawn_workers_respect_global_max_rows_and_cross_file_boundaries(parquet_files):
    from genrec.core.data import StreamingParquetRankingDataset
    from genrec.trainers.loaders import make_dataloader

    paths, feature_map = parquet_files
    all_ids = []
    for rank in range(2):
        stream = StreamingParquetRankingDataset(
            paths,
            feature_map,
            batch_size=3,
            max_rows=17,
            rank=rank,
            world_size=2,
        )
        restored = pickle.loads(pickle.dumps(stream))
        assert restored.num_rows == 17
        loader = make_dataloader(
            restored, batch_size=None, num_workers=2, multiprocessing_context="spawn"
        )
        batches = list(loader)
        assert len(batches) == len(stream)
        all_ids.extend(i for batch in batches for i in batch["features"]["C1"].tolist())
    assert sorted(all_ids) == list(range(17))


@pytest.mark.parametrize("limit,ranks", [(1, 3), (4, 3), (7, 3), (11, 2), (12, 4), (17, 3)])
def test_even_shards_have_equal_shapes_and_mask_only_duplicate_rows(parquet_files, limit, ranks):
    from genrec.data.streaming_ranking import StreamingParquetRankingDataset

    paths, feature_map = parquet_files
    observed, shapes = [], set()
    for rank in range(ranks):
        batches = list(
            StreamingParquetRankingDataset(
                paths,
                feature_map,
                batch_size=2,
                max_rows=limit,
                rank=rank,
                world_size=ranks,
                even_batches=True,
            )
        )
        shapes.add(tuple(len(batch["labels"]) for batch in batches))
        for batch in batches:
            valid = batch["valid_rows"]
            observed.extend(batch["features"]["C1"][valid].tolist())
    assert len(shapes) == 1
    assert observed == list(range(limit))


@pytest.mark.parametrize("limit,ranks", [(1, 3), (4, 3), (7, 3), (11, 2), (12, 4), (17, 3)])
def test_distributed_stream_loss_weights_real_rows_including_empty_ranks(
    parquet_files,
    limit,
    ranks,
):
    from types import SimpleNamespace

    import torch

    from genrec.data.streaming_ranking import StreamingParquetRankingDataset
    from genrec.trainers.ranking_trainer import streaming_loss

    paths, feature_map = parquet_files
    accelerator = SimpleNamespace(num_processes=ranks, device=torch.device("cpu"))
    weight = torch.tensor(2.0, requires_grad=True)

    def model(features, labels):
        # The regularizer must also retain its coefficient after rank averaging.
        return None, (features["C1"].float() * weight - labels).square().mean() + weight.square()

    streams = [
        StreamingParquetRankingDataset(
            paths,
            feature_map,
            batch_size=2,
            max_rows=limit,
            rank=rank,
            world_size=ranks,
            even_batches=True,
        )
        for rank in range(ranks)
    ]
    for batches in zip(*streams):
        losses = [streaming_loss(model, batch, accelerator) for batch in batches]
        averaged = torch.stack(losses).mean()
        ids = torch.cat([b["features"]["C1"][b["valid_rows"]] for b in batches])
        labels = torch.cat([b["labels"][b["valid_rows"]] for b in batches])
        reference = model({"C1": ids}, labels)[1]
        assert all(b["global_rows"] == len(ids) for b in batches)
        torch.testing.assert_close(averaged, reference)
        torch.testing.assert_close(
            torch.autograd.grad(averaged, weight)[0],
            torch.autograd.grad(reference, weight)[0],
        )


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "column,value",
    [
        ("label", 2),
        ("label", 1.0 + 1e-10),
        ("C1", 1.0 + 1e-10),
        ("C1", None),
        ("C1", -1),
        ("I1", float("nan")),
    ],
)
def test_invalid_source_columns_fail_before_silent_casting(
    parquet_files, tmp_path, column, value, streaming
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from genrec.data.criteo_ranking import ranking_dataset

    paths, _ = parquet_files
    row = {"I1": [1.0], "C1": [1], "C2": [2], "label": [0]}
    row[column] = [value]
    pq.write_table(pa.table(row), paths[0])
    with pytest.raises(ValueError, match="binary|categorical|non-finite|null"):
        list(ranking_dataset(tmp_path, "train", streaming=streaming))


def test_signed_and_unsigned_shards_keep_exact_ids_in_one_batch(parquet_files):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from genrec.core.data import StreamingParquetRankingDataset

    paths, _ = parquet_files
    feature_map = {"features": {"C1": {"type": "categorical", "vocab_size": 2**54}}}
    ids = [2**53 + 1, 2**53 + 3]
    for path, value, dtype in zip(paths, ids, (pa.int64(), pa.uint64())):
        pq.write_table(pa.table({"C1": pa.array([value], type=dtype), "label": [1]}), path)
    stream = StreamingParquetRankingDataset(paths[:2], feature_map, batch_size=2)
    assert next(iter(stream))["features"]["C1"].tolist() == ids

    pq.write_table(pa.table({"C1": pa.array([2**63], type=pa.uint64()), "label": [1]}), paths[1])
    with pytest.raises(ValueError, match="int64"):
        next(iter(stream))


@pytest.mark.parametrize("streaming", [False, True])
def test_ranking_trainer_uses_single_reader_policy_and_deferred_test(
    parquet_files,
    tmp_path,
    monkeypatch,
    streaming,
):
    from genrec.trainers import ranking_trainer

    out = tmp_path / "run"
    calls = []
    original = ranking_trainer.ranking_dataset

    def record(*args, **kwargs):
        if args[1] == "test":
            assert (out / "checkpoint_best.pt").is_file()
        calls.append((args[1], kwargs["streaming"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(ranking_trainer, "ranking_dataset", record)
    ranking_trainer.train(
        dataset_folder=str(tmp_path),
        save_dir_root=str(out),
        streaming=streaming,
        batch_size=4,
        eval_batch_size=3,
        max_train_rows=8,
        max_eval_rows=7,
        num_workers=0,
        embedding_dim=4,
        token_num=3,
        token_dim=6,
        num_blocks=1,
        ffn_hidden=6,
        tokenizer_hidden=8,
        epochs=1,
        amp=False,
    )
    assert calls == [("train", streaming), ("valid", streaming), ("test", streaming)]
    payload = json.loads((out / "results.json").read_text())
    assert payload["config"]["train_samples"] == 8
    assert payload["config"]["test_samples"] == payload["config"]["valid_samples"] == 7
    assert 0 <= payload["metrics"]["AUC"] <= 1
