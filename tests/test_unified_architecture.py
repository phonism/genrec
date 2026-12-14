"""Comprehensive verification for GenRec's unified core architecture.

Pure-Python contracts (lazy imports, splitting, registry, CLI, env expansion)
run even without PyTorch; model/engine/streaming/pipeline tests run whenever
PyTorch and optional dependencies are installed.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from genrec.cli import build_train_command, main as cli_main
from genrec.core.data import (
    CanonicalSequenceDataset,
    FLOAT32_MAX_EXACT_INT,
    split_interactions,
)
from genrec.core.model import TaskType, list_models


REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Lazy imports, registry, CLI, and config env-var expansion (pure Python)
# ---------------------------------------------------------------------------

def test_top_level_import_is_lazy_and_does_not_force_torch():
    code = (
        "import sys, genrec; "
        "from genrec.core.model import list_models; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly!'; "
        "assert len(list_models()) >= 15"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_model_registry_covers_all_task_domains_and_valid_configs():
    by_task = {task: list_models(task) for task in TaskType}
    assert all(len(specs) >= 2 for specs in by_task.values())
    for spec in list_models():
        assert (REPO_ROOT / spec.default_config).exists(), f"missing config for {spec.name}: {spec.default_config}"


def test_cli_list_and_dry_run_train(capsys):
    assert cli_main(["list", "--task", "generative"]) == 0
    out = capsys.readouterr().out
    assert "onerec" in out and "tiger" in out and "sasrec" not in out

    assert cli_main(["train", "sasrec", "--split", "beauty", "--gin", "train.epochs=2", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "genrec.trainers.sasrec_trainer" in out
    assert "config/sasrec/amazon.gin" in out
    assert "--split beauty" in out
    assert "train.epochs=2" in out

    cmd = build_train_command("rankmixer", split=None)
    assert cmd[1:4] == ["-m", "genrec.trainers.rankmixer_trainer", "config/rankmixer/criteo_x1.gin"]


def test_expand_config_env_supports_defaults_and_overrides(monkeypatch):
    pytest.importorskip("gin")
    pytest.importorskip("torch")
    from genrec.modules.utils import expand_config_env

    monkeypatch.setenv("GENREC_TEST_HUB", "/fast/models")
    monkeypatch.delenv("GENREC_MISSING_VAR", raising=False)
    text = 'A = "${GENREC_TEST_HUB}/qwen"\nB = "${GENREC_MISSING_VAR:-./fallback}"\nC = "${GENREC_MISSING_VAR}"'
    expanded = expand_config_env(text)
    assert 'A = "/fast/models/qwen"' in expanded
    assert 'B = "./fallback"' in expanded
    assert 'C = "${GENREC_MISSING_VAR}"' in expanded


# ---------------------------------------------------------------------------
# 2. Canonical data splitting & model-agnostic dataset (pure Python)
# ---------------------------------------------------------------------------

def test_split_interactions_leave_one_out_has_no_placeholders_or_leakage():
    users = {
        "u1": [(10, 1), (20, 2), (30, 3), (40, 4), (50, 5)],
        "u2": [(50, 9), (10, 6), (30, 8), (20, 7), (40, 10)],  # unsorted timestamps
    }
    splits = split_interactions(users, protocol="leave_one_out", min_seq_len=5)
    assert len(splits.train) == len(splits.valid) == len(splits.test) == 2

    u1_train = next(s for s in splits.train if s.user_id == "u1")
    u1_valid = next(s for s in splits.valid if s.user_id == "u1")
    u1_test = next(s for s in splits.test if s.user_id == "u1")
    assert u1_train.history == (1, 2) and u1_train.target == 3
    assert u1_valid.history == (1, 2, 3) and u1_valid.target == 4
    assert u1_test.history == (1, 2, 3, 4) and u1_test.target == 5

    u2_test = next(s for s in splits.test if s.user_id == "u2")
    assert u2_test.history == (6, 7, 8, 10) and u2_test.target == 9


def test_split_interactions_global_temporal_enforces_strict_time_cutoffs():
    users = {
        "u1": [(1, 10), (2, 11), (3, 12), (8, 13), (10, 14)],
        "u2": [(4, 20), (5, 21), (6, 22), (9, 23), (11, 24)],
    }
    splits = split_interactions(
        users, protocol="global_temporal", min_seq_len=5,
        temporal_train_ratio=0.5, temporal_valid_ratio=0.2,
    )
    assert splits.info.train_cutoff < splits.info.valid_cutoff
    for s in splits.train:
        assert s.target_timestamp <= splits.info.train_cutoff
    for s in splits.valid:
        assert splits.info.train_cutoff < s.target_timestamp <= splits.info.valid_cutoff
    for s in splits.test:
        assert s.target_timestamp > splits.info.valid_cutoff


def test_canonical_sequence_dataset_attaches_pluggable_semantic_ids():
    users = {"u1": [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]}
    splits = split_interactions(users, protocol="leave_one_out", min_seq_len=5)
    item_to_sid = {i: [i, i + 10] for i in range(1, 6)}
    ds = CanonicalSequenceDataset(splits.test, max_seq_len=2, item_to_sem_ids=item_to_sid)
    row = ds[0]
    assert row["history"] == [3, 4]
    assert row["target"] == 5
    assert row["history_sem_ids"] == [[3, 13], [4, 14]]
    assert row["target_sem_ids"] == [5, 15]


# ---------------------------------------------------------------------------
# 3. Streaming Parquet CTR dataset & int64 large-ID safety
# ---------------------------------------------------------------------------

def test_streaming_parquet_preserves_int64_ids_beyond_float32_limit(tmp_path):
    torch = pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from genrec.core.data import StreamingParquetRankingDataset
    from genrec.data.criteo_ranking import CriteoRankingDataset

    big_vocab = FLOAT32_MAX_EXACT_INT + 100
    id_a = FLOAT32_MAX_EXACT_INT + 1  # 16,777,217 -> rounds in float32!
    id_b = FLOAT32_MAX_EXACT_INT + 2  # 16,777,218
    fmap = {
        "labels": ["label"],
        "features": [
            {"I1": {"type": "numeric"}},
            {"C1": {"type": "categorical", "vocab_size": big_vocab, "padding_idx": 0}},
        ],
    }
    (tmp_path / "feature_map.json").write_text(json.dumps(fmap))
    pq.write_table(
        pa.table({"I1": [0.5, 1.5], "C1": [id_a, id_b], "label": [0, 1]}),
        tmp_path / "train.parquet",
    )

    # Legacy float32 stacked reader refuses silent truncation loudly
    with pytest.raises(ValueError, match="StreamingParquetRankingDataset"):
        CriteoRankingDataset(tmp_path, "train")

    # Streaming reader preserves exact int64 IDs
    stream_ds = StreamingParquetRankingDataset([tmp_path / "train.parquet"], fmap, batch_size=2)
    batches = list(stream_ds)
    assert len(batches) == 1
    assert batches[0]["features"]["C1"].dtype == torch.int64
    assert batches[0]["features"]["C1"].tolist() == [id_a, id_b]
    assert batches[0]["features"]["I1"].dtype == torch.float32


def test_streaming_parquet_multi_shard_and_rankmixer_wukong_forward(tmp_path):
    torch = pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from genrec.core.data import StreamingParquetRankingDataset
    from genrec.core.model import build_model

    fmap = {
        "labels": ["label"],
        "features": [
            {"I1": {"type": "numeric"}},
            {"C1": {"type": "categorical", "vocab_size": 10, "padding_idx": 0}},
            {"C2": {"type": "categorical", "vocab_size": 8, "padding_idx": 0}},
        ],
    }
    shards = []
    for idx in range(2):
        path = tmp_path / f"part_{idx}.parquet"
        pq.write_table(
            pa.table({"I1": [0.1, 0.2, 0.3], "C1": [1, 2, 3], "C2": [4, 5, 6], "label": [0, 1, 0]}),
            path,
        )
        shards.append(path)

    rank0 = list(StreamingParquetRankingDataset(shards, fmap, batch_size=2, rank=0, world_size=2))
    rank1 = list(StreamingParquetRankingDataset(shards, fmap, batch_size=2, rank=1, world_size=2))
    assert sum(len(b["labels"]) for b in rank0) == 3
    assert sum(len(b["labels"]) for b in rank1) == 3

    batch = rank0[0]
    for name, extra in [
        ("rankmixer", dict(embedding_dim=4, token_num=3, token_dim=6, num_blocks=1, ffn_hidden=6, tokenizer_hidden=8)),
        ("wukong", dict(embedding_dim=4, num_blocks=1, fmb_tokens=2, lcb_tokens=2, rank=2, fmb_hidden=(8,), head_hidden=(8,))),
    ]:
        model = build_model(name, feature_map=fmap, **extra)
        logits, loss = model(batch["features"], batch["labels"])
        assert logits.shape == (len(batch["labels"]), 1)
        assert torch.isfinite(loss)
        loss.backward()


# ---------------------------------------------------------------------------
# 4. Pluggable ItemTokenizer (RQ-KMeans torch backend + RQ-VAE adapter)
# ---------------------------------------------------------------------------

def test_rqkmeans_tokenizer_torch_backend_roundtrip_and_health(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from genrec.core.tokenizer import RqKmeansTokenizer, append_disambiguation_code

    rng = np.random.default_rng(7)
    embs = rng.normal(size=(40, 16)).astype(np.float32)

    tok = RqKmeansTokenizer(num_layers=2, codebook_size=8, backend="torch", max_iter=20, seed=7, device="cpu")
    tok.fit(embs)
    sids = tok.encode(embs)
    assert sids.shape == (40, 2)
    assert sids.min() >= 0 and sids.max() < 8

    recon = tok.decode(sids)
    assert recon.shape == embs.shape
    assert np.linalg.norm(embs - recon) < np.linalg.norm(embs)

    health = tok.health_report(sids)
    assert health.num_items == 40 and health.num_layers == 2
    assert 0.0 <= health.collision_rate <= 1.0

    ckpt = tmp_path / "rqkmeans.pt"
    tok.save(ckpt)
    loaded = RqKmeansTokenizer.load(ckpt)
    np.testing.assert_array_equal(loaded.encode(embs), sids)

    disamb, stats = append_disambiguation_code([[1, 2], [1, 2], [3, 4]], codebook_size=4)
    assert disamb.tolist() == [[1, 2, 0], [1, 2, 1], [3, 4, 0]]
    assert stats["collision_groups"] == 1


def test_rqvae_tokenizer_adapter_roundtrip(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from genrec.core.tokenizer import RqVaeTokenizer
    from genrec.models.rqvae import RqVae

    torch.manual_seed(0)
    rqvae = RqVae(
        input_dim=8, embed_dim=4, hidden_dims=[8], codebook_size=6,
        n_layers=2, codebook_kmeans_init=False,
    )
    tok = RqVaeTokenizer(rqvae, device="cpu", batch_size=8)
    embs = np.random.default_rng(1).normal(size=(16, 8)).astype(np.float32)
    sids = tok.encode(embs)
    assert sids.shape == (16, 2)

    path = tmp_path / "rqvae.pt"
    tok.save(path)
    fresh = RqVae(
        input_dim=8, embed_dim=4, hidden_dims=[8], codebook_size=6,
        n_layers=2, codebook_kmeans_init=False,
    )
    loaded = RqVaeTokenizer.load(path, model=fresh, device="cpu")
    np.testing.assert_array_equal(loaded.encode(embs), sids)


# ---------------------------------------------------------------------------
# 5. Dynamic CatalogTrie, Trie compat, and shared LLMCodebookMixin
# ---------------------------------------------------------------------------

def test_catalog_trie_dynamic_insert_remove_and_prompt_len_slicing():
    torch = pytest.importorskip("torch")
    from genrec.core.decoding import CatalogTrie
    from genrec.utils.generation_trie import Trie
    from tests.test_onerec_prefix import FakeTokenizer

    tok = FakeTokenizer()
    trie = CatalogTrie.from_semantic_ids([[1, 2], [1, 3]], num_codebooks=2, codebook_size=8, tokenizer=tok)
    c0_1 = tok("<C0_1>").input_ids[0]
    c0_4 = tok("<C0_4>").input_ids[0]
    c1_2 = tok("<C1_2>").input_ids[0]
    c1_3 = tok("<C1_3>").input_ids[0]
    c1_5 = tok("<C1_5>").input_ids[0]

    # Prompt-agnostic O(1) prefix slicing (works with any language / no "### Response:" marker)
    cb = trie.get_prefix_allowed_tokens_fn(prompt_len=3)
    assert cb(0, torch.tensor([101, 102, 103])) == [c0_1]
    assert set(cb(0, torch.tensor([101, 102, 103, c0_1]))) == {c1_2, c1_3}

    # Live catalog insert & remove
    assert trie.insert_semantic_id([4, 5])
    assert set(trie.allowed_token_ids(())) == {c0_1, c0_4}
    assert trie.allowed_token_ids((c0_4,)) == [c1_5]

    assert trie.remove_semantic_id([4, 5])
    assert trie.allowed_token_ids(()) == [c0_1]

    # Legacy GRAM Trie wrapper parity
    gram_trie = Trie([[10, 20], [10, 30]])
    assert len(gram_trie) == 2
    assert set(gram_trie.get([10])) == {20, 30}
    reloaded = Trie.load_from_dict(gram_trie.trie_dict)
    assert set(reloaded.get([10])) == {20, 30}


def test_llm_codebook_mixin_unifies_lcrec_and_onerec_and_batches_tokens():
    torch = pytest.importorskip("torch")
    from genrec.models.lcrec import LCRec
    from genrec.models.onerec import OneRec

    class CountingTokenizer:
        def __init__(self):
            self.vocab = ["<pad>", "<eos>"]
            self.calls = 0
            self.eos_token_id = 1

        def add_special_tokens(self, mapping):
            self.calls += 1
            tokens = mapping["additional_special_tokens"]
            self.vocab.extend(tokens)
            return len(tokens)

        def __len__(self):
            return len(self.vocab)

    class DummyBackbone:
        def __init__(self):
            self.config = SimpleNamespace(vocab_size=2)
            self.resized = None

        def resize_token_embeddings(self, n, mean_resizing=False):
            del mean_resizing
            self.resized = n

    for cls in (LCRec, OneRec):
        obj = cls.__new__(cls)
        torch.nn.Module.__init__(obj)
        obj.tokenizer = CountingTokenizer()
        obj.model = DummyBackbone()
        added = obj.add_codebook_tokens(num_codebooks=3, codebook_size=16)
        assert added == 48
        assert obj.tokenizer.calls == 1, "add_codebook_tokens must be O(N) batched, not O(N^2) looped"
        assert obj.model.resized == 50
        assert obj.model.config.vocab_size == 50


# ---------------------------------------------------------------------------
# 6. Unified Evaluators & TrainerEngine (end-to-end train + resume + test)
# ---------------------------------------------------------------------------

def test_topk_evaluator_matches_naive_reference_exactly():
    torch = pytest.importorskip("torch")
    from genrec.core.engine import TopKEvaluator

    targets = torch.tensor([5, 2, 9, 4])
    preds = torch.tensor([
        [5, 1, 2, 3, 4],  # rank 0 -> R@1=1, R@5=1, NDCG=1.0, MRR=1.0
        [1, 3, 2, 4, 5],  # rank 2 -> R@1=0, R@5=1, NDCG=1/log2(4)=0.5, MRR=1/3
        [1, 2, 3, 4, 5],  # miss   -> R@1=0, R@5=0, NDCG=0, MRR=1/2501
        [8, 4, 1, 2, 3],  # rank 1 -> R@1=0, R@5=1, NDCG=1/log2(3), MRR=1/2
    ])
    ev = TopKEvaluator(ks=(1, 5), compute_mrr=True, mrr_cutoff=2500)
    ev.update(targets, preds)
    m = ev.compute()
    assert m["Recall@1"] == pytest.approx(0.25)
    assert m["Recall@5"] == pytest.approx(0.75)
    assert m["NDCG@1"] == pytest.approx(0.25)
    assert m["NDCG@5"] == pytest.approx((1.0 + 0.5 + 0.0 + 1.0 / math.log2(3.0)) / 4.0)
    assert m["MRR"] == pytest.approx((1.0 + 1.0 / 3.0 + 1.0 / 2501.0 + 0.5) / 4.0)


def test_trainer_engine_end_to_end_sasrec_and_resume(tmp_path):
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator
    from torch.utils.data import DataLoader
    from genrec.core.engine import TrainConfig, TrainerEngine
    from genrec.data.amazon_sasrec import sasrec_collate_fn, sasrec_eval_collate_fn
    from genrec.models.sasrec import SASRec
    from genrec.modules.utils import setup_logger
    from genrec.trainers.sasrec_trainer import evaluate as sasrec_evaluate

    torch.manual_seed(42)
    users = {
        f"u{u}": [(t, ((u + t) % 12) + 1) for t in range(1, 7)]
        for u in range(24)
    }
    splits = split_interactions(users, protocol="leave_one_out", min_seq_len=5)
    train_ds = CanonicalSequenceDataset(splits.train, max_seq_len=6)
    valid_ds = CanonicalSequenceDataset(splits.valid, max_seq_len=6)
    test_ds = CanonicalSequenceDataset(splits.test, max_seq_len=6)

    train_dl = DataLoader(train_ds, batch_size=8, shuffle=False, collate_fn=lambda b: sasrec_collate_fn(b, max_seq_len=6))
    valid_dl = DataLoader(valid_ds, batch_size=8, shuffle=False, collate_fn=lambda b: sasrec_eval_collate_fn(b, max_seq_len=6))
    test_dl = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=lambda b: sasrec_eval_collate_fn(b, max_seq_len=6))

    model = SASRec(num_items=12, max_seq_len=6, embed_dim=16, num_heads=2, num_blocks=1, ffn_dim=32, dropout=0.0, loss_type="ce")
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    acc = Accelerator(cpu=True)
    logger = setup_logger(str(tmp_path / "run1"), name="test_engine_sasrec")

    cfg = TrainConfig(
        model_name="sasrec", split="synthetic", save_dir=str(tmp_path / "run1"),
        epochs=2, batch_size=8, eval_batch_size=8, patience=5, monitor_metric="Recall@10",
    )
    engine = TrainerEngine(cfg, acc, logger)
    res = engine.fit(
        model=model, optimizer=opt, train_loader=train_dl, valid_loader=valid_dl, test_loader=test_dl,
        train_step_fn=lambda m, b: m(b["input_ids"], b["targets"])[1],
        eval_fn=sasrec_evaluate,
        results_extra={"evaluation_level": "item"},
    )
    assert res.best_epoch >= 0
    assert res.best_checkpoint is not None and res.best_checkpoint.exists()
    assert res.test_metrics is not None and "Recall@10" in res.test_metrics
    assert (tmp_path / "run1" / "results.json").exists()
    assert (tmp_path / "run1" / "metrics-by-epoch.json").exists()
    assert (tmp_path / "run1" / "progress.json").exists()

    # Resume for 1 additional epoch from atomic checkpoint
    model2 = SASRec(num_items=12, max_seq_len=6, embed_dim=16, num_heads=2, num_blocks=1, ffn_dim=32, dropout=0.0, loss_type="ce")
    opt2 = torch.optim.Adam(model2.parameters(), lr=1e-2)
    cfg2 = TrainConfig(
        model_name="sasrec", split="synthetic", save_dir=str(tmp_path / "run2"),
        resume_from=str(res.best_checkpoint), epochs=res.best_epoch + 2,
        batch_size=8, eval_batch_size=8, patience=5, monitor_metric="Recall@10",
    )
    res2 = TrainerEngine(cfg2, acc, logger).fit(
        model=model2, optimizer=opt2, train_loader=train_dl, valid_loader=valid_dl, test_loader=test_dl,
        train_step_fn=lambda m, b: m(b["input_ids"], b["targets"])[1],
        eval_fn=sasrec_evaluate,
    )
    assert len(res2.history) == 1


# ---------------------------------------------------------------------------
# 7. Industrial GenerativeRecPipeline with live item registration
# ---------------------------------------------------------------------------

def test_generative_pipeline_live_item_onboarding_and_delisting():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from genrec.core.decoding import CatalogTrie
    from genrec.core.pipeline import GenerativeRecPipeline
    from genrec.core.tokenizer import RqKmeansTokenizer
    from genrec.modules.metrics import SemanticIdItemMapper
    from tests.test_lcrec_constrained_beam import decoding_tables, make_model
    from tests.test_onerec_prefix import FakeTokenizer

    # Fit a tiny 2-layer, 4-code tokenizer on synthetic item embeddings
    rng = np.random.default_rng(123)
    embs = rng.normal(size=(8, 6)).astype(np.float32)
    item_tok = RqKmeansTokenizer(num_layers=2, codebook_size=4, backend="torch", max_iter=15, seed=123, device="cpu").fit(embs)
    initial_sids = item_tok.encode(embs).tolist()

    llm_tok = FakeTokenizer()
    trie = CatalogTrie.from_semantic_ids(initial_sids, num_codebooks=2, codebook_size=4, tokenizer=llm_tok)
    mapper = SemanticIdItemMapper(initial_sids)
    pos_mask, code_map = decoding_tables()
    model = make_model()

    pipeline = GenerativeRecPipeline(
        model=model, tokenizer=item_tok, trie=trie, item_mapper=mapper,
        position_mask=pos_mask, code_map=code_map,
    )
    res = pipeline.recommend(torch.ones(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.long), topk=2, beam_width=2)
    assert res.item_ids.shape == (2, 2)
    assert (res.item_ids >= 0).all()

    # Register a brand-new cold-start item live with high popularity so it wins its bucket
    new_emb = item_tok.decode(np.array([[3, 3]]))[0]
    assigned_sid = pipeline.register_item(item_id=999, embedding=new_emb, popularity=10_000)
    assert assigned_sid == (3, 3)

    # FixedPreferenceLM prefers [3, 3] above all else -> item 999 must now rank #1 immediately!
    res_after = pipeline.recommend(torch.ones(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.long), topk=2, beam_width=2)
    assert int(res_after.item_ids[0, 0].item()) == 999

    # Delist item 999 -> no longer returned as #1
    assert pipeline.remove_item(999)
    res_removed = pipeline.recommend(torch.ones(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.long), topk=2, beam_width=2)
    assert 999 not in res_removed.item_ids[0].tolist()


def test_migrated_trainers_hstu_fuxi_and_streaming_ranking_engine(tmp_path):
    torch = pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from accelerate import Accelerator
    from torch.utils.data import DataLoader
    import genrec.models as models_pkg
    from genrec.core.data import StreamingParquetRankingDataset
    from genrec.core.engine import TrainConfig, TrainerEngine
    from genrec.data.amazon_hstu import hstu_collate_fn, hstu_eval_collate_fn
    from genrec.models.fuxi_alpha import FuXiAlpha
    from genrec.models.hstu import HSTU
    from genrec.models.rankmixer import RankMixer
    from genrec.modules.utils import setup_logger
    from genrec.trainers.fuxi_alpha_trainer import evaluate as fuxi_evaluate
    from genrec.trainers.hstu_trainer import evaluate as hstu_evaluate
    from genrec.trainers.ranking_trainer import evaluate as ranking_evaluate

    # Verify previously missing top-level model exports exist in genrec.models.__all__
    for expected in ("OneRec", "RPGModel", "NoteLLM", "RqKmeans", "SASRec", "HSTU", "FuXiAlpha", "RankMixer", "Wukong"):
        assert expected in models_pkg.__all__

    # 1. Migrated HSTU evaluate + TrainerEngine
    torch.manual_seed(0)
    users = {f"u{u}": [(t * 10, ((u + t) % 10) + 1) for t in range(1, 7)] for u in range(16)}
    splits = split_interactions(users, protocol="leave_one_out", min_seq_len=5)
    h_train = DataLoader(CanonicalSequenceDataset(splits.train, max_seq_len=6), batch_size=8, collate_fn=lambda b: hstu_collate_fn(b, 6))
    h_valid = DataLoader(CanonicalSequenceDataset(splits.valid, max_seq_len=6), batch_size=8, collate_fn=lambda b: hstu_eval_collate_fn(b, 6))
    hstu = HSTU(num_items=10, max_seq_len=6, embed_dim=16, num_heads=2, num_blocks=1, dropout=0.0)
    acc = Accelerator(cpu=True)
    logger = setup_logger(str(tmp_path / "hstu"), name="test_hstu_engine")
    res_h = TrainerEngine(
        TrainConfig(model_name="hstu", split="syn", save_dir=str(tmp_path / "hstu"), epochs=2, batch_size=8, eval_batch_size=8),
        acc, logger,
    ).fit(
        model=hstu, optimizer=torch.optim.Adam(hstu.parameters(), lr=1e-2),
        train_loader=h_train, valid_loader=h_valid, test_loader=h_valid,
        train_step_fn=lambda m, b: m(b["input_ids"], b["timestamps"], b["targets"])[1],
        eval_fn=lambda m, dl, a: hstu_evaluate(m, dl, a, use_temporal_bias=True),
    )
    assert res_h.test_metrics is not None and "Recall@10" in res_h.test_metrics

    # 2. Migrated FuXi evaluate (exact history filtering + MRR@2500)
    fuxi = FuXiAlpha(3, max_seq_len=2, max_output_len=1, embed_dim=4, num_blocks=1)
    fuxi_batch = {
        "input_ids": torch.tensor([[1, 2, 0], [1, 2, 0]]),
        "timestamps": torch.tensor([[10, 20, 30], [10, 20, 30]]),
        "target_items": torch.tensor([1, 3]),
    }
    cpu = SimpleNamespace(device=torch.device("cpu"), gather_for_metrics=lambda values: values)
    fm = fuxi_evaluate(fuxi, [fuxi_batch], cpu, torch.tensor([1, 2, 3]))
    assert fm["Recall@1"] == fm["Recall@10"] == fm["NDCG@10"] == 0.5
    assert fm["MRR"] == pytest.approx((1.0 + 1.0 / 2501.0) / 2.0)

    # 3. Migrated Ranking evaluate + TrainerEngine over StreamingParquetRankingDataset
    fmap = {
        "labels": ["label"],
        "features": [
            {"I1": {"type": "numeric"}},
            {"C1": {"type": "categorical", "vocab_size": 10, "padding_idx": 0}},
            {"C2": {"type": "categorical", "vocab_size": 8, "padding_idx": 0}},
        ],
    }
    pq_path = tmp_path / "ctr.parquet"
    pq.write_table(
        pa.table({
            "I1": [0.1, 0.9, 0.2, 0.8, 0.15, 0.85, 0.3, 0.7],
            "C1": [1, 2, 1, 2, 3, 4, 3, 4],
            "C2": [1, 2, 2, 1, 3, 4, 4, 3],
            "label": [0, 1, 0, 1, 0, 1, 0, 1],
        }),
        pq_path,
    )
    stream_loader = DataLoader(StreamingParquetRankingDataset([pq_path], fmap, batch_size=4), batch_size=None)
    rm = RankMixer(fmap, embedding_dim=4, token_num=3, token_dim=6, num_blocks=1, ffn_hidden=6, tokenizer_hidden=8)
    logger_r = setup_logger(str(tmp_path / "ctr"), name="test_ctr_engine")
    res_r = TrainerEngine(
        TrainConfig(
            model_name="rankmixer", split="syn", save_dir=str(tmp_path / "ctr"),
            epochs=2, batch_size=4, eval_batch_size=4,
            monitor_metric="logloss", monitor_mode="min", patience=5,
        ),
        acc, logger_r,
    ).fit(
        model=rm, optimizer=torch.optim.Adam(rm.parameters(), lr=1e-2),
        train_loader=stream_loader, valid_loader=stream_loader, test_loader=stream_loader,
        train_step_fn=lambda m, b: m(b["features"], b["labels"])[1],
        eval_fn=ranking_evaluate,
    )
    assert res_r.test_metrics is not None and 0.0 <= res_r.test_metrics["AUC"] <= 1.0
    assert res_r.test_metrics["logloss"] > 0.0


def test_trainer_engine_step_budget_custom_checkpoint_and_deferred_test(tmp_path):
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator
    from torch.utils.data import DataLoader, TensorDataset
    from genrec.core.engine import TrainConfig, TrainerEngine

    torch.manual_seed(0)
    x = torch.randn(16, 4)
    y = torch.randn(16, 1)
    train_dl = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    valid_dl = DataLoader(TensorDataset(x[:4], y[:4]), batch_size=2, shuffle=False)

    model = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)

    events = []
    test_factory_calls = [0]
    saved_state = {}

    def save_ckpt(tag, epoch, mdl, meta):
        events.append((tag, epoch, meta["global_step"]))
        if tag == "best":
            saved_state["w"] = mdl.weight.detach().clone()
            path = tmp_path / "custom_best.pt"
            torch.save(mdl.state_dict(), path)
            return path
        return None

    def load_best(mdl):
        events.append(("load_best", -1, -1))
        mdl.load_state_dict(torch.load(tmp_path / "custom_best.pt", weights_only=False))

    def test_factory():
        test_factory_calls[0] += 1
        assert ("load_best", -1, -1) in events  # Must only build test AFTER best reload
        return valid_dl

    eval_scores = iter([0.2, 0.8, 0.5])

    def eval_fn(mdl, dl, acc):
        return {"Recall@10": next(eval_scores)}

    cfg = TrainConfig(
        model_name="step_test",
        split="syn",
        save_dir=str(tmp_path / "run"),
        epochs=1,
        max_steps=5,
        max_train_batches=2,
        batch_size=2,
        eval_batch_size=2,
        eval_every_steps=3,
        save_every_steps=3,
        save_final=True,
        patience=10,
        monitor_metric="Recall@10",
        monitor_mode="max",
        scheduler_step_on="step",
    )
    engine = TrainerEngine(cfg, Accelerator(cpu=True), logging.getLogger("test_step"))
    res = engine.fit(
        model=model,
        optimizer=opt,
        train_loader=train_dl,
        valid_loader=valid_dl,
        test_loader_factory=test_factory,
        train_step_fn=lambda m, b: torch.nn.functional.mse_loss(m(b[0]), b[1]),
        eval_fn=eval_fn,
        scheduler=sched,
        save_checkpoint_fn=save_ckpt,
        load_best_fn=load_best,
        results_extra_fn=lambda: {"evaluation_level": "item", "custom_tag": "ok"},
    )

    assert test_factory_calls[0] == 1
    assert res.best_step == 5
    assert any(tag == "best" for tag, _, _ in events)
    assert any(tag == "latest" for tag, _, _ in events)
    assert any(tag == "final" for tag, _, _ in events)
    # 5 optimizer steps -> lr = 0.1 * 0.9**5
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1 * (0.9 ** 5), rel=1e-5)
    payload = json.loads((tmp_path / "run" / "results.json").read_text())
    assert payload["extra"]["custom_tag"] == "ok"
    assert payload["extra"]["best_step"] == 5


def test_migrated_rpg_trainer_evaluate_and_engine_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator
    from genrec.core.engine import TrainConfig, TrainerEngine, atomic_torch_save
    from genrec.models.rpg import RPGModel
    from genrec.trainers.rpg_trainer import evaluate as rpg_evaluate

    torch.manual_seed(7)
    n_items, n_codebook, codebook_size = 16, 4, 8
    item_id2tokens = torch.zeros(n_items, n_codebook, dtype=torch.long)
    for item_id in range(1, n_items):
        item_id2tokens[item_id] = torch.tensor(
            [((item_id + c) % codebook_size) + c * codebook_size + 1 for c in range(n_codebook)]
        )

    model = RPGModel(
        n_items=n_items,
        n_codebook=n_codebook,
        codebook_size=codebook_size,
        item_id2tokens=item_id2tokens,
        n_embd=16,
        n_layer=1,
        n_head=2,
        n_inner=32,
        max_seq_len=6,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        num_beams=4,
        n_edges=3,
        propagation_steps=1,
    )
    train_batches = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 0, 0, 0], [2, 3, 4, 5, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]]),
            "labels": torch.tensor([[2, 3, 4, -100, -100, -100], [3, 4, 5, 6, -100, -100]]),
        }
    ]
    eval_batches = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 0, 0, 0], [2, 3, 4, 0, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]]),
            "seq_lens": torch.tensor([3, 3]),
            "labels": torch.tensor([[4], [5]]),
        }
    ]
    acc = Accelerator(cpu=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    best_path = tmp_path / "rpg" / "best_model.pt"

    engine = TrainerEngine(
        TrainConfig(
            model_name="rpg", split="syn", save_dir=str(tmp_path / "rpg"),
            epochs=2, batch_size=2, eval_batch_size=2,
            monitor_metric="NDCG@10", monitor_mode="max",
            scheduler_step_on="step", patience=5,
        ),
        acc,
        logging.getLogger("test_rpg"),
    )
    res = engine.fit(
        model=model,
        optimizer=opt,
        train_loader=train_batches,
        valid_loader=eval_batches,
        test_loader=eval_batches,
        train_step_fn=lambda m, b: m(b["input_ids"], b["attention_mask"], labels=b["labels"])["loss"],
        eval_fn=rpg_evaluate,
        save_checkpoint_fn=lambda tag, ep, m, meta: atomic_torch_save(m.state_dict(), best_path) if tag == "best" else None,
        load_best_fn=lambda m: m.load_state_dict(torch.load(best_path, weights_only=False)),
        results_extra={"evaluation_level": "item"},
    )
    assert best_path.exists()
    assert res.test_metrics is not None and "NDCG@10" in res.test_metrics
    assert (tmp_path / "rpg" / "results.json").exists()


def test_migrated_tiger_and_cobra_trainers_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils.data import Dataset
    from genrec.data.schemas import SeqData
    from genrec.trainers import cobra_trainer, tiger_trainer

    # 1) Real tiger_trainer.train with a tiny synthetic SeqData dataset
    sem_ids = [[i % 4, (i // 4) % 4, (i * 3) % 4] for i in range(8)]
    sequences = [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7]]

    class _FakeTigerDataset(Dataset):
        evaluation_protocol = "leave_one_out"

        def __init__(self, root, train_test_split="train", max_seq_len=4, pretrained_rqvae_path=None):
            self.sem_ids_list = sem_ids
            self.raw_sem_ids_list = sem_ids
            self.sequences = sequences
            self.samples = [
                SeqData(
                    user_id=u,
                    item_ids=sem_ids[seq[0]] + sem_ids[seq[1]],
                    target_ids=sem_ids[seq[2]],
                    target_item=seq[2],
                )
                for u, seq in enumerate(sequences)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]

    tiger_dir = tmp_path / "tiger_out"
    tiger_trainer.train(
        num_workers=0,
        epochs=1,
        max_steps=2,
        batch_size=2,
        infer_batch_size=2,
        learning_rate=1e-3,
        save_dir_root=str(tiger_dir),
        dataset=_FakeTigerDataset,
        wandb_logging=False,
        num_layers=1,
        num_decoder_layers=1,
        d_model=16,
        d_ff=32,
        num_heads=2,
        d_kv=8,
        codebook_size=4,
        sem_id_dim=3,
        max_seq_len=4,
        beam_size=2,
        eval_every_steps=2,
        save_training_state_every_steps=2,
        lr_schedule="cosine",
        num_warmup_steps=1,
    )
    assert (tiger_dir / "best_model.pt").exists()
    assert (tiger_dir / "latest_training_state.pt").exists()
    assert (tiger_dir / "results.json").exists()
    tiger_res = json.loads((tiger_dir / "results.json").read_text())
    assert tiger_res["extra"]["evaluation_level"] == "item"
    assert tiger_res["extra"]["best_step"] == 2
    assert "Recall@10" in tiger_res["metrics"]

    # 2) Real cobra_trainer.train with a tiny synthetic light-encoder dataset
    cobra_sem_ids = [[i % 8, (i // 2) % 8, (i * 3) % 8] for i in range(12)]
    cobra_sequences = [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7]]

    class _FakeTokenizer:
        def __call__(self, texts, padding="max_length", truncation=True, max_length=6, return_tensors="pt"):
            rows = [[1, (len(t) % 10) + 2, 3, 0, 0, 0][:max_length] for t in texts]
            return {"input_ids": torch.tensor(rows, dtype=torch.long)}

    class _FakeCobraDataset(Dataset):
        evaluation_protocol = "leave_one_out"

        def __init__(self, root, train_test_split="train", max_seq_len=4, pretrained_rqvae_path=None):
            self.sem_ids_list = cobra_sem_ids
            self.item_texts = {i: f"item_{i}" for i in range(len(cobra_sem_ids))}
            self.tokenizer = _FakeTokenizer()
            self.max_text_len = 6
            self.samples = [
                {
                    "input_ids": [c for item in seq[:2] for c in cobra_sem_ids[item]],
                    "history_item_ids": list(seq[:2]),
                    "encoder_input_ids": torch.tensor([[1, 2, 3, 0, 0, 0], [1, 3, 4, 0, 0, 0]], dtype=torch.long),
                    "target_sem_ids": list(cobra_sem_ids[seq[2]]),
                    "target_encoder_input_ids": torch.tensor([[1, 4, 5, 0, 0, 0]], dtype=torch.long),
                    "target_item": seq[2],
                }
                for seq in cobra_sequences
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]

    cobra_dir = tmp_path / "cobra_out"
    cobra_trainer.train(
        num_workers=0,
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        save_dir_root=str(cobra_dir),
        dataset=_FakeCobraDataset,
        wandb_logging=False,
        max_train_batches=2,
        save_every_epoch=1,
        eval_valid_every_epoch=1,
        do_eval=True,
        encoder_n_layers=1,
        encoder_hidden_dim=16,
        encoder_num_heads=2,
        encoder_vocab_size=32,
        id_vocab_size=8,
        n_codebooks=3,
        d_model=16,
        max_len=64,
        decoder_n_layers=1,
        decoder_num_heads=2,
        encoder_type="light",
        num_warmup_steps=1,
        max_seq_len=4,
        eval_n_beam=2,
    )
    assert (cobra_dir / "best_model.pt").exists()
    assert (cobra_dir / "checkpoint_final.pt").exists()
    assert (cobra_dir / "results.json").exists()
    cobra_res = json.loads((cobra_dir / "results.json").read_text())
    assert cobra_res["extra"]["evaluation_level"] == "item"
    assert "sparse_only_metrics" in cobra_res["extra"]
    assert "Recall@10" in cobra_res["metrics"]


def test_migrated_lcrec_and_onerec_sft_helpers_and_engine_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator
    from genrec.core.decoding import CatalogTrie, LLMCodebookMixin
    from genrec.core.engine import TrainConfig, TrainerEngine
    from genrec.modules.metrics import SemanticIdItemMapper
    from genrec.trainers.lcrec_trainer import (
        ConstrainedDecodingHelper,
        lcrec_collate_fn,
        make_hf_checkpoint_callbacks,
    )
    from genrec.trainers.onerec_sft_trainer import evaluate_onerec, onerec_collate_fn

    class _MiniTok:
        def __init__(self):
            self.vocab = {"<pad>": 0, "<eos>": 1, "###": 2, "Response:": 3, "hi": 4}
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.eos_token = "<eos>"
            self.unk_token_id = None
            self.padding_side = "right"

        def __len__(self):
            return len(self.vocab)

        def convert_tokens_to_ids(self, tok):
            return self.vocab.get(tok, -1)

        def add_special_tokens(self, d):
            added = 0
            for t in d.get("additional_special_tokens", []):
                if t not in self.vocab:
                    self.vocab[t] = len(self.vocab)
                    added += 1
            return added

        def __call__(self, texts, padding=False, truncation=False, max_length=64, return_tensors=None, add_special_tokens=True):
            single = isinstance(texts, str)
            items = [texts] if single else list(texts)
            rows = [[self.vocab.get(tok, 4) for tok in s.split()] or [4] for s in items]
            if padding:
                ml = max(len(r) for r in rows)
                if self.padding_side == "left":
                    attn = [[0] * (ml - len(r)) + [1] * len(r) for r in rows]
                    rows = [[0] * (ml - len(r)) + r for r in rows]
                else:
                    attn = [[1] * len(r) + [0] * (ml - len(r)) for r in rows]
                    rows = [r + [0] * (ml - len(r)) for r in rows]
            else:
                attn = [[1] * len(r) for r in rows]
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor(rows, dtype=torch.long),
                    "attention_mask": torch.tensor(attn, dtype=torch.long),
                }
            return SimpleNamespace(input_ids=rows[0] if single else rows)

        def save_pretrained(self, save_dir):
            (Path(save_dir) / "tokenizer.json").write_text("{}\n")

    class _TinyCausalLM(torch.nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=vocab_size)
            self.embed = torch.nn.Embedding(vocab_size, 8)
            self.lm_head = torch.nn.Linear(8, vocab_size)

        def resize_token_embeddings(self, n, mean_resizing=False):
            self.embed = torch.nn.Embedding(n, 8)
            self.lm_head = torch.nn.Linear(8, n)
            self.config.vocab_size = n

        def forward(self, input_ids, attention_mask=None, labels=None, past_key_values=None, use_cache=False):
            h = self.embed(input_ids)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            if use_cache:
                kv = h.unsqueeze(1)  # [B, 1, S, D]
                if past_key_values is not None:
                    pk, pv = past_key_values[0]
                    kv = torch.cat([pk, kv], dim=2)
                cache = ((kv, kv),)
            else:
                cache = None
            return SimpleNamespace(logits=logits, loss=loss, past_key_values=cache)

        def save_pretrained(self, save_dir, **kwargs):
            (Path(save_dir) / "model.pt").write_bytes(b"ok")

    class _TinyLLMRec(LLMCodebookMixin, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokenizer = _MiniTok()
            self.model = _TinyCausalLM(len(self.tokenizer))

        def forward(self, input_ids, attention_mask=None, labels=None):
            return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    model = _TinyLLMRec()
    model.add_codebook_tokens(num_codebooks=2, codebook_size=3)
    helper = ConstrainedDecodingHelper(2, 3, model.tokenizer)
    assert helper.position_mask[0].sum().item() == 3
    assert helper.position_mask[1].sum().item() == 3
    assert helper.position_mask[2, model.tokenizer.eos_token_id].item() is True

    sem_ids = [[0, 1], [1, 2], [2, 0]]
    item_mapper = SemanticIdItemMapper.from_sequences(sem_ids, [[0, 1, 2]])
    trie = CatalogTrie.from_semantic_ids(sem_ids, num_codebooks=2, codebook_size=3, tokenizer=model.tokenizer)

    raw_samples = [
        {"prompt": "### Response:", "response": " <C0_0> <C1_1>", "task": "sidsft", "target_sem_ids": [0, 1], "target_item": 0},
        {"prompt": "### Response:", "response": " <C0_1> <C1_2>", "task": "title2sid", "target_sem_ids": [1, 2], "target_item": 1},
    ]
    train_batch = onerec_collate_fn(raw_samples, model.tokenizer, max_length=32, num_codebooks=2, is_eval=False)
    eval_batch = onerec_collate_fn(raw_samples, model.tokenizer, max_length=32, num_codebooks=2, is_eval=True)
    assert train_batch["tasks"] == ["seqrec", "item2index"]
    assert train_batch["original_tasks"] == ["sidsft", "title2sid"]
    assert lcrec_collate_fn(
        [{"prompt": "### Response:", "response": " <C0_0> <C1_1>", "task": "seqrec", "target_sem_ids": [0, 1], "target_item": 0}],
        model.tokenizer, max_length=32, num_codebooks=2, is_eval=False,
    )["labels"].shape[0] == 1

    acc = Accelerator(cpu=True)
    save_dir = tmp_path / "onerec_sft_run"
    logger = logging.getLogger("test_onerec_sft")
    save_ckpt, load_best = make_hf_checkpoint_callbacks(acc, str(save_dir), logger, fsdp_collective=True)
    eval_state = {}

    def eval_fn(mdl, dl, a):
        metrics, topk = evaluate_onerec(
            mdl, dl, a, model.tokenizer, helper, num_codebooks=2,
            beam_width=2, logger=logger, epoch=0,
            item_mapper=item_mapper, prefix_trie=trie,
        )
        eval_state["last"] = metrics
        return topk

    engine = TrainerEngine(
        TrainConfig(
            model_name="onerec_sft", split="syn", save_dir=str(save_dir),
            epochs=2, batch_size=2, eval_batch_size=2,
            save_every_epoch=1, save_final=True, patience=5,
            monitor_metric="Recall@10", monitor_mode="max",
            scheduler_step_on="step",
        ),
        acc,
        logger,
    )
    res = engine.fit(
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-2),
        train_loader=[train_batch],
        valid_loader=[eval_batch],
        test_loader=[eval_batch],
        train_step_fn=lambda m, b: m(b["input_ids"], b["attention_mask"], labels=b["labels"]).loss,
        eval_fn=eval_fn,
        save_checkpoint_fn=save_ckpt,
        load_best_fn=load_best,
        results_extra_fn=lambda: {
            "evaluation_level": "item",
            "sid_reference_metrics": dict(eval_state["last"].get("sid_topk", {})),
        },
    )
    assert res.test_metrics is not None and "Recall@10" in res.test_metrics
    assert (save_dir / "checkpoint_best" / "model.pt").exists()
    assert (save_dir / "checkpoint_final" / "model.pt").exists()
    assert (save_dir / "results.json").exists()


