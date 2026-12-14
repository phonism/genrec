"""Prompt assignment, provenance and strict replay tests. Most run without torch."""

import copy
import json
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from genrec.data.eval_prompts import EvaluationPrompts, matched_eval_manifest, recorded_test_loader
from genrec.modules.metrics import SemanticIdItemMapper
from scripts.aggregate_results import group
from scripts.audit_onerec_pairs import (
    MATCH,
    METRICS,
    analyze,
    archive_records,
    pair_records,
    raw_pair,
    run_records,
    suffix_ablation,
)

TEMPLATES = ("past {}", "user {}", "seen {}", "purchases {}", "suggest {}")


class Samples:
    split = "beauty"
    evaluation_protocol = "leave_one_out"
    sem_ids_list = [[0], [0], [1]]
    item_id_mapping = {"X": 0, "Y": 1, "Z": 2}
    max_seq_len = 20
    eval_prompts = EvaluationPrompts(TEMPLATES)

    def __init__(self, phase, n=10):
        self.train_test_split = phase
        self.users = [f"example-{i}" for i in range(n)]
        self.samples = list(self.eval_prompts.samples(self, "sidsft"))

    def last_transitions(self, length):
        for i, user in enumerate(self.users):
            yield user, [i % 3, 1][-length:], i % 2

    def __getitem__(self, index):
        sample = self.samples[index]
        return {
            "prompt": self.eval_prompts.templates[sample["template_id"]].format(sample["history"]),
            "target_item": sample["target"],
        }

    def __len__(self):
        return len(self.samples)


def make_manifest(valid=None, test=None, mapper=None):
    return matched_eval_manifest(
        valid or Samples("valid"),
        test or Samples("test"),
        mapper or SemanticIdItemMapper(Samples.sem_ids_list),
        beam_width=10,
        max_length=512,
    )


def test_stable_across_workers_and_order_and_independent_of_labels():
    policy = EvaluationPrompts(TEMPLATES)
    users = [f"x-{i}" for i in range(120)]
    state = random.getstate()

    def draw(seq, phase, spec=policy):
        return {uid: spec.assign(uid, "toys", phase, "global_temporal") for uid in seq}

    expected = draw(users, "valid")
    assert expected == draw(reversed(users), "valid")
    sharded = {k: v for i in range(4) for k, v in draw(users[i::4], "valid").items()}
    assert sharded == expected
    assert set(expected.values()) == set(range(len(TEMPLATES)))
    assert expected != draw(users, "test")
    assert expected != draw(users, "valid", replace(policy, seed=1))
    assert random.getstate() == state
    ds = Samples("valid")
    ds.last_transitions = lambda length: ((uid, [2], 2) for uid in ds.users)
    rekeyed = list(policy.samples(ds, "sidsft"))
    assert [row["template_id"] for row in ds.samples] == [row["template_id"] for row in rekeyed]
    # Cross-checked with shasum -a 256 over the compact JSON plus newline.
    assert [expected[uid] for uid in users[:5]] == [0, 1, 3, 0, 0]


@pytest.mark.parametrize("bad", [-1, 5, True, 1.0, "2"])
def test_template_bounds(bad):
    with pytest.raises(ValueError, match="index"):
        EvaluationPrompts(TEMPLATES, index=bad)


def test_fixed_index_sweep_and_invalid_policy():
    assert EvaluationPrompts(TEMPLATES, index=0).assign("user", "beauty", "valid", "p") == 0
    with pytest.raises(ValueError, match="seed"):
        EvaluationPrompts(TEMPLATES, seed=False)
    with pytest.raises(ValueError, match="at least"):
        EvaluationPrompts(())
    with pytest.raises(ValueError, match="valid and test"):
        EvaluationPrompts(TEMPLATES).assign("user", "beauty", "train", "p")


def test_manifest_tracks_truncation_target_prompt_catalog_and_decoding_without_pii():
    valid, test = Samples("valid"), Samples("test")
    first = make_manifest(valid, test)
    assert first == make_manifest()
    assert "example-" not in json.dumps(first)
    assert sum(first["valid"]["template_counts"]) == len(valid)
    test.samples = test.samples[:2]
    capped = make_manifest(valid, test)
    assert capped["test"]["n"] == 2
    assert first["valid"] == capped["valid"] and first["sha256"] != capped["sha256"]
    test.samples[0]["target"] = 1 - test.samples[0]["target"]
    assert make_manifest(valid, test)["sha256"] != capped["sha256"]
    test.samples[0]["target"] = 1 - test.samples[0]["target"]
    test.samples[0]["template_id"] = (test.samples[0]["template_id"] + 1) % 5
    assert make_manifest(valid, test)["sha256"] != capped["sha256"]
    alternate = SemanticIdItemMapper(Samples.sem_ids_list, {1: 500})
    assert first["catalog_sha256"] != make_manifest(mapper=alternate)["catalog_sha256"]
    with pytest.raises(ValueError, match="semantic IDs"):
        make_manifest(mapper=SemanticIdItemMapper([[1], [0], [1]]))
    test.eval_prompts = replace(test.eval_prompts, seed=7)
    with pytest.raises(ValueError, match="inconsistent"):
        make_manifest(valid, test)
    assert (
        matched_eval_manifest(SimpleNamespace(), None, None, beam_width=10, max_length=512) is None
    )


def test_test_loader_stays_lazy_and_manifest_matches_capped_order():
    valid, test = Samples("valid"), Samples("test")
    calls = []

    def limited(dataset):
        return SimpleNamespace(dataset=SimpleNamespace(dataset=dataset, indices=range(3)))

    def factory():
        calls.append(1)
        return limited(test)

    config = {}
    loader = recorded_test_loader(
        factory,
        limited(valid),
        SemanticIdItemMapper(Samples.sem_ids_list),
        config,
        beam_width=10,
        max_length=512,
        logger=SimpleNamespace(info=lambda *args: None),
    )
    assert not calls and not config
    assert loader().dataset.dataset is test and calls == [1]
    assert config["eval_prompts"] == make_manifest(Samples("valid", 3), Samples("test", 3))
    assert len(test.samples) == len(valid.samples) == 10


@pytest.mark.parametrize("model", ["onerec_sft", "onerec_grpo", "lcrec"])
def test_grouping_does_not_mix_prompt_or_sample_draws(model):
    base = {"model": model, "split": "beauty"}
    manifest = make_manifest()
    rows = [base] + [
        {**base, "config": {"eval_prompts": m}}
        for m in [manifest, make_manifest(), make_manifest(test=Samples("test", 2))]
    ]
    assert sorted(map(len, group(rows).values())) == [1, 1, 2]


def test_archived_24_pairs_are_reproducible():
    records = archive_records()
    pairs = pair_records(records, legacy=True)
    summary = analyze(pairs, legacy=True)
    assert summary["all"]["n"] == 24
    assert summary["sft_fallback"]["n"] == 22
    assert summary["sft_fallback"]["Recall@10"]["equal"] == 1
    assert summary["sft_fallback"]["Recall@10"]["mean_abs_pp"] == pytest.approx(0.041469, abs=1e-6)
    assert summary["all"]["Recall@10"]["mean_pp"] == pytest.approx(0.036040, abs=1e-6)
    assert summary["if_fallback_delta_were_zero_pp"]["Recall@10"] == pytest.approx(
        0.016313, abs=1e-6
    )
    with pytest.raises(ValueError, match="duplicate"):
        pair_records(records + [records[-1]], legacy=True)
    with pytest.raises(ValueError, match="incomplete"):
        pair_records(records[:-1], legacy=True)


def test_suffix_ablation_is_separate_and_seed_matched():
    records = archive_records()
    extra = archive_records(suffix_only=True)
    report = suffix_ablation(records, extra)
    assert report["summary"]["n"] == 3
    assert report["summary"]["Recall@10"]["positive"] == 3
    assert report["summary"]["Recall@10"]["mean_pp"] == pytest.approx(0.688637, abs=1e-6)
    with pytest.raises(ValueError, match="per seed"):
        suffix_ablation(records, extra[:2] + [extra[0]])
    extra[0]["source"] = "unknown"
    with pytest.raises(ValueError, match="different source"):
        suffix_ablation(records, extra)


def run_pair():
    base = {
        "split": "beauty",
        "seed": 42,
        "git_sha": "abcdeff",
        "source_bundle": "sample.tar.gz",
        "source_bundle_sha256": "0" * 64,
        "metrics": dict.fromkeys(METRICS, 0.25),
        "config": {
            **dict.fromkeys(MATCH, 1),
            "evaluation_protocol": "leave_one_out",
            "seed": 42,
            "save_dir_root": "out/sft",
            "eval_beam_width": 10,
            "max_length": 512,
            "eval_prompts": make_manifest(),
        },
        "extra": {
            "evaluation_level": "item",
            "sid_resolution": "most_popular_training_only",
            "sid_reference_metrics": {"Recall@10": 0.5},
            "best_valid_recall@10": 0.7,
            "best_epoch": 0,
        },
        "model": "onerec_sft",
    }
    grpo = copy.deepcopy(base)
    grpo["model"] = "onerec_grpo"
    grpo["config"].update(
        sft_checkpoint_path="out/sft/checkpoint_best",
        epochs=2,
        eval_every_epoch=1,
        reward_type="exact",
        temperature=1.0,
        num_generations=8,
        use_beam_search=False,
    )
    grpo["extra"].update(
        test_policy="one_shot_after_validation_selection",
        best_epoch=-1,
        validation_candidates=[{"epoch": i, "Recall@10": 0.7} for i in (-1, 0, 1)],
    )
    return base, grpo


def test_new_results_require_replayed_baseline_and_strict_selection(tmp_path):
    sft, rl = run_pair()
    for row in (sft, rl):
        path = tmp_path / row["model"]
        path.mkdir()
        (path / "results.json").write_text(json.dumps(row))
    pairs = pair_records(run_records([tmp_path]), legacy=False)
    assert len(pairs) == 1 and pairs[0]["grpo_epoch"] == -1
    rl["metrics"]["Recall@1"] = 0.249
    with pytest.raises(ValueError, match="same-policy"):
        raw_pair(sft, rl)
    rl["extra"]["best_epoch"] = 1
    with pytest.raises(ValueError, match="strict"):
        raw_pair(sft, rl)
    rl["extra"]["validation_candidates"][-1]["Recall@10"] = 0.8
    rl["extra"]["best_valid_recall@10"] = 0.8
    assert raw_pair(sft, rl)["sft_valid"] == 0.7
    rl["extra"]["validation_candidates"][0]["Recall@10"] = 0.6
    with pytest.raises(ValueError, match="starting policy"):
        raw_pair(sft, rl)


@pytest.mark.parametrize(
    "path,value,error",
    [
        (("config", "sft_checkpoint_path"), "other", "checkpoint path"),
        (("config", "eval_prompts"), None, "unmatched"),
        (("config", "eval_beam_width"), 20, "eval_beam_width"),
        (("config", "max_eval_samples"), 9, "max_eval_samples"),
        (("extra", "validation_candidates"), [], "incomplete validation"),
        (("metrics", "Recall@1"), float("nan"), "score"),
        (("extra", "evaluation_level"), "sid", "evaluation_level"),
    ],
)
def test_refuse_unmatched_results(path, value, error):
    sft, rl = run_pair()
    rl[path[0]][path[1]] = value
    with pytest.raises(ValueError, match=error):
        raw_pair(sft, rl)


def test_partial_or_malformed_manifests_do_not_pass():
    sft, rl = run_pair()
    sft["config"]["eval_prompts"]["test"]["n"] += 1
    with pytest.raises(ValueError, match="digest"):
        raw_pair(sft, rl)


@pytest.mark.parametrize("name", ["onerec", "lcrec"])
def test_adapter_replays_frozen_rows_and_preserves_random_training(name, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("gin")
    from genrec.data.amazon_lcrec import PROMPT_TEMPLATES, AmazonLCRecDataset
    from genrec.data.amazon_onerec import ONEREC_PROMPT_TEMPLATES, AmazonOneRecSFTDataset

    if name == "onerec":
        cls, task, templates = AmazonOneRecSFTDataset, "sidsft", ONEREC_PROMPT_TEMPLATES["sidsft"]
    else:
        cls, task, templates = AmazonLCRecDataset, "seqrec", PROMPT_TEMPLATES["seqrec"]
    ds = cls.__new__(cls)
    ds.train_test_split = "valid"
    ds._max_seq_len = 2
    ds.history_sep, ds.add_prefix, ds.n_codebooks = ", ", False, 1
    ds.split, ds.evaluation_protocol = "beauty", "leave_one_out"
    ds.eval_prompts = EvaluationPrompts(tuple(templates))
    ds.samples = []
    ds.user_ids = ["a", "b"]
    ds.visible_sequences = [[0, 1, 2], [1, 2, 0]]
    ds.sem_ids_list = [[0], [1], [2]]
    ds._generate_samples()
    first = [ds[i] for i in range(2)]
    assert [item["target_item"] for item in first] == [2, 0]
    choices = iter([templates[0], templates[1]])
    monkeypatch.setattr(random, "choice", lambda _: next(choices))
    assert [ds[1], ds[0]] == list(reversed(first))
    ds.train_test_split = "train"
    ds.samples = [{"task": task, "history": [0, 1], "target": 2}]
    assert ds[0]["prompt"] != ds[0]["prompt"]
