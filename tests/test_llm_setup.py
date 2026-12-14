"""Model construction must finish before token tables, optimizers and distributed wrappers."""

import json
import logging
from types import SimpleNamespace

import pytest

from genrec.trainers.llm_setup import build_codebook_model, make_hf_checkpoint_callbacks


def _options():
    return dict(
        accelerator=SimpleNamespace(is_main_process=True, state=SimpleNamespace()),
        logger=logging.getLogger(__name__),
        num_codebooks=2,
        codebook_size=3,
        eval_only=False,
        use_lora=False,
        lora_r=2,
        lora_alpha=4,
        lora_dropout=0.0,
    )


def test_full_checkpoint_is_the_only_backbone_loaded(tmp_path):
    calls = []

    class Wrapper:
        def __init__(self, pretrained_path):
            calls.append(("load", pretrained_path))

        def add_codebook_tokens(self, **kwargs):
            calls.append(("tokens", kwargs))

        def add_item_sep_token(self):
            calls.append(("sep",))

        def gradient_checkpointing_enable(self, **kwargs):
            calls.append(("grad",))

    opts = {**_options(), "eval_only": True, "add_item_separator": True}
    build_codebook_model(Wrapper, pretrained_path="base", checkpoint_path=tmp_path, **opts)
    assert calls == [
        ("load", tmp_path),
        ("tokens", {"num_codebooks": 2, "codebook_size": 3}),
        ("sep",),
    ]


@pytest.fixture
def tiny_checkpoint(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokenizer = Tokenizer(
        WordLevel(vocab={"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "next": 3}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    # Deliberately noncanonical order. A helper made from the base vocabulary
    # or an independent expansion would get the wrong ID for <C1_2>.
    tokenizer.add_special_tokens({"additional_special_tokens": ["<C1_2>", "<C0_1>"]})
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tokenizer),
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=2,
        )
    )
    directory = tmp_path / "tiny"
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return str(directory)


@pytest.mark.parametrize("entry", ["lcrec", "onerec_sft"])
def test_checkpoint_parameters_are_updated_by_actual_trainer(
    tmp_path,
    tiny_checkpoint,
    entry,
    monkeypatch,
):
    import torch
    from accelerate import Accelerator

    from genrec.core.engine import TrainerEngine
    from genrec.trainers import lcrec_trainer, onerec_sft_trainer

    module = lcrec_trainer if entry == "lcrec" else onerec_sft_trainer
    train = module.train if entry == "lcrec" else module.train_sft
    monkeypatch.setattr(module, "setup_accelerator", lambda **kwargs: Accelerator(cpu=True))

    class Dataset:
        evaluation_protocol = "leave_one_out"
        sem_ids_list = [[0, 1], [1, 2]]
        sequences = [[0, 1, 0, 1, 0]]

        def __init__(self, **kwargs):
            self.samples = [
                {
                    "prompt": "next ",
                    "response": "<C0_1><C1_2>",
                    "target_sem_ids": [1, 2],
                    "target_item": 1,
                    "task": "seqrec" if entry == "lcrec" else "sidsft",
                }
            ] * 2

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    verified = []

    def run_one_update(engine, *, model, optimizer, train_loader, train_step_fn, **kwargs):
        raw = engine.accelerator.unwrap_model(model)
        trainable = {id(p) for p in raw.parameters() if p.requires_grad}
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        assert trainable and trainable <= optimized
        assert raw.tokenizer.convert_tokens_to_ids("<C1_2>") == 4
        batch = next(iter(train_loader))
        assert 4 in batch["input_ids"][0].tolist()
        before = raw.model.get_input_embeddings().weight.detach().clone()
        model.train()
        loss = train_step_fn(model, batch)
        assert torch.isfinite(loss)
        engine.accelerator.backward(loss)
        optimizer.step()
        assert not torch.equal(before, raw.model.get_input_embeddings().weight)
        verified.append(True)

    monkeypatch.setattr(TrainerEngine, "fit", run_one_update)
    opts = {"warmup_steps": 0} if entry == "onerec_sft" else {}
    train(
        dataset=Dataset,
        save_dir_root=str(tmp_path / entry),
        num_workers=0,
        pretrained_path=str(tmp_path / "unused_base"),
        checkpoint_path=tiny_checkpoint,
        epochs=1,
        batch_size=2,
        eval_batch_size=2,
        gradient_accumulate_every=1,
        use_lora=False,
        num_codebooks=2,
        codebook_size=3,
        amp=False,
        warmup_ratio=0.0,
        **opts,
    )
    assert verified == [True]


def test_adapter_restores_expanded_vocabulary_before_trainable_parameters(
    tiny_checkpoint, tmp_path
):
    pytest.importorskip("peft")
    from genrec.models.onerec import OneRec

    opts = {**_options(), "use_lora": True, "add_item_separator": True}
    model = build_codebook_model(
        OneRec, pretrained_path=tiny_checkpoint, checkpoint_path=None, **opts
    )
    adapter = tmp_path / "adapter"
    model.save_pretrained(str(adapter))
    restored = build_codebook_model(
        OneRec,
        pretrained_path=tiny_checkpoint,
        checkpoint_path=str(adapter),
        **opts,
    )
    assert restored.tokenizer.get_vocab() == model.tokenizer.get_vocab()
    assert len(restored.tokenizer) == restored.model.get_input_embeddings().num_embeddings
    assert any("lora_" in name and p.requires_grad for name, p in restored.named_parameters())


def test_non_main_rank_can_restore_its_local_weights_without_a_full_export(tmp_path):
    torch = pytest.importorskip("torch")

    class LocalModel(torch.nn.Linear):
        def save_pretrained(self, path, **kwargs):
            assert not kwargs["is_main_process"] and kwargs["state_dict"] == {}

    model = LocalModel(2, 1)
    model.bias.requires_grad_(False)
    accelerator = SimpleNamespace(
        is_main_process=False,
        unwrap_model=lambda m: m,
        get_state_dict=lambda m: {},
        wait_for_everyone=lambda: None,
        save=lambda *args: None,
    )
    save, load = make_hf_checkpoint_callbacks(
        accelerator, str(tmp_path), logging.getLogger(__name__), fsdp_collective=True
    )
    with pytest.raises(RuntimeError, match="missing"):
        load(model)
    original = model.weight.detach().clone()
    save("best", 0, model, {"best_metric": 1.0, "global_step": 5})
    with torch.no_grad():
        model.weight.add_(2.0)
    save("final", 1, model, {"global_step": 10})
    load(model)
    torch.testing.assert_close(model.weight, original)


@pytest.mark.parametrize("mode", ["train", "train_no_eval", "eval_only"])
def test_clm_uses_selected_weights_and_opens_only_requested_splits(
    tiny_checkpoint,
    tmp_path,
    mode,
    monkeypatch,
):
    from accelerate import Accelerator

    from genrec.trainers import onerec_clm_trainer as trainer

    out = tmp_path / mode
    opened = []
    monkeypatch.setattr(trainer, "setup_accelerator", lambda **kwargs: Accelerator(cpu=True))

    class Dataset:
        evaluation_protocol = "leave_one_out"
        sem_ids_list = [[0, 1], [1, 2]]
        sequences = [[0, 1, 0, 1, 0]]

        def __init__(self, train_test_split, **kwargs):
            if train_test_split == "test":
                assert (out / "checkpoint_best" / "tokenizer_config.json").exists()
                assert (out / "checkpoint_final" / "tokenizer_config.json").exists()
            opened.append(train_test_split)
            self.samples = [{"item_seq": [0, 1, 0], "target": 1, "target_sem_ids": [1, 2]}] * 2

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    trainer.train_clm(
        dataset=Dataset,
        save_dir_root=str(out),
        num_workers=0,
        checkpoint_path=tiny_checkpoint,
        pretrained_path=str(tmp_path / "unused_base"),
        do_eval=mode != "train_no_eval",
        eval_only=mode == "eval_only",
        epochs=1,
        eval_every_epoch=5,
        batch_size=2,
        eval_batch_size=2,
        gradient_accumulate_every=1,
        use_lora=False,
        num_codebooks=2,
        codebook_size=3,
        eval_beam_width=2,
        amp=False,
        warmup_steps=0,
        max_eval_samples=1,
    )
    expected = {
        "train": ["train", "valid", "test"],
        "train_no_eval": ["train"],
        "eval_only": ["train", "valid"],
    }
    assert opened == expected[mode]
    assert (out / "checkpoint_final").is_dir() == (mode != "eval_only")
    assert (out / "results.json").is_file() == (mode == "train")
    if mode == "train":
        payload = json.loads((out / "results.json").read_text())
        assert payload["extra"]["best_epoch"] == 0
        assert payload["extra"]["test_policy"] == "one_shot_after_validation_selection"
        assert "Recall@10" in payload["extra"]["sid_reference_metrics"]


def test_registered_model_classes_are_importable():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from genrec import models
    from genrec.core.model import get_model_spec, list_models
    from genrec.models.notellm import Query2Embedding

    for spec in list_models():
        assert isinstance(spec.load_class(), type), spec.name
    assert get_model_spec("notellm").load_class() is models.NoteLLM is Query2Embedding


def test_generation_batches_restore_tokenizer_options_after_failure():
    pytest.importorskip("torch")
    from genrec.trainers.llm_batches import onerec_collate_fn, rl_collate_fn

    class Tokenizer:
        padding_side = truncation_side = "right"

        def __call__(self, *args, **kwargs):
            assert self.padding_side == "left"
            raise ValueError("invalid prompt")

    tokenizer = Tokenizer()
    row = {"prompt": "x", "response": "y", "task": "sidsft"}
    with pytest.raises(ValueError, match="invalid prompt"):
        onerec_collate_fn([row], tokenizer, is_eval=True)
    assert tokenizer.padding_side == tokenizer.truncation_side == "right"
    with pytest.raises(ValueError, match="invalid prompt"):
        rl_collate_fn([row], tokenizer)
    assert tokenizer.padding_side == tokenizer.truncation_side == "right"


def test_task_metrics_use_one_integer_reduction_for_all_tasks():
    torch = pytest.importorskip("torch")
    from genrec.trainers.llm_evaluation import sync_task_counts

    calls = []

    def reduce(tensor, reduction):
        calls.append(reduction)
        assert tensor.dtype == torch.long
        return tensor * 2

    acc = SimpleNamespace(num_processes=2, device="cpu", reduce=reduce)
    baseline = 2**24 + 1
    seqrec = {"correct": [baseline, 5], "total": baseline, "exact": 2}
    text = {"total": 8, "exact": 3}
    sync_task_counts(acc, seqrec, text)
    assert calls == ["sum"]
    assert seqrec == {"correct": [2 * baseline, 10], "total": 2 * baseline, "exact": 4}
    assert text == {"total": 16, "exact": 6}


def test_catalog_clm_and_instruction_decoding_share_one_vocabulary(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from genrec.modules.prefix_trie import PrefixTrie
    from genrec.trainers.llm_evaluation import ConstrainedDecodingHelper
    from genrec.trainers.onerec_clm_trainer import CLMTokenMapper

    class Tokenizer:
        pad_token_id, eos_token_id, unk_token_id = 0, 1, 2
        vocab = {"<C0_0>": 7, "<C0_1>": 6, "<C1_0>": 9, "<C1_1>": 8, "<|item_sep|>": 5}

        def __len__(self):
            return 10

        def convert_tokens_to_ids(self, token):
            return self.vocab.get(token, self.unk_token_id)

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[3, 4] if text == "### Response:" else [2])

    tokenizer = Tokenizer()
    trie = PrefixTrie([[0, 1], [1, 0]], 2, 2, tokenizer)
    for token in list(tokenizer.vocab):
        if token.startswith("<C"):
            monkeypatch.delitem(tokenizer.vocab, token)
    mapper = CLMTokenMapper(tokenizer, 2, 2, token_id_map=trie.token_id_map)
    helper = ConstrainedDecodingHelper(2, 2, tokenizer, token_id_map=trie.token_id_map)
    assert mapper.item_to_tokens([0, 1]) == trie.sem_ids_to_token_ids([0, 1]) == [7, 8]
    assert helper.code_map[0, 7] == 0 and helper.code_map[1, 8] == 1
    for prefix in (trie, helper):
        callback = prefix.get_prefix_allowed_tokens_fn()
        assert set(callback(0, torch.tensor([7, 8, 5]))) == {6, 7}
        assert set(callback(0, torch.tensor([3, 4, 7, 8, 3, 4]))) == {6, 7}
        assert set(
            prefix.get_prefix_allowed_tokens_fn(prompt_len=3)(0, torch.tensor([5, 7, 8]))
        ) == {6, 7}
    with pytest.raises(ValueError, match="missing codebook tokens"):
        ConstrainedDecodingHelper(2, 2, tokenizer)
    tokenizer.vocab.update({"<C0_0>": 7, "<C0_1>": 7})
    with pytest.raises(ValueError, match="duplicate codebook token"):
        ConstrainedDecodingHelper(2, 2, tokenizer)


def test_index_to_item_generation_is_free_text_with_a_separate_reference(
    tiny_checkpoint,
    monkeypatch,
):
    import torch
    from accelerate import Accelerator

    from genrec.models.lcrec import LCRec
    from genrec.modules.metrics import SemanticIdItemMapper
    from genrec.trainers.llm_batches import lcrec_collate_fn
    from genrec.trainers.llm_evaluation import ConstrainedDecodingHelper, evaluate

    model = LCRec(pretrained_path=tiny_checkpoint)
    model.add_codebook_tokens(num_codebooks=2, codebook_size=3)
    tok = model.tokenizer
    batch = lcrec_collate_fn(
        [{"task": "index2item", "prompt": "<C0_0>", "response": "next"}],
        tok,
        num_codebooks=2,
        is_eval=True,
    )
    expected = tok.convert_tokens_to_ids("next")
    assert expected not in batch["input_ids"]

    def generate(input_ids, **kwargs):
        assert "prefix_allowed_tokens_fn" not in kwargs
        return torch.cat([input_ids, input_ids.new_tensor([[expected]])], dim=1)

    monkeypatch.setattr(model.model, "generate", generate)
    metrics, _ = evaluate(
        model,
        [batch],
        Accelerator(cpu=True),
        tok,
        ConstrainedDecodingHelper(2, 3, tok),
        2,
        item_mapper=SemanticIdItemMapper([[0, 1]]),
    )
    assert metrics["index2item"] == {"total": 1, "exact": 1}


@pytest.mark.parametrize("use_lora,beta", [(False, 0.001), (True, 0), (True, 0.001)])
def test_grpo_keeps_sft_as_a_candidate_and_loads_test_after_selection(
    tmp_path,
    tiny_checkpoint,
    monkeypatch,
    use_lora,
    beta,
):
    if use_lora:
        pytest.importorskip("peft")
    from accelerate import Accelerator

    from genrec.models.onerec import OneRec
    from genrec.trainers import onerec_grpo_trainer as trainer

    base = OneRec(pretrained_path=tiny_checkpoint)
    base.add_codebook_tokens(num_codebooks=2, codebook_size=3)
    base.save_pretrained(str(tmp_path / "sft"))
    out = tmp_path / "grpo"
    opened = []
    monkeypatch.setattr(trainer, "setup_accelerator", lambda **kwargs: Accelerator(cpu=True))

    class Dataset:
        evaluation_protocol = "leave_one_out"
        sem_ids_list = [[0, 1], [1, 2]]
        sequences = [[0, 1, 0, 1, 0]]

        def __init__(self, train_test_split="train", **kwargs):
            if train_test_split == "test":
                assert (out / "checkpoint_final" / "tokenizer_config.json").exists()
            opened.append(train_test_split)
            self.samples = [
                {
                    "prompt": "next ### Response:",
                    "response": "<C0_1><C1_2>",
                    "target_sem_ids": [1, 2],
                    "target_item": 1,
                    "task": "sidsft",
                }
            ] * 2

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    trainer.train_grpo(
        rl_dataset=Dataset,
        eval_dataset=Dataset,
        save_dir_root=str(out),
        num_workers=0,
        epochs=1,
        batch_size=2,
        eval_batch_size=2,
        gradient_accumulate_every=1,
        sft_checkpoint_path=str(tmp_path / "sft"),
        num_generations=2,
        use_lora=use_lora,
        lora_r=2,
        lora_alpha=4,
        beta=beta,
        amp=False,
        num_codebooks=2,
        codebook_size=3,
        eval_beam_width=2,
        warmup_steps=0,
        save_every_epoch=0,
    )
    assert opened == ["train", "valid", "test"]
    assert (out / "checkpoint_final" / "adapter_config.json").exists() == use_lora
    result = json.loads((out / "results.json").read_text())
    # Both SID paths fit in the beam, so GRPO cannot improve over the SFT baseline.
    assert result["extra"]["best_epoch"] == -1
    assert result["metrics"]["Recall@10"] == 1.0
