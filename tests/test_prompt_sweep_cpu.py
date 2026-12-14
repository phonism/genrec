"""Offline integration through real gin, tiny local checkpoints and both evaluators."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def make_local_data(root, family):
    import numpy as np
    import pandas as pd
    import torch

    from genrec.data.amazon_records import DATASET_CONFIGS

    raw = root / "raw" / "beauty"
    cache = root / "processed" / "beauty"
    raw.mkdir(parents=True)
    cache.mkdir(parents=True)
    paths = DATASET_CONFIGS["beauty"]
    with (
        gzip.open(raw / paths["reviews"], "wt") as reviews,
        gzip.open(raw / paths["meta"], "wt") as meta,
    ):
        for item in range(12):
            meta.write(json.dumps(dict(asin=str(item), title=f"item{item}")) + "\n")
        for user, length in enumerate((12, 7, 9)):
            for t in range(length):
                reviews.write(
                    json.dumps(
                        dict(
                            asin=str((user + t) % 12),
                            reviewerID=f"visitor_{user}",
                            unixReviewTime=t,
                        )
                    )
                    + "\n"
                )
    vectors = np.eye(12, dtype="float32")
    pd.DataFrame({"embedding": list(vectors)}).to_parquet(cache / "item_emb_tiny.parquet")
    path = root / "quantizer.pt"
    if family == "onerec":
        from genrec.models.rqkmeans import RqKmeans

        quantizer = RqKmeans(n_layers=2, codebook_size=12)
        quantizer.centroids = [vectors, vectors]
        quantizer.save(str(path))
        bindings = [
            f'AmazonOneRecSFTDataset.pretrained_rqkmeans_path = "{path}"',
            "AmazonOneRecSFTDataset.rqkmeans_n_layers = 2",
            "AmazonOneRecSFTDataset.rqkmeans_codebook_size = 12",
        ]
    else:
        from genrec.models.rqvae import RqVae

        config = dict(
            input_dim=12,
            embed_dim=6,
            hidden_dims=[8],
            codebook_size=12,
            n_layers=2,
            n_cat_features=0,
            codebook_kmeans_init=False,
        )
        model = RqVae(**config)
        torch.save({"model": model.state_dict(), "model_config": config, "epoch": 1}, path)
        bindings = [
            f'train.pretrained_rqvae_path = "{path}"',
            "AmazonLCRecDataset.rqvae_n_layers = 2",
            "AmazonLCRecDataset.rqvae_codebook_size = 12",
            "AmazonLCRecDataset.rqvae_input_dim = 12",
            "AmazonLCRecDataset.rqvae_embed_dim = 6",
            "AmazonLCRecDataset.rqvae_hidden_dims = [8]",
        ]
    return bindings


def make_local_checkpoint(path, family):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    from genrec.data.amazon_lcrec import PROMPT_TEMPLATES
    from genrec.data.amazon_onerec import ONEREC_PROMPT_TEMPLATES

    bank = ONEREC_PROMPT_TEMPLATES["sidsft"] if family == "onerec" else PROMPT_TEMPLATES["seqrec"]
    vocabulary = ["[UNK]", "[PAD]", "[EOS]"] + sorted(set(" ".join(bank).split()))
    backend = Tokenizer(
        WordLevel({word: i for i, word in enumerate(vocabulary)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
        additional_special_tokens=[f"<C{c}_{j}>" for c in range(2) for j in range(12)],
    )
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tokenizer),
            n_positions=256,
            n_embd=16,
            n_layer=1,
            n_head=1,
            bos_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    )
    tokenizer.save_pretrained(path)
    model.save_pretrained(path)
    return len(bank)


@pytest.mark.parametrize("family", ["onerec", "lcrec"])
def test_identical_checkpoints_on_all_prompts(tmp_path, family):
    for module in ("gin", "torch", "transformers", "accelerate", "wandb", "pyarrow", "einops"):
        pytest.importorskip(module)
    import torch

    checkpoint = tmp_path / "model"
    result = tmp_path / "sweep.json"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        bindings = make_local_data(tmp_path, family)
        n_templates = make_local_checkpoint(checkpoint, family)
    is_one = family == "onerec"
    recipe = "onerec/amazon/sft.gin" if is_one else "lcrec/amazon/lcrec.gin"
    train = "train_sft" if is_one else "train"
    cls = "AmazonOneRecSFTDataset" if is_one else "AmazonLCRecDataset"
    bindings.extend(
        [
            f'{cls}.encoder_model_name = "tiny"',
            f'{train}.dataset_folder = "{tmp_path}"',
            f"{train}.num_codebooks = 2",
            f"{train}.codebook_size = 12",
            f"{train}.eval_batch_size = 2",
        ]
    )
    command = [
        sys.executable,
        "-B",
        "-m",
        "scripts.paired_prompt_sweep",
        "--config",
        f"config/{recipe}",
        "--family",
        family,
        "--protocol",
        "leave_one_out",
        "--split",
        "beauty",
        "--baseline",
        str(checkpoint),
        "--candidate",
        str(checkpoint),
        "--output",
        str(result),
    ]
    for binding in bindings:
        command.extend(["--gin", binding])
    child = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
        env=dict(
            os.environ,
            ACCELERATE_USE_CPU="true",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_OFFLINE="1",
            WANDB_MODE="disabled",
            OMP_NUM_THREADS="1",
        ),
    )
    assert child.returncode == 0, child.stderr[-3000:]
    summary = json.loads(result.read_text())
    assert summary["phase"] == "valid" and summary["queries"] == 3
    assert "test" not in summary["eval_prompts"]
    assert "visitor_" not in result.read_text()
    assert summary["templates"] == n_templates
    assert len(set(summary["template_input_sha256"])) == n_templates
    assert summary["baseline_sha256"] == summary["candidate_sha256"]
    assert summary["baseline_batch_rank_changes"] == summary["candidate_batch_rank_changes"]
    assert len(summary["mixed_batch_input_sha256"]) == 64
    for metric in summary["metrics"].values():
        assert metric["delta_pp"] == metric["assigned_delta_pp"] == 0
        assert metric["paired_draw_sd_pp"] == metric["mixed_batch_delta_pp"] == 0
        assert metric["by_template_delta_pp"] == [0] * n_templates
