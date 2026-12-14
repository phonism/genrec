"""Compare two local full checkpoints on every validation prompt.

Run as python -m scripts.paired_prompt_sweep. No optimization, no test split,
one process. The two passes must have identical token IDs, masks and targets.
Only digests, counts and aggregate statistics are written.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
from functools import partial
from pathlib import Path

from genrec.core.prompt_sweep import compare_ranks
from genrec.data.eval_prompts import matched_eval_manifest
from genrec.modules.metrics import SemanticIdItemMapper


def checkpoint_digest(path):
    """Identify model/tokenizer bytes independently of the directory name."""
    files = sorted(
        f
        for f in path.iterdir()
        if f.is_file()
        and f.suffix
        in {
            ".safetensors",
            ".bin",
            ".json",
            ".txt",
            ".model",
            ".tiktoken",
        }
    )
    if (
        not (path / "config.json").is_file()
        or not (path / "tokenizer_config.json").is_file()
        or (path / "adapter_config.json").is_file()
        or not any(f.suffix in (".bin", ".safetensors") for f in files)
    ):
        raise ValueError(f"expected a local full model and tokenizer in {path}")
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.stat().st_size.to_bytes(8, "big"))
        with f.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


class BatchRanks:
    """Record first rank of the target after the trainer's item-level resolution."""

    def __init__(self):
        self.digest = hashlib.sha256()
        self.ranks = []

    def __call__(self, ids, attention, targets, predictions):
        import torch

        for tensor in (ids, attention, targets):
            self.digest.update(json.dumps(list(tensor.shape)).encode() + b"\0")
            self.digest.update(tensor.detach().cpu().numpy().astype("<i8", copy=False).tobytes())
        matches = predictions.eq(targets.unsqueeze(1))
        ranks = torch.where(matches.any(1), matches.long().argmax(1) + 1, 0)
        self.ranks.extend(ranks.cpu().tolist())


def read_config(args):
    """Use the same gin files as training. Refuse automatic downloads and regeneration."""
    import gin

    from genrec.data.amazon import DATASET_CONFIGS
    from genrec.data.amazon_lcrec import AmazonLCRecDataset
    from genrec.data.amazon_onerec import AmazonOneRecSFTDataset
    from genrec.modules.utils import expand_config_env
    from genrec.trainers import lcrec_trainer, onerec_sft_trainer

    is_one = args.family == "onerec"
    train = onerec_sft_trainer.train_sft if is_one else lcrec_trainer.train
    cls = AmazonOneRecSFTDataset if is_one else AmazonLCRecDataset

    def expand(text):
        return expand_config_env(text).replace("{split}", args.split)

    gin.parse_config(expand(args.config.read_text()))
    gin.parse_config([expand(binding) for binding in args.gin])
    params = gin.get_bindings(train)
    dataset_params = gin.get_bindings(cls)
    root = Path(params["dataset_folder"])
    raw = root / "raw" / args.split
    encoder = Path(dataset_params["encoder_model_name"]).name
    files = [raw / filename for filename in DATASET_CONFIGS[args.split].values()]
    files.append(root / "processed" / args.split / f"item_emb_{encoder}.parquet")
    kwargs = {
        "root": str(root),
        "split": args.split,
        "train_test_split": "valid",
        "max_seq_len": params["max_seq_len"],
        "max_text_len": params["max_text_len"],
        "evaluation_protocol": args.protocol,
        "eval_prompt_seed": args.prompt_seed,
        "eval_prompt_index": None,
    }
    if is_one:
        if dataset_params.get("tokenizer_type") != "rqkmeans":
            raise ValueError("OneRec sweep expects the Amazon RQ-KMeans recipe")
        files.append(Path(dataset_params["pretrained_rqkmeans_path"]))
    else:
        kwargs["pretrained_rqvae_path"] = params["pretrained_rqvae_path"]
        files.append(Path(kwargs["pretrained_rqvae_path"]))
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing local dataset/quantizer artifacts: {missing}")

    valid = cls(**kwargs)
    if args.limit:
        valid.samples = valid.samples[: args.limit]
    if not len(valid):
        raise ValueError("empty validation split")
    return valid, params


def sweep_checkpoint(model, valid, mapper, params, accelerator, family):
    """Score each query under every template, retaining local ranks only in memory."""
    from torch.utils.data import DataLoader

    from genrec.modules.prefix_trie import PrefixTrie
    from genrec.trainers.llm_evaluation import ConstrainedDecodingHelper, evaluate
    from genrec.trainers.llm_batches import lcrec_collate_fn, onerec_collate_fn

    if accelerator.num_processes != 1:
        raise ValueError("prompt sweep requires one process for aligned query order")
    if valid.train_test_split != "valid" or not len(valid):
        raise ValueError("the sweep requires a nonempty validation split")
    num = params["num_codebooks"]
    width = params["eval_beam_width"]
    size = params["codebook_size"]
    tokenizer = model.tokenizer
    helper = ConstrainedDecodingHelper(num, size, tokenizer)
    if (
        any(len(helper.allowed_tokens[c]) != size for c in range(num))
        or len(helper.all_codebook_tokens) != size * num
        or tokenizer.unk_token_id in helper.all_codebook_tokens
        or tokenizer.eos_token_id is None
        or tokenizer.pad_token_id is None
    ):
        raise ValueError("missing SID tokens in checkpoint tokenizer")
    if width < 10 or valid.n_codebooks != num:
        raise ValueError("expected beam >= 10 and matching codebook geometry")
    one = family == "onerec"
    prefix = PrefixTrie(valid.sem_ids_list, num, size, tokenizer) if one else None
    collate = partial(
        onerec_collate_fn if one else lcrec_collate_fn,
        tokenizer=tokenizer,
        max_length=params["max_length"],
        num_codebooks=num,
        is_eval=True,
    )
    model = accelerator.prepare(model)

    def capture(view):
        loader = DataLoader(
            view,
            batch_size=params["eval_batch_size"],
            shuffle=False,
            num_workers=0,
            collate_fn=collate,
        )
        collect = BatchRanks()
        _, metrics = evaluate(
            model,
            loader,
            accelerator,
            tokenizer,
            helper,
            num,
            beam_width=width,
            eval_tasks={"seqrec"},
            item_mapper=mapper,
            prefix_trie=prefix,
            on_seqrec_batch=collect,
        )
        if len(collect.ranks) != len(valid):
            raise ValueError("some validation queries were dropped or repeated")
        for k in (1, 5, 10):
            recall = sum(0 < r <= k for r in collect.ranks) / len(valid)
            if not math.isclose(metrics[f"Recall@{k}"], recall, rel_tol=0, abs_tol=1e-12):
                raise ValueError("captured ranks disagree with trainer metrics")
        return collect.ranks, collect.digest.hexdigest()

    # Mixed prompts change the longest padded sequence within a batch. Score
    # this layout explicitly instead of assuming invariance to left padding.
    mixed, mixed_digest = capture(valid)
    ranks, digests = [], []
    for index in range(len(valid.eval_prompts.templates)):
        view = copy.copy(valid)
        view.samples = [dict(row, template_id=index) for row in valid.samples]
        values, digest = capture(view)
        ranks.append(values)
        digests.append(digest)
    return ranks, digests, mixed, mixed_digest


def run(args):
    import torch
    from accelerate import Accelerator

    from genrec.models.lcrec import LCRec
    from genrec.models.onerec import OneRec

    accelerator = Accelerator(mixed_precision="no")
    if accelerator.num_processes != 1:
        raise ValueError("launch single-process validation only")
    paths = [args.baseline, args.candidate]
    hashes = [checkpoint_digest(p) for p in paths]
    valid, params = read_config(args)
    mapper = SemanticIdItemMapper.from_dataset(valid)
    manifest = matched_eval_manifest(
        valid, None, mapper, beam_width=params["eval_beam_width"], max_length=params["max_length"]
    )
    factory = OneRec if args.family == "onerec" else LCRec
    passes = []
    for path in paths:
        model = factory(pretrained_path=str(path))
        passes.append(sweep_checkpoint(model, valid, mapper, params, accelerator, args.family))
        del model
        accelerator.free_memory()
        gc.collect()
    (baseline, digests, a, a_digest), (candidate, other, b, b_digest) = passes
    if digests != other or a_digest != b_digest:
        raise ValueError("the checkpoint tokenizations, masks or targets differ")
    if hashes[0] == hashes[1] and (baseline != candidate or a != b):
        raise ValueError("same checkpoint replay produced different item ranks")
    assigned = [row["template_id"] for row in valid.samples]
    result = compare_ranks(baseline, candidate, assigned)
    direct = compare_ranks([a], [b], [0] * len(a))
    for key, row in result["metrics"].items():
        row["mixed_batch_delta_pp"] = direct["metrics"][key]["delta_pp"]
    return {
        "family": args.family,
        "phase": "valid",
        "limit": args.limit,
        "torch": str(torch.__version__),
        "device": str(accelerator.device),
        "eval_batch_size": params["eval_batch_size"],
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "gin_overrides_sha256": hashlib.sha256(json.dumps(args.gin).encode()).hexdigest(),
        "mixed_batch_input_sha256": a_digest,
        "baseline_batch_rank_changes": sum(a[i] != baseline[t][i] for i, t in enumerate(assigned)),
        "candidate_batch_rank_changes": sum(
            b[i] != candidate[t][i] for i, t in enumerate(assigned)
        ),
        "baseline_sha256": hashes[0],
        "candidate_sha256": hashes[1],
        "eval_prompts": manifest,
        "template_input_sha256": digests,
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["onerec", "lcrec"], required=True)
    parser.add_argument("--config", type=Path, required=True, help="SFT gin config")
    parser.add_argument("--gin", action="append", default=[])
    parser.add_argument("--split", choices=["beauty", "sports", "toys", "home"], required=True)
    parser.add_argument("--protocol", choices=["leave_one_out", "global_temporal"], required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--prompt-seed", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, default=0, help="First N queries for a smoke test, 0 for all"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0 or args.output.exists():
        parser.error("use a nonnegative limit and a new output file")
    result = run(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"Wrote validation sweep for {result['queries']} queries to {args.output}")


if __name__ == "__main__":
    main()
