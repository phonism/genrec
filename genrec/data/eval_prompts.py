"""Reproducible held-out prompts for the sequential recommendation adapters.

Template assignment uses the user, split, phase and protocol only. No target,
item, model, training seed, rank, worker, sampling order or Python hash salt
enters the draw. Training still draws from the original prompt lists.
"""

from __future__ import annotations

import hashlib
import json
from copy import copy
from dataclasses import dataclass

VERSION = "user-sha256-v1"


def _wire(value):
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()


@dataclass(frozen=True)
class EvaluationPrompts:
    """An optional explicit index is useful for a full-template sensitivity sweep."""

    templates: tuple[str, ...]
    seed: int = 0
    index: int | None = None

    def __post_init__(self):
        if not self.templates:
            raise ValueError("evaluation needs at least one prompt template")
        if type(self.seed) is not int:
            raise ValueError("eval_prompt_seed must be an integer")
        if self.index is not None and (
            type(self.index) is not int or not 0 <= self.index < len(self.templates)
        ):
            raise ValueError(f"eval_prompt_index must be in [0, {len(self.templates)}) or None")

    def assign(self, user_id, split, phase, protocol):
        if phase not in ("valid", "test"):
            raise ValueError("frozen templates apply only to valid and test")
        if self.index is not None:
            return self.index
        data = _wire([VERSION, self.seed, split, phase, protocol, user_id])
        return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") % len(self.templates)

    def samples(self, dataset, task):
        phase = dataset.train_test_split
        for uid, history, target in dataset.last_transitions(dataset.max_seq_len):
            yield {
                "task": task,
                "history": history,
                "target": target,
                "template_id": self.assign(uid, dataset.split, phase, dataset.evaluation_protocol),
            }

    def describe(self):
        return {
            "policy": VERSION if self.index is None else "fixed-index-v1",
            "seed": self.seed if self.index is None else None,
            "index": self.index,
            "n_templates": len(self.templates),
            "templates_sha256": hashlib.sha256(_wire(self.templates)).hexdigest(),
        }


def matched_eval_manifest(valid, test, mapper, *, beam_width, max_length):
    """Hash effective, post-limit evaluation rows, never persist user data.

    Includes rendered prompts (formatting and SIDs), raw history and targets,
    catalog identity, training-only SID resolution and decoding bounds. This
    records dataset inputs, not the tokenizer, weights or GPU determinism.
    Custom dataset factories without EvaluationPrompts retain their old API.
    """
    policy = getattr(valid, "eval_prompts", None)
    if policy is None:
        return None
    manifest = {
        **policy.describe(),
        "beam_width": beam_width,
        "max_length": max_length,
        "split": valid.split,
        "protocol": valid.evaluation_protocol,
    }
    catalog = hashlib.sha256()
    for asin, item in sorted(valid.item_id_mapping.items(), key=lambda pair: pair[1]):
        sid = tuple(valid.sem_ids_list[item])
        if mapper.semantic_id(item) != sid:
            raise ValueError("evaluation and training semantic IDs differ")
        catalog.update(_wire([asin, item, sid, mapper.sid_to_item[sid]]))
    if mapper.num_items != len(valid.item_id_mapping):
        raise ValueError("evaluation and training catalogs differ in size")
    manifest["catalog_sha256"] = catalog.hexdigest()

    for phase, dataset in (("valid", valid), ("test", test)):
        if dataset is None:
            continue
        if (
            dataset.train_test_split != phase
            or dataset.eval_prompts != policy
            or dataset.split != valid.split
            or dataset.evaluation_protocol != valid.evaluation_protocol
            or dataset.item_id_mapping != valid.item_id_mapping
            or dataset.sem_ids_list != valid.sem_ids_list
        ):
            raise ValueError(f"inconsistent {phase} evaluation dataset")
        digest = hashlib.sha256()
        counts = [0] * len(policy.templates)
        for i, sample in enumerate(dataset.samples):
            template_id = sample["template_id"]
            counts[template_id] += 1
            row = dataset[i]
            digest.update(
                _wire([template_id, sample["history"], row["target_item"], row["prompt"]])
            )
        manifest[phase] = {
            "n": len(dataset),
            "template_counts": counts,
            "rows_sha256": digest.hexdigest(),
        }
    manifest["sha256"] = hashlib.sha256(_wire(manifest)).hexdigest()
    return manifest


def _loader_view(loader):
    """Reflect SequenceEvalLoaders' lightweight Subset without mutating its source."""
    dataset = loader.dataset
    source = getattr(dataset, "dataset", None)
    if hasattr(dataset, "indices") and getattr(source, "eval_prompts", None) is not None:
        view = copy(source)
        view.samples = [source.samples[i] for i in dataset.indices]
        return view
    return dataset


def recorded_test_loader(factory, valid_loader, mapper, config, *, beam_width, max_length, logger):
    """Defer creation and hashing of test data until selection has finished."""

    def load():
        test_loader = factory()
        if valid_loader is not None:
            manifest = matched_eval_manifest(
                _loader_view(valid_loader),
                _loader_view(test_loader),
                mapper,
                beam_width=beam_width,
                max_length=max_length,
            )
            if manifest is not None:
                config["eval_prompts"] = manifest
                logger.info("Evaluation input SHA256 %s", manifest["sha256"])
        return test_loader

    return load
