"""
Amazon OneRec Dataset for OneRec model training.

OneRec uses 4 training tasks (simplified from LCRec's 6):
- sidsft: Given history SIDs, predict next item's SID (= LCRec's seqrec)
- title2sid: Given item title, predict SID (= LCRec's item2index_title)
- sid2title: Given SID, predict item title (= LCRec's index2item_title)
- fusionseqrec: Given history SIDs, predict next item's title

Uses 3 codebooks (vs LCRec's 5).
"""
import os
import random
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Set

import gin
import torch
from torch.utils.data import Dataset

from genrec.core.tokenizer import append_disambiguation_code
from genrec.data.amazon import (
    DATASET_CONFIGS,
    AmazonItemDataset,
    parse_gzip_json,
)
from genrec.data.amazon_sequences import AmazonPromptDataset, AmazonSequenceViews
from genrec.data.eval_prompts import EvaluationPrompts

# SFT prompt format (same as LCRec)
SFT_PROMPT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:"
)

HISTORY_SEP = ", "
ADD_PREFIX = True


def add_disambiguation_suffix(
    sem_ids_list: List[List[int]], codebook_size: int
) -> tuple[List[List[int]], Dict[str, int]]:
    """Append a deterministic within-bucket code so every catalog SID is unique."""
    codes, stats = append_disambiguation_code(sem_ids_list, codebook_size)
    return codes.tolist(), stats


# Prompt templates for OneRec tasks (5 per task, simplified from LCRec)
ONEREC_PROMPT_TEMPLATES = {
    "sidsft": [
        "User interaction history: {history}\nPredict the next item:",
        "Given the user's past interactions: {history}\nWhat item will they interact with next?",
        "The user has interacted with: {history}\nRecommend the next item:",
        "Based on history: {history}\nNext item prediction:",
        "A user has the following purchase history: {history}\nCan you predict the next possible item?",
    ],
    "title2sid": [
        "Item title: {title}\nItem index:",
        "Given the item titled \"{title}\", what is its index?",
        "Find the index for item: {title}\nIndex:",
        "What is the index of the item with title: {title}?",
        "Item named \"{title}\" has index:",
    ],
    "sid2title": [
        "Item index: {index}\nItem title:",
        "Given index {index}, what is the item's title?",
        "Find the title for item with index: {index}",
        "What item has index {index}? Title:",
        "Index {index} corresponds to item titled:",
    ],
    "fusionseqrec": [
        "User interaction history: {history}\nPredict the next item title:",
        "Given history: {history}\nRecommend next item with its name:",
        "Based on: {history}\nNext item title:",
        "History: {history}\nPredict next item's name:",
        "User has interacted with: {history}\nNext item title:",
    ],
}


@gin.configurable
class AmazonOneRecSFTDataset(AmazonPromptDataset):
    """
    Amazon Dataset for OneRec SFT training.

    4 tasks: sidsft, title2sid, sid2title, fusionseqrec.
    Uses 3 codebooks by default.
    """

    def __init__(
        self,
        root: str = "dataset/amazon2023",
        split: str = "arts_crafts_and_sewing",
        train_test_split: str = "train",
        max_seq_len: int = 20,
        max_text_len: int = 128,
        # Tokenizer type: "rqvae" or "rqkmeans"
        tokenizer_type: str = "rqvae",
        # RQ-VAE config (used when tokenizer_type="rqvae")
        pretrained_rqvae_path: str = "./out/onerec/amazon2023/{split}/rqvae/checkpoint.pt",
        encoder_model_name: str = "./models_hub/sentence-t5-xl",
        rqvae_input_dim: int = 768,
        rqvae_embed_dim: int = 64,
        rqvae_hidden_dims: Sequence[int] = (512, 256, 128),
        rqvae_codebook_size: int = 256,
        rqvae_n_layers: int = 3,
        # RQ-KMeans config (used when tokenizer_type="rqkmeans")
        pretrained_rqkmeans_path: str = "",
        rqkmeans_codebook_size: int = 8192,
        rqkmeans_n_layers: int = 3,
        add_disambiguation: bool = False,
        # Task configuration
        enabled_tasks: List[str] = None,
        task_sample_weights: Dict[str, float] = None,
        evaluation_protocol: str = "leave_one_out",
        temporal_train_ratio: float = 0.8,
        temporal_valid_ratio: float = 0.1,
        eval_prompt_seed: int = 0,
        eval_prompt_index: Optional[int] = None,
    ) -> None:
        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self._max_seq_len = max_seq_len
        self.max_text_len = max_text_len
        self.evaluation_protocol = evaluation_protocol
        self.temporal_train_ratio = temporal_train_ratio
        self.temporal_valid_ratio = temporal_valid_ratio
        self.eval_prompts = EvaluationPrompts(
            tuple(ONEREC_PROMPT_TEMPLATES["sidsft"]), eval_prompt_seed, eval_prompt_index
        )

        self.enabled_tasks: Set[str] = set(enabled_tasks or [
            "sidsft", "title2sid", "sid2title", "fusionseqrec"
        ])

        self.task_sample_weights = task_sample_weights or {
            "sidsft": 1.0,
            "title2sid": 0.5,
            "sid2title": 0.5,
            "fusionseqrec": 0.5,
        }

        # Load item dataset for embeddings
        item_dataset = AmazonItemDataset(
            root=root,
            split=split,
            train_test_split="all",
            encoder_model_name=encoder_model_name,
        )
        self.item_embeddings = torch.tensor(item_dataset.embeddings, dtype=torch.float32)

        # Generate semantic IDs based on tokenizer type
        if tokenizer_type == "rqkmeans":
            from genrec.models.rqkmeans import RqKmeans
            self.n_codebooks = rqkmeans_n_layers
            self.codebook_size = rqkmeans_codebook_size
            path = pretrained_rqkmeans_path.format(split=self.split)
            rqkmeans = RqKmeans.load(path)
            output = rqkmeans.assign(item_dataset.embeddings.astype('float32'))
            self.sem_ids_list = output.sem_ids.tolist()
        else:
            from genrec.models.rqvae import RqVae
            self.n_codebooks = rqvae_n_layers
            self.codebook_size = rqvae_codebook_size
            pretrained_rqvae_path = pretrained_rqvae_path.format(split=self.split)
            rqvae = RqVae(
                input_dim=rqvae_input_dim,
                embed_dim=rqvae_embed_dim,
                hidden_dims=list(rqvae_hidden_dims),
                codebook_size=rqvae_codebook_size,
                codebook_kmeans_init=False,
                codebook_normalize=False,
                codebook_sim_vq=False,
                n_layers=rqvae_n_layers,
                n_cat_features=0,
                commitment_weight=0.25,
            )
            rqvae.load_pretrained(pretrained_rqvae_path)
            rqvae.eval()
            with torch.no_grad():
                self.sem_ids_list = rqvae.get_semantic_ids(self.item_embeddings).sem_ids.tolist()

        self.raw_sem_ids_list = [list(sem_ids) for sem_ids in self.sem_ids_list]
        if add_disambiguation:
            self.sem_ids_list, suffix_stats = add_disambiguation_suffix(
                self.sem_ids_list, self.codebook_size
            )
            self.n_codebooks += 1
            print(
                "OneRec SID disambiguation: "
                f"raw_unique={suffix_stats['raw_unique']}/{len(self.sem_ids_list)}, "
                f"collision_groups={suffix_stats['collision_groups']}, "
                f"collision_items={suffix_stats['collision_items']}, "
                f"max_group={suffix_stats['max_group']}, final_unique=100%"
            )

        self._read_interactions()
        self._load_item_metadata()
        self._build_split()

    def _load_item_metadata(self) -> None:
        """Load item metadata for text generation."""
        config = DATASET_CONFIGS[self.split]
        meta_path = os.path.join(self.root, "raw", self.split, config["meta"])
        item_id_mapping = self.item_id_mapping
        self.item_titles: Dict[int, str] = {}
        for meta in parse_gzip_json(meta_path):
            asin = meta.get('asin')
            if asin in item_id_mapping:
                item_id = item_id_mapping[asin]
                title = meta.get('title', '')
                self.item_titles[item_id] = title.strip() or f"item_{item_id}"

        # Fill missing items
        for i in range(len(item_id_mapping)):
            if i not in self.item_titles:
                self.item_titles[i] = f"item_{i}"

        self.num_items = len(item_id_mapping)

    evaluation_task = "sidsft"
    history_sep = HISTORY_SEP
    add_prefix = ADD_PREFIX

    def _training_examples(self):
        """OneRec groups tasks by transition, then adds bidirectional title alignment."""
        tasks = [task for task in ("sidsft", "fusionseqrec") if task in self.enabled_tasks]
        if tasks:
            for seq in self.visible_sequences:
                for i in range(1, len(seq)):
                    history = seq[max(0, i - self.max_seq_len):i]
                    for task in tasks:
                        yield {"task": task, "history": history, "target": seq[i]}

        for task in ("title2sid", "sid2title"):
            if task in self.enabled_tasks:
                for item in range(min(self.num_items, len(self.sem_ids_list))):
                    yield {"task": task, "item_id": item}

    def _get_random_prompt(self, task: str) -> str:
        """Get a random prompt template for the task."""
        templates = ONEREC_PROMPT_TEMPLATES.get(task, ONEREC_PROMPT_TEMPLATES["sidsft"])
        return random.choice(templates)

    def _format_sidsft(
        self, history: List[int], target: int, template_id: Optional[int] = None,
    ) -> Dict[str, str]:
        """Format sidsft task."""
        history_str = self._history_to_tokens(history)
        target_tokens = self._sem_ids_to_tokens(
            self.sem_ids_list[target] if target < len(self.sem_ids_list) else [0] * self.n_codebooks
        )
        prompt_template = (
            self._get_random_prompt("sidsft") if template_id is None
            else self.eval_prompts.templates[template_id]
        )
        instruction = prompt_template.format(history=history_str)
        prompt = SFT_PROMPT.format(instruction=instruction)
        return {"prompt": prompt, "response": target_tokens}

    def _format_title2sid(self, item_id: int) -> Dict[str, str]:
        """Format title2sid task."""
        title = self.item_titles.get(item_id, f"item_{item_id}")
        sem_ids = self.sem_ids_list[item_id] if item_id < len(self.sem_ids_list) else [0] * self.n_codebooks
        instruction = self._get_random_prompt("title2sid").format(title=title)
        prompt = SFT_PROMPT.format(instruction=instruction)
        return {"prompt": prompt, "response": self._sem_ids_to_tokens(sem_ids)}

    def _format_sid2title(self, item_id: int) -> Dict[str, str]:
        """Format sid2title task."""
        title = self.item_titles.get(item_id, f"item_{item_id}")
        sem_ids = self.sem_ids_list[item_id] if item_id < len(self.sem_ids_list) else [0] * self.n_codebooks
        index_str = self._sem_ids_to_tokens(sem_ids)
        instruction = self._get_random_prompt("sid2title").format(index=index_str)
        prompt = SFT_PROMPT.format(instruction=instruction)
        return {"prompt": prompt, "response": title}

    def _format_fusionseqrec(self, history: List[int], target: int) -> Dict[str, str]:
        """Format fusionseqrec task (history -> next item title)."""
        history_str = self._history_to_tokens(history)
        target_title = self.item_titles.get(target, f"item_{target}")
        instruction = self._get_random_prompt("fusionseqrec").format(history=history_str)
        prompt = SFT_PROMPT.format(instruction=instruction)
        return {"prompt": prompt, "response": target_title}

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        task = sample['task']

        if task == 'sidsft':
            template_id = None if self.train_test_split == "train" else sample["template_id"]
            formatted = self._format_sidsft(sample['history'], sample['target'], template_id)
            target = sample['target']
            return {
                'task': task,
                'prompt': formatted['prompt'],
                'response': formatted['response'],
                'target_item': target,
                'target_sem_ids': self.sem_ids_list[target] if target < len(self.sem_ids_list) else [0] * self.n_codebooks,
            }
        elif task == 'title2sid':
            formatted = self._format_title2sid(sample['item_id'])
            item_id = sample['item_id']
            return {
                'task': task,
                'prompt': formatted['prompt'],
                'response': formatted['response'],
                'target_item': item_id,
                'target_sem_ids': self.sem_ids_list[item_id] if item_id < len(self.sem_ids_list) else [0] * self.n_codebooks,
            }
        elif task == 'sid2title':
            formatted = self._format_sid2title(sample['item_id'])
            item_id = sample['item_id']
            return {
                'task': task,
                'prompt': formatted['prompt'],
                'response': formatted['response'],
                'target_item': item_id,
                'target_sem_ids': self.sem_ids_list[item_id] if item_id < len(self.sem_ids_list) else [0] * self.n_codebooks,
            }
        elif task == 'fusionseqrec':
            formatted = self._format_fusionseqrec(sample['history'], sample['target'])
            target = sample['target']
            return {
                'task': task,
                'prompt': formatted['prompt'],
                'response': formatted['response'],
                'target_item': target,
                'target_sem_ids': self.sem_ids_list[target] if target < len(self.sem_ids_list) else [0] * self.n_codebooks,
            }
        else:
            raise ValueError(f"Unknown task: {task}")


@gin.configurable
class AmazonOneRecRLDataset(AmazonSequenceViews, Dataset):
    """
    Amazon Dataset for OneRec GRPO training.

    Returns prompt-only data (no response) for RL generation.
    3 RL data types:
    - sidsft: SID history -> next SID (main task)
    - title2sid: item title -> SID (alignment task)
    - title_seqrec: title history -> next SID (cross-modal, limited to max_cross_modal samples)
    """

    def __init__(
        self,
        root: str = "dataset/amazon2023",
        split: str = "arts_crafts_and_sewing",
        max_seq_len: int = 20,
        # Tokenizer type: "rqvae" or "rqkmeans"
        tokenizer_type: str = "rqvae",
        # RQ-VAE config (used when tokenizer_type="rqvae")
        pretrained_rqvae_path: str = "./out/onerec/amazon2023/{split}/rqvae/checkpoint.pt",
        encoder_model_name: str = "./models_hub/sentence-t5-xl",
        rqvae_input_dim: int = 768,
        rqvae_embed_dim: int = 64,
        rqvae_hidden_dims: Sequence[int] = (512, 256, 128),
        rqvae_codebook_size: int = 256,
        rqvae_n_layers: int = 3,
        # RQ-KMeans config (used when tokenizer_type="rqkmeans")
        pretrained_rqkmeans_path: str = "",
        rqkmeans_codebook_size: int = 8192,
        rqkmeans_n_layers: int = 3,
        add_disambiguation: bool = False,
        # RL-specific
        max_cross_modal: int = 10000,
        rl_tasks: List[str] = None,
        evaluation_protocol: str = "leave_one_out",
        temporal_train_ratio: float = 0.8,
        temporal_valid_ratio: float = 0.1,
    ) -> None:
        self.root = root
        self.split = split.lower()
        self._max_seq_len = max_seq_len
        self.max_cross_modal = max_cross_modal
        self.train_test_split = "train"
        self.evaluation_protocol = evaluation_protocol
        self.temporal_train_ratio = temporal_train_ratio
        self.temporal_valid_ratio = temporal_valid_ratio

        self.rl_tasks = set(rl_tasks or ["sidsft", "title2sid", "title_seqrec"])

        # Load item dataset for embeddings
        item_dataset = AmazonItemDataset(
            root=root,
            split=split,
            train_test_split="all",
            encoder_model_name=encoder_model_name,
        )
        self.item_embeddings = torch.tensor(item_dataset.embeddings, dtype=torch.float32)

        # Generate semantic IDs based on tokenizer type
        if tokenizer_type == "rqkmeans":
            from genrec.models.rqkmeans import RqKmeans
            self.n_codebooks = rqkmeans_n_layers
            self.codebook_size = rqkmeans_codebook_size
            path = pretrained_rqkmeans_path.format(split=self.split)
            rqkmeans = RqKmeans.load(path)
            output = rqkmeans.assign(item_dataset.embeddings.astype('float32'))
            self.sem_ids_list = output.sem_ids.tolist()
        else:
            from genrec.models.rqvae import RqVae
            self.n_codebooks = rqvae_n_layers
            self.codebook_size = rqvae_codebook_size
            pretrained_rqvae_path = pretrained_rqvae_path.format(split=self.split)
            rqvae = RqVae(
                input_dim=rqvae_input_dim,
                embed_dim=rqvae_embed_dim,
                hidden_dims=list(rqvae_hidden_dims),
                codebook_size=rqvae_codebook_size,
                codebook_kmeans_init=False,
                codebook_normalize=False,
                codebook_sim_vq=False,
                n_layers=rqvae_n_layers,
                n_cat_features=0,
                commitment_weight=0.25,
            )
            rqvae.load_pretrained(pretrained_rqvae_path)
            rqvae.eval()
            with torch.no_grad():
                self.sem_ids_list = rqvae.get_semantic_ids(self.item_embeddings).sem_ids.tolist()

        self.raw_sem_ids_list = [list(sem_ids) for sem_ids in self.sem_ids_list]
        if add_disambiguation:
            self.sem_ids_list, suffix_stats = add_disambiguation_suffix(
                self.sem_ids_list, self.codebook_size
            )
            self.n_codebooks += 1
            print(
                "OneRec RL SID disambiguation: "
                f"raw_unique={suffix_stats['raw_unique']}/{len(self.sem_ids_list)}, "
                f"collision_groups={suffix_stats['collision_groups']}, "
                f"collision_items={suffix_stats['collision_items']}, "
                f"max_group={suffix_stats['max_group']}, final_unique=100%"
            )

        self._read_interactions()
        self._load_item_metadata()
        self._build_split()

    def _load_item_metadata(self) -> None:
        """Load item titles."""
        config = DATASET_CONFIGS[self.split]
        meta_path = os.path.join(self.root, "raw", self.split, config["meta"])
        item_id_mapping = self.item_id_mapping
        self.item_titles: Dict[int, str] = {}
        for meta in parse_gzip_json(meta_path):
            asin = meta.get('asin')
            if asin in item_id_mapping:
                item_id = item_id_mapping[asin]
                title = meta.get('title', '')
                self.item_titles[item_id] = title.strip() or f"item_{item_id}"

        for i in range(len(item_id_mapping)):
            if i not in self.item_titles:
                self.item_titles[i] = f"item_{i}"

        self.num_items = len(item_id_mapping)

    def _sem_ids_to_tokens(self, sem_ids: List[int]) -> str:
        return "".join(f"<C{c}_{code}>" for c, code in enumerate(sem_ids))

    def _history_to_tokens(self, history: List[int]) -> str:
        tokens = []
        for idx, item_id in enumerate(history):
            if item_id < len(self.sem_ids_list):
                item_token = self._sem_ids_to_tokens(self.sem_ids_list[item_id])
            else:
                item_token = "<UNK>"
            tokens.append(f"{idx + 1}. {item_token}")
        return HISTORY_SEP.join(tokens)

    def _history_to_titles(self, history: List[int]) -> str:
        """Convert history item IDs to title string."""
        tokens = []
        for idx, item_id in enumerate(history):
            title = self.item_titles.get(item_id, f"item_{item_id}")
            tokens.append(f"{idx + 1}. {title}")
        return HISTORY_SEP.join(tokens)

    def _generate_samples(self) -> None:
        if self.train_test_split != "train":
            raise ValueError("RL samples are defined for the training split only")
        self._generate_rl_samples()

    def _generate_rl_samples(self) -> None:
        """Generate RL training samples."""
        self.samples = []

        # sidsft: SID history -> next SID
        if "sidsft" in self.rl_tasks:
            for _, history, target in self.last_transitions(self._max_seq_len):
                instruction = random.choice(ONEREC_PROMPT_TEMPLATES["sidsft"]).format(
                    history=self._history_to_tokens(history)
                )
                self.samples.append({
                    'task': 'sidsft',
                    'prompt': SFT_PROMPT.format(instruction=instruction),
                    'target_sem_ids': self.sem_ids_list[target] if target < len(self.sem_ids_list) else [0] * self.n_codebooks,
                    'target_item': target,
                })

        # title2sid: item title -> SID
        if "title2sid" in self.rl_tasks:
            for item_id in range(self.num_items):
                if item_id < len(self.sem_ids_list):
                    title = self.item_titles.get(item_id, f"item_{item_id}")
                    instruction = random.choice(ONEREC_PROMPT_TEMPLATES["title2sid"]).format(title=title)
                    self.samples.append({
                        'task': 'title2sid',
                        'prompt': SFT_PROMPT.format(instruction=instruction),
                        'target_sem_ids': self.sem_ids_list[item_id],
                        'target_item': item_id,
                    })

        # title_seqrec: title history -> next SID (cross-modal)
        if "title_seqrec" in self.rl_tasks:
            cross_modal_samples = []
            for _, history, target in self.last_transitions(self._max_seq_len):
                history_str = self._history_to_titles(history)
                instruction = f"User has interacted with: {history_str}\nPredict the next item index:"
                cross_modal_samples.append({
                    'task': 'title_seqrec',
                    'prompt': SFT_PROMPT.format(instruction=instruction),
                    'target_sem_ids': self.sem_ids_list[target] if target < len(self.sem_ids_list) else [0] * self.n_codebooks,
                    'target_item': target,
                })
            # Limit cross-modal samples
            if len(cross_modal_samples) > self.max_cross_modal:
                cross_modal_samples = random.sample(cross_modal_samples, self.max_cross_modal)
            self.samples.extend(cross_modal_samples)

        random.shuffle(self.samples)
        print(f"Generated {len(self.samples)} OneRec RL samples")
        task_counts = {}
        for s in self.samples:
            task_counts[s['task']] = task_counts.get(s['task'], 0) + 1
        print(f"RL task distribution: {task_counts}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]
