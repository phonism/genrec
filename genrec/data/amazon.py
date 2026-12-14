"""
Amazon Reviews Dataset for RQVAE training.
Supports automatic download and processing of Amazon Review 2014 5-core data.
"""
import fcntl
import hashlib
import logging
import os
import urllib.request
from collections.abc import Sequence
from typing import Dict, List

import gin
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from genrec.core.tokenizer import append_disambiguation_code
from genrec.data.amazon_records import DATASET_CONFIGS, parse_gzip_json
from genrec.data.amazon_sequences import AmazonSequenceViews

logger = logging.getLogger(__name__)


def semantic_id_layer_usage(
    semantic_ids: torch.Tensor,
    codebook_size: int,
) -> List[float]:
    """Return the fraction of used codes in each SID layer."""
    semantic_ids = torch.as_tensor(semantic_ids)
    if semantic_ids.ndim != 2:
        raise ValueError("semantic_ids must have shape [items, layers]")
    if codebook_size <= 0:
        raise ValueError("codebook_size must be positive")
    return [
        int(torch.unique(semantic_ids[:, layer]).numel()) / codebook_size
        for layer in range(semantic_ids.shape[1])
    ]


def stable_hash_bucket(value: str, num_buckets: int) -> int:
    """Map a string to a stable feature-hashing bucket.

    Python's built-in ``hash`` is salted per process, which makes a user token
    change between training and a later standalone evaluation process.  TIGER
    only specifies the hashing trick, not a concrete hash function, so use a
    fixed BLAKE2 digest for reproducible bucket assignments.
    """
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")
    digest = hashlib.blake2b(
        value.encode("utf-8"), digest_size=8, person=b"genrec"
    ).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % num_buckets


# Amazon Review 2014 download URLs
AMAZON_REVIEW_BASE_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"


def download_file(url: str, dest_path: str) -> None:
    """Download file with progress bar."""
    if os.path.exists(dest_path):
        logger.info(f"File already exists: {dest_path}")
        return

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    logger.info(f"Downloading {url} -> {dest_path}")

    with urllib.request.urlopen(url) as response:
        total_size = int(response.headers.get('content-length', 0))
        with open(dest_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
                    pbar.update(len(chunk))

    logger.info(f"Downloaded: {dest_path}")


@gin.configurable
class AmazonItemDataset(Dataset):
    """
    Amazon Item Dataset for RQVAE training.

    Automatically downloads and processes Amazon Review 2014 5-core data.
    Generates item embeddings using sentence transformers.

    Args:
        root: Root directory for data storage
        split: Dataset category ("beauty", "sports", "toys", "clothing")
        train_test_split: "all", "train", or "eval" (95%/5% random split)
        encoder_model_name: Sentence transformer model name or path
        force_regenerate: Regenerate embeddings even if cached
    """

    def __init__(
        self,
        root: str = "dataset/amazon",
        split: str = "beauty",
        train_test_split: str = "all",
        encoder_model_name: str = "sentence-transformers/sentence-t5-base",
        force_regenerate: bool = False,
        item_text_format: str = "legacy",
    ) -> None:
        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self.encoder_model_name = encoder_model_name
        self.force_regenerate = force_regenerate
        self.item_text_format = item_text_format

        if item_text_format not in {"legacy", "tiger_paper", "cobra_paper"}:
            raise ValueError(
                "item_text_format must be 'legacy', 'tiger_paper' or "
                "'cobra_paper', got "
                f"{item_text_format!r}"
            )

        if self.split not in DATASET_CONFIGS:
            raise ValueError(f"Unknown split: {split}. Available: {list(DATASET_CONFIGS.keys())}")

        # Paths — include encoder name in parquet filename to avoid cache conflicts
        self.raw_dir = os.path.join(root, "raw", self.split)
        self.processed_dir = os.path.join(root, "processed", self.split)
        encoder_short_name = os.path.basename(encoder_model_name.rstrip("/"))
        format_suffix = "" if item_text_format == "legacy" else f"_{item_text_format}"
        self.parquet_path = os.path.join(
            self.processed_dir,
            f"item_emb_{encoder_short_name}{format_suffix}.parquet",
        )

        # Download if needed
        self._download_if_needed()

        # Load or generate embeddings
        if os.path.exists(self.parquet_path) and not force_regenerate:
            self._load_embeddings()
        else:
            self._generate_embeddings()

        # Apply train/eval split (95%/5% random split)
        self._apply_split()

    def _download_if_needed(self) -> None:
        """Download raw data files if not present."""
        os.makedirs(self.raw_dir, exist_ok=True)
        config = DATASET_CONFIGS[self.split]

        # Download reviews
        reviews_path = os.path.join(self.raw_dir, config["reviews"])
        if not os.path.exists(reviews_path):
            reviews_url = f"{AMAZON_REVIEW_BASE_URL}/{config['reviews']}"
            download_file(reviews_url, reviews_path)

        # Download metadata
        meta_path = os.path.join(self.raw_dir, config["meta"])
        if not os.path.exists(meta_path):
            meta_url = f"{AMAZON_REVIEW_BASE_URL}/{config['meta']}"
            download_file(meta_url, meta_path)

    def _load_embeddings(self) -> None:
        """Load embeddings from cached parquet file."""
        df = pd.read_parquet(self.parquet_path)
        self.embeddings = np.stack(df['embedding'].values, axis=0)
        self.dim = self.embeddings.shape[-1]
        logger.info(f"Loaded {len(self.embeddings)} embeddings from {self.parquet_path}")

    def _generate_embeddings(self) -> None:
        """Generate embeddings once across concurrent Codex sessions."""
        os.makedirs(self.processed_dir, exist_ok=True)
        lock_path = self.parquet_path + ".lock"
        with open(lock_path, "a+") as lock_file:
            logger.info(f"Waiting for embedding cache lock: {lock_path}")
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            # Another task may have populated the cache while this constructor
            # was waiting. Recheck only after acquiring the OS lock.
            if os.path.exists(self.parquet_path) and not self.force_regenerate:
                self._load_embeddings()
                return
            self._generate_embeddings_unlocked()

    def _generate_embeddings_unlocked(self) -> None:
        """Generate one cache while the caller owns its exclusive lock."""
        config = DATASET_CONFIGS[self.split]

        reviews_path = os.path.join(self.raw_dir, config["reviews"])
        meta_path = os.path.join(self.raw_dir, config["meta"])

        # Build item mapping from reviews (preserves order)
        logger.info("Building item mapping from reviews...")
        item_id_mapping: Dict[str, int] = {}
        for review in tqdm(parse_gzip_json(reviews_path), desc="Processing reviews"):
            asin = review.get('asin')
            if asin and asin not in item_id_mapping:
                item_id_mapping[asin] = len(item_id_mapping) + 1

        logger.info(f"Found {len(item_id_mapping)} unique items")

        # Load metadata
        logger.info("Loading metadata...")
        item_info: Dict[int, dict] = {}
        for meta in tqdm(parse_gzip_json(meta_path), desc="Processing metadata"):
            asin = meta.get('asin')
            if asin in item_id_mapping:
                item_id = item_id_mapping[asin]
                item_info[item_id] = {
                    'title': meta.get('title'),
                    'price': meta.get('price'),
                    'salesRank': meta.get('salesRank'),
                    'brand': meta.get('brand'),
                    'categories': meta.get('categories'),
                    'description': meta.get('description'),
                }

        logger.info(f"Loaded metadata for {len(item_info)} items")

        # Generate embeddings (batch encode for efficiency with large models)
        logger.info(f"Generating embeddings with {self.encoder_model_name}...")
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.encoder_model_name)

        sorted_ids = sorted(item_info.keys())
        texts = []
        for item_id in sorted_ids:
            info = item_info[item_id]
            if self.item_text_format == "tiger_paper":
                # TIGER section 4.1: title, price, brand and category.  Keep a
                # separate cache from the legacy template, which also includes
                # salesRank, so changing formats can never silently reuse stale
                # embeddings.
                semantics = (
                    f"title: {info.get('title', '')}\n"
                    f"price: {info.get('price', '')}\n"
                    f"brand: {info.get('brand', '')}\n"
                    f"category: {info.get('categories', '')}"
                )
            elif self.item_text_format == "cobra_paper":
                # COBRA section 4.1 lists exactly these four public-dataset
                # attributes.  Keep it separate from the historical template,
                # which used salesRank/brand and omitted description.
                semantics = (
                    f"title: {info.get('title', '')}\n"
                    f"price: {info.get('price', '')}\n"
                    f"category: {info.get('categories', '')}\n"
                    f"description: {info.get('description', '')}"
                )
            else:
                semantics = (
                    f"'title':{info.get('title', '')}\n"
                    f" 'price':{info.get('price', '')}\n"
                    f" 'salesRank':{info.get('salesRank', '')}\n"
                    f" 'brand':{info.get('brand', '')}\n"
                    f" 'categories':{info.get('categories', '')}"
                )
            texts.append(semantics)

        logger.info(f"Batch encoding {len(texts)} items...")
        all_embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)

        item_embeddings: List[dict] = []
        for i, item_id in enumerate(sorted_ids):
            item_embeddings.append({
                'ItemID': item_id,
                'embedding': all_embeddings[i].tolist()
            })

        # Save to parquet
        df = pd.DataFrame(item_embeddings)
        temporary_path = f"{self.parquet_path}.part.{os.getpid()}"
        try:
            df.to_parquet(temporary_path, index=False)
            os.replace(temporary_path, self.parquet_path)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
        logger.info(f"Saved embeddings to {self.parquet_path}")

        # Store embeddings
        self.embeddings = np.stack(df['embedding'].values, axis=0)
        self.dim = self.embeddings.shape[-1]

    def _apply_split(self) -> None:
        """Apply train/eval split."""
        if self.train_test_split == "all":
            return

        gen = torch.Generator()
        gen.manual_seed(42)
        is_train = torch.rand(len(self.embeddings), generator=gen) > 0.05

        if self.train_test_split == "train":
            self.embeddings = self.embeddings[is_train.numpy()]
        elif self.train_test_split == "eval":
            self.embeddings = self.embeddings[~is_train.numpy()]

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> List[float]:
        return self.embeddings[idx].tolist()


@gin.configurable
class AmazonSeqDataset(AmazonSequenceViews, Dataset):
    """
    Amazon Sequence Dataset for TIGER training.

    Loads user interaction sequences from Amazon Review data and generates
    semantic IDs using a pretrained RQVAE model.

    Training uses sliding window strategy (same as reference):
    - For each user sequence, generate N-1 training samples
    - Each item (except first) serves as a target once

    Valid/Test uses leave-one-out:
    - Valid: history = seq[:-2], target = seq[-2]
    - Test: history = seq[:-1], target = seq[-1]
    """

    def __init__(
        self,
        root: str = "dataset/amazon",
        split: str = "beauty",
        train_test_split: str = "train",
        max_seq_len: int = 20,
        subsample: bool = True,  # Kept for backward compatibility, ignored
        add_disambiguation: bool = True,  # Add 4th code to disambiguate collisions
        dedup_sinkhorn: bool = False,  # LC-Rec-style last-layer Sinkhorn dedup (keeps n codes)
        user_hash_buckets: int = 10000,
        pretrained_rqvae_path: str = "./out/rqvae/amazon/{split}/checkpoint.pt",
        encoder_model_name: str = "sentence-transformers/sentence-t5-base",
        item_text_format: str = "legacy",
        # RQVAE config - should match pretrained model
        rqvae_input_dim: int = 768,
        rqvae_embed_dim: int = 32,
        rqvae_hidden_dims: Sequence[int] = (512, 256, 128, 64),
        rqvae_codebook_size: int = 256,
        rqvae_n_layers: int = 3,
        rqvae_mlp_activation: str = "silu",
        rqvae_mlp_bias: bool = False,
        min_raw_codebook_usage: float = 0.0,
        evaluation_protocol: str = "leave_one_out",
        temporal_train_ratio: float = 0.8,
        temporal_valid_ratio: float = 0.1,
    ) -> None:
        from genrec.models.rqvae import RqVae

        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self._max_seq_len = max_seq_len
        self.add_disambiguation = add_disambiguation
        self.dedup_sinkhorn = dedup_sinkhorn
        self.user_hash_buckets = user_hash_buckets
        self.item_text_format = item_text_format
        self.rqvae_codebook_size = rqvae_codebook_size
        self.rqvae_n_layers = rqvae_n_layers
        self.rqvae_mlp_activation = rqvae_mlp_activation
        self.rqvae_mlp_bias = rqvae_mlp_bias
        if not 0.0 <= min_raw_codebook_usage <= 1.0:
            raise ValueError("min_raw_codebook_usage must be in [0, 1]")
        self.evaluation_protocol = evaluation_protocol
        self.temporal_train_ratio = temporal_train_ratio
        self.temporal_valid_ratio = temporal_valid_ratio

        # Replace {split} placeholder in rqvae path
        pretrained_rqvae_path = pretrained_rqvae_path.format(split=self.split)

        # Load item dataset for embeddings
        item_dataset = AmazonItemDataset(
            root=root,
            split=split,
            train_test_split="all",
            encoder_model_name=encoder_model_name,
            item_text_format=item_text_format,
        )
        self.item_embeddings = torch.tensor(item_dataset.embeddings, dtype=torch.float32)

        # Load pretrained RQVAE and generate semantic IDs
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
            mlp_activation=rqvae_mlp_activation,
            mlp_bias=rqvae_mlp_bias,
        )
        rqvae.load_pretrained(pretrained_rqvae_path)
        rqvae.eval()

        with torch.no_grad():
            nearest_sem_ids = rqvae.get_semantic_ids(
                self.item_embeddings
            ).sem_ids
            layer_usage = semantic_id_layer_usage(
                nearest_sem_ids, rqvae_codebook_size
            )
            if min(layer_usage, default=0.0) < min_raw_codebook_usage:
                raise RuntimeError(
                    "Refusing to build TIGER data from an unhealthy RQ-VAE: "
                    f"raw layer usage={layer_usage}, required minimum="
                    f"{min_raw_codebook_usage:.2%}."
                )
            if self.dedup_sinkhorn:
                # LC-Rec-style: resolve collisions by re-quantizing the last code
                # with Sinkhorn, keeping the same number of codes (no 4th token).
                final_sem_ids = rqvae.get_semantic_ids_dedup(
                    self.item_embeddings
                ).tolist()
            else:
                final_sem_ids = nearest_sem_ids.tolist()

        self.raw_sem_ids_list = [list(codes) for codes in nearest_sem_ids.tolist()]
        self.sem_ids_list = [list(codes) for codes in final_sem_ids]
        print(
            "TIGER RQ-VAE raw layer usage: "
            f"{[round(value, 4) for value in layer_usage]}"
        )

        # Disambiguation suffix and Sinkhorn dedup are alternative collision
        # strategies: running both would emit n+1-code IDs that downstream
        # sem_id_dim=n consumers silently misalign (the 4th code aliases into
        # codebook-0's token range). dedup_sinkhorn wins when both are set.
        if self.add_disambiguation and self.dedup_sinkhorn:
            logger.warning(
                "dedup_sinkhorn=True already resolves collisions — "
                "skipping the disambiguation suffix (add_disambiguation ignored)."
            )
        elif self.add_disambiguation:
            self.sem_ids_list = self._add_disambiguation_suffix(self.sem_ids_list)

        # Load user sequences and generate samples
        self._read_interactions()
        self._build_split()

    def _add_disambiguation_suffix(self, sem_ids_list: List[List[int]]) -> List[List[int]]:
        """Use the same stable, bounded collision ordinals as OneRec."""
        codes, stats = append_disambiguation_code(sem_ids_list, self.rqvae_codebook_size)
        logger.info("Semantic ID collision statistics: %s", stats)
        return codes.tolist()

    def _generate_samples(self) -> None:
        """TIGER trains on every transition and evaluates one held-out target per user."""
        self.samples = []
        for uid, seq in zip(self.user_ids, self.visible_sequences):
            user_id = stable_hash_bucket(uid, self.user_hash_buckets)
            first = 1 if self.train_test_split == "train" else max(1, len(seq) - 1)
            for i in range(first, len(seq)):
                self.samples.append({
                    "user_id": user_id,
                    "history": seq[max(0, i - self._max_seq_len):i],
                    "target": seq[i],
                })

        logger.info(f"Generated {len(self.samples)} samples for {self.train_test_split}")

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from genrec.data.schemas import SeqData

        sample = self.samples[idx]
        user_id = sample['user_id']
        history_items = sample['history']
        target_item = sample['target']

        # Convert to semantic IDs
        item_sem_ids = []
        for item_id in history_items:
            if item_id < len(self.sem_ids_list):
                item_sem_ids.extend(self.sem_ids_list[item_id])

        sid_width = (
            len(self.sem_ids_list[0])
            if self.sem_ids_list
            else self.rqvae_n_layers
        )
        target_sem_ids = (
            self.sem_ids_list[target_item]
            if target_item < len(self.sem_ids_list)
            else [0] * sid_width
        )

        return SeqData(
            user_id=user_id,
            item_ids=item_sem_ids,
            target_ids=target_sem_ids,
            target_item=target_item,
        )


if __name__ == "__main__":
    # Test dataset creation with auto-download
    dataset = AmazonItemDataset(
        root="dataset/amazon",
        split="beauty",
        train_test_split="train",
        encoder_model_name="sentence-transformers/sentence-t5-base",
    )
    print(f"Dataset size: {len(dataset)}")
    print(f"Embedding dim: {dataset.dim}")
    print(f"First embedding shape: {len(dataset[0])}")
