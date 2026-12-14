"""
RQ-KMeans Fitting Script.

Fits Residual Quantized K-Means on item embeddings via the unified
:class:`RqKmeansTokenizer` (supporting sklearn and fast PyTorch backends).

Usage:
    python genrec/trainers/rqkmeans_trainer.py config/onerec/amazon/rqkmeans.gin --split beauty
"""
import os
import gin
import numpy as np

from genrec.core.tokenizer import RqKmeansTokenizer
from genrec.data.amazon import AmazonItemDataset
from genrec.modules.utils import get_run_split, parse_config
from genrec.trainers.trainer_utils import save_run_results, set_seed


@gin.configurable
def fit_rqkmeans(
    dataset=AmazonItemDataset,
    dataset_folder: str = "dataset/amazon",
    encoder_model_name: str = "./models_hub/Qwen3-Embedding-8B",
    n_layers: int = 3,
    codebook_size: int = 8192,
    save_dir_root: str = "out/onerec/amazon/{split}/rqkmeans",
    random_state: int = 42,
    max_iter: int = 100,
    batch_size: int = 4096,
    backend: str = "auto",
    n_init: int = 10,
    dead_reinit: bool = True,
    seed: int = 42,
):
    """Fit RQ-KMeans on item embeddings and report standardized codebook health."""
    _run_config = dict(locals())
    set_seed(seed)
    print("=== RQ-KMeans Fitting ===")
    print(f"  encoder: {encoder_model_name}")
    print(f"  codebook_size: {codebook_size}, n_layers: {n_layers}, backend: {backend}")
    print(f"  save_dir: {save_dir_root}")

    print("\n--- Loading embeddings ---")
    item_dataset = dataset(
        root=dataset_folder,
        train_test_split="all",
        encoder_model_name=encoder_model_name,
    )
    embeddings = item_dataset.embeddings.astype(np.float32)
    print(f"Loaded {len(embeddings)} embeddings, dim={embeddings.shape[1]}")

    print("\n--- Fitting RQ-KMeans ---")
    tokenizer = RqKmeansTokenizer(
        num_layers=n_layers,
        codebook_size=codebook_size,
        backend=backend,
        max_iter=max_iter,
        n_init=n_init,
        batch_size=batch_size,
        dead_reinit=dead_reinit,
        seed=random_state,
    )
    tokenizer.fit(embeddings)

    sem_ids = tokenizer.encode(embeddings)
    health = tokenizer.health_report(sem_ids)
    print("\n--- Codebook Health ---")
    print(f"  Total items: {health.num_items}")
    print(f"  Unique SIDs: {health.unique_sids}")
    print(f"  Collision rate: {health.collision_rate:.4%}")
    print(f"  Max collision group: {health.max_collision_group}")
    print(f"  Per-layer usage: {[round(u, 4) for u in health.per_layer_usage]}")

    os.makedirs(save_dir_root, exist_ok=True)
    save_path = os.path.join(save_dir_root, "rqkmeans.pt")
    tokenizer.save(save_path)
    print(f"\n=== Done. Saved to {save_path} ===")

    save_run_results(
        save_dir=save_dir_root,
        model="rqkmeans",
        split=get_run_split(),
        seed=seed,
        metrics={
            "collision_rate": float(health.collision_rate),
            "unique_sids": int(health.unique_sids),
            "total_items": int(health.num_items),
            "max_collision": int(health.max_collision_group),
        },
        config=_run_config,
        extra={"codebook_health": health.to_dict()},
    )


if __name__ == "__main__":
    parse_config()
    fit_rqkmeans()
