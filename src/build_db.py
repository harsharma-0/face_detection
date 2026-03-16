from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from src.model import FaceEmbedder
from src.utils import ensure_dir, get_device, load_config, setup_logging

logger = logging.getLogger("drone_face")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
BATCH_SIZE = 32


def load_embedder(config: dict[str, Any], device: torch.device) -> FaceEmbedder:
    model_cfg = config["model"]
    embedder = FaceEmbedder(
        backbone_name=model_cfg["backbone"],
        embedding_dim=model_cfg["embedding_dim"],
        pretrained=False,
    )

    ckpt_dir = Path(config["training"]["checkpoint_dir"])
    ckpt_path = ckpt_dir / "best.pth"
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    if "model_state_dict" in checkpoint:
        prefix = "embedder."
        state = {
            k[len(prefix):]: v
            for k, v in checkpoint["model_state_dict"].items()
            if k.startswith(prefix)
        }
        embedder.load_state_dict(state)
    elif "state_dict" in checkpoint:
        embedder.load_state_dict(checkpoint["state_dict"])
    else:
        embedder.load_state_dict(checkpoint)

    embedder.to(device)
    embedder.eval()
    return embedder


def extract_embeddings(
    embedder: FaceEmbedder,
    image_dir: Path,
    image_size: int,
    device: torch.device,
) -> np.ndarray:
    transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        return np.empty((0, embedder.embedding_dim), dtype=np.float32)

    tensors = [transform(Image.open(p).convert("RGB")) for p in paths]

    all_embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(tensors), BATCH_SIZE):
            batch = torch.stack(tensors[start : start + BATCH_SIZE]).to(device)
            emb = embedder(batch).cpu().numpy()
            all_embeddings.append(emb)

    return np.concatenate(all_embeddings, axis=0)


def _cosine_similarity_mean(embeddings: np.ndarray) -> float:
    if embeddings.shape[0] < 2:
        return 1.0
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / np.clip(norms, 1e-8, None)
    sim_matrix = normed @ normed.T
    n = sim_matrix.shape[0]
    upper_indices = np.triu_indices(n, k=1)
    return float(sim_matrix[upper_indices].mean())


def build_embedding_database(config_path: str) -> None:
    config = load_config(config_path)
    setup_logging(config)
    device = get_device(config)

    logger.info("Loading trained embedder from checkpoint")
    embedder = load_embedder(config, device)

    class_map_path = Path(config["data"]["class_map_path"])
    with open(class_map_path, "r") as f:
        class_map: dict[str, int] = json.load(f)

    processed_dir = Path(config["data"]["processed_dir"])
    image_size: int = config["data"]["image_size"]

    avg_embeddings: list[np.ndarray] = []
    metadata: dict[str, str] = {}

    for idx, person_name in enumerate(sorted(class_map.keys())):
        person_dir = processed_dir / person_name
        if not person_dir.is_dir():
            logger.warning("Directory not found for '%s', skipping", person_name)
            continue

        embeddings = extract_embeddings(embedder, person_dir, image_size, device)
        if embeddings.shape[0] == 0:
            logger.warning("No images found for '%s', skipping", person_name)
            continue

        avg_emb = embeddings.mean(axis=0)
        norm = np.linalg.norm(avg_emb)
        avg_emb = avg_emb / max(norm, 1e-8)

        intra_sim = _cosine_similarity_mean(embeddings)
        logger.info(
            "%-25s | images: %4d | mean_norm: %.4f | intra_cos_sim: %.4f",
            person_name,
            embeddings.shape[0],
            float(np.linalg.norm(embeddings, axis=1).mean()),
            intra_sim,
        )

        db_idx = len(avg_embeddings)
        avg_embeddings.append(avg_emb)
        metadata[str(db_idx)] = person_name

    if not avg_embeddings:
        logger.error("No embeddings collected — aborting database build")
        return

    embedding_matrix = np.stack(avg_embeddings).astype(np.float32)

    try:
        import faiss
    except ImportError:
        logger.error("faiss not installed — cannot build database")
        return

    index = faiss.IndexFlatIP(embedding_matrix.shape[1])
    index.add(embedding_matrix)

    index_path = Path(config["database"]["index_path"])
    metadata_path = Path(config["database"]["metadata_path"])
    ensure_dir(index_path.parent)
    ensure_dir(metadata_path.parent)

    faiss.write_index(index, str(index_path))
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "Database built — persons: %d | index size: %d | saved to %s",
        len(metadata),
        index.ntotal,
        index_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS embedding database")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration YAML file",
    )
    args = parser.parse_args()
    build_embedding_database(args.config)
