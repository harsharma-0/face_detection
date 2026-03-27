from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.model import InsightFaceEmbedder
from src.utils import ensure_dir, load_config, setup_logging

logger = logging.getLogger("drone_face")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
BATCH_SIZE = 32


def extract_embeddings(
    embedder: InsightFaceEmbedder,
    image_dir: Path,
    image_size: int,
) -> np.ndarray:
    """Read aligned face images and extract embeddings. No CLAHE/denoising —
    InsightFace was trained on raw faces, so we keep it consistent with inference."""
    paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        return np.empty((0, InsightFaceEmbedder.EMBEDDING_DIM), dtype=np.float32)

    faces: list[np.ndarray] = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        if img.shape[0] != image_size or img.shape[1] != image_size:
            img = cv2.resize(img, (image_size, image_size))
        faces.append(img)

    if not faces:
        return np.empty((0, InsightFaceEmbedder.EMBEDDING_DIM), dtype=np.float32)

    all_embeddings: list[np.ndarray] = []
    for start in range(0, len(faces), BATCH_SIZE):
        batch = faces[start: start + BATCH_SIZE]
        emb = embedder.get_embeddings_batch(batch)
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

    logger.info("Loading InsightFace pre-trained recognition model")
    model_path = config.get("model", {}).get("insightface_model_path", None)
    embedder = InsightFaceEmbedder(model_path=model_path)

    class_map_path = Path(config["data"]["class_map_path"])
    with open(class_map_path, "r") as f:
        class_map: dict[str, int] = json.load(f)

    processed_dir = Path(config["data"]["processed_dir"])
    image_size: int = config["data"]["image_size"]

    all_embeddings: list[np.ndarray] = []
    metadata: dict[str, str] = {}
    global_idx = 0

    for person_name in sorted(class_map.keys()):
        person_dir = processed_dir / person_name
        if not person_dir.is_dir():
            logger.warning("Directory not found for '%s', skipping", person_name)
            continue

        embeddings = extract_embeddings(embedder, person_dir, image_size)
        if embeddings.shape[0] == 0:
            logger.warning("No images found for '%s', skipping", person_name)
            continue

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.clip(norms, 1e-8, None)

        intra_sim = _cosine_similarity_mean(embeddings)
        logger.info(
            "%-25s | images: %4d | mean_norm: %.4f | intra_cos_sim: %.4f",
            person_name,
            embeddings.shape[0],
            float(norms.mean()),
            intra_sim,
        )

        for emb in embeddings:
            all_embeddings.append(emb)
            metadata[str(global_idx)] = person_name
            global_idx += 1

    if not all_embeddings:
        logger.error("No embeddings collected — aborting database build")
        return

    embedding_matrix = np.stack(all_embeddings).astype(np.float32)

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
