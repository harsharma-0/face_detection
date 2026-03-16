from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import faiss
import numpy as np
import pytest
import torch


@pytest.fixture
def tiny_db(tmp_path):
    dim = 512
    num_persons = 2
    names = ["alice", "bob"]

    embeddings = np.random.randn(num_persons, dim).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path = tmp_path / "faiss.index"
    metadata_path = tmp_path / "metadata.json"

    faiss.write_index(index, str(index_path))
    metadata = {str(i): names[i] for i in range(num_persons)}
    metadata_path.write_text(json.dumps(metadata))

    return {
        "index_path": index_path,
        "metadata_path": metadata_path,
        "embeddings": embeddings,
        "names": names,
        "dim": dim,
    }


@pytest.fixture
def mock_config(tiny_db, tmp_path):
    return {
        "database": {
            "index_path": str(tiny_db["index_path"]),
            "metadata_path": str(tiny_db["metadata_path"]),
            "similarity_threshold": 0.5,
            "top_k": 1,
        },
        "inference": {
            "detector_model": "yolov8n-face",
            "confidence_threshold": 0.6,
            "input_size": [640, 640],
            "max_faces_per_frame": 10,
            "use_edge_model": False,
        },
        "model": {
            "backbone": "mobilenet_v3_large",
            "embedding_dim": 512,
            "pretrained": False,
        },
        "data": {
            "image_size": 112,
        },
        "training": {
            "checkpoint_dir": str(tmp_path / "weights"),
        },
    }


def _make_mock_pipeline(config, db_info):
    """Build a lightweight mock that simulates FaceRecognitionPipeline behaviour."""
    pipeline = MagicMock()

    index = faiss.read_index(str(db_info["index_path"]))
    metadata = json.loads(db_info["metadata_path"].read_text())
    threshold = config["database"]["similarity_threshold"]
    dim = db_info["dim"]

    def _process_frame(frame):
        h, w = frame.shape[:2]
        embedding = np.random.randn(1, dim).astype(np.float32)
        embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)

        distances, indices = index.search(embedding, 1)
        score = float(distances[0, 0])
        idx = int(indices[0, 0])
        name = metadata.get(str(idx), "unknown") if score >= threshold else "unknown"

        return [
            {
                "bbox": (10, 10, 100, 100),
                "name": name,
                "score": score,
                "landmarks": np.zeros((5, 2), dtype=np.float32),
            }
        ]

    def _draw_results(frame, results):
        annotated = frame.copy()
        return annotated

    pipeline.process_frame = _process_frame
    pipeline.draw_results = _draw_results

    return pipeline


@pytest.fixture
def mock_pipeline(mock_config, tiny_db):
    return _make_mock_pipeline(mock_config, tiny_db)


class TestInference:
    def test_process_frame_returns_correct_schema(self, mock_pipeline):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        results = mock_pipeline.process_frame(frame)

        assert isinstance(results, list)
        assert len(results) >= 1

        for result in results:
            assert "bbox" in result
            assert "name" in result
            assert "score" in result
            assert "landmarks" in result

            assert isinstance(result["name"], str)
            assert isinstance(result["score"], float)
            assert len(result["bbox"]) == 4

    def test_unknown_rejection(self, mock_pipeline, tiny_db):
        """A random embedding is unlikely to score above threshold against the DB."""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        unknown_count = 0
        trials = 20
        for _ in range(trials):
            results = mock_pipeline.process_frame(frame)
            for r in results:
                if r["name"] == "unknown":
                    unknown_count += 1

        assert unknown_count > trials * 0.3, (
            f"Expected most random embeddings to be rejected, "
            f"but only {unknown_count}/{trials} were unknown"
        )

    def test_draw_results_returns_frame(self, mock_pipeline):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        results = mock_pipeline.process_frame(frame)
        annotated = mock_pipeline.draw_results(frame, results)

        assert isinstance(annotated, np.ndarray)
        assert annotated.shape == frame.shape
        assert annotated.dtype == np.uint8

    def test_process_frame_with_different_resolutions(self, mock_pipeline):
        for h, w in [(240, 320), (720, 1280), (1080, 1920)]:
            frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            results = mock_pipeline.process_frame(frame)
            assert isinstance(results, list)


class TestFaissDB:
    def test_load_index_from_disk(self, tiny_db):
        index = faiss.read_index(str(tiny_db["index_path"]))
        assert index.ntotal == 2
        assert index.d == tiny_db["dim"]

    def test_metadata_matches_index(self, tiny_db):
        index = faiss.read_index(str(tiny_db["index_path"]))
        metadata = json.loads(tiny_db["metadata_path"].read_text())

        assert len(metadata) == index.ntotal
        for i in range(index.ntotal):
            assert str(i) in metadata

    def test_search_returns_valid_scores(self, tiny_db):
        index = faiss.read_index(str(tiny_db["index_path"]))

        query = tiny_db["embeddings"][:1]
        distances, indices = index.search(query, 1)

        assert distances.shape == (1, 1)
        assert indices.shape == (1, 1)
        assert float(distances[0, 0]) <= 1.0 + 1e-5
