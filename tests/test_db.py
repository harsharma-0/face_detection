from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest


def _build_test_index(num_persons: int, dim: int):
    embeddings = np.random.randn(num_persons, dim).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, 1e-8, None)

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    metadata = {str(i): f"person_{i}" for i in range(num_persons)}
    return index, metadata, embeddings


class TestDatabase:
    def test_faiss_index_creation(self, tmp_path):
        dim = 512
        num_persons = 5
        index, metadata, embeddings = _build_test_index(num_persons, dim)

        assert index.ntotal == num_persons
        assert index.d == dim

        index_path = tmp_path / "test.index"
        faiss.write_index(index, str(index_path))
        loaded = faiss.read_index(str(index_path))
        assert loaded.ntotal == num_persons

    def test_metadata_consistency(self, tmp_path):
        dim = 512
        num_persons = 8
        index, metadata, embeddings = _build_test_index(num_persons, dim)

        metadata_path = tmp_path / "metadata.json"
        metadata_path.write_text(json.dumps(metadata))
        loaded_metadata = json.loads(metadata_path.read_text())

        assert len(loaded_metadata) == index.ntotal

        for idx in range(index.ntotal):
            assert str(idx) in loaded_metadata
            assert isinstance(loaded_metadata[str(idx)], str)

    def test_cosine_similarity_on_normalized_vectors(self):
        dim = 128

        v1 = np.array([1.0] + [0.0] * (dim - 1), dtype=np.float32).reshape(1, dim)
        v2 = np.array([1.0] + [0.0] * (dim - 1), dtype=np.float32).reshape(1, dim)
        v3 = np.array([0.0, 1.0] + [0.0] * (dim - 2), dtype=np.float32).reshape(1, dim)

        all_vecs = np.vstack([v1, v2, v3])
        index = faiss.IndexFlatIP(dim)
        index.add(all_vecs)

        distances, indices = index.search(v1, 3)

        assert indices[0, 0] in (0, 1)
        np.testing.assert_almost_equal(distances[0, 0], 1.0, decimal=5)

        orthogonal_idx = np.where(indices[0] == 2)[0][0]
        np.testing.assert_almost_equal(
            distances[0, orthogonal_idx], 0.0, decimal=5
        )

    def test_search_top_k(self):
        dim = 64
        num_persons = 10
        index, metadata, embeddings = _build_test_index(num_persons, dim)

        query = embeddings[:1]
        k = 3
        distances, indices = index.search(query, k)

        assert distances.shape == (1, k)
        assert indices.shape == (1, k)
        assert indices[0, 0] == 0
        assert distances[0, 0] >= distances[0, 1]
        assert distances[0, 1] >= distances[0, 2]

    def test_empty_index(self):
        dim = 512
        index = faiss.IndexFlatIP(dim)
        assert index.ntotal == 0

        query = np.random.randn(1, dim).astype(np.float32)
        query /= np.linalg.norm(query, axis=1, keepdims=True)
        distances, indices = index.search(query, 1)
        assert indices[0, 0] == -1

    def test_add_incremental(self):
        dim = 256
        index = faiss.IndexFlatIP(dim)

        for i in range(5):
            vec = np.random.randn(1, dim).astype(np.float32)
            vec /= np.linalg.norm(vec, axis=1, keepdims=True)
            index.add(vec)
            assert index.ntotal == i + 1

    def test_l2_normalized_self_similarity(self):
        dim = 512
        vec = np.random.randn(1, dim).astype(np.float32)
        vec /= np.linalg.norm(vec)

        index = faiss.IndexFlatIP(dim)
        index.add(vec)

        distances, _ = index.search(vec, 1)
        np.testing.assert_almost_equal(distances[0, 0], 1.0, decimal=4)
