from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import torch

from src.data_pipeline import FaceDataset, align_face, get_augmentation_pipeline


@pytest.fixture
def dummy_config(tmp_path):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    class_map_path = tmp_path / "class_map.json"
    class_map_path.write_text("{}")
    return {
        "data": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(processed_dir),
            "image_size": 112,
            "min_images_per_person": 3,
            "val_split": 0.2,
            "class_map_path": str(class_map_path),
        },
        "training": {
            "batch_size": 2,
            "num_workers": 0,
        },
    }


@pytest.fixture
def dummy_processed_dir(tmp_path):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()

    class_map = {}
    persons = ["alice", "bob"]

    for label, name in enumerate(persons):
        person_dir = processed_dir / name
        person_dir.mkdir()
        class_map[name] = label

        for i in range(3):
            img = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
            cv2.imwrite(str(person_dir / f"{i:03d}.jpg"), img)

    return processed_dir, class_map


class TestFaceDataset:
    def test_dataset_loads(self, dummy_processed_dir):
        processed_dir, class_map = dummy_processed_dir
        dataset = FaceDataset(processed_dir, class_map)
        assert len(dataset) == 6  # 2 persons * 3 images

    def test_dataset_getitem_shape(self, dummy_processed_dir):
        processed_dir, class_map = dummy_processed_dir
        transform = get_augmentation_pipeline(112)
        dataset = FaceDataset(processed_dir, class_map, transform=transform)

        tensor, label = dataset[0]
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 112, 112)
        assert isinstance(label, int)
        assert 0 <= label < 2

    def test_dataset_without_transform(self, dummy_processed_dir):
        processed_dir, class_map = dummy_processed_dir
        dataset = FaceDataset(processed_dir, class_map, transform=None)

        tensor, label = dataset[0]
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 112, 112)

    def test_augmentations_dont_crash(self):
        pipeline = get_augmentation_pipeline(112)
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        result = pipeline(image=img)
        assert result["image"].shape == (3, 112, 112)
        assert isinstance(result["image"], torch.Tensor)

    def test_empty_class_map(self, tmp_path):
        processed_dir = tmp_path / "empty"
        processed_dir.mkdir()
        dataset = FaceDataset(processed_dir, {})
        assert len(dataset) == 0


class TestPreprocessing:
    def test_align_face_output_shape(self):
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        landmarks = np.array(
            [
                [200.0, 200.0],
                [400.0, 200.0],
                [300.0, 300.0],
                [220.0, 380.0],
                [380.0, 380.0],
            ],
            dtype=np.float32,
        )
        aligned = align_face(img, landmarks)
        assert aligned.shape == (112, 112, 3)
        assert aligned.dtype == np.uint8

    def test_align_face_deterministic(self):
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        landmarks = np.array(
            [
                [200.0, 200.0],
                [400.0, 200.0],
                [300.0, 300.0],
                [220.0, 380.0],
                [380.0, 380.0],
            ],
            dtype=np.float32,
        )
        aligned_1 = align_face(img, landmarks)
        aligned_2 = align_face(img, landmarks)
        np.testing.assert_array_equal(aligned_1, aligned_2)

    def test_align_face_small_image(self):
        img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        landmarks = np.array(
            [
                [10.0, 15.0],
                [35.0, 15.0],
                [22.0, 28.0],
                [14.0, 40.0],
                [32.0, 40.0],
            ],
            dtype=np.float32,
        )
        aligned = align_face(img, landmarks)
        assert aligned.shape == (112, 112, 3)
