from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, random_split

from src.utils import ensure_dir, load_config

logger = logging.getLogger("drone_face")

REFERENCE_LANDMARKS_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_face(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    src_pts = landmarks.astype(np.float32).reshape(5, 2)
    transform_matrix, _ = cv2.estimateAffinePartial2D(
        src_pts, REFERENCE_LANDMARKS_112, method=cv2.LMEDS
    )
    aligned = cv2.warpAffine(
        image, transform_matrix, (112, 112), borderValue=(0, 0, 0)
    )
    return aligned


def preprocess_face(image: np.ndarray) -> np.ndarray | None:
    """OpenCV-based quality checks and cleaning for a cropped face image.

    Returns the cleaned image, or None if the image fails quality checks.
    """
    if image is None or image.size == 0:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 30.0:
        logger.debug("Skipping blurry image (laplacian=%.1f)", laplacian_var)
        return None

    mean_brightness = gray.mean()
    if mean_brightness < 20 or mean_brightness > 240:
        logger.debug("Skipping over/under-exposed image (mean=%.1f)", mean_brightness)
        return None

    image = cv2.fastNlMeansDenoisingColored(image, None, 6, 6, 7, 21)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_channel = clahe.apply(l_channel)
    image = cv2.cvtColor(cv2.merge([l_channel, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    return image


def get_train_transform(image_size: int) -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.3, contrast_limit=0.3, p=0.5
            ),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.Rotate(limit=20, p=0.5),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(4, 12),
                hole_width_range=(4, 12),
                p=0.3,
            ),
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4
            ),
            A.GaussNoise(p=0.2),
            A.Perspective(scale=(0.02, 0.05), p=0.3),
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2(),
        ]
    )


def get_val_transform(image_size: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2(),
        ]
    )


class FaceDataset(Dataset):
    def __init__(
        self,
        processed_dir: Path,
        class_map: dict[str, int],
        transform: A.Compose | None = None,
    ) -> None:
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        for person_name, label in class_map.items():
            person_dir = processed_dir / person_name
            if not person_dir.is_dir():
                continue
            for img_path in sorted(person_dir.glob("*.jpg")):
                self.samples.append((img_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented["image"]
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0

        return image, label


def _load_face_detector() -> Any:
    try:
        from insightface.app import FaceAnalysis

        detector = FaceAnalysis(
            name="buffalo_l", allowed_modules=["detection", "landmark_2d_106"]
        )
        detector.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(640, 640))
        return detector
    except (ImportError, Exception) as exc:
        logger.warning("insightface unavailable (%s), falling back to Haar cascade", exc)
        return None


def _detect_with_insightface(
    detector: Any, image: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None]:
    faces = detector.get(image)
    if not faces:
        return None, None
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    bbox = face.bbox.astype(int)
    landmarks = face.landmark_2d_106 if hasattr(face, "landmark_2d_106") else None

    if landmarks is not None and landmarks.shape[0] >= 106:
        kps = np.array(
            [
                landmarks[38],   # left eye
                landmarks[88],   # right eye
                landmarks[86],   # nose
                landmarks[52],   # left mouth
                landmarks[61],   # right mouth
            ],
            dtype=np.float32,
        )
    elif hasattr(face, "kps") and face.kps is not None:
        kps = face.kps.astype(np.float32)
    else:
        kps = None

    return bbox, kps


def _detect_with_cascade(
    image: np.ndarray, image_size: int
) -> tuple[np.ndarray | None, None]:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detections = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(detections) == 0:
        return None, None

    x, y, w, h = max(detections, key=lambda d: d[2] * d[3])
    bbox = np.array([x, y, x + w, y + h], dtype=int)
    return bbox, None


def _crop_face(image: np.ndarray, bbox: np.ndarray, image_size: int) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = image[y1:y2, x1:x2]
    return cv2.resize(crop, (image_size, image_size))


def run_preprocessing(config: dict[str, Any]) -> None:
    data_cfg = config["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    processed_dir = Path(data_cfg["processed_dir"])
    image_size: int = data_cfg["image_size"]
    min_images: int = data_cfg["min_images_per_person"]
    class_map_path = Path(data_cfg["class_map_path"])

    ensure_dir(processed_dir)

    detector = _load_face_detector()

    class_map: dict[str, int] = {}
    stats: dict[str, dict[str, int]] = {}
    label_counter = 0

    person_dirs = sorted(
        [d for d in raw_dir.iterdir() if d.is_dir()],
        key=lambda p: p.name,
    )

    for person_dir in person_dirs:
        person_name = person_dir.name
        out_dir = processed_dir / person_name
        ensure_dir(out_dir)

        class_map[person_name] = label_counter
        label_counter += 1

        processed_count = 0
        skipped_count = 0

        for img_path in sorted(person_dir.glob("*.jpg")):
            image = cv2.imread(str(img_path))
            if image is None:
                skipped_count += 1
                continue

            if detector is not None:
                bbox, landmarks = _detect_with_insightface(detector, image)
            else:
                bbox, landmarks = _detect_with_cascade(image, image_size)

            if bbox is None:
                skipped_count += 1
                continue

            if landmarks is not None:
                face = align_face(image, landmarks)
                face = cv2.resize(face, (image_size, image_size))
            else:
                face = _crop_face(image, bbox, image_size)

            cv2.imwrite(str(out_dir / img_path.name), face)
            processed_count += 1

        stats[person_name] = {
            "processed": processed_count,
            "skipped": skipped_count,
        }

        if processed_count < min_images:
            logger.warning(
                "%s: only %d images (minimum %d)",
                person_name,
                processed_count,
                min_images,
            )
        logger.info(
            "%s: %d processed, %d skipped", person_name, processed_count, skipped_count
        )

    ensure_dir(class_map_path.parent)
    class_map_path.write_text(json.dumps(class_map, indent=2))
    logger.info("Class map saved to %s (%d classes)", class_map_path, len(class_map))

    manifest = {
        "num_classes": len(class_map),
        "image_size": image_size,
        "per_person": stats,
    }
    manifest_path = processed_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("Manifest saved to %s", manifest_path)


def create_dataloaders(
    config: dict[str, Any],
) -> tuple[DataLoader, DataLoader]:
    data_cfg = config["data"]
    training_cfg = config["training"]

    processed_dir = Path(data_cfg["processed_dir"])
    class_map_path = Path(data_cfg["class_map_path"])
    image_size: int = data_cfg["image_size"]
    val_split: float = data_cfg["val_split"]
    batch_size: int = training_cfg["batch_size"]
    num_workers: int = training_cfg.get("num_workers", 4)

    class_map: dict[str, int] = json.loads(class_map_path.read_text())

    train_transform = get_train_transform(image_size)
    val_transform = get_val_transform(image_size)

    full_dataset = FaceDataset(processed_dir, class_map, transform=None)
    total = len(full_dataset)
    val_size = int(total * val_split)
    train_size = total - val_size

    gen = torch.Generator().manual_seed(42)
    train_indices, val_indices = torch.utils.data.random_split(
        range(total), [train_size, val_size], generator=gen,
    )

    train_ds = FaceDataset(processed_dir, class_map, transform=train_transform)
    val_ds = FaceDataset(processed_dir, class_map, transform=val_transform)

    train_ds = torch.utils.data.Subset(train_ds, train_indices.indices)
    val_ds = torch.utils.data.Subset(val_ds, val_indices.indices)

    effective_batch = min(batch_size, train_size) if train_size > 0 else batch_size
    train_loader = DataLoader(
        train_ds,
        batch_size=effective_batch,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(train_size > effective_batch),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(val_size, 1)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    logger.info(
        "Dataloaders ready — train: %d samples, val: %d samples",
        train_size,
        val_size,
    )
    return train_loader, val_loader


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess face images")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    from src.utils import setup_logging

    setup_logging(cfg)
    run_preprocessing(cfg)
