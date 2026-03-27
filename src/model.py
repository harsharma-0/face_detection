from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

logger = logging.getLogger("drone_face")


_BACKBONE_REGISTRY: dict[str, tuple[Any, int]] = {
    "mobilenet_v3_large": (tv_models.mobilenet_v3_large, 960),
    "efficientnet_b0": (tv_models.efficientnet_b0, 1280),
}


class FaceEmbedder(nn.Module):

    def __init__(
        self,
        backbone_name: str,
        embedding_dim: int,
        pretrained: bool,
    ) -> None:
        super().__init__()
        if backbone_name not in _BACKBONE_REGISTRY:
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. "
                f"Choose from: {list(_BACKBONE_REGISTRY)}"
            )

        self.embedding_dim = embedding_dim

        factory, last_channel = _BACKBONE_REGISTRY[backbone_name]
        weights = "IMAGENET1K_V1" if pretrained else None
        backbone: nn.Module = factory(weights=weights)

        if backbone_name.startswith("mobilenet"):
            self.features = backbone.features
            self.pool = nn.AdaptiveAvgPool2d(1)
        else:
            self.features = backbone.features
            self.pool = nn.AdaptiveAvgPool2d(1)

        self.projector = nn.Sequential(
            nn.Linear(last_channel, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.projector(x)
        return F.normalize(x, p=2, dim=1)


class ArcFaceLoss(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        scale: float = 64.0,
        margin: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale = scale
        self.margin = margin

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self._cos_m = math.cos(margin)
        self._sin_m = math.sin(margin)
        # Threshold below which sin(theta) is numerically unstable
        self._threshold = math.cos(math.pi - margin)
        self._mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cos_theta = F.linear(F.normalize(embeddings, p=2, dim=1), w_norm)
        cos_theta = cos_theta.clamp(-1.0, 1.0)

        sin_theta = torch.sqrt(1.0 - cos_theta.pow(2))
        # cos(theta + m) = cos(theta)*cos(m) - sin(theta)*sin(m)
        cos_theta_m = cos_theta * self._cos_m - sin_theta * self._sin_m

        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)

        logits = torch.where(one_hot.bool(), cos_theta_m, cos_theta)
        logits = logits * self.scale

        return F.cross_entropy(logits, labels)


class FaceRecognitionModel(nn.Module):

    def __init__(self, config: dict[str, Any], num_classes: int) -> None:
        super().__init__()
        model_cfg = config["model"]

        self.embedder = FaceEmbedder(
            backbone_name=model_cfg["backbone"],
            embedding_dim=model_cfg["embedding_dim"],
            pretrained=model_cfg["pretrained"],
        )
        self.arcface = ArcFaceLoss(
            in_features=model_cfg["embedding_dim"],
            out_features=num_classes,
            scale=float(model_cfg["arcface_scale"]),
            margin=float(model_cfg["arcface_margin"]),
        )

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.embedder(images)
        loss = self.arcface(embeddings, labels)
        return loss, embeddings

    def get_embedder(self) -> FaceEmbedder:
        return self.embedder

    @contextmanager
    def inference_mode(self) -> Iterator[FaceEmbedder]:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            yield self.embedder
        if was_training:
            self.train()


def build_model(config: dict[str, Any], num_classes: int) -> FaceRecognitionModel:
    return FaceRecognitionModel(config, num_classes)


class InsightFaceEmbedder:
    """Wrapper around InsightFace's pre-trained w600k_r50 recognition model.

    Produces 512-dim L2-normalized embeddings using a model trained on
    600K identities — far more discriminative than a custom-trained model
    on a handful of classes.
    """

    EMBEDDING_DIM = 512

    def __init__(self, model_path: str | None = None, ctx_id: int = -1) -> None:
        import onnxruntime as ort

        if model_path is None:
            model_path = os.path.expanduser(
                "~/.insightface/models/buffalo_l/w600k_r50.onnx"
            )
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"InsightFace recognition model not found at {model_path}. "
                "Run `insightface.app.FaceAnalysis(name='buffalo_l')` once to download it."
            )

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ctx_id >= 0 else ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(model_path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        logger.info("Loaded InsightFace recognition model from %s", model_path)

    def _preprocess(self, bgr_face: np.ndarray) -> np.ndarray:
        """Convert a 112x112 BGR uint8 face to model input format."""
        img = cv2.cvtColor(bgr_face, cv2.COLOR_BGR2RGB)
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)
        img = (img - 127.5) / 127.5
        return img

    def get_embedding(self, bgr_face: np.ndarray) -> np.ndarray:
        blob = self._preprocess(bgr_face)[np.newaxis, ...]
        emb = self._session.run(None, {self._input_name: blob})[0][0]
        norm = np.linalg.norm(emb)
        return emb / max(norm, 1e-8)

    def get_embeddings_batch(self, faces: list[np.ndarray]) -> np.ndarray:
        blob = np.stack([self._preprocess(f) for f in faces])
        embs = self._session.run(None, {self._input_name: blob})[0]
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return embs / np.clip(norms, 1e-8, None)
