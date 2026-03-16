from __future__ import annotations

import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import faiss
import numpy as np
import torch

from src.data_pipeline import align_face
from src.model import FaceEmbedder
from src.utils import Timer, draw_bbox, get_device

logger = logging.getLogger("drone_face")


class FaceDetector:
    """Swappable face detector supporting YOLOv8-face and RetinaFace backends."""

    def __init__(self, config: dict[str, Any], device: torch.device) -> None:
        inf_cfg = config["inference"]
        self._conf_thresh: float = float(inf_cfg["confidence_threshold"])
        self._max_faces: int = int(inf_cfg["max_faces_per_frame"])
        self._input_size: tuple[int, int] = tuple(inf_cfg["input_size"])
        detector_name: str = inf_cfg["detector_model"]

        if detector_name.startswith("yolov8"):
            from ultralytics import YOLO

            self._backend = "yolo"
            self._model: Any = YOLO(f"{detector_name}.pt")
            self._model.to(device)
        elif detector_name == "retinaface":
            from insightface.app import FaceAnalysis

            self._backend = "insightface"
            ctx_id = 0 if device.type == "cuda" else -1
            self._model = FaceAnalysis(
                name="buffalo_l", allowed_modules=["detection"],
            )
            self._model.prepare(ctx_id=ctx_id, det_size=self._input_size)
        else:
            raise ValueError(f"Unsupported detector: {detector_name}")

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        if self._backend == "yolo":
            return self._detect_yolo(frame)
        return self._detect_retinaface(frame)

    def _detect_yolo(self, frame: np.ndarray) -> list[dict[str, Any]]:
        results = self._model.predict(
            frame,
            imgsz=self._input_size[0],
            conf=self._conf_thresh,
            verbose=False,
        )
        detections: list[dict[str, Any]] = []
        for r in results:
            if r.boxes is None:
                continue
            confs = r.boxes.conf.cpu().numpy()
            xyxys = r.boxes.xyxy.cpu().numpy().astype(np.int32)
            has_kps = hasattr(r, "keypoints") and r.keypoints is not None
            kps_all = r.keypoints.xy.cpu().numpy() if has_kps else None

            for i in range(len(confs)):
                c = float(confs[i])
                if c < self._conf_thresh:
                    continue
                lm: np.ndarray | None = None
                if kps_all is not None and kps_all.shape[1] >= 5:
                    lm = kps_all[i, :5].astype(np.float32)
                detections.append({
                    "bbox": xyxys[i].tolist(),
                    "confidence": c,
                    "landmarks": lm,
                })

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections[: self._max_faces]

    def _detect_retinaface(self, frame: np.ndarray) -> list[dict[str, Any]]:
        faces = self._model.get(frame)
        detections: list[dict[str, Any]] = []
        for face in faces:
            c = float(face.det_score)
            if c < self._conf_thresh:
                continue
            lm: np.ndarray | None = None
            if hasattr(face, "kps") and face.kps is not None:
                lm = face.kps[:5].astype(np.float32)
            detections.append({
                "bbox": face.bbox.astype(np.int32).tolist(),
                "confidence": c,
                "landmarks": lm,
            })

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections[: self._max_faces]


class FaceRecognitionPipeline:
    """End-to-end detect -> align -> embed -> search pipeline.

    All file I/O and model loading happens in __init__. The hot path
    (process_frame) performs zero disk access and a single batched
    forward pass for embedding extraction.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._device = get_device(config)
        inf_cfg = config["inference"]
        db_cfg = config["database"]
        model_cfg = config["model"]

        self._image_size: int = int(config["data"]["image_size"])
        self._top_k: int = int(db_cfg["top_k"])
        self._sim_thresh: float = float(db_cfg["similarity_threshold"])
        self._max_faces: int = int(inf_cfg["max_faces_per_frame"])
        self._use_edge: bool = bool(inf_cfg.get("use_edge_model", False))

        # ---------- detector ----------
        self._detector = FaceDetector(config, self._device)

        # ---------- embedder ----------
        if self._use_edge:
            from edge.edge_runner import EdgeRunner

            self._edge_runner: Any = EdgeRunner(config)
            self._embedder: FaceEmbedder | None = None
        else:
            self._embedder = self._load_embedder(config, model_cfg)
            self._edge_runner = None

        # ---------- FAISS index + metadata ----------
        self._index: faiss.Index = faiss.read_index(str(Path(db_cfg["index_path"])))
        self._is_ip: bool = (
            self._index.metric_type == faiss.METRIC_INNER_PRODUCT
        )

        with open(Path(db_cfg["metadata_path"]), "r") as fh:
            self._metadata: dict[str, str] = json.load(fh)

        # ---------- pre-allocated buffers ----------
        self._batch_buf = torch.zeros(
            self._max_faces, 3, self._image_size, self._image_size,
            dtype=torch.float32,
            device=self._device,
        )
        self._norm_mean = torch.tensor(
            [0.485, 0.456, 0.406], dtype=torch.float32, device=self._device,
        ).view(3, 1, 1)
        self._norm_std = torch.tensor(
            [0.229, 0.224, 0.225], dtype=torch.float32, device=self._device,
        ).view(3, 1, 1)

        # ---------- FPS bookkeeping ----------
        self._frame_times: deque[float] = deque(maxlen=30)

        logger.info(
            "Pipeline ready — device=%s, edge=%s, index_size=%d",
            self._device, self._use_edge, self._index.ntotal,
        )

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _load_embedder(
        self, config: dict[str, Any], model_cfg: dict[str, Any],
    ) -> FaceEmbedder:
        embedder = FaceEmbedder(
            backbone_name=model_cfg["backbone"],
            embedding_dim=int(model_cfg["embedding_dim"]),
            pretrained=bool(model_cfg["pretrained"]),
        )
        ckpt_path = Path(config["training"]["checkpoint_dir"]) / "best.pth"
        ckpt = torch.load(ckpt_path, map_location=self._device, weights_only=False)

        if "embedder" in ckpt:
            embedder.load_state_dict(ckpt["embedder"])
        elif "model_state_dict" in ckpt:
            prefix = "embedder."
            state = {
                k[len(prefix):]: v
                for k, v in ckpt["model_state_dict"].items()
                if k.startswith(prefix)
            }
            embedder.load_state_dict(state)
        else:
            embedder.load_state_dict(ckpt)

        embedder.to(self._device).eval()
        return embedder

    # ------------------------------------------------------------------
    # Per-face helpers (called inside the hot loop)
    # ------------------------------------------------------------------

    def _align_crop(self, frame: np.ndarray, det: dict[str, Any]) -> np.ndarray:
        """Return an aligned (or naively cropped) face as BGR HWC uint8."""
        lm = det["landmarks"]
        if lm is not None:
            face = align_face(frame, lm)
        else:
            x1, y1, x2, y2 = det["bbox"]
            h, w = frame.shape[:2]
            face = frame[max(0, y1): min(h, y2), max(0, x1): min(w, x2)]

        if face.shape[0] != self._image_size or face.shape[1] != self._image_size:
            face = cv2.resize(
                face, (self._image_size, self._image_size),
                interpolation=cv2.INTER_LINEAR,
            )
        return face

    def _preprocess_to_buffer(
        self, crops: list[np.ndarray], n: int,
    ) -> torch.Tensor:
        """Write *n* BGR crops into the pre-allocated batch tensor and normalise."""
        for i in range(n):
            rgb = cv2.cvtColor(crops[i], cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb.transpose(2, 0, 1)).to(
                device=self._device, dtype=torch.float32, non_blocking=True,
            )
            t.div_(255.0)
            self._batch_buf[i] = t

        batch = self._batch_buf[:n]
        batch.sub_(self._norm_mean).div_(self._norm_std)
        return batch

    def _search(self, embeddings: np.ndarray) -> list[tuple[str, float]]:
        distances, indices = self._index.search(embeddings, self._top_k)
        out: list[tuple[str, float]] = []
        for i in range(len(embeddings)):
            idx = int(indices[i, 0])
            dist = float(distances[i, 0])
            sim = dist if self._is_ip else 1.0 / (1.0 + dist)

            if idx >= 0 and sim >= self._sim_thresh:
                name = self._metadata.get(str(idx), "unknown")
            else:
                name = "unknown"
            out.append((name, sim))
        return out

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> list[dict[str, Any]]:
        self._frame_times.append(time.perf_counter())

        # DETECT
        with Timer() as t_det:
            detections = self._detector.detect(frame)

        if not detections:
            logger.debug("det=%.1fms | 0 faces", t_det.elapsed_ms)
            return []

        n = len(detections)

        # ALIGN / CROP
        with Timer() as t_align:
            crops = [self._align_crop(frame, d) for d in detections]

        # EMBED (single batched forward pass)
        with Timer() as t_emb:
            if self._use_edge:
                emb_np = np.stack(
                    [self._edge_runner.run(c) for c in crops],
                ).astype(np.float32)
            else:
                batch = self._preprocess_to_buffer(crops, n)
                with torch.no_grad():
                    emb_np = self._embedder(batch).cpu().numpy()  # type: ignore[union-attr]

        # SEARCH
        with Timer() as t_search:
            matches = self._search(emb_np)

        results: list[dict[str, Any]] = [
            {
                "bbox": det["bbox"],
                "name": name,
                "score": score,
                "landmarks": det["landmarks"],
            }
            for det, (name, score) in zip(detections, matches)
        ]

        logger.debug(
            "det=%.1fms align=%.1fms emb=%.1fms search=%.1fms | faces=%d",
            t_det.elapsed_ms,
            t_align.elapsed_ms,
            t_emb.elapsed_ms,
            t_search.elapsed_ms,
            n,
        )
        return results

    @property
    def fps(self) -> float:
        times = self._frame_times
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 0.0 else 0.0

    def draw_results(
        self, frame: np.ndarray, results: list[dict[str, Any]],
    ) -> np.ndarray:
        out = frame.copy()
        for r in results:
            color = (0, 255, 0) if r["name"] != "unknown" else (0, 0, 255)
            draw_bbox(out, tuple(r["bbox"]), r["name"], r["score"], color)

        cv2.putText(
            out,
            f"FPS: {self.fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return out
