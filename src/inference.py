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
from src.model import InsightFaceEmbedder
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

        # ---------- embedder (InsightFace pre-trained) ----------
        insightface_path = model_cfg.get("insightface_model_path", None)
        self._insightface_embedder = InsightFaceEmbedder(
            model_path=insightface_path,
        )

        # ---------- FAISS index + metadata ----------
        self._index: faiss.Index = faiss.read_index(str(Path(db_cfg["index_path"])))
        self._is_ip: bool = (
            self._index.metric_type == faiss.METRIC_INNER_PRODUCT
        )

        with open(Path(db_cfg["metadata_path"]), "r") as fh:
            self._metadata: dict[str, str] = json.load(fh)

        # ---------- FPS bookkeeping ----------
        self._frame_times: deque[float] = deque(maxlen=30)

        logger.info(
            "Pipeline ready — device=%s, index_size=%d",
            self._device, self._index.ntotal,
        )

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

    def _search(self, embeddings: np.ndarray) -> list[tuple[str, float]]:
        k = min(self._top_k, self._index.ntotal)
        if k == 0:
            return [("unknown", 0.0)] * len(embeddings)

        distances, indices = self._index.search(embeddings, k)
        out: list[tuple[str, float]] = []
        for i in range(len(embeddings)):
            sims = distances[i] if self._is_ip else 1.0 / (1.0 + distances[i])
            valid = [(self._metadata.get(str(int(indices[i, j])), "unknown"), float(sims[j]))
                     for j in range(k)
                     if int(indices[i, j]) >= 0 and float(sims[j]) >= self._sim_thresh]

            if not valid:
                out.append(("unknown", float(sims[0]) if k > 0 else 0.0))
                continue

            from collections import Counter
            votes = Counter(name for name, _ in valid)
            best_name = votes.most_common(1)[0][0]
            best_sim = max(s for n, s in valid if n == best_name)
            out.append((best_name, best_sim))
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

        # EMBED (InsightFace pre-trained model)
        with Timer() as t_emb:
            emb_np = self._insightface_embedder.get_embeddings_batch(crops)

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

        match_str = " | ".join(f"{r['name']}={r['score']:.3f}" for r in results)
        logger.debug(
            "faces=%d | %s | det=%.0fms emb=%.0fms",
            n, match_str, t_det.elapsed_ms, t_emb.elapsed_ms,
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
