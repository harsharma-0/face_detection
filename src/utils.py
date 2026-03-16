from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    project_root = config_path.parent.parent

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    def _resolve_paths(d: dict, root: Path) -> dict:
        for key, value in d.items():
            if isinstance(value, dict):
                _resolve_paths(value, root)
            elif isinstance(value, str) and (key.endswith("_dir") or key.endswith("_path")):
                d[key] = (root / value).resolve()
        return d

    return _resolve_paths(config, project_root)


def get_device(config: dict[str, Any]) -> torch.device:
    device_cfg = config.get("training", {}).get("device", "auto")
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return torch.device(device_cfg)
    except RuntimeError:
        return torch.device("cpu")


def setup_logging(config: dict[str, Any]) -> logging.Logger:
    log_cfg = config.get("logging", {})
    level_name = log_cfg.get("level", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logger = logging.getLogger("drone_face")
    logger.setLevel(level)

    if not logger.handlers:
        console = logging.StreamHandler()
        console.setLevel(level)
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console.setFormatter(formatter)
        logger.addHandler(console)

    if log_cfg.get("tensorboard", False):
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_log_dir = log_cfg.get("log_dir", "runs")
            writer = SummaryWriter(log_dir=str(tb_log_dir))
            logger.tb_writer = writer  # type: ignore[attr-defined]
        except ImportError:
            logger.warning("tensorboard not installed — skipping TensorBoard writer")

    return logger


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._val: float = 0.0
        self._sum: float = 0.0
        self._count: int = 0

    def update(self, val: float, n: int = 1) -> None:
        self._val = val
        self._sum += val * n
        self._count += n

    @property
    def val(self) -> float:
        return self._val

    @property
    def avg(self) -> float:
        return self._sum / self._count if self._count else 0.0

    @property
    def sum(self) -> float:
        return self._sum

    @property
    def count(self) -> int:
        return self._count


class Timer:
    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def cosine_similarity_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Assumes a and b are already L2-normalized; result is simply the dot product.
    return torch.mm(a, b.t())


def draw_bbox(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    name: str,
    score: float,
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"{name} {score:.2f}"
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x1, y1 - th - baseline - 4), (x1 + tw, y1), color, cv2.FILLED)
    cv2.putText(
        frame, label, (x1, y1 - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA,
    )
    return frame


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
