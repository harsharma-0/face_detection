from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


logger = logging.getLogger("drone_face")


class EdgeRunner:

    def __init__(self, config: dict[str, Any]) -> None:
        self._image_size: int = config["data"]["image_size"]
        edge_cfg = config["edge"]

        self._runtime: str = ""
        self._session: Any = None
        self._interpreter: Any = None
        self._trt_context: Any = None
        self._trt_bindings: Any = None
        self._embedding_dim: int = config["model"]["embedding_dim"]
        self._latency_ms: float = 0.0

        self._init_runtime(edge_cfg)
        self._warmup(edge_cfg.get("warmup_runs", 10))

    def _init_runtime(self, edge_cfg: dict[str, Any]) -> None:
        trt_path = Path(edge_cfg["tensorrt_path"])
        onnx_path = Path(edge_cfg["onnx_path"])
        tflite_path = Path(edge_cfg["tflite_path"])

        if self._try_tensorrt(trt_path):
            return
        if self._try_onnx(onnx_path):
            return
        if self._try_tflite(tflite_path):
            return

        raise RuntimeError(
            "No supported edge runtime found. Ensure at least one of "
            f"[{trt_path}, {onnx_path}, {tflite_path}] exists with matching runtime installed."
        )

    def _try_tensorrt(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            import tensorrt as trt

            trt_logger = trt.Logger(trt.Logger.WARNING)
            with open(path, "rb") as f, trt.Runtime(trt_logger) as runtime:
                engine = runtime.deserialize_cuda_engine(f.read())

            self._trt_context = engine.create_execution_context()
            self._runtime = "tensorrt"
            logger.info("Loaded TensorRT engine from %s", path)
            return True
        except (ImportError, Exception) as exc:
            logger.debug("TensorRT init failed: %s", exc)
            return False

    def _try_onnx(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            import onnxruntime as ort

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in ort.get_available_providers()
                else ["CPUExecutionProvider"]
            )
            self._session = ort.InferenceSession(str(path), providers=providers)
            self._runtime = "onnxruntime"
            logger.info("Loaded ONNX model from %s (providers=%s)", path, providers)
            return True
        except (ImportError, Exception) as exc:
            logger.debug("ONNX Runtime init failed: %s", exc)
            return False

    def _try_tflite(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                from tensorflow.lite import Interpreter  # type: ignore[import-untyped]

            self._interpreter = Interpreter(model_path=str(path))
            self._interpreter.allocate_tensors()
            self._runtime = "tflite"
            logger.info("Loaded TFLite model from %s", path)
            return True
        except (ImportError, Exception) as exc:
            logger.debug("TFLite init failed: %s", exc)
            return False

    def _warmup(self, num_runs: int) -> None:
        dummy = np.random.randint(0, 255, (self._image_size, self._image_size, 3), dtype=np.uint8)
        latencies: list[float] = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            self.run(dummy)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        latencies.sort()
        self._latency_ms = latencies[len(latencies) // 2] if latencies else 0.0
        logger.info(
            "Warmup done (%d runs) — median latency: %.2f ms [runtime=%s]",
            num_runs,
            self._latency_ms,
            self._runtime,
        )

    def preprocess(self, face_crop: np.ndarray) -> np.ndarray:
        img = cv2.resize(face_crop, (self._image_size, self._image_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std

        img = np.transpose(img, (2, 0, 1))
        return np.expand_dims(img, axis=0).astype(np.float32)

    def run(self, face_crop: np.ndarray) -> np.ndarray:
        tensor = self.preprocess(face_crop)

        if self._runtime == "onnxruntime":
            embedding = self._run_onnx(tensor)
        elif self._runtime == "tflite":
            embedding = self._run_tflite(tensor)
        elif self._runtime == "tensorrt":
            embedding = self._run_tensorrt(tensor)
        else:
            raise RuntimeError("No runtime loaded")

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.reshape(self._embedding_dim)

    def _run_onnx(self, tensor: np.ndarray) -> np.ndarray:
        input_name = self._session.get_inputs()[0].name
        result = self._session.run(None, {input_name: tensor})
        return result[0]

    def _run_tflite(self, tensor: np.ndarray) -> np.ndarray:
        input_details = self._interpreter.get_input_details()
        output_details = self._interpreter.get_output_details()
        self._interpreter.set_tensor(input_details[0]["index"], tensor)
        self._interpreter.invoke()
        return self._interpreter.get_tensor(output_details[0]["index"])

    def _run_tensorrt(self, tensor: np.ndarray) -> np.ndarray:
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda

        output = np.empty((1, self._embedding_dim), dtype=np.float32)
        d_input = cuda.mem_alloc(tensor.nbytes)
        d_output = cuda.mem_alloc(output.nbytes)
        cuda.memcpy_htod(d_input, tensor)
        self._trt_context.execute_v2(bindings=[int(d_input), int(d_output)])
        cuda.memcpy_dtoh(output, d_output)
        d_input.free()
        d_output.free()
        return output

    @property
    def runtime_name(self) -> str:
        return self._runtime

    @property
    def latency_ms(self) -> float:
        return self._latency_ms


if __name__ == "__main__":
    import argparse

    from src.utils import load_config, setup_logging

    parser = argparse.ArgumentParser(description="Quick-test the EdgeRunner")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config)

    runner = EdgeRunner(config)

    img_size = config["data"]["image_size"]
    dummy = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
    embedding = runner.run(dummy)

    print(f"Runtime : {runner.runtime_name}")
    print(f"Latency : {runner.latency_ms:.2f} ms")
    print(f"Embedding shape: {embedding.shape}")
    print(f"L2 norm : {np.linalg.norm(embedding):.6f}")
