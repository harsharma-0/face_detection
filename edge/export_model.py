from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.model import FaceEmbedder
from src.utils import ensure_dir, load_config, setup_logging


def _file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def _load_embedder(config: dict[str, Any]) -> FaceEmbedder:
    model_cfg = config["model"]
    embedder = FaceEmbedder(
        backbone_name=model_cfg["backbone"],
        embedding_dim=model_cfg["embedding_dim"],
        pretrained=False,
    )
    ckpt_path = Path(config["training"]["checkpoint_dir"]) / "best.pth"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    full_state = checkpoint["model_state_dict"]
    prefix = "embedder."
    embedder_state = {
        k[len(prefix):]: v for k, v in full_state.items() if k.startswith(prefix)
    }
    embedder.load_state_dict(embedder_state)
    embedder.eval()
    return embedder


def _dummy_input(config: dict[str, Any]) -> torch.Tensor:
    img_size = config["data"]["image_size"]
    return torch.randn(1, 3, img_size, img_size)


def export_to_onnx(config: dict[str, Any]) -> Path:
    logger = logging.getLogger("drone_face")
    edge_cfg = config["edge"]
    onnx_path = Path(edge_cfg["onnx_path"])
    ensure_dir(onnx_path.parent)

    embedder = _load_embedder(config)
    dummy = _dummy_input(config)

    logger.info("Exporting ONNX model to %s (opset 17)", onnx_path)
    torch.onnx.export(
        embedder,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    try:
        import onnx
        from onnxsim import simplify

        model_onnx = onnx.load(str(onnx_path))
        simplified, ok = simplify(model_onnx)
        if ok:
            onnx.save(simplified, str(onnx_path))
            logger.info("ONNX model simplified successfully")
        else:
            logger.warning("onnxsim simplification returned check=False, keeping original")
    except ImportError:
        logger.info("onnxsim not available — skipping simplification")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            torch_out = embedder(dummy).numpy()
        ort_out = sess.run(None, {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(torch_out - ort_out)))
        verified = max_diff < 1e-4
        logger.info(
            "ONNX verification %s (max abs diff: %.2e)",
            "PASSED" if verified else "FAILED",
            max_diff,
        )
    except ImportError:
        logger.warning("onnxruntime not installed — skipping ONNX verification")

    logger.info("ONNX model saved: %s (%.2f MB)", onnx_path, _file_size_mb(onnx_path))
    return onnx_path


def export_to_tflite(config: dict[str, Any]) -> Path:
    logger = logging.getLogger("drone_face")
    edge_cfg = config["edge"]
    tflite_path = Path(edge_cfg["tflite_path"])
    ensure_dir(tflite_path.parent)

    onnx_path = Path(edge_cfg["onnx_path"])
    if not onnx_path.exists():
        logger.info("ONNX model not found — exporting first")
        onnx_path = export_to_onnx(config)

    import onnx
    from onnx_tf.backend import prepare

    logger.info("Converting ONNX -> TF SavedModel")
    onnx_model = onnx.load(str(onnx_path))
    tf_rep = prepare(onnx_model)
    saved_model_dir = tflite_path.parent / "tf_saved_model"
    tf_rep.export_graph(str(saved_model_dir))

    import tensorflow as tf

    logger.info("Converting TF SavedModel -> TFLite")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))

    if edge_cfg.get("quantize", False):
        logger.info("Applying post-training INT8 quantization")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        processed_dir = Path(config["data"]["processed_dir"])
        image_size = config["data"]["image_size"]
        sample_images = sorted(processed_dir.rglob("*.jpg"))[:100]

        def representative_dataset():
            import cv2

            for img_path in sample_images:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                img = cv2.resize(img, (image_size, image_size))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = img.astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                img = (img - mean) / std
                img = np.transpose(img, (2, 0, 1))[np.newaxis, ...]
                yield [img]

        converter.representative_dataset = representative_dataset

    tflite_model = converter.convert()
    tflite_path.write_bytes(tflite_model)

    logger.info("TFLite model saved: %s (%.2f MB)", tflite_path, _file_size_mb(tflite_path))
    return tflite_path


def export_to_tensorrt(config: dict[str, Any]) -> Path:
    logger = logging.getLogger("drone_face")
    edge_cfg = config["edge"]
    trt_path = Path(edge_cfg["tensorrt_path"])
    ensure_dir(trt_path.parent)

    onnx_path = Path(edge_cfg["onnx_path"])
    if not onnx_path.exists():
        logger.info("ONNX model not found — exporting first")
        onnx_path = export_to_onnx(config)

    precision = edge_cfg.get("precision", "fp16")

    try:
        from torch2trt import torch2trt

        logger.info("Converting to TensorRT via torch2trt (precision=%s)", precision)
        embedder = _load_embedder(config).cuda()
        dummy = _dummy_input(config).cuda()

        trt_kwargs: dict[str, Any] = {"max_batch_size": 16}
        if precision == "fp16":
            trt_kwargs["fp16_mode"] = True
        elif precision == "int8":
            trt_kwargs["int8_mode"] = True

        model_trt = torch2trt(embedder, [dummy], **trt_kwargs)
        torch.save(model_trt.state_dict(), str(trt_path))

        logger.info(
            "TensorRT engine saved: %s (%.2f MB)", trt_path, _file_size_mb(trt_path),
        )
        return trt_path
    except ImportError:
        logger.info("torch2trt not available — falling back to trtexec")

    trtexec_cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={trt_path}",
        "--workspace=1024",
    ]
    if precision == "fp16":
        trtexec_cmd.append("--fp16")
    elif precision == "int8":
        trtexec_cmd.append("--int8")

    logger.info("Running: %s", " ".join(trtexec_cmd))
    result = subprocess.run(trtexec_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("trtexec failed:\n%s", result.stderr)
        raise RuntimeError(f"trtexec exited with code {result.returncode}")

    logger.info(
        "TensorRT engine saved: %s (%.2f MB)", trt_path, _file_size_mb(trt_path),
    )
    return trt_path


_EXPORTERS: dict[str, Any] = {
    "onnx": export_to_onnx,
    "tflite": export_to_tflite,
    "tensorrt": export_to_tensorrt,
}


def export_model(config_path: str, format_override: str | None = None) -> None:
    config = load_config(config_path)
    setup_logging(config)
    logger = logging.getLogger("drone_face")

    fmt = format_override or config["edge"].get("export_format", "onnx")
    logger.info("Export requested: format=%s", fmt)

    if fmt == "all":
        for name, fn in _EXPORTERS.items():
            try:
                fn(config)
            except Exception:
                logger.exception("Failed to export %s", name)
    elif fmt in _EXPORTERS:
        _EXPORTERS[fmt](config)
    else:
        raise ValueError(f"Unknown export format '{fmt}'. Choose from: {list(_EXPORTERS)} or 'all'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export FaceEmbedder for edge deployment")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--format", type=str, default=None, choices=[*_EXPORTERS, "all"],
        help="Override export format from config",
    )
    args = parser.parse_args()
    export_model(args.config, format_override=args.format)
