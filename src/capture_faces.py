from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.data_pipeline import align_face
from src.stream import open_video_capture
from src.utils import ensure_dir, load_config, setup_logging

logger = logging.getLogger("drone_face")

POSE_PROMPTS = [
    "Look STRAIGHT at the camera",
    "Turn head slightly LEFT",
    "Turn head slightly RIGHT",
    "Tilt head slightly UP",
    "Tilt head slightly DOWN",
    "Turn head MORE to the LEFT",
    "Turn head MORE to the RIGHT",
    "Tilt head and look UPPER-LEFT",
    "Tilt head and look UPPER-RIGHT",
    "Free pose — any angle you like",
]

_GREEN = (0, 255, 0)
_RED = (0, 0, 255)
_YELLOW = (0, 255, 255)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_BLUE = (255, 180, 0)


def _load_face_detector(config: dict[str, Any]) -> Any:
    """Load the face detector specified in config.inference.detector_model.

    Falls back through: YOLOv8 → InsightFace → Haar cascade.
    """
    detector_name: str = config.get("inference", {}).get("detector_model", "yolov8n-face")
    conf_thresh: float = float(config.get("inference", {}).get("confidence_threshold", 0.5))

    if detector_name.startswith("yolov8"):
        try:
            from ultralytics import YOLO

            model = YOLO(f"{detector_name}.pt")
            logger.info("Loaded YOLOv8 detector: %s", detector_name)
            return ("yolo", model, conf_thresh)
        except Exception as exc:
            logger.warning("YOLOv8 load failed (%s), trying InsightFace", exc)

    try:
        from insightface.app import FaceAnalysis

        det_size = tuple(config.get("inference", {}).get("input_size", [640, 640]))
        fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"])
        import torch
        ctx_id = 0 if torch.cuda.is_available() else -1
        fa.prepare(ctx_id=ctx_id, det_size=det_size)
        logger.info("Loaded InsightFace RetinaFace detector")
        return ("insightface", fa, conf_thresh)
    except Exception as exc:
        logger.warning("InsightFace load failed (%s), falling back to Haar cascade", exc)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    logger.info("Using Haar cascade face detector (no landmarks available)")
    return ("cascade", cascade, conf_thresh)


def _detect_faces(
    detector_tuple: tuple,
    frame: np.ndarray,
) -> list[dict[str, Any]]:
    """Run detection and return a list of {bbox, confidence, landmarks}."""
    backend, model, conf_thresh = detector_tuple
    detections: list[dict[str, Any]] = []

    if backend == "yolo":
        results = model.predict(frame, conf=conf_thresh, verbose=False)
        for r in results:
            if r.boxes is None:
                continue
            confs = r.boxes.conf.cpu().numpy()
            xyxys = r.boxes.xyxy.cpu().numpy().astype(np.int32)
            has_kps = hasattr(r, "keypoints") and r.keypoints is not None
            kps_all = r.keypoints.xy.cpu().numpy() if has_kps else None

            for i in range(len(confs)):
                lm: np.ndarray | None = None
                if kps_all is not None and kps_all.shape[1] >= 5:
                    lm = kps_all[i, :5].astype(np.float32)
                detections.append({
                    "bbox": xyxys[i].tolist(),
                    "confidence": float(confs[i]),
                    "landmarks": lm,
                })

    elif backend == "insightface":
        faces = model.get(frame)
        for face in faces:
            c = float(face.det_score)
            if c < conf_thresh:
                continue
            lm: np.ndarray | None = None
            if hasattr(face, "kps") and face.kps is not None:
                lm = face.kps[:5].astype(np.float32)
            detections.append({
                "bbox": face.bbox.astype(np.int32).tolist(),
                "confidence": c,
                "landmarks": lm,
            })

    elif backend == "cascade":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = model.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in rects:
            detections.append({
                "bbox": [int(x), int(y), int(x + w), int(y + h)],
                "confidence": 1.0,
                "landmarks": None,
            })

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def _crop_face(
    frame: np.ndarray,
    det: dict[str, Any],
    image_size: int,
    margin_ratio: float = 0.25,
) -> np.ndarray:
    """Crop the detected face with optional alignment and a configurable margin."""
    lm = det["landmarks"]
    if lm is not None:
        aligned = align_face(frame, lm)
        return cv2.resize(aligned, (image_size, image_size))

    x1, y1, x2, y2 = det["bbox"]
    h, w = frame.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    mx = int(bw * margin_ratio)
    my = int(bh * margin_ratio)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    crop = frame[y1:y2, x1:x2]
    return cv2.resize(crop, (image_size, image_size))


def _draw_overlay(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    saved_count: int,
    target_count: int,
    person_name: str,
    pose_prompt: str,
    selected_idx: int,
) -> np.ndarray:
    """Annotate the frame with bounding boxes, status bar, and instructions."""
    out = frame.copy()
    fh, fw = out.shape[:2]

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        is_selected = (i == selected_idx)
        color = _GREEN if is_selected else _YELLOW
        thickness = 3 if is_selected else 1
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{det['confidence']:.2f}"
        if is_selected:
            label = f"SELECTED  {label}"
        cv2.putText(out, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    bar_h = 110
    overlay = out[:bar_h, :].copy()
    cv2.rectangle(out, (0, 0), (fw, bar_h), _BLACK, cv2.FILLED)
    cv2.addWeighted(overlay, 0.3, out[:bar_h, :], 0.7, 0, out[:bar_h, :])

    cv2.putText(out, f"Person: {person_name}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, _WHITE, 2, cv2.LINE_AA)

    progress = f"Saved: {saved_count}/{target_count}"
    prog_color = _GREEN if saved_count >= target_count else _YELLOW
    cv2.putText(out, progress, (10, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, prog_color, 2, cv2.LINE_AA)

    cv2.putText(out, pose_prompt, (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, _BLUE, 2, cv2.LINE_AA)

    instructions = "[S] Save  [N] Next pose  [Q] Quit"
    (tw, _), _ = cv2.getTextSize(instructions, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(out, instructions, (fw - tw - 10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1, cv2.LINE_AA)

    if detections:
        crop = _crop_face(frame, detections[selected_idx], 112)
        preview = cv2.resize(crop, (bar_h - 10, bar_h - 10))
        px = fw - preview.shape[1] - 5
        py = 5
        out[py:py + preview.shape[0], px:px + preview.shape[1]] = preview

    return out


def _show_flash(frame: np.ndarray, text: str, color: tuple) -> np.ndarray:
    """Brief visual feedback overlay for save events."""
    out = frame.copy()
    fh, fw = out.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
    cx, cy = (fw - tw) // 2, fh // 2
    cv2.rectangle(out, (cx - 20, cy - th - 20), (cx + tw + 20, cy + 20), _BLACK, cv2.FILLED)
    cv2.putText(out, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
    return out


def run_capture(
    config_path: str,
    person_name: str,
    target_count: int = 40,
    source_override: str | int | None = None,
) -> None:
    config = load_config(config_path)
    setup_logging(config)

    if source_override is not None:
        config.setdefault("stream", {})["source"] = source_override

    image_size: int = config.get("data", {}).get("image_size", 112)
    raw_dir = Path(config["data"]["raw_dir"])
    save_dir = raw_dir / person_name
    ensure_dir(save_dir)

    existing = list(save_dir.glob("*.jpg"))
    saved_count = len(existing)
    img_counter = saved_count
    logger.info("Save directory: %s (%d existing images)", save_dir, saved_count)

    logger.info("Loading face detector...")
    detector = _load_face_detector(config)

    cap = open_video_capture(config)

    pose_idx = 0
    selected_face_idx = 0
    flash_until = 0.0
    flash_frame: np.ndarray | None = None

    window_name = f"Capture Faces — {person_name}"
    logger.info("Starting capture. Target: %d images. Press [S] to save, [Q] to quit.", target_count)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning("Cannot read frame — stream may have ended")
                break

            detections = _detect_faces(detector, frame)

            if selected_face_idx >= len(detections):
                selected_face_idx = 0

            pose_prompt = POSE_PROMPTS[pose_idx % len(POSE_PROMPTS)]
            annotated = _draw_overlay(
                frame, detections, saved_count, target_count,
                person_name, pose_prompt, selected_face_idx,
            )

            now = time.monotonic()
            if now < flash_until and flash_frame is not None:
                display_frame = flash_frame
            else:
                display_frame = annotated

            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                logger.info("Quit requested")
                break

            if key == ord("s") and detections:
                det = detections[selected_face_idx]
                face_crop = _crop_face(frame, det, image_size)

                img_counter += 1
                filename = f"{img_counter:04d}.jpg"
                filepath = save_dir / filename
                cv2.imwrite(str(filepath), face_crop)
                saved_count += 1

                logger.info(
                    "Saved %s (%d/%d) conf=%.2f",
                    filepath.name, saved_count, target_count, det["confidence"],
                )

                flash_frame = _show_flash(annotated, f"Saved #{saved_count}", _GREEN)
                flash_until = time.monotonic() + 0.3

                if saved_count >= target_count:
                    logger.info("Target reached! %d images captured.", saved_count)

            # Also save the raw (uncropped) frame alongside the crop for reference
            if key == ord("r") and detections:
                det = detections[selected_face_idx]
                face_crop = _crop_face(frame, det, image_size)

                img_counter += 1
                filename = f"{img_counter:04d}.jpg"
                cv2.imwrite(str(save_dir / filename), face_crop)
                saved_count += 1

                raw_name = f"{img_counter:04d}_full.jpg"
                cv2.imwrite(str(save_dir / raw_name), frame)

                logger.info(
                    "Saved %s + raw frame (%d/%d)",
                    filename, saved_count, target_count,
                )
                flash_frame = _show_flash(annotated, f"Saved #{saved_count} + raw", _GREEN)
                flash_until = time.monotonic() + 0.3

            if key == ord("n"):
                pose_idx += 1
                logger.info("Pose prompt: %s", POSE_PROMPTS[pose_idx % len(POSE_PROMPTS)])

            if key == ord("f") and len(detections) > 1:
                selected_face_idx = (selected_face_idx + 1) % len(detections)
                logger.info("Selected face %d/%d", selected_face_idx + 1, len(detections))

            if key == ord("a") and detections:
                det = detections[selected_face_idx]
                for _ in range(min(5, target_count - saved_count)):
                    face_crop = _crop_face(frame, det, image_size)
                    img_counter += 1
                    filename = f"{img_counter:04d}.jpg"
                    cv2.imwrite(str(save_dir / filename), face_crop)
                    saved_count += 1
                logger.info("Burst saved — total now %d", saved_count)
                flash_frame = _show_flash(annotated, f"Burst! {saved_count} total", _YELLOW)
                flash_until = time.monotonic() + 0.4

    except KeyboardInterrupt:
        logger.info("Interrupted by user")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info(
            "Capture session ended — %d images saved to %s",
            saved_count, save_dir,
        )
        if saved_count < target_count:
            logger.warning(
                "Only %d/%d images captured. Re-run to collect more.",
                saved_count, target_count,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Capture face images from a live stream to build the recognition database",
    )
    parser.add_argument(
        "person_name",
        type=str,
        help="Name of the person (creates data/raw/<person_name>/ folder)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=40,
        help="Target number of face images to capture (default: 40)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Override stream source (RTSP URL or camera index)",
    )
    args = parser.parse_args()

    source_override: str | int | None = None
    if args.source is not None:
        try:
            source_override = int(args.source)
        except ValueError:
            source_override = args.source

    run_capture(args.config, args.person_name, args.target, source_override)
