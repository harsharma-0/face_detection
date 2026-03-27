from __future__ import annotations

import argparse
import collections
import logging
import time
from pathlib import Path
from typing import Any

import cv2

from src.inference import FaceRecognitionPipeline
from src.utils import load_config, setup_logging

logger = logging.getLogger("drone_face")


def open_video_capture(config: dict[str, Any]) -> cv2.VideoCapture:
    stream_cfg = config.get("stream", {})
    source: int | str = stream_cfg.get("source", 0)
    gst_pipeline: str | None = stream_cfg.get("gstreamer_pipeline")

    cap: cv2.VideoCapture

    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
    elif isinstance(source, str) and source.lower() == "csi":
        if not gst_pipeline:
            raise RuntimeError(
                "stream.source is 'csi' but no stream.gstreamer_pipeline provided"
            )
        cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
    elif isinstance(source, str) and source.startswith("rtsp://"):
        if gst_pipeline:
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
        else:
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    logger.info("Opened video source: %s", source)
    return cap


def run_stream(config_path: str) -> None:
    config = load_config(config_path)
    setup_logging(config)

    stream_cfg: dict[str, Any] = config.get("stream", {})
    fps_target: int = stream_cfg.get("fps_target", 30)
    display: bool = stream_cfg.get("display", True)
    output_video_path: str | Path | None = stream_cfg.get("output_video")

    cap = open_video_capture(config)
    pipeline = FaceRecognitionPipeline(config)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target_delay = 1.0 / fps_target if fps_target > 0 else 0.0

    writer: cv2.VideoWriter | None = None
    if output_video_path is not None:
        output_video_path = Path(output_video_path)
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(output_video_path), fourcc, fps_target, (frame_width, frame_height)
        )
        if not writer.isOpened():
            logger.warning("Failed to open video writer at %s", output_video_path)
            writer = None
        else:
            logger.info("Recording to %s", output_video_path)

    recognize_every: int = stream_cfg.get("recognize_every", 3)

    frame_times: collections.deque[float] = collections.deque(maxlen=30)
    total_frames = 0
    stream_start = time.monotonic()
    last_results: list = []

    try:
        while True:
            loop_start = time.monotonic()

            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning("Empty frame received — source may have disconnected")
                break

            if total_frames % recognize_every == 0:
                last_results = pipeline.process_frame(frame)

            annotated_frame = pipeline.draw_results(frame, last_results)

            if display:
                cv2.imshow("Drone Face Recognition", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Quit requested via 'q' key")
                    break

            if writer is not None:
                writer.write(annotated_frame)

            total_frames += 1
            elapsed = time.monotonic() - loop_start
            frame_times.append(elapsed)

            if total_frames % 60 == 0:
                avg_frame_time = sum(frame_times) / len(frame_times)
                rolling_fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
                logger.info(
                    "Frames: %d | Rolling avg FPS: %.1f", total_frames, rolling_fps
                )

            sleep_time = target_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down stream")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

        total_elapsed = time.monotonic() - stream_start
        avg_fps = total_frames / total_elapsed if total_elapsed > 0 else 0.0
        logger.info(
            "Stream ended — %d frames processed in %.1fs (avg %.1f FPS)",
            total_frames,
            total_elapsed,
            avg_fps,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drone Face Recognition Stream")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path("configs") / "config.yaml"),
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()
    run_stream(args.config)
