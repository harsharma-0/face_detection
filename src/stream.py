from __future__ import annotations

import argparse
import collections
import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.inference import FaceRecognitionPipeline
from src.utils import load_config, setup_logging

logger = logging.getLogger("drone_face")

_MAX_RECONNECT_ATTEMPTS = 5
_RECONNECT_DELAY_SEC = 3.0


class ThreadedFrameReader:
    """Continuously reads frames in a background thread, keeping only the latest.

    This prevents RTSP buffer buildup that causes increasing lag when
    processing is slower than the camera frame rate.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ret = False
        self._running = True
        self._consecutive_failures = 0
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ret, frame = self._cap.read()
            with self._lock:
                self._ret = ret
                if ret and frame is not None:
                    self._frame = frame
                    self._consecutive_failures = 0
                else:
                    self._consecutive_failures += 1

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            return self._ret, self._frame.copy() if self._frame is not None else None

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=3.0)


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
        cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    logger.info("Opened video source: %s", source)
    return cap


def _try_reconnect(config: dict[str, Any]) -> cv2.VideoCapture | None:
    source = config.get("stream", {}).get("source", 0)
    for attempt in range(1, _MAX_RECONNECT_ATTEMPTS + 1):
        logger.warning(
            "Reconnect attempt %d/%d to %s ...",
            attempt, _MAX_RECONNECT_ATTEMPTS, source,
        )
        time.sleep(_RECONNECT_DELAY_SEC)
        try:
            cap = open_video_capture(config)
            return cap
        except RuntimeError:
            continue
    return None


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

    reader = ThreadedFrameReader(cap)

    frame_times: collections.deque[float] = collections.deque(maxlen=30)
    total_frames = 0
    dropped_frames = 0
    stream_start = time.monotonic()
    last_results: list = []

    try:
        while True:
            loop_start = time.monotonic()

            ret, frame = reader.read()

            if not ret or frame is None:
                if reader.consecutive_failures > fps_target * 2:
                    logger.warning("Stream lost — attempting reconnect")
                    reader.stop()
                    cap.release()
                    new_cap = _try_reconnect(config)
                    if new_cap is None:
                        logger.error("All reconnect attempts failed — exiting")
                        break
                    cap = new_cap
                    reader = ThreadedFrameReader(cap)
                    logger.info("Reconnected successfully")
                    continue
                time.sleep(0.01)
                continue

            if frame.shape[0] == 0 or frame.shape[1] == 0:
                dropped_frames += 1
                continue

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
                    "Frames: %d | FPS: %.1f | dropped: %d",
                    total_frames, rolling_fps, dropped_frames,
                )

            sleep_time = target_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down stream")

    finally:
        reader.stop()
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

        total_elapsed = time.monotonic() - stream_start
        avg_fps = total_frames / total_elapsed if total_elapsed > 0 else 0.0
        logger.info(
            "Stream ended — %d frames processed, %d dropped in %.1fs (avg %.1f FPS)",
            total_frames,
            dropped_frames,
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
