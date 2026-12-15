import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import httpx
import imageio
import numpy as np


def check_health(base_url: str, timeout: float = 3.0) -> str:
    try:
        response = httpx.get(f"{base_url}/health", timeout=timeout)
        response.raise_for_status()
        health = response.json()
        return health.get("status")
    except httpx.HTTPError:
        return "offline"


def to_grayscale_jpeg(raw_bytes: bytes) -> bytes:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return raw_bytes
    ok, buf = cv2.imencode(".jpg", gray)
    return buf.tobytes() if ok else raw_bytes


def predict_image(
    base_url: str,
    filename: str,
    img_bytes: bytes,
    mime_type: str,
    conf: float,
    timeout: float = 30.0,
) -> tuple[dict, bytes]:
    files = {"file": (filename, img_bytes, mime_type)}
    with httpx.Client(timeout=timeout) as client:
        response = client.post(
            f"{base_url}/predict",
            files=files,
            params={"conf": conf},
        )
        response_img = client.post(
            f"{base_url}/predict/image",
            files=files,
            params={"conf": conf},
        )
        response.raise_for_status()
        response_img.raise_for_status()
        return (response.json(), response_img.content)


def process_video(
    base_url: str,
    video_bytes: bytes,
    conf: float,
    frame_step: int = 3,
    to_grayscale: bool = False,
    on_frame: Callable[[float, np.ndarray], None] | None = None,
    timeout: float = 30.0,
) -> tuple[bytes, dict]:
    start_time = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp_dir:
        in_path = Path(tmp_dir) / "input.mp4"
        out_path = Path(tmp_dir) / "output.mp4"
        in_path.write_bytes(video_bytes)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise ValueError("Failed to open uploaded video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_fps = max(1.0, fps / frame_step)

        writer = imageio.get_writer(
            str(out_path),
            fps=out_fps,
            codec="libx264",
            pixelformat="yuv420p",
        )

        processed_frames = 0
        frame_idx = 0
        try:
            with httpx.Client(timeout=timeout) as client:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    if frame_idx % frame_step == 0:
                        if to_grayscale:
                            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                        ok_enc, buf = cv2.imencode(".jpg", frame)
                        if not ok_enc:
                            frame_idx += 1
                            continue

                        resp = client.post(
                            f"{base_url}/predict/image",
                            files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
                            params={"conf": conf},
                        )
                        resp.raise_for_status()

                        arr = np.frombuffer(resp.content, dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                        writer.append_data(rgb)
                        processed_frames += 1
                        if on_frame is not None:
                            progress = (
                                min((frame_idx + 1) / total_frames, 1.0)
                                if total_frames > 0
                                else 0.0
                            )
                            on_frame(progress, rgb)

                    frame_idx += 1
        finally:
            cap.release()
            writer.close()

        out_bytes = out_path.read_bytes()

    stats = {
        "total_frames": frame_idx,
        "processed_frames": processed_frames,
        "out_fps": round(out_fps, 1),
        "elapsed_s": round(time.perf_counter() - start_time, 2),
    }
    return out_bytes, stats
