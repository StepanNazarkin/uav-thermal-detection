import time
from pathlib import Path

import cv2
from PIL import Image
from ultralytics import YOLO
from ultralytics.engine.results import Results

from uav_thermal_detection.api.schema import Detection, PredictResponse


class ThermalDetector:
    def __init__(self, weights_path: Path, imgsz: int = 800) -> None:
        if not Path(weights_path).exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        self.imgsz = imgsz
        self.model = YOLO(str(weights_path))

    def _run_inference(
        self, image: Image.Image, conf: float
    ) -> tuple[Results, int, int, float]:
        rgb = image.convert("RGB")
        width, height = rgb.size

        start_time = time.perf_counter()
        result = self.model.predict(rgb, imgsz=self.imgsz, conf=conf, verbose=False)[0]
        inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return result, width, height, inference_time_ms

    def predict(self, image: Image.Image, conf: float = 0.35) -> PredictResponse:
        result, width, height, inference_time_ms = self._run_inference(image, conf)

        detections = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                class_name = self.model.names[class_id]
                confidence = round(float(box.conf.item()), 4)
                bbox = [round(float(v), 2) for v in box.xyxy[0].tolist()]

                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        bbox=bbox,
                    )
                )

        return PredictResponse(
            image_width=width,
            image_height=height,
            inference_time_ms=inference_time_ms,
            detections=detections,
        )

    def predict_annotated(self, image: Image.Image, conf: float = 0.35) -> bytes:
        result, _, _, _ = self._run_inference(image, conf)

        annotated_bgr = result.plot()

        ok, encoded = cv2.imencode(".jpg", annotated_bgr)

        if not ok:
            raise RuntimeError("Failed to encode annotated image to JPEG")

        return encoded.tobytes()
