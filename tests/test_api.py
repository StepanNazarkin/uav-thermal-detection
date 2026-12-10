import io

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from PIL import Image

from uav_thermal_detection.api.deps import get_detector
from uav_thermal_detection.api.main import app
from uav_thermal_detection.api.schema import Detection, PredictResponse

IMAGE_WIDTH = 64
IMAGE_HEIGHT = 64


class FakeDetector:
    def predict(self, image: Image.Image, conf: float = 0.35) -> PredictResponse:

        detections = []
        detection = Detection(
            class_id=1,
            class_name="Person",
            confidence=0.5,
            bbox=[10, 10, 20, 20],
        )
        detections.append(detection)
        return PredictResponse(
            image_width=image.width,
            image_height=image.height,
            inference_time_ms=4,
            detections=detections,
        )

    def predict_annotated(self, image: Image.Image, conf: float = 0.35) -> bytes:
        return _make_jpeg_bytes()


def _make_jpeg_bytes(width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> bytes:
    buffer = io.BytesIO()
    Image.new("L", (width, height), color=128).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def client() -> None:
    fake_detector = FakeDetector()
    app.state.detector = fake_detector
    app.dependency_overrides[get_detector] = lambda: fake_detector
    yield TestClient(app)
    app.dependency_overrides.clear()
    app.state.detector = None


@pytest.fixture
def client_without_model() -> None:
    app.state.detector = None
    app.dependency_overrides.clear()
    yield TestClient(app)
    app.state.detector = None


def test_health_ok(client: TestClient) -> None:
    response = client.get("/uav-thermal-detector/health")
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_health_degraded(client_without_model: TestClient) -> None:
    response = client_without_model.get("/uav-thermal-detector/health")
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"status": "degraded", "model_loaded": False}


def test_readiness_with_model(client: TestClient) -> None:
    response = client.get("/uav-thermal-detector/ready")
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_readiness_without_model(client_without_model: TestClient) -> None:
    response = client_without_model.get("/uav-thermal-detector/ready")
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


def test_predict_ok(client: TestClient) -> None:
    response = client.post(
        "/uav-thermal-detector/predict",
        files={"file": ("frame.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    body = response.json()
    assert response.status_code == status.HTTP_200_OK
    assert body["image_width"] == IMAGE_WIDTH
    assert body["image_height"] == IMAGE_HEIGHT
    assert body["num_detections"] == 1
    assert body["detections"][0]["class_name"] == "Person"


def test_predict_image_ok(client: TestClient) -> None:
    response = client.post(
        "/uav-thermal-detector/predict/image",
        files={"file": ("frame.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == status.HTTP_200_OK
    assert Image.open(io.BytesIO(response.content)).size == (IMAGE_WIDTH, IMAGE_HEIGHT)
    assert response.headers["content-type"] == "image/jpeg"


@pytest.mark.parametrize(
    "endpoint",
    ["/uav-thermal-detector/predict", "/uav-thermal-detector/predict/image"],
)
def test_predict_without_model(client_without_model: TestClient, endpoint: str) -> None:
    response = client_without_model.post(
        endpoint,
        files={"file": ("frame.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


@pytest.mark.parametrize(
    "endpoint",
    ["/uav-thermal-detector/predict", "/uav-thermal-detector/predict/image"],
)
@pytest.mark.parametrize("payload", [b"", b"not-an-image"])
def test_predict_invalid_file(
    client: TestClient, endpoint: str, payload: bytes
) -> None:
    response = client.post(
        endpoint,
        files={"file": ("bad.jpg", payload, "image/jpeg")},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST


def test_predict_invalid_conf(client: TestClient) -> None:
    response = client.post(
        "/uav-thermal-detector/predict",
        files={"file": ("bad.jpg", _make_jpeg_bytes(), "image/jpeg")},
        params={"conf": 2.0},
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
