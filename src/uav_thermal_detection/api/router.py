import io

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from uav_thermal_detection.api.deps import DetectorDep, ImageFileDep
from uav_thermal_detection.api.schema import HealthResponse, PredictResponse


def _parse_image(file_bytes: bytes) -> Image.Image:
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
        return image
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file",
        ) from exc


router = APIRouter(prefix="/uav-thermal-detector")


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def get_health(request: Request) -> HealthResponse:
    detector = getattr(request.app.state, "detector", None)
    model_loaded = detector is not None
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
    )


@router.get("/ready", response_model=HealthResponse, tags=["Health"])
def get_ready(detector: DetectorDep) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=True,
    )


@router.post(
    "/predict",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
    tags=["Detection"],
)
def predict(
    file: ImageFileDep,
    detector: DetectorDep,
    conf: float = Query(0.35, ge=0.05, le=0.95),
) -> PredictResponse:
    image = _parse_image(file.file.read())
    return detector.predict(image, conf=conf)


@router.post(
    "/predict/image",
    response_class=Response,
    status_code=status.HTTP_200_OK,
    responses={200: {"content": {"image/jpeg": {}}}},
    tags=["Detection"],
)
def predict_image(
    file: ImageFileDep,
    detector: DetectorDep,
    conf: float = Query(0.35, ge=0.05, le=0.95),
) -> Response:
    image = _parse_image(file.file.read())
    annotated = detector.predict_annotated(image, conf=conf)
    return Response(content=annotated, media_type="image/jpeg")
