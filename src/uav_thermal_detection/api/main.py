import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from uav_thermal_detection.api.router import router
from uav_thermal_detection.api.service import ThermalDetector


@asynccontextmanager
async def lifespan(app: FastAPI):
    DEFAULT_MODEL_PATH = (
        Path(__file__).resolve().parents[3] / "checkpoints" / "best_yolo.pt"
    )
    model_path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    imgsz = int(os.getenv("MODEL_IMGSZ", "800"))
    logger = logging.getLogger(__name__)
    try:
        app.state.detector = ThermalDetector(model_path, imgsz=imgsz)
    except FileNotFoundError as exc:
        logger.warning("Model weights not found, starting in degraded mode: %s", exc)
        app.state.detector = None

    yield
    app.state.detector = None


app = FastAPI(
    title="UAV Thermal Detection API",
    description="Detect objects on UAV thermal frames",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)
