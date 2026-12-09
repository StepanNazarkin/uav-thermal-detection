from typing import Literal

from pydantic import BaseModel, Field, computed_field


class Detection(BaseModel):
    class_id: int = Field(ge=0, description="Detection class ID")
    class_name: str = Field(
        min_length=3, max_length=50, description="Detection class name"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence score for this detection"
    )
    bbox: list[float] = Field(
        min_length=4,
        max_length=4,
        description="Bounding box coordinates [x1, y1, x2, y2]",
    )


class PredictResponse(BaseModel):
    image_width: int = Field(gt=0, description="Image width in pixels")
    image_height: int = Field(gt=0, description="Image height in pixels")
    inference_time_ms: float = Field(
        ge=0.0, description="Model inference time in milliseconds"
    )
    detections: list[Detection] = Field(
        default_factory=list, description="List of detected objects"
    )

    @computed_field(description="Number of found objects")
    @property
    def num_detections(self) -> int:
        return len(self.detections)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"] = Field(
        default="ok", description="Service health status"
    )
    model_loaded: bool = Field(default=False, description="Is model loaded")
