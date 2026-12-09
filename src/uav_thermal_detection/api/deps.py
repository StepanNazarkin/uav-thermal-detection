from typing import Annotated

from fastapi import Depends, File, HTTPException, Request, UploadFile, status

from uav_thermal_detection.api.service import ThermalDetector


def get_detector(request: Request) -> ThermalDetector:
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detector model is not loaded",
        )
    return detector


DetectorDep = Annotated[ThermalDetector, Depends(get_detector)]

ImageFileDep = Annotated[UploadFile, File(description="Thermal frame file")]
