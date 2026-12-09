from fastapi import HTTPException, Request, status

from uav_thermal_detection.api.service import ThermalDetector


def get_detector(request: Request) -> ThermalDetector:
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detector model is not loaded"
        )
    return detector