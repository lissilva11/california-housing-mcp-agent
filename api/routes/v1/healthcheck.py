from fastapi import APIRouter
from api.model_loader import get_model_uri
from api.schemas import HealthResponse

router = APIRouter()

@router.get(
    "/health",
    response_model=HealthResponse,
    operation_id="health_check",
    summary="Health check",
    description="Return the health status of the prediction API.",
    tags=["system"],
)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_uri=get_model_uri(),
    )