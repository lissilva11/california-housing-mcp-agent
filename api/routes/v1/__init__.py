from fastapi import APIRouter

from api.routes.v1.agent import router as agent_router
from api.routes.v1.batch_predict import router as batch_predict_router
from api.routes.v1.healthcheck import router as healthcheck_router
from api.routes.v1.predict import router as predict_router

router = APIRouter(prefix="/v1")
router.include_router(healthcheck_router)
router.include_router(predict_router)
router.include_router(batch_predict_router)
router.include_router(agent_router)

__all__ = ["router"]
