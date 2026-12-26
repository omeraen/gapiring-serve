from fastapi import APIRouter

from . import capabilities, health, speech, voices
from .openapi import JSON_OK, UNAVAILABLE

router = APIRouter()
router.include_router(health.router, responses=JSON_OK)
router.include_router(voices.router, prefix="/v1", responses={**JSON_OK, **UNAVAILABLE})
router.include_router(capabilities.router, prefix="/v1", responses={**JSON_OK, **UNAVAILABLE})
router.include_router(speech.router, prefix="/v1")
