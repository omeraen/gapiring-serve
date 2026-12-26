from fastapi import APIRouter, Security
from fastapi.security import APIKeyHeader

from . import capabilities, health, speech, voices
from .openapi import JSON_OK, UNAUTHORIZED, UNAVAILABLE

api_key_header = APIKeyHeader(name="X-API-Key", scheme_name="API_KEY")
router = APIRouter(dependencies=[Security(api_key_header)], responses=UNAUTHORIZED)
router.include_router(health.router, responses=JSON_OK)
router.include_router(voices.router, prefix="/v1", responses={**JSON_OK, **UNAVAILABLE})
router.include_router(capabilities.router, prefix="/v1", responses={**JSON_OK, **UNAVAILABLE})
router.include_router(speech.router, prefix="/v1")
