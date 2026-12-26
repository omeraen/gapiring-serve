from fastapi import APIRouter

from app.core.catalog import (
    AUDIO,
    MAX_ACTIVE_MODIFIERS,
    MODEL_NAME,
    NORMALIZE_OPTIONS,
    ROLES,
    SOUND_TAGS,
)
from app.schemas import Capabilities

router = APIRouter()


@router.get("/capabilities", summary="Get model settings and supported parameter combinations")
async def capabilities() -> Capabilities:
    """For each role, `serious` and `hesitant` list the `manner` values that support each flag."""
    return Capabilities(
        model=MODEL_NAME,
        language="uz",
        normalize=NORMALIZE_OPTIONS,
        sound_tags=SOUND_TAGS,
        audio=AUDIO,
        max_active_modifiers=MAX_ACTIVE_MODIFIERS,
        roles=ROLES,
    )
