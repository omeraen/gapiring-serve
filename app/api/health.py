from fastapi import APIRouter

from app.schemas import Health

router = APIRouter()


@router.get("/health", summary="Check whether the HTTP server is responding")
async def health() -> Health:
    """This endpoint responds even while the model is loading or generating speech."""
    return Health(status="ok")
