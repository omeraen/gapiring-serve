from fastapi import APIRouter, Request

from app.schemas import Voices

router = APIRouter()


@router.get("/voices", summary="List available voices")
async def voices(request: Request) -> Voices:
    """Use one of these IDs in the `voice` field of each speech request."""
    return Voices(voices=request.app.state.worker.voices)
