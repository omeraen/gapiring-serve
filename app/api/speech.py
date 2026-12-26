import asyncio
import json
from collections.abc import AsyncIterator, Awaitable
from typing import Annotated, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect

from app.api.openapi import SPEECH_ERRORS, audio_response
from app.audio.encoder import encode_wav
from app.core.catalog import AUDIO
from app.core.worker import SynthesisWorker
from app.errors import SynthesisFailed
from app.schemas import SpeechRequest


async def _require_utf8(request: Request) -> None:
    # json.loads(bytes) also accepts UTF-16 and UTF-32. FastAPI has cached the body.
    body = await request.body()
    if not body or json.detect_encoding(body) not in ("utf-8", "utf-8-sig"):
        raise HTTPException(status_code=400)


router = APIRouter(prefix="/speech", responses=SPEECH_ERRORS, dependencies=[Depends(_require_utf8)])

_WAV_HEADERS = {"Content-Disposition": 'attachment; filename="speech.wav"'}
_STREAM_HEADERS = {
    "X-Audio-Format": AUDIO.encoding,
    "X-Audio-Sample-Rate": str(AUDIO.sample_rate_hz),
    "X-Audio-Channels": str(AUDIO.channels),
    "Cache-Control": "no-store",
    "X-Accel-Buffering": "no",
}


async def _audio_blocks(
    request: Request, payload: SpeechRequest
) -> AsyncIterator[AsyncIterator[bytes]]:
    worker: SynthesisWorker = request.app.state.worker
    if payload.voice not in worker.voices:
        raise RequestValidationError(
            [
                {
                    "type": "unknown_voice",
                    "loc": ("body", "voice"),
                    "msg": "Choose a voice from /v1/voices.",
                    "ctx": {"allowed": worker.voices},
                }
            ]
        )
    async with worker.stream(payload) as blocks:
        yield blocks


Blocks = Annotated[AsyncIterator[bytes], Depends(_audio_blocks)]
T = TypeVar("T")


async def _while_connected(request: Request, audio: Awaitable[T]) -> T:
    # FastAPI has consumed the full body. Only http.disconnect can follow it.
    ready = asyncio.ensure_future(audio)
    disconnect = asyncio.ensure_future(request.receive())
    try:
        await asyncio.wait((ready, disconnect), return_when=asyncio.FIRST_COMPLETED)
        if disconnect.done():
            raise ClientDisconnect
        return ready.result()
    finally:
        ready.cancel()
        disconnect.cancel()
        await asyncio.gather(ready, disconnect, return_exceptions=True)


async def _wav(blocks: AsyncIterator[bytes]) -> bytes:
    chunks = [chunk async for chunk in blocks]
    try:
        return await run_in_threadpool(encode_wav, chunks)
    except Exception as exc:
        raise SynthesisFailed("WAV encoding failed.") from exc


@router.post(
    "",
    summary="Synthesize speech as a WAV file",
    response_class=Response,
    responses=audio_response(
        "audio/wav", "WAV file with 24 kHz, 16-bit mono PCM audio.", _WAV_HEADERS, file=True
    ),
)
async def speech(request: Request, blocks: Blocks) -> Response:
    data = await _while_connected(request, _wav(blocks))
    return Response(data, media_type="audio/wav", headers=_WAV_HEADERS)


@router.post(
    "/stream",
    summary="Stream synthesized speech as raw PCM",
    response_class=StreamingResponse,
    responses=audio_response(
        "application/octet-stream", "Raw 24 kHz mono PCM audio (S16LE).", _STREAM_HEADERS
    ),
)
async def stream_speech(request: Request, blocks: Blocks) -> StreamingResponse:
    """Streaming starts with the first audio chunk. If synthesis fails after that,
    the stream ends without a final chunk.
    """
    first = await _while_connected(request, anext(blocks))

    async def body() -> AsyncIterator[bytes]:
        yield first
        try:
            async for chunk in blocks:
                yield chunk
        except SynthesisFailed as exc:
            # Bypass the JSON handler once the response has started.
            raise RuntimeError("Audio stream interrupted") from exc

    return StreamingResponse(body(), media_type="application/octet-stream", headers=_STREAM_HEADERS)
