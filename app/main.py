import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from email.message import Message
from secrets import compare_digest
from time import perf_counter
from uuid import uuid4

import anyio
from fastapi import FastAPI, Request
from starlette._utils import get_route_path
from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.types import Message as ASGIMessage

from app.api import api_key_header, router
from app.api.openapi import document_voices
from app.config import get_settings
from app.core.engine import SpeechEngine
from app.core.worker import SynthesisWorker
from app.errors import error_response, register_handlers

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    app.state.worker = None

    async def load() -> None:
        started = perf_counter()
        try:
            engine = await anyio.to_thread.run_sync(
                SpeechEngine, settings.gpu_mem, settings.kv_cache_size, settings.batch_size
            )
            if tasks.cancel_scope.cancel_called:
                return
            worker = SynthesisWorker(engine, buffer_size=settings.buffer_size, tasks=tasks)
            document_voices(app, worker.voices)
        except Exception:
            logger.exception("Failed to initialize the speech model")
            return
        app.state.worker = worker
        logger.info(
            "Speech model ready in %.3f s, continuous batching up to %d requests",
            perf_counter() - started,
            settings.batch_size,
        )

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(load)
        try:
            yield
        finally:
            app.state.worker = None
            app.openapi_schema = None
            tasks.cancel()


def has_valid_api_key(request: Request) -> bool:
    keys = request.headers.getlist(api_key_header.model.name)
    return (
        len(keys) == 1
        and keys[0].isascii()
        and compare_digest(keys[0], get_settings().api_key.get_secret_value())
    )


def is_json(request: Request) -> bool:
    header = Message()
    header["content-type"] = request.headers.get("content-type", "")
    return (
        header.get_content_type() == "application/json"
        and header.get_content_charset("utf-8") == "utf-8"
    )


class RequestMiddleware:
    """Check credentials, readiness and media type before FastAPI parses the body."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        request.state.request_id = f"req_{uuid4().hex}"
        path = get_route_path(scope)
        if (path == "/health" or path.startswith("/v1/")) and not has_valid_api_key(request):
            response = error_response(
                request,
                401,
                "invalid_api_key",
                "Missing or invalid API key.",
                headers={"WWW-Authenticate": "APIKey"},
            )
            await response(scope, receive, send)
            return

        if path.startswith("/v1/"):
            if getattr(request.app.state, "worker", None) is None:
                response = error_response(
                    request, 503, "model_unavailable", "The speech model is not available."
                )
                await response(scope, receive, send)
                return
            if request.method == "POST" and not is_json(request):
                response = error_response(
                    request, 415, "unsupported_media_type", "Use application/json with UTF-8."
                )
                await response(scope, receive, send)
                return

        async def send_with_id(message: ASGIMessage) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request.state.request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except ClientDisconnect:
            return


app = FastAPI(title="Gapiring Serve", version="0.2.1", lifespan=lifespan)
app.add_middleware(RequestMiddleware)
register_handlers(app)
app.include_router(router)
