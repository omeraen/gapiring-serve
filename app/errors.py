import logging
from collections.abc import Mapping

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.core.catalog import NORMALIZE_OPTIONS
from app.schemas import ErrorResponse

logger = logging.getLogger("uvicorn.error")


class InvalidText(ValueError):
    """A text validation failure with a client-safe message."""


class SynthesisFailed(Exception):
    """Inference or encoding failed."""


def error_response(
    request: Request,
    status: int,
    code: str,
    message: str,
    *,
    field: str | None = None,
    allowed: list[str | bool | None] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    request_id = request.state.request_id
    body = ErrorResponse(
        request_id=request_id,
        error={"code": code, "message": message, "field": field, "allowed": allowed},
    )
    return JSONResponse(
        body.model_dump(mode="json", exclude_none=True),
        status_code=status,
        headers={"X-Request-ID": request_id, **(headers or {})},
    )


def invalid_json(request: Request) -> JSONResponse:
    return error_response(
        request, 400, "invalid_json", "The request body must be valid JSON encoded in UTF-8."
    )


def register_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        error = exc.errors()[0]
        kind = error["type"]
        location = error["loc"]
        if kind == "json_invalid":
            return invalid_json(request)

        field = location[1] if len(location) > 1 else None
        if kind in {"invalid_text", "unknown_voice", "invalid_combination", "invalid_request"}:
            context = error.get("ctx", {})
            return error_response(
                request,
                422,
                kind,
                error["msg"],
                field=context.get("field", field),
                allowed=context.get("allowed"),
            )
        if field == "text" and kind == "string_too_short":
            return error_response(
                request, 422, "invalid_text", "Text cannot be blank.", field=field
            )
        if field == "normalize" and kind == "literal_error":
            return error_response(
                request,
                422,
                "invalid_request",
                "Choose a normalization mode or null.",
                field=field,
                allowed=list(NORMALIZE_OPTIONS),
            )
        return error_response(request, 422, "invalid_request", error["msg"], field=field)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        if exc.status_code == 400:
            return invalid_json(request)
        return error_response(
            request, exc.status_code, "invalid_request", exc.detail, headers=exc.headers
        )

    @app.exception_handler(InvalidText)
    async def invalid_text(request: Request, exc: InvalidText) -> JSONResponse:
        return error_response(request, 422, "invalid_text", str(exc), field="text")

    @app.exception_handler(SynthesisFailed)
    @app.exception_handler(Exception)
    async def synthesis_failed(request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, SynthesisFailed):
            logger.error("Synthesis failed request_id=%s", request.state.request_id, exc_info=exc)
        else:
            # Starlette re-raises unhandled errors for the ASGI server to log.
            exc.add_note(f"request_id={request.state.request_id}")
        return error_response(request, 500, "synthesis_failed", "Speech synthesis failed.")
