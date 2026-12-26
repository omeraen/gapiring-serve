from typing import Any

from fastapi import FastAPI

from app.schemas import ErrorResponse, SpeechRequest

Responses = dict[int | str, dict[str, Any]]

REQUEST_ID = {
    "X-Request-ID": {"required": True, "schema": {"type": "string", "example": "req_57b1aa"}}
}
JSON_OK: Responses = {200: {"headers": REQUEST_ID}}
_ERROR = {"model": ErrorResponse, "headers": REQUEST_ID}
UNAUTHORIZED: Responses = {
    401: {
        **_ERROR,
        "description": "Missing or invalid API key.",
        "headers": {
            **REQUEST_ID,
            "WWW-Authenticate": {"required": True, "schema": {"type": "string", "const": "APIKey"}},
        },
    }
}
UNAVAILABLE: Responses = {
    503: {**_ERROR, "description": "The model is loading or failed to initialize."}
}
SPEECH_ERRORS: Responses = {
    400: {**_ERROR, "description": "The request body could not be parsed as JSON."},
    415: {**_ERROR, "description": "Use `application/json` with UTF-8 encoding."},
    422: {**_ERROR, "description": "Check request fields, text, voice, and parameter combinations."},
    500: {**_ERROR, "description": "Synthesis or encoding failed before audio transmission began."},
    **UNAVAILABLE,
}


def document_voices(app: FastAPI, voices: tuple[str, ...]) -> None:
    """Update the cached schema even if a client opened the docs during warm-up."""
    schema = app.openapi()["components"]["schemas"][SpeechRequest.__name__]
    schema["properties"]["voice"]["enum"] = list(voices)
    schema["examples"] = [
        {
            "text": "Salom!",
            "voice": voices[0],
            "role": "assistant",
            "manner": "warm",
            "serious": False,
            "hesitant": False,
            "normalize": "literary",
        }
    ]


def audio_response(
    media_type: str, description: str, headers: dict[str, str], *, file: bool = False
) -> Responses:
    documented_headers = {
        name: {"required": True, "schema": {"type": "string", "const": value}}
        for name, value in headers.items()
    }
    if file:
        documented_headers["Content-Length"] = {"required": True, "schema": {"type": "integer"}}
    return {
        200: {
            "description": description,
            "headers": {**REQUEST_ID, **documented_headers},
            "content": {media_type: {"schema": {"type": "string", "format": "binary"}}},
        }
    }
