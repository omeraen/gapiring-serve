from typing import Literal

from pydantic import BaseModel

from app.core.catalog import Audio, Normalization, Role


class Health(BaseModel):
    status: Literal["ok"]


class Voices(BaseModel):
    voices: tuple[str, ...]


class Capabilities(BaseModel):
    model: str
    language: str
    normalize: tuple[Normalization | None, ...]
    sound_tags: tuple[str, ...]
    audio: Audio
    max_active_modifiers: int
    roles: dict[str, Role]


class ErrorDetail(BaseModel):
    code: Literal[
        "invalid_api_key",
        "invalid_json",
        "unsupported_media_type",
        "invalid_request",
        "invalid_text",
        "unknown_voice",
        "invalid_combination",
        "model_unavailable",
        "synthesis_failed",
    ]
    message: str
    field: str | None = None
    allowed: list[str | bool | None] | None = None


class ErrorResponse(BaseModel):
    request_id: str
    error: ErrorDetail
