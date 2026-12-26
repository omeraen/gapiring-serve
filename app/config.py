from functools import cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from uvicorn.config import LOG_LEVELS

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", frozen=True)

    gpu_mem: float = Field(gt=0, le=1, allow_inf_nan=False)
    kv_cache_size: int = Field(ge=0)
    buffer_size: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    log_level: str = "info"
    log_requests: bool = False

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        level = value.strip().lower()
        if level not in LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}")
        return level


@cache
def get_settings() -> Settings:
    return Settings()
