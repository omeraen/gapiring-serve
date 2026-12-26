from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GAPIRING_", env_file=ROOT / ".env", extra="ignore", frozen=True
    )

    gpu_mem: float = Field(validation_alias="GPU_MEM", gt=0, le=1, allow_inf_nan=False)
    kv_cache_size: int = Field(ge=0)
    buffer_size: int = Field(gt=0)
