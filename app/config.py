from pathlib import Path

from pydantic import PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GAPIRING_", env_file=ROOT / ".env", extra="ignore", frozen=True
    )

    buffer_size: PositiveInt = 4
