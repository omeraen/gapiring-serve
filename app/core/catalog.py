from typing import Literal, get_args

import gapiring
from gapiring.engine import EVENTS, tags_for
from pydantic import BaseModel

MODEL_NAME = "Gapiring Large v2"
SOUND_TAGS = tuple(EVENTS)
MAX_ACTIVE_MODIFIERS = 1
Normalization = Literal["literary", "conversational"]
NORMALIZE_OPTIONS = (*get_args(Normalization), None)


class Role(BaseModel, frozen=True):
    manners: tuple[str, ...]
    serious: tuple[str, ...]
    hesitant: tuple[str, ...]


class Audio(BaseModel, frozen=True):
    sample_rate_hz: int
    channels: int
    encoding: str
    file: str
    stream: str


def _role(name: str) -> Role:
    manners = gapiring.manners(name)

    def compatible(*, serious: bool = False, hesitant: bool = False) -> tuple[str, ...]:
        allowed = []
        for manner in manners:
            try:
                tags_for(name, manner, serious=serious, hesitant=hesitant)
            except ValueError:
                continue
            allowed.append(manner)
        return tuple(allowed)

    return Role(
        manners=manners,
        serious=compatible(serious=True),
        hesitant=compatible(hesitant=True),
    )


ROLES = {name: _role(name) for name in gapiring.ROLES}
AUDIO = Audio(
    sample_rate_hz=gapiring.SAMPLE_RATE, channels=1, encoding="pcm_s16le", file="wav", stream="raw"
)
