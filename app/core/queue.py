from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from threading import Event

from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream

from app.errors import InvalidText, SynthesisFailed
from app.schemas import SpeechRequest


@dataclass(eq=False, slots=True)
class SynthesisJob:
    payload: SpeechRequest
    output: MemoryObjectSendStream[bytes]
    cancelled: Event = field(default_factory=Event)
    error: Exception | None = None

    def cancel(self) -> None:
        self.cancelled.set()
        self.error = None  # Tracebacks can retain this job and its model inputs.
        # Wakes both a blocked producer and a client waiting for the first block.
        self.output.close()

    async def blocks(self, receiver: MemoryObjectReceiveStream[bytes]) -> AsyncIterator[bytes]:
        async for block in receiver:
            yield block
        if isinstance(self.error, (InvalidText, SynthesisFailed)):
            raise self.error
        if self.error is not None:
            raise SynthesisFailed("Speech synthesis failed.") from self.error
        if self.cancelled.is_set():
            raise SynthesisFailed("Speech synthesis was interrupted.")
