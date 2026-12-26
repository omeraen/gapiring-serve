import traceback
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager

import anyio
from anyio.abc import TaskGroup
from anyio.streams.memory import MemoryObjectSendStream

from app.core.engine import SpeechEngine
from app.errors import InvalidText, SynthesisFailed
from app.schemas import SpeechRequest


class SynthesisWorker:
    def __init__(self, engine: SpeechEngine, buffer_size: int, tasks: TaskGroup) -> None:
        self._engine = engine
        self._buffer_size = buffer_size
        self._tasks = tasks
        self._limiter = anyio.CapacityLimiter(1)

    @property
    def voices(self) -> tuple[str, ...]:
        return self._engine.voices

    @asynccontextmanager
    async def stream(self, payload: SpeechRequest) -> AsyncGenerator[AsyncIterator[bytes], None]:
        if self._tasks.cancel_scope.cancel_called:
            raise SynthesisFailed("The synthesis worker has stopped.")

        sender, receiver = anyio.create_memory_object_stream[bytes](self._buffer_size)
        producer = self._tasks.start_soon(self._synthesize, payload, sender)

        async def blocks() -> AsyncIterator[bytes]:
            async for block in receiver:
                yield block
            try:
                error = await producer
            except anyio.TaskCancelled as exc:
                raise SynthesisFailed("Speech synthesis was interrupted.") from exc
            if error is None:
                return

            # Keep the traceback for logging without retaining the model inputs.
            traceback.clear_frames(error.__traceback__)
            if isinstance(error, (InvalidText, SynthesisFailed)):
                raise error
            raise SynthesisFailed("Speech synthesis failed.") from error

        with receiver:
            try:
                yield blocks()
            finally:
                producer.cancel()

    async def _synthesize(
        self, payload: SpeechRequest, sender: MemoryObjectSendStream[bytes]
    ) -> Exception | None:
        with sender:
            try:
                # Keep the model slot until the thread exits, even on disconnect.
                await anyio.to_thread.run_sync(
                    self._produce, payload, sender, limiter=self._limiter, abandon_on_cancel=False
                )
            except Exception as exc:  # noqa: BLE001
                # A failed request must not cancel the other tasks in the lifespan group.
                return exc
        return None

    def _produce(self, payload: SpeechRequest, sender: MemoryObjectSendStream[bytes]) -> None:
        chunks = self._engine.stream(payload)
        emitted = False
        try:
            while True:
                anyio.from_thread.check_cancelled()
                chunk = next(chunks, None)
                if chunk is None:
                    if not emitted:
                        raise SynthesisFailed("The model returned no audio.")
                    return
                if chunk:
                    anyio.from_thread.check_cancelled()
                    anyio.from_thread.run(sender.send, chunk)
                    emitted = True
        finally:
            if close := getattr(chunks, "close", None):
                close()
