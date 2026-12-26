from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager

import anyio

from app.core.engine import SpeechEngine
from app.core.queue import SynthesisJob
from app.errors import SynthesisFailed
from app.schemas import SpeechRequest


class SynthesisWorker:
    def __init__(self, engine: SpeechEngine, buffer_size: int) -> None:
        self._engine = engine
        self._buffer_size = buffer_size
        # asyncio.Queue cannot remove a disconnected client from the middle.
        self._pending: OrderedDict[SynthesisJob, None] = OrderedDict()
        self._ready = asyncio.Event()
        self._active: SynthesisJob | None = None
        self._closed = False

    @property
    def voices(self) -> tuple[str, ...]:
        return self._engine.voices

    @asynccontextmanager
    async def stream(self, payload: SpeechRequest) -> AsyncGenerator[AsyncIterator[bytes], None]:
        if self._closed:
            raise SynthesisFailed("The synthesis worker has stopped.")

        sender, receiver = anyio.create_memory_object_stream[bytes](self._buffer_size)
        job = SynthesisJob(payload, sender)
        self._pending[job] = None
        self._ready.set()
        with receiver:
            try:
                yield job.blocks(receiver)
            finally:
                self._pending.pop(job, None)
                job.cancel()

    async def run(self) -> None:
        try:
            while not self._closed:
                if not self._pending:
                    self._ready.clear()
                    await self._ready.wait()
                    continue

                self._active, _ = self._pending.popitem(last=False)
                try:
                    await anyio.to_thread.run_sync(self._produce, self._active)
                except Exception as exc:
                    if not self._active.cancelled.is_set():
                        self._active.error = exc
                self._active.output.close()
                self._active = None
        finally:
            await self.close()

    def _produce(self, job: SynthesisJob) -> None:
        chunks = self._engine.stream(job.payload)
        emitted = False
        try:
            while not job.cancelled.is_set():
                chunk = next(chunks, None)
                if chunk is None:
                    if not emitted:
                        raise SynthesisFailed("The model returned no audio.")
                    return
                if chunk:
                    anyio.from_thread.run(job.output.send, chunk)
                    emitted = True
        finally:
            if close := getattr(chunks, "close", None):
                close()

    async def close(self) -> None:
        self._closed = True
        if self._active is not None:
            self._active.cancel()
        for job in self._pending:
            job.cancel()
        self._pending.clear()
        self._ready.set()
