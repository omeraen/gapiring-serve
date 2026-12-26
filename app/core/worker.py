import traceback
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import anyio
from anyio.abc import TaskGroup
from anyio.streams.memory import MemoryObjectSendStream

from app.core.engine import SpeechEngine
from app.core.synthesis import Step
from app.errors import InvalidText, SynthesisFailed
from app.schemas import SpeechRequest


@dataclass(eq=False)
class _Job:
    payload: SpeechRequest
    sender: MemoryObjectSendStream[bytes]
    started: bool = False
    cancelled: bool = False
    emitted: bool = False
    error: Exception | None = None


class SynthesisWorker:
    """One scheduling loop owns the model. Only the current step runs off-loop."""

    def __init__(self, engine: SpeechEngine, buffer_size: int, tasks: TaskGroup) -> None:
        self._engine = engine
        self._buffer_size = buffer_size
        self._tasks = tasks
        self._waiting: OrderedDict[_Job, None] = OrderedDict()
        self._active: dict[int, _Job] = {}
        self._running = False
        self._wake = anyio.Event()

    @property
    def voices(self) -> tuple[str, ...]:
        return self._engine.voices

    @asynccontextmanager
    async def stream(self, payload: SpeechRequest) -> AsyncGenerator[AsyncIterator[bytes], None]:
        if self._tasks.cancel_scope.cancel_called:
            raise SynthesisFailed("The synthesis worker has stopped.")

        sender, receiver = anyio.create_memory_object_stream[bytes](self._buffer_size)
        job = _Job(payload, sender)
        self._waiting[job] = None
        if not self._running:
            self._tasks.start_soon(self._schedule)
            self._running = True
        self._wake.set()

        async def blocks() -> AsyncIterator[bytes]:
            async for block in receiver:
                self._wake.set()
                yield block
            if job.error is not None:
                if isinstance(job.error, (InvalidText, SynthesisFailed)):
                    raise job.error
                raise SynthesisFailed("Speech synthesis failed.") from job.error

        with receiver:
            try:
                yield blocks()
            finally:
                job.cancelled = True
                if job in self._waiting:
                    del self._waiting[job]
                    job.sender.close()
                self._wake.set()

    def _finish(self, slot: int, error: Exception | None = None) -> None:
        job = self._active.pop(slot)
        self._engine.release(slot)
        if error is not None:
            traceback.clear_frames(error.__traceback__)
        elif not job.cancelled and not job.emitted:
            error = SynthesisFailed("The model returned no audio.")
        job.error = error
        job.sender.close()

    def _step(self, batch: dict[int, _Job]) -> dict[int, Step | Exception]:
        # Normalization, inference and PCM conversion stay off the HTTP event loop.
        results: dict[int, Step | Exception] = {}
        ready = []
        for slot, job in batch.items():
            if not job.started:
                try:
                    self._engine.start(slot, job.payload)
                    job.started = True
                except Exception as exc:  # noqa: BLE001 - per-request errors reach the caller
                    results[slot] = exc
                    continue
            ready.append(slot)
        if ready:
            try:
                results.update(self._engine.step(ready))
            except Exception as exc:  # noqa: BLE001 - keep the scheduler alive
                # Only the participants in a failed backbone call lose their state.
                results.update(dict.fromkeys(ready, exc))
        return results

    async def _schedule(self) -> None:
        try:
            while self._waiting or self._active:
                for slot, job in list(self._active.items()):
                    if job.cancelled:
                        self._finish(slot)
                for slot in range(self._engine.max_batch_size):
                    if not self._waiting:
                        break
                    if slot in self._active:
                        continue
                    job, _ = self._waiting.popitem(last=False)
                    self._active[slot] = job

                # One step produces at most one chunk per slot. Only this task sends,
                # so reserving room here also makes send_nowait safe after inference.
                batch = {
                    slot: job
                    for slot, job in self._active.items()
                    if job.sender.statistics().current_buffer_used < self._buffer_size
                }
                if not batch:
                    if self._active:
                        self._wake = anyio.Event()
                        await self._wake.wait()
                    continue

                results = await anyio.to_thread.run_sync(self._step, batch, abandon_on_cancel=False)
                for slot, result in results.items():
                    job = batch[slot]
                    if job.cancelled:
                        self._finish(slot)
                    elif isinstance(result, Exception):
                        self._finish(slot, result)
                    else:
                        if result.pcm:
                            job.sender.send_nowait(result.pcm)
                            job.emitted = True
                        if result.done:
                            self._finish(slot)
        finally:
            self._running = False
            for slot in list(self._active):
                self._finish(slot, SynthesisFailed("Speech synthesis was interrupted."))
            while self._waiting:
                job, _ = self._waiting.popitem(last=False)
                job.error = SynthesisFailed("Speech synthesis was interrupted.")
                job.sender.close()
