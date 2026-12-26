import asyncio
import http.client
import io
import json
import threading
import wave
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, closing, contextmanager

import anyio
import httpx2 as httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.audio.encoder import encode_pcm
from app.config import Settings
from app.core.engine import SpeechEngine
from app.core.worker import SynthesisWorker
from app.errors import SynthesisFailed
from app.main import app
from app.schemas import SpeechRequest

from .conftest import (
    CHUNKS,
    DATA,
    POSTS,
    Audio,
    FakeGapiring,
    check_error,
    live_server,
    wait_ready,
    wait_until,
)


@pytest.fixture
def http_client(model: FakeGapiring) -> Iterator[httpx.Client]:
    with live_server() as client:
        wait_ready(client)
        model.calls.clear()
        yield client


@pytest.mark.usefixtures("settings_env")
def test_buffer_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GAPIRING_BUFFER_SIZE", raising=False)
    with pytest.raises(ValidationError, match="buffer_size"):
        Settings(_env_file=None)
    monkeypatch.setenv("GAPIRING_BUFFER_SIZE", "0")
    with pytest.raises(ValidationError, match="buffer_size"):
        Settings(_env_file=None)
    monkeypatch.setenv("GAPIRING_BUFFER_SIZE", "1")
    assert Settings(_env_file=None).buffer_size == 1


def test_encoding_and_generator_errors(
    client: TestClient, model: FakeGapiring, monkeypatch: pytest.MonkeyPatch
) -> None:
    def error_after_first(text: str) -> Audio:
        yield CHUNKS[0]
        raise RuntimeError("/private/file.onnx")

    def broken_encoder(chunks: list[bytes]) -> bytes:
        raise OSError("secret")

    for path in POSTS:
        for chunks in [[], [np.array([], np.float32)], [np.array([np.nan], np.float32)]]:
            model.generate = lambda text, pieces=chunks: iter(pieces)
            response = client.post(path, json=DATA)
            check_error(response, 500, "synthesis_failed")
            assert DATA["text"] not in response.text

    model.generate = error_after_first
    response = client.post(POSTS[0], json=DATA)
    check_error(response, 500, "synthesis_failed")
    assert "/private/" not in response.text

    model.generate = lambda text: iter(CHUNKS)
    monkeypatch.setattr("app.api.speech.encode_wav", broken_encoder)
    response = client.post(POSTS[0], json=DATA)
    check_error(response, 500, "synthesis_failed")
    assert "secret" not in response.text
    assert client.post(POSTS[1], json=DATA).status_code == 200


def test_http_first_chunk_and_late_error(
    http_client: httpx.Client, model: FakeGapiring, caplog: pytest.LogCaptureFixture
) -> None:
    release = threading.Event()

    def controlled(text: str) -> Audio:
        yield np.empty(0, np.float32)
        if text == "Early.":
            raise RuntimeError("before first block")
        yield CHUNKS[0]
        assert release.wait(5)
        if text == "Late.":
            raise RuntimeError("after first block")
        yield CHUNKS[1]

    model.generate = controlled
    early = http_client.post(POSTS[1], json=DATA | {"text": "Early."})
    check_error(early, 500, "synthesis_failed")
    for text in ("Success.", "Late."):
        release.clear()
        with http_client.stream("POST", POSTS[1], json=DATA | {"text": text}) as response:
            try:
                assert response.status_code == 200
                assert response.headers["transfer-encoding"] == "chunked"
                assert "content-length" not in response.headers
                chunks = response.iter_raw()
                assert next(chunks) == encode_pcm(CHUNKS[0])
                assert http_client.get("/health", timeout=2).status_code == 200
            finally:
                release.set()
            if text == "Late.":
                with pytest.raises(httpx.RemoteProtocolError):
                    next(chunks)
                assert response.headers["x-request-id"] in caplog.text
                assert "after first block" in caplog.text
            else:
                assert b"".join(chunks) == encode_pcm(CHUNKS[1])
    assert http_client.post(POSTS[0], json=DATA).status_code == 200


@contextmanager
def pending_post(client: httpx.Client, path: str, text: str) -> Iterator[http.client.HTTPConnection]:
    # Wait for the server to enter and leave the real stream context around this request.
    entered, exited = threading.Event(), threading.Event()
    worker = app.state.worker
    stream = worker.stream

    @asynccontextmanager
    async def observed(payload: SpeechRequest) -> AsyncIterator[AsyncIterator[bytes]]:
        try:
            async with stream(payload) as blocks:
                entered.set()
                yield blocks
        finally:
            exited.set()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(worker, "stream", observed)
        conn = http.client.HTTPConnection("127.0.0.1", client.base_url.port, timeout=5)
        with closing(conn):
            conn.request(
                "POST", path, json.dumps(DATA | {"text": text}), {"Content-Type": "application/json"}
            )
            assert entered.wait(3)
            yield conn
        assert exited.wait(3)


def test_queue_cancellation(http_client: httpx.Client, model: FakeGapiring) -> None:
    release = threading.Event()

    def slow(text: str) -> Audio:
        yield CHUNKS[0]
        if text == "Active.":
            assert release.wait(5)
        else:
            yield np.zeros(6000, np.float32)
        yield CHUNKS[1]

    model.generate = slow
    with http_client.stream("POST", POSTS[1], json=DATA | {"text": "Active."}) as active:
        try:
            chunks = active.iter_raw()
            assert next(chunks) == encode_pcm(CHUNKS[0])
            for path in POSTS:
                with pending_post(http_client, path, "Cancelled."):
                    assert http_client.get("/health", timeout=2).status_code == 200
            with pending_post(http_client, POSTS[0], "Next.") as queued:
                assert [text for text, _ in model.calls] == ["Active."]
                release.set()
                with queued.getresponse() as response:
                    assert response.status == 200
                    with wave.open(io.BytesIO(response.read())) as file:
                        pcm = file.readframes(file.getnframes())
                        assert pcm == encode_pcm(CHUNKS[0]) + bytes(12000) + encode_pcm(CHUNKS[1])
            assert b"".join(chunks) == encode_pcm(CHUNKS[1])
        finally:
            release.set()
    assert [text for text, _ in model.calls] == ["Active.", "Next."]


@pytest.mark.parametrize("stage", ["before-first", "stream", "wav"])
def test_active_disconnect(http_client: httpx.Client, model: FakeGapiring, stage: str) -> None:
    blocked, release, closed = threading.Event(), threading.Event(), threading.Event()
    cancelled = threading.Event()
    consumed = []

    def controlled(text: str) -> Audio:
        try:
            if stage != "before-first":
                yield CHUNKS[0]
            blocked.set()
            assert release.wait(5)
            # A blocking model step can still return a block after cancellation.
            try:
                anyio.from_thread.check_cancelled()
            except asyncio.CancelledError:
                cancelled.set()
            yield CHUNKS[1]
            consumed.append("unwanted block")
        finally:
            closed.set()

    model.generate = controlled
    path = POSTS[0] if stage == "wav" else POSTS[1]
    try:
        with pending_post(http_client, path, "Disconnect.") as conn:
            if stage == "stream":
                with conn.getresponse() as response:
                    assert response.read1() == encode_pcm(CHUNKS[0])
            assert blocked.wait(3)
    finally:
        release.set()
    assert closed.wait(3)
    assert cancelled.is_set()
    assert not consumed
    model.generate = lambda text: iter(CHUNKS)
    assert http_client.post(POSTS[0], json=DATA, timeout=2).status_code == 200


@pytest.mark.anyio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_backpressure_and_stop(shutdown: bool) -> None:
    produced: list[int] = []
    closed = threading.Event()

    class SlowReaderEngine(SpeechEngine):
        def __init__(self) -> None:
            pass

        def stream(self, payload: SpeechRequest) -> Iterator[bytes]:
            try:
                for i in range(100):
                    produced.append(i)
                    yield b"pcm"
            finally:
                closed.set()

    payload = SpeechRequest.model_validate(DATA)
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tasks:
            worker = SynthesisWorker(SlowReaderEngine(), buffer_size=1, tasks=tasks)
            async with worker.stream(payload), worker.stream(payload) as waiting:
                await anyio.to_thread.run_sync(wait_until, lambda: len(produced) >= 2)
                # One block in the buffer and one blocked send, with no consumer.
                await anyio.wait_all_tasks_blocked()
                assert produced == [0, 1]
                if shutdown:
                    tasks.cancel()
                    # Let the reader observe the interrupted synthesis despite group cancellation.
                    with anyio.fail_after(2, shield=True), pytest.raises(SynthesisFailed):
                        await anext(waiting)
    assert closed.is_set()
    assert produced == [0, 1]
