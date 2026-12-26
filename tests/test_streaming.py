import asyncio
import http.client
import io
import json
import threading
import wave
from collections.abc import Iterator
from contextlib import closing

import httpx2 as httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio.encoder import encode_pcm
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


def pending_post(client: httpx.Client, path: str, text: str) -> http.client.HTTPConnection:
    conn = http.client.HTTPConnection("127.0.0.1", client.base_url.port, timeout=5)
    conn.request(
        "POST", path, json.dumps(DATA | {"text": text}), {"Content-Type": "application/json"}
    )
    return conn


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
    worker = app.state.worker
    with http_client.stream("POST", POSTS[1], json=DATA | {"text": "Active."}) as active:
        try:
            chunks = active.iter_raw()
            assert next(chunks) == encode_pcm(CHUNKS[0])
            for path in POSTS:
                with closing(pending_post(http_client, path, "Cancelled.")):
                    wait_until(lambda: len(worker._pending) == 1)
                    assert http_client.get("/health", timeout=2).status_code == 200
                wait_until(lambda: not worker._pending)
            with closing(pending_post(http_client, POSTS[0], "Next.")) as queued:
                wait_until(lambda: len(worker._pending) == 1)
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
    consumed = []

    def controlled(text: str) -> Audio:
        try:
            if stage != "before-first":
                yield CHUNKS[0]
            blocked.set()
            assert release.wait(5)
            yield CHUNKS[1]
            consumed.append("unwanted block")
        finally:
            closed.set()

    model.generate = controlled
    path = POSTS[0] if stage == "wav" else POSTS[1]
    try:
        with closing(pending_post(http_client, path, "Disconnect.")) as conn:
            if stage == "stream":
                with conn.getresponse() as response:
                    assert response.read1() == encode_pcm(CHUNKS[0])
            assert blocked.wait(3)
            job = app.state.worker._active
        wait_until(job.cancelled.is_set)
    finally:
        release.set()
    assert closed.wait(3)
    assert not consumed
    model.generate = lambda text: iter(CHUNKS)
    assert http_client.post(POSTS[0], json=DATA, timeout=2).status_code == 200


@pytest.mark.parametrize("shutdown", [False, True])
def test_backpressure_and_stop(shutdown: bool) -> None:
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

    async def exercise() -> None:
        worker = SynthesisWorker(SlowReaderEngine(), buffer_size=1)
        task = asyncio.create_task(worker.run())
        payload = SpeechRequest.model_validate(DATA)
        try:
            async with worker.stream(payload), worker.stream(payload) as waiting:
                await asyncio.to_thread(wait_until, lambda: len(produced) >= 2)
                # One block in the buffer and one blocked send, with no consumer.
                await asyncio.sleep(0.02)
                assert produced == [0, 1]
                if shutdown:
                    await worker.close()
                    with pytest.raises(SynthesisFailed):
                        await anext(waiting)
            assert await asyncio.to_thread(closed.wait, 2)
            assert produced == [0, 1]
        finally:
            await worker.close()
            await asyncio.wait_for(task, timeout=2)

    asyncio.run(exercise())
