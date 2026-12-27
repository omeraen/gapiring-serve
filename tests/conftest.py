import json
import socket
import threading
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import gapiring
import httpx2 as httpx
import numpy as np
import onnxruntime as ort
import pytest
import uvicorn
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from app.config import get_settings
from app.core.kv_cache import BatchedKVCache
from app.main import app

TEST_API_KEY = "test-api-key"
AUTH_HEADERS = {"X-API-Key": TEST_API_KEY}
DATA: dict[str, Any] = {
    "text": "Salom!",
    "voice": "f1",
    "role": "assistant",
    "manner": "neutral",
    "serious": False,
    "hesitant": False,
    "normalize": "literary",
}
POSTS = ("/v1/speech", "/v1/speech/stream")
CHUNKS = (
    np.array([-1.1, -1, -0.5, 0, 0.5, 1, 1.1], dtype=np.float32),
    np.array([0.1, -0.1], dtype=np.float32),
)
Audio = Iterator[NDArray[np.float32]]


class FakeGapiring:
    voices: tuple[str, ...] = ("f1", "m1")

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.batches: list[tuple[int, ...]] = []
        self.streams: dict[int, Audio] = {}
        self.loads = 0
        self.generate: Callable[[str], Audio] = lambda text: iter(CHUNKS)

    def load(
        self,
        model: str,
        *,
        path: Path,
        precision: str,
        normalize: str | None,
        session_options: ort.SessionOptions,
        kv_cache: BatchedKVCache,
    ) -> "FakeGapiring":
        assert model == path.name == "large"
        assert precision == "full" and normalize is None
        assert session_options.get_session_config_entry("session.use_env_allocators") == "1"
        assert isinstance(kv_cache, BatchedKVCache)
        self.loads += 1
        return self

    def start(self, slot: int, text: str, **kwargs: Any) -> None:
        assert slot not in self.streams
        self.calls.append((text, kwargs))
        self.streams[slot] = self.generate(text)

    def step(self, slots: list[int]) -> dict[int, gapiring.Step | Exception]:
        self.batches.append(tuple(slots))
        results = {}
        for slot in slots:
            try:
                chunk = next(self.streams[slot], None)
                results[slot] = gapiring.Step(audio=chunk, done=chunk is None)
            except (ValueError, RuntimeError) as exc:
                results[slot] = exc
        return results

    def release(self, slot: int) -> None:
        if close := getattr(self.streams.pop(slot, None), "close", None):
            close()


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "large"
    folder.mkdir()
    for graph in ("text_conditioner", "flow_lm_main", "flow_lm_flow", "mimi_decoder"):
        (folder / f"{graph}.onnx").touch()
    (folder / "voices").mkdir()
    shape = (1, 65, 1024)
    for voice in FakeGapiring.voices:
        np.save(folder / "voices" / voice, np.ones(shape, np.float32))
    bundle = {
        "schema": "gapiring-v2",
        "model": "Gapiring Large v2",
        "sample_rate": 24000,
        "samples_per_frame": 1920,
        "voice_shapes": {voice: shape for voice in FakeGapiring.voices},
    }
    (folder / "bundle.json").write_text(json.dumps(bundle))
    return folder


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPU_MEM", "1.0")
    monkeypatch.setenv("KV_CACHE_SIZE", "1024")
    monkeypatch.setenv("BUFFER_SIZE", "1")
    monkeypatch.setenv("BATCH_SIZE", "4")


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch, model_dir: Path, settings_env: None) -> FakeGapiring:
    def fetch(model: str, *, precision: str) -> Path:
        assert model == "large" and precision == "full"
        return model_dir.parent

    fake = FakeGapiring()
    monkeypatch.setattr(gapiring, "fetch", fetch)
    monkeypatch.setattr(gapiring, "Gapiring", fake.load)
    monkeypatch.setattr("app.core.gpu._total_cuda_memory", lambda: 16 * 1024**3)
    monkeypatch.setattr("app.core.gpu._register_arena", lambda limit_bytes: None)
    return fake


def wait_until(condition: Callable[[], bool], timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "Condition did not become true in time"
        time.sleep(0.01)


def wait_ready(client: httpx.Client, timeout: float = 5) -> None:
    def ready() -> bool:
        response = client.get("/v1/voices")
        assert response.status_code in (200, 503), response.text
        return response.status_code == 200

    wait_until(ready, timeout)


def authenticated_client() -> TestClient:
    return TestClient(app, headers=AUTH_HEADERS.copy())


@pytest.fixture
def client(model: FakeGapiring) -> Iterator[TestClient]:
    with authenticated_client() as client:
        wait_ready(client)
        assert model.loads == 1
        assert [options["voice"] for _, options in model.calls] == ["f1", "m1"]
        model.calls.clear()
        yield client
    assert app.state.worker is None


@contextmanager
def live_server() -> Generator[httpx.Client, None, None]:
    config = uvicorn.Config(app, log_config=None, access_log=False, timeout_graceful_shutdown=3)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            wait_until(lambda: server.started)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}",
                headers=AUTH_HEADERS,
                trust_env=False,
                timeout=30,
            ) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            assert not thread.is_alive()


def check_error(
    response: httpx.Response, status: int, code: str, field: str | None = None
) -> dict[str, Any]:
    assert response.status_code == status, response.content[:500]
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert body["request_id"] == response.headers["x-request-id"]
    assert body["request_id"].startswith("req_")
    error = body["error"]
    assert error["code"] == code
    assert error["message"].isascii() and any(c.isalpha() for c in error["message"])
    if field:
        assert error["field"] == field
    return error
