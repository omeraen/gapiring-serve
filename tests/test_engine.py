import json
import threading
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from gapiring import text_front
from gapiring.engine import split_text

from app.core.engine import SpeechEngine
from app.main import app

from .conftest import (
    CHUNKS,
    DATA,
    POSTS,
    Audio,
    FakeGapiring,
    authenticated_client,
    check_error,
    wait_ready,
)


def test_normalization(
    client: TestClient, model: FakeGapiring, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare = Mock(wraps=text_front.prepare)
    monkeypatch.setattr(text_front, "prepare", prepare)
    for register, text, output in [
        ("literary", "Салом, 12 та", "Salom, o'n ikkita."),
        ("literary", "Oʻzbekiston Gʼolib oʻrik", "O'zbekiston G'olib o'rik."),
        ("literary", "Maktabga ketyapman.", "Maktabga ketyapman."),
        ("conversational", "Maktabga ketyapman.", "Maktabga ketvomman."),
        (None, "Мактaб 12", "Мактaб 12"),
        ("literary", "2026-yil", "Ikki ming yigirma oltinchi yil."),
    ]:
        prepare.reset_mock()
        payload = DATA | {"text": f"  {text}  ", "normalize": register}
        assert client.post(POSTS[0], json=payload).status_code == 200
        if register is None:
            prepare.assert_not_called()
        else:
            prepare.assert_called_once_with(text, register=register)
        assert model.calls[-1][0] == output
    for tag in ("[laugh]", "[breath]", "[pause]", "[sigh]"):
        for register in (None, "literary", "conversational"):
            payload = DATA | {"text": f"Salom {tag} dunyo", "normalize": register}
            assert client.post(POSTS[1], json=payload).status_code == 200
            assert tag in model.calls[-1][0]
    assert model.loads == 1


@pytest.mark.parametrize("path", POSTS)
def test_accepts_unknown_sound_tags(client: TestClient, model: FakeGapiring, path: str) -> None:
    for text in (
        "Salom [laughing]",
        "Salom [SIGH]",
        "[clap] salom",
        "[breath] [foo] gap",
    ):
        for mode in (None, "literary", "conversational"):
            payload = DATA | {"text": text, "normalize": mode}
            assert client.post(path, json=payload).status_code == 200
            expected = text if mode is None else text_front.prepare(text, register=mode)
            assert model.calls[-1][0] == expected


@pytest.mark.parametrize("path", POSTS)
def test_accepts_control_tokens(client: TestClient, model: FakeGapiring, path: str) -> None:
    text = "Salom§dunyo"
    for mode in (None, "literary", "conversational"):
        payload = DATA | {"text": text, "normalize": mode}
        assert client.post(path, json=payload).status_code == 200
        expected = text if mode is None else text_front.prepare(text, register=mode)
        assert model.calls[-1][0] == expected


@pytest.mark.parametrize("path", POSTS)
def test_invalid_text(client: TestClient, model: FakeGapiring, path: str) -> None:
    for text in (
        "",
        "   \n",
        "!!!",
        "🙂",
        "[sigh] [pause]",
        "[laugh] !",
    ):
        for mode in (None, "literary"):
            payload = DATA | {"text": text, "normalize": mode}
            check_error(client.post(path, json=payload), 422, "invalid_text", "text")
    assert not model.calls


@pytest.mark.parametrize(
    ("role", "manner", "limit", "hard"),
    [("assistant", "neutral", 150, 240), ("narrator", "book", 280, 340)],
)
def test_long_text(
    client: TestClient, model: FakeGapiring, role: str, manner: str, limit: int, hard: int
) -> None:
    data = DATA | {"role": role, "manner": manner, "normalize": None}
    for text in ("salom " * 200, "Salom! " * 100, "salom, " * 150, "x" * hard):
        response = client.post(POSTS[1], json=data | {"text": text})
        assert response.status_code == 200
        pieces = split_text(model.calls[-1][0], limit, hard)
        assert max(map(len, pieces)) <= hard
        assert " ".join(pieces).replace(",", "") == text.strip().replace(",", "")
    model.calls.clear()
    for text in ("x" * (hard + 1), "salom " + "t" * hard + "-end"):
        check_error(client.post(POSTS[0], json=data | {"text": text}), 422, "invalid_text", "text")
    assert not model.calls


@pytest.mark.parametrize(
    "missing",
    [
        "text_conditioner.onnx",
        "flow_lm_flow.onnx",
        "flow_lm_main.onnx",
        "mimi_decoder.onnx",
        "bundle.json",
        "voices/f1.npy",
        "voices/m1.npy",
    ],
)
def test_required_files(model: FakeGapiring, model_dir: Path, missing: str) -> None:
    path = model_dir / missing
    if path.suffix == ".onnx":
        path.rename(path.with_name(f"{path.stem}_int8.onnx"))
    else:
        path.unlink()
    with pytest.raises(FileNotFoundError) as error:
        SpeechEngine(gpu_mem=1.0, kv_cache_size=1024, max_batch_size=2)
    assert str(path) in str(error.value)
    assert model.loads == 0


def test_inconsistent_model_data(model: FakeGapiring, model_dir: Path) -> None:
    model.voices = ("f1",)
    with pytest.raises(ValueError):
        SpeechEngine(gpu_mem=1.0, kv_cache_size=1024, max_batch_size=2)
    model.voices = ("f1", "m1")
    path = model_dir / "bundle.json"
    bundle = json.loads(path.read_text())
    for field, bad in (
        ("schema", "v1"),
        ("sample_rate", 16000),
        ("samples_per_frame", 800),
        ("model", "Gapiring Edge v2"),
        ("voice_shapes", {"f1": [1, 65, 1024]}),
    ):
        path.write_text(json.dumps(bundle | {field: bad}))
        with pytest.raises(ValueError):
            SpeechEngine(gpu_mem=1.0, kv_cache_size=1024, max_batch_size=2)
    path.write_text(json.dumps(bundle))
    for bad_data in (
        np.zeros(10, np.float32),
        np.zeros((1, 65, 1024), np.int16),
        np.full((1, 65, 1024), np.nan, np.float32),
    ):
        np.save(model_dir / "voices/m1.npy", bad_data)
        with pytest.raises(ValueError):
            SpeechEngine(gpu_mem=1.0, kv_cache_size=1024, max_batch_size=2)


def test_health_during_warmup(model: FakeGapiring) -> None:
    entered, release = threading.Event(), threading.Event()

    def warmup(text: str) -> Audio:
        if len(model.calls) == 2:
            entered.set()
            assert release.wait(timeout=5)
        yield from CHUNKS

    model.generate = warmup
    with authenticated_client() as client:
        try:
            assert entered.wait(timeout=3)
            assert client.get("/health").json() == {"status": "ok"}
            for path in POSTS:
                unauthorized = client.post(path, content=b"{", headers={"X-API-Key": "wrong"})
                check_error(unauthorized, 401, "invalid_api_key")
                check_error(client.post(path, json=DATA), 503, "model_unavailable")
                check_error(client.post(path, content=b"{"), 503, "model_unavailable")
            for path in ("/v1/voices", "/v1/capabilities"):
                check_error(client.get(path), 503, "model_unavailable")
        finally:
            release.set()
        wait_ready(client)
        assert client.post(POSTS[0], json=DATA).status_code == 200
    assert model.loads == 1 and app.state.worker is None


def test_failed_warmup(model: FakeGapiring) -> None:
    failed = threading.Event()

    def empty(text: str) -> Audio:
        failed.set()
        return iter(())

    model.generate = empty
    with authenticated_client() as client:
        assert failed.wait(timeout=3)
        check_error(client.get("/v1/voices"), 503, "model_unavailable")
        assert client.get("/health").status_code == 200
    assert model.loads == 1 and app.state.worker is None


@pytest.mark.parametrize(
    ("role", "manner", "hard"),
    [("assistant", "neutral", 240), ("narrator", "book", 340)],
)
def test_oversized_number_skips_normalizer(
    client: TestClient,
    model: FakeGapiring,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    manner: str,
    hard: int,
) -> None:
    prepare = Mock()
    monkeypatch.setattr(text_front, "prepare", prepare)
    payload = DATA | {"role": role, "manner": manner, "text": "Raqam " + "7" * (hard + 1)}
    check_error(client.post(POSTS[0], json=payload), 422, "invalid_text", "text")
    prepare.assert_not_called()
    assert not model.calls


def test_shutdown_during_initialization(model: FakeGapiring) -> None:
    entered = threading.Event()
    release = threading.Event()

    def warmup(text: str) -> Audio:
        entered.set()
        assert release.wait(3)
        yield from CHUNKS

    model.generate = warmup
    with authenticated_client() as client:
        assert entered.wait(3)
        assert client.get("/health").status_code == 200
        timer = threading.Timer(0.05, release.set)
        timer.start()
    timer.join()
    assert app.state.worker is None and model.loads == 1
