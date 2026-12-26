"""Run explicitly with pytest -s tests/integration_model.py on Linux."""

import io
import resource
import time
import wave

import numpy as np
import onnxruntime as ort
import pytest

from app.config import Settings
from app.core.engine import SpeechEngine
from app.main import app
from app.schemas import SpeechRequest

from .conftest import DATA, POSTS, live_server, wait_ready


def test_cuda_intermediates_and_stream_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = set()
    bind = ort.IOBinding.bind_ortvalue_input
    run = ort.InferenceSession.run_with_iobinding
    as_numpy = ort.OrtValue.numpy

    def check_input(binding: ort.IOBinding, name: str, value: ort.OrtValue) -> None:
        assert value.device_name().lower() == "cuda", name
        bind(binding, name, value)

    def check_outputs(session: ort.InferenceSession, binding: ort.IOBinding) -> None:
        run(session, binding)
        for spec, value in zip(session.get_outputs(), binding.get_outputs(), strict=True):
            device = "cpu" if spec.name in {"audio", "eos_logit"} else "cuda"
            assert value.device_name().lower() == device, spec.name
            seen.add(spec.name)

    def host_only(value: ort.OrtValue) -> np.ndarray:
        assert value.device_name().lower() == "cpu"
        return as_numpy(value)

    monkeypatch.setattr(ort.IOBinding, "bind_ortvalue_input", check_input)
    monkeypatch.setattr(ort.InferenceSession, "run_with_iobinding", check_outputs)
    monkeypatch.setattr(ort.OrtValue, "numpy", host_only)
    engine = SpeechEngine(Settings().gpu_mem)
    request = SpeechRequest(**(DATA | {"text": "Salom! Sizga qanday yordam beray?"}))
    expected = list(engine.stream(request))
    assert {"text_embeddings", "conditioning", "sequence", "latents", "next_step", "audio"} <= seen
    assert len(expected[0]) == 1920 * 2
    assert all(len(block) == 3 * 1920 * 2 for block in expected[1:-1])

    # Cancelling a stream must leave the cached voice and decoder initial state intact.
    partial = engine.stream(request)
    assert next(partial) == expected[0]
    partial.close()
    assert list(engine.stream(request)) == expected


def test_local_fp32_over_http() -> None:
    started = time.perf_counter()
    with live_server() as client:
        assert client.get("/health").json() == {"status": "ok"}
        wait_ready(client, timeout=120)
        print(f"Server launch to readiness: {time.perf_counter() - started:.3f} s")
        for voice in ("f1", "m1"):
            data = DATA | {"voice": voice, "text": "Salom! Sizga qanday yordam beray?"}
            start = time.perf_counter()
            with client.stream("POST", POSTS[1], json=data) as stream:
                assert stream.status_code == 200
                assert stream.headers["x-audio-format"] == "pcm_s16le"
                assert stream.headers["x-audio-sample-rate"] == "24000"
                assert stream.headers["x-audio-channels"] == "1"
                assert "content-length" not in stream.headers
                chunks = stream.iter_raw()
                first = next(chunks)
                ttfa = time.perf_counter() - start
                assert client.get("/health").status_code == 200
                remaining = b"".join(chunks)
                elapsed = time.perf_counter() - start
            assert first and remaining and not first.startswith(b"RIFF")
            pcm = first + remaining
            assert len(pcm) % 2 == 0
            samples = np.frombuffer(pcm, dtype="<i2")
            assert samples.min() < 0 < samples.max()
            seconds = len(samples) / 24000
            print(
                f"{voice}: first read {len(first)} bytes, TTFA {ttfa * 1000:.1f} ms, "
                f"total {elapsed:.3f} s, audio {seconds:.3f} s, RTF {elapsed / seconds:.3f}"
            )

            file = client.post(POSTS[0], json=data)
            assert file.status_code == 200 and file.headers["content-type"] == "audio/wav"
            assert int(file.headers["content-length"]) == len(file.content)
            with wave.open(io.BytesIO(file.content)) as audio:
                assert audio.getparams()[:5] == (1, 2, 24000, len(samples), "NONE")
                # Both requests use Gapiring's default seed.
                assert audio.readframes(len(samples)) == pcm
        peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"Peak RSS including pytest, Uvicorn and client: {peak_kib / 1024:.1f} MiB")
    assert app.state.worker is None
