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


def test_cuda_intermediates_and_stream_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = set()
    raw_inputs = {}
    addresses = set()
    bind_raw = ort.IOBinding.bind_input
    bind = ort.IOBinding.bind_ortvalue_input
    run = ort.InferenceSession.run_with_iobinding
    as_numpy = ort.OrtValue.numpy

    def check_raw(binding, name, device_type, device_id, element_type, shape, buffer_ptr):
        assert (device_type, device_id) == ("cuda", 0)
        if name.startswith("state_"):
            assert element_type == np.float32 and shape[1:] == [1, 16, 64]
            raw_inputs["out_" + name] = buffer_ptr
        bind_raw(binding, name, device_type, device_id, element_type, shape, buffer_ptr)

    def check_input(binding: ort.IOBinding, name: str, value: ort.OrtValue) -> None:
        assert value.device_name().lower() == "cuda", name
        bind(binding, name, value)

    def check_outputs(session: ort.InferenceSession, binding: ort.IOBinding) -> None:
        run(session, binding)
        if raw_inputs:
            assert len(raw_inputs) == len(set(raw_inputs.values())) == 48
            addresses.add(tuple(raw_inputs.values()))
        for spec, value in zip(session.get_outputs(), binding.get_outputs(), strict=True):
            device = "cpu" if spec.name in {"audio", "eos_logit"} else "cuda"
            assert value.device_name().lower() == device, spec.name
            if spec.name in raw_inputs:
                assert value.data_ptr() == raw_inputs.pop(spec.name)
            seen.add(spec.name)
        assert not raw_inputs

    def host_only(value: ort.OrtValue) -> np.ndarray:
        assert value.device_name().lower() == "cpu"
        return as_numpy(value)

    monkeypatch.setattr(ort.IOBinding, "bind_input", check_raw)
    monkeypatch.setattr(ort.IOBinding, "bind_ortvalue_input", check_input)
    monkeypatch.setattr(ort.InferenceSession, "run_with_iobinding", check_outputs)
    monkeypatch.setattr(ort.OrtValue, "numpy", host_only)
    engine = SpeechEngine(Settings().gpu_mem, kv_cache_size=256)
    # Two compact voice prefixes and a single shared workspace.
    assert len(addresses) == 3
    seen.clear()
    addresses.clear()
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
    assert len(addresses) == 1


def test_static_kv_matches_dynamic_after_growth_and_voice_switch() -> None:
    text = (
        "Bugun ertalab o‘quvchilar maktabga yig‘ilib ustozlariga yangi kitoblarini ko‘rsatishdi "
        "va sayohat davomida ularni qanday taassurotlar kutayotganini birgalikda muhokama qilishdi "
        "hamda o‘zlarining yangi do‘stlari haqida bir-birlariga qiziqarli hikoyalar aytib berishdi "
        "va yoz kunlari oromgohga qaytishni rejalashtirishdi."
    )
    requests = [
        SpeechRequest(**(DATA | {"text": text, "role": "narrator", "manner": "book"})),
        SpeechRequest(**(DATA | {"voice": "m1"})),
        SpeechRequest(**DATA),
    ]
    fraction = Settings().gpu_mem
    dynamic = SpeechEngine(fraction, kv_cache_size=0)
    expected = [list(dynamic.stream(request)) for request in requests]
    del dynamic  # Release the model before allocating the second copy.

    static = SpeechEngine(fraction, kv_cache_size=256)
    for request, chunks in zip(requests, expected, strict=True):
        assert list(static.stream(request)) == chunks
    # This phrase crosses a capacity boundary during autoregressive decoding.
    assert static._tts._tts._kv_cache._work.capacity > 256
