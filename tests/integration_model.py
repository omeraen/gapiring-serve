"""Run explicitly with pytest -s tests/integration_model.py on Linux."""

import io
import resource
import time
import wave

import numpy as np
import onnxruntime as ort
import pytest
from gapiring.engine import PIECE

from app.config import Settings
from app.core.engine import SpeechEngine
from app.core.kv_cache import BatchedKVCache
from app.core.synthesis import Step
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


def test_http_stream_stays_active_during_slot_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BATCH_SIZE", "2")
    decode = []
    prefill = []
    original = BatchedKVCache.step

    def observe(self, session, sequence, text, slots, offsets):
        cond, eos = original(self, session, sequence, text, slots, offsets)
        assert cond.shape() == [len(slots), 1024] and eos.shape == (len(slots),)
        if sequence.shape()[1]:
            decode.append(tuple(slots))
        else:
            prefill.extend(slots)
        return cond, eos

    monkeypatch.setattr(BatchedKVCache, "step", observe)
    with live_server() as client:
        wait_ready(client, timeout=120)
        decode.clear()
        prefill.clear()
        long = DATA | {
            "text": "Bugun ertalab maktabga boramiz. " * 8,
            "role": "narrator",
            "manner": "book",
        }
        short = DATA | {"text": "Rahmat, yaxshi.", "voice": "m1"}
        with client.stream("POST", POSTS[1], json=long) as stream:
            assert stream.status_code == 200
            chunks = stream.iter_raw()
            first = next(chunks)
            assert first
            for path in POSTS:
                start = len(decode)
                response = client.post(path, json=short)
                assert response.status_code == 200
                assert (0, 1) in decode[start:]
                assert len(response.content) >= 3840
            assert prefill[:3] == [0, 1, 1]
            assert next(chunks)
            # Abandon the long response after two other requests have completed.
        assert client.post(POSTS[0], json=short).status_code == 200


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
            assert element_type == np.float32 and shape[1:] == [16, 64]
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
    engine = SpeechEngine(Settings().gpu_mem, kv_cache_size=256, max_batch_size=3)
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
    # Use a non-contiguous subset and change the batch order on each step.
    # Reusing the first slot with a different voice must not affect its peer.
    other = SpeechRequest(**(DATA | {"voice": "m1", "text": "Rahmat, yaxshi."}))

    def paired(first: SpeechRequest) -> list[bytes]:
        engine.start(0, first)
        engine.start(2, request)
        blocks = []
        try:
            for i in range(10):
                results = engine.step([0, 2] if i % 2 else [2, 0])
                assert all(isinstance(r, Step) for r in results.values())
                if results[2].pcm:
                    blocks.append(results[2].pcm)
        finally:
            engine.release(0)
            engine.release(2)
        return blocks

    blocks = paired(other)
    assert len(blocks) == 4
    assert blocks == paired(other.model_copy(update={"voice": "f1"}))
    assert list(engine.stream(request)) == expected
    assert len(addresses) == 1
    # Force two short pieces. Both must start from the voice prefix with a
    # fresh decoder, a fresh noise sequence and a one-frame first block.
    monkeypatch.setitem(PIECE, "assistant", (6, 240))
    short = SpeechRequest(**DATA)
    repeated = short.model_copy(update={"text": "Salom! Salom!"})
    one = list(engine.stream(short))
    assert list(engine.stream(repeated)) == [*one, bytes(12000), *one]


def test_kv_capacity_does_not_change_audio_after_growth_and_voice_switch() -> None:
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
    engine = SpeechEngine(fraction, kv_cache_size=0, max_batch_size=2)
    expected = [list(engine.stream(request)) for request in requests]
    del engine  # Release the model before allocating the second copy.

    engine = SpeechEngine(fraction, kv_cache_size=256, max_batch_size=2)
    # Pause a second stream across a cache resize triggered by the long
    # phrase in slot 0. The resumed audio must match the original exactly.
    engine.start(1, requests[1])
    first = engine.step([1])[1]
    assert isinstance(first, Step) and first.pcm
    resumed = [first.pcm]
    assert list(engine.stream(requests[0])) == expected[0]
    assert engine._tts._cache._work.capacity > 256
    while True:
        step = engine.step([1])[1]
        assert isinstance(step, Step)
        if step.pcm:
            resumed.append(step.pcm)
        if step.done:
            engine.release(1)
            break
    assert resumed == expected[1]
    for request, chunks in zip(requests[1:], expected[1:], strict=True):
        assert list(engine.stream(request)) == chunks
