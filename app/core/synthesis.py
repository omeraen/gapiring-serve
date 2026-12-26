"""One autoregressive CUDA step for a changing set of Gapiring streams."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from gapiring import SAMPLE_RATE, Gapiring
from gapiring.engine import PIECE, _run_bound, split_text, tags_for

from app.audio.encoder import encode_pcm
from app.core.kv_cache import BatchedKVCache

_PAUSE = bytes(int(0.25 * SAMPLE_RATE) * 2)
_CHUNK_FRAMES = 3


@dataclass(frozen=True)
class Step:
    pcm: bytes = b""
    done: bool = False


@dataclass
class _Piece:
    position: int
    sequence: ort.OrtValue
    noise: ort.OrtValue
    noise_step: ort.OrtValue
    pending: ort.OrtValue
    decoder: list[ort.OrtValue]
    limit: int
    after_eos: int
    frame: int = 0


@dataclass
class _Stream:
    pieces: deque[str]
    voice: str
    tags: str
    piece: _Piece | None = None
    pause: bool = False


class BatchedGapiring:
    def __init__(self, path: Path, options: ort.SessionOptions, cache: BatchedKVCache) -> None:
        gapiring = Gapiring(
            "large",
            path=path,
            precision="full",
            normalize=None,
            session_options=options,
            kv_cache=cache,
        )
        self.voices = tuple(gapiring.voices)
        # The pinned CUDA wheel owns the four sessions and immutable initial states.
        self._model = gapiring._tts
        self._cache = cache
        self._streams: dict[int, _Stream] = {}
        self._empty_text = {1: self._model._empty_text}

    def start(
        self,
        slot: int,
        text: str,
        *,
        voice: str,
        role: str = "assistant",
        manner: str | None = None,
        serious: bool = False,
        hesitant: bool = False,
    ) -> None:
        if slot in self._streams:
            raise RuntimeError("Synthesis slot is still in use")
        tags = tags_for(role, manner, serious=serious, hesitant=hesitant)
        pieces = split_text(self._model.prepared(text), *PIECE.get(role, ()))
        self._streams[slot] = _Stream(deque(pieces), voice, tags)

    def release(self, slot: int) -> None:
        self._streams.pop(slot, None)

    def _prefill(self, slot: int, stream: _Stream) -> _Piece:
        t = self._model
        m = t.meta
        text = stream.pieces.popleft()
        ids = t.tokens(text, stream.tags, prepared=True)
        tokens = ort.OrtValue.ortvalue_from_numpy(np.array([ids], np.int64), "cuda")
        (emb,) = _run_bound(t.text_cond, {"token_ids": tokens}, {"text_embeddings": "cuda"})
        prefix = self._cache.start(slot, t.voice_state(stream.voice), len(ids))
        self._cache.step(t.main, t._empty_seq, emb, [slot], [prefix])
        limit = int(
            (len(ids) / m["tokens_per_second_estimate"] + m["gen_seconds_padding"])
            * m["frame_rate"]
        )
        # Same seed and draw order as Gapiring.stream, independent of the batch order.
        noise = np.random.default_rng(0).standard_normal((limit, t.ldim)) * np.sqrt(
            m["temperature"]
        )
        return _Piece(
            position=prefix + len(ids),
            sequence=t._bos,
            noise=ort.OrtValue.ortvalue_from_numpy(noise.astype(np.float32), "cuda"),
            noise_step=t._first_step,
            pending=t._empty_seq,
            decoder=t._initial_dec,
            limit=limit,
            after_eos=5 if len(text.split()) <= 4 else 3,
        )

    def _advance(self, piece: _Piece, cond: ort.OrtValue, row: int, eos: float) -> bytes:
        t = self._model
        m = t.meta
        piece.position += 1
        if eos > m["eos_threshold"] and piece.frame >= m["min_frames_before_eos"]:
            piece.limit = min(piece.limit, piece.frame + piece.after_eos)

        # The flow and Mimi exports keep batch=1. Bind a CUDA view of this row
        # and keep noise, pending latents and decoder states private to the slot.
        io = t.flow.io_binding()
        ptr = cond.data_ptr() + row * t.dim * np.dtype(np.float32).itemsize
        io.bind_input("c", "cuda", 0, np.float32, [1, t.dim], ptr)
        io.bind_ortvalue_input("s", t._s0)
        io.bind_ortvalue_input("t", t._s1)
        io.bind_ortvalue_input("noise", piece.noise)
        io.bind_ortvalue_input("step", piece.noise_step)
        io.bind_ortvalue_input("pending", piece.pending)
        for name in ("sequence", "latents", "next_step"):
            io.bind_output(name, "cuda")
        t.flow.run_with_iobinding(io)
        piece.sequence, piece.pending, piece.noise_step = io.get_outputs()
        piece.frame += 1
        if (
            piece.frame != 1
            and piece.frame < piece.limit
            and piece.pending.shape()[1] < _CHUNK_FRAMES
        ):
            return b""

        audio, *piece.decoder = _run_bound(
            t.dec,
            {"latent": piece.pending},
            {"audio": "cpu"},
            m["mimi_state_manifest"],
            piece.decoder,
        )
        piece.pending = t._empty_seq
        samples = audio.numpy().reshape(-1)
        if piece.frame == 1:
            n = min(m["fade_in_samples"], len(samples))
            samples[:n] *= np.linspace(0, 1, m["fade_in_samples"], dtype=np.float32)[:n]
        return encode_pcm(samples)

    def step(self, slots: list[int]) -> dict[int, Step | Exception]:
        """Prefill new pieces separately, then issue one backbone call for all ready frames."""
        results: dict[int, Step | Exception] = {}
        ready: dict[int, _Piece] = {}
        for slot in slots:
            stream = self._streams[slot]
            if stream.pause:
                results[slot] = Step(_PAUSE)
                stream.pause = False
                continue
            try:
                if stream.piece is None:
                    stream.piece = self._prefill(slot, stream)
                ready[slot] = stream.piece
            except Exception as exc:  # noqa: BLE001 - isolate a failed prompt
                results[slot] = exc
        if not ready:
            return results

        t = self._model
        size = len(ready)
        if size not in self._empty_text:
            self._empty_text[size] = ort.OrtValue.ortvalue_from_shape_and_type(
                [size, 0, t.dim], np.float32, "cuda"
            )
        sequences = self._cache.pack_frames([p.sequence for p in ready.values()])
        cond, eos = self._cache.step(
            t.main,
            sequences,
            self._empty_text[size],
            list(ready),
            [p.position for p in ready.values()],
        )
        for row, (slot, piece) in enumerate(ready.items()):
            try:
                pcm = self._advance(piece, cond, row, eos[row])
                stream = self._streams[slot]
                if piece.frame == piece.limit:
                    stream.piece = None
                    stream.pause = bool(stream.pieces)
                results[slot] = Step(pcm, done=stream.piece is None and not stream.pieces)
            except Exception as exc:  # noqa: BLE001 - isolate a failed decoder
                results[slot] = exc
        return results
