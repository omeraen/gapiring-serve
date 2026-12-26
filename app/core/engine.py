import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap

import gapiring
import numpy as np
from gapiring import SAMPLE_RATE, text_front
from gapiring.engine import PIECE, pocket_text, split_text

from app.audio.encoder import encode_pcm
from app.core.catalog import MODEL_NAME
from app.core.gpu import cuda_session_options
from app.core.kv_cache import BatchedKVCache
from app.errors import InvalidText
from app.schemas import SpeechRequest


def _check_bundle(model_dir: Path) -> set[str]:
    # Gapiring falls back to int8 if an FP32 graph is missing.
    for name in ("text_conditioner", "flow_lm_main", "flow_lm_flow", "mimi_decoder"):
        path = model_dir / f"{name}.onnx"
        if not path.is_file():
            raise FileNotFoundError(path)

    bundle = json.loads((model_dir / "bundle.json").read_text(encoding="utf-8"))
    if (
        bundle["schema"] != "gapiring-v2"
        or bundle["model"] != MODEL_NAME
        or bundle["sample_rate"] != SAMPLE_RATE
        or bundle["samples_per_frame"] != 1920
    ):
        raise ValueError("Incompatible Gapiring model bundle.")

    shapes = bundle["voice_shapes"]
    if not isinstance(shapes, dict) or not shapes:
        raise ValueError("The model bundle must declare at least one voice.")
    for voice, shape in shapes.items():
        if not voice.strip() or Path(voice).name != voice:
            raise ValueError("Invalid voice ID in the model bundle.")
        data = np.load(model_dir / "voices" / f"{voice}.npy", allow_pickle=False)
        if (
            data.shape != tuple(shape)
            or data.shape != (1, 65, 1024)
            or data.dtype != np.float32
            or not np.isfinite(data).all()
        ):
            raise ValueError(f"Invalid voice embedding for {voice}.")
    return set(shapes)


def _split_long_phrases(text: str, limit: int, hard: int) -> str:
    pieces = split_text(text, limit, hard)
    if all(len(piece) <= hard for piece in pieces):
        return text

    for index, piece in enumerate(pieces):
        if len(piece) <= hard:
            continue
        lines = wrap(
            " ".join(piece.split()), width=hard, break_long_words=False, break_on_hyphens=False
        )
        if any(len(line) > hard for line in lines):
            raise InvalidText(f"A single word cannot exceed {hard} characters for this role.")
        pieces[index] = "\n".join(lines)
    # Keep piece boundaries for the per-request decoder and its pauses.
    return "\n".join(pieces)


def prepare_text(payload: SpeechRequest) -> str:
    text = payload.text
    limit, hard = PIECE.get(payload.role, (150, 240))
    if payload.normalize is not None:
        # Gapiring leaves very long digit runs intact but processes them quadratically.
        if len(text) > hard and any(len(m[0]) > hard for m in re.finditer(r"\d+", text)):
            raise InvalidText(f"A single number cannot exceed {hard} digits for this role.")
        text = text_front.prepare(text, register=payload.normalize)
    # Gapiring maps sound tags to non-alphabetic symbols and folds apostrophes.
    if not any(char.isalpha() or char.isdigit() for char in pocket_text(text)):
        raise InvalidText("Text must contain at least one letter or digit outside sound tags.")
    return _split_long_phrases(text, limit, hard)


@dataclass(frozen=True, slots=True)
class PcmStep:
    pcm: bytes = b""
    done: bool = False


class SpeechEngine:
    def __init__(self, gpu_mem: float, kv_cache_size: int, max_batch_size: int) -> None:
        self.max_batch_size = max_batch_size
        options = cuda_session_options(gpu_mem)
        # Resolve the snapshot once so validation and inference use the same files.
        model_dir = gapiring.fetch("large", precision="full") / "large"
        declared_voices = _check_bundle(model_dir)
        self._cache = BatchedKVCache(kv_cache_size, max_batch_size)
        self._tts = gapiring.Gapiring(
            "large",
            path=model_dir,
            precision="full",
            normalize=None,
            session_options=options,
            kv_cache=self._cache,
        )
        self.voices = self._tts.voices
        if set(self.voices) != declared_voices:
            raise ValueError("Loaded voices do not match the model bundle.")
        for voice in self.voices:
            self._tts.start(0, "Salom!", voice=voice)
            if not sum(map(len, self._drain())):
                raise ValueError(f"No audio during warm-up for {voice}.")

    def start(self, slot: int, payload: SpeechRequest) -> None:
        self._tts.start(
            slot,
            prepare_text(payload),
            voice=payload.voice,
            role=payload.role,
            manner=payload.manner,
            serious=payload.serious,
            hesitant=payload.hesitant,
        )

    def step(self, slots: list[int]) -> dict[int, PcmStep | Exception]:
        results: dict[int, PcmStep | Exception] = {}
        for slot, result in self._tts.step(slots).items():
            if isinstance(result, Exception):
                results[slot] = result
                continue
            try:
                pcm = b"" if result.audio is None else encode_pcm(result.audio)
                results[slot] = PcmStep(pcm, done=result.done)
            except Exception as exc:  # noqa: BLE001 - isolate encoding failures to one slot
                results[slot] = exc
        return results

    def release(self, slot: int) -> None:
        self._tts.release(slot)

    def _drain(self) -> Iterator[bytes]:
        try:
            while True:
                result = self.step([0])[0]
                if isinstance(result, Exception):
                    raise result
                if result.pcm:
                    yield result.pcm
                if result.done:
                    return
        finally:
            self.release(0)

    def stream(self, payload: SpeechRequest) -> Iterator[bytes]:
        """Drive the same step API directly for a single offline request."""
        self.start(0, payload)
        yield from self._drain()
