import wave
from collections.abc import Iterable
from io import BytesIO

import numpy as np
from gapiring import SAMPLE_RATE
from numpy.typing import NDArray


def encode_pcm(chunk: NDArray[np.float32]) -> bytes:
    if not np.isfinite(chunk).all():
        raise ValueError("The model returned non-finite audio samples.")
    return (np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes()


def encode_wav(chunks: Iterable[bytes]) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        for chunk in chunks:
            audio.writeframesraw(chunk)
    return buffer.getvalue()
