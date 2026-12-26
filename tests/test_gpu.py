import ctypes
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient
from gapiring.engine import _streaming_flow
from onnx import TensorProto, helper
from pydantic import ValidationError

from app.config import Settings
from app.core import gpu
from app.main import app

from .conftest import FakeGapiring, wait_ready


def test_streaming_flow_adds_noise_and_appends_frames(tmp_path: Path) -> None:
    # A tiny flow model with a known direction lets us test the rewrite without a GPU.
    graph = helper.make_graph(
        [helper.make_node("Identity", ["c"], ["flow_dir"])],
        "flow",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2]) for name in ("c", "x")],
        [helper.make_tensor_value_info("flow_dir", TensorProto.FLOAT, [1, 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path = tmp_path / "flow_lm_flow.onnx"
    original = model.SerializeToString()
    path.write_bytes(original)
    session = ort.InferenceSession(_streaming_flow(path, 2), providers=["CPUExecutionProvider"])
    assert path.read_bytes() == original

    noise = np.array([[1, -2], [3, -1], [5, -6]], np.float32)
    index = np.array([0], np.int64)
    pending = np.empty((1, 0, 2), np.float32)
    for step in range(len(noise)):
        direction = np.array([[step, 3]], np.float32)
        frame, chunk, index = session.run(
            None, {"c": direction, "noise": noise, "step": index, "pending": pending}
        )
        np.testing.assert_array_equal(frame, (noise[step] + direction)[:, None, :])
        np.testing.assert_array_equal(chunk, np.concatenate([pending, frame], axis=1))
        np.testing.assert_array_equal(index, [step + 1])
        pending = chunk


@pytest.mark.usefixtures("settings_env")
@pytest.mark.parametrize("value", [None, "", "0", "-0.1", "1.01", "NaN", "inf", "25%"])
def test_gpu_mem_requires_a_fraction(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("GPU_MEM", raising=False)
    else:
        monkeypatch.setenv("GPU_MEM", value)
    with pytest.raises(ValidationError, match="gpu_mem"):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("total", "fraction", "expected"),
    [
        (34_072_559_616, "0.2", 6_133_060_731),
        (8 * 1024**3, "0.25", 2 * 1024**3 - 256 * 1024**2),
        (10 * 1024**3, "1.0", 9 * 1024**3),
    ],
)
def test_gpu_mem_applied_before_model_load(
    model: FakeGapiring, monkeypatch: pytest.MonkeyPatch, total: int, fraction: str, expected: int
) -> None:
    monkeypatch.setenv("GPU_MEM", fraction)
    monkeypatch.setattr(gpu, "_total_cuda_memory", lambda: total)
    allocations = []
    monkeypatch.setattr(
        gpu, "_register_arena", lambda limit: allocations.append((limit, model.loads))
    )
    with TestClient(app) as client:
        wait_ready(client)
    assert allocations == [(expected, 0)]


def test_budget_must_cover_cuda_overhead(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu, "_total_cuda_memory", lambda: 8 * 1024**3)
    register = Mock()
    monkeypatch.setattr(gpu, "_register_arena", register)
    with pytest.raises(ValueError, match="GPU_MEM"):
        gpu.cuda_session_options(1 / 32)
    register.assert_not_called()


def test_shared_arena_uses_total_visible_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = Mock(spec=["cuInit", "cuDeviceGet", "cuDeviceTotalMem_v2"])
    driver.cuInit.return_value = driver.cuDeviceGet.return_value = 0

    def total_memory(output, device):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_size_t))[0] = 16 * 1024**3
        return 0

    driver.cuDeviceTotalMem_v2.side_effect = total_memory
    monkeypatch.setattr(gpu.ctypes, "CDLL", lambda name: driver)
    monkeypatch.setattr(gpu.ort, "preload_dlls", Mock())
    register = Mock()
    monkeypatch.setattr(gpu.ort, "create_and_register_allocator_v2", register)
    try:
        for _ in range(2):
            options = gpu.cuda_session_options(0.5)
            assert options.get_session_config_entry("session.use_env_allocators") == "1"
        register.assert_called_once()
        provider, memory, _, arena = register.call_args.args
        assert provider == "CUDAExecutionProvider"
        assert memory.name == "Cuda" and memory.device_id == 0
        assert arena.max_mem == 8 * 1024**3 - (8 * 1024**3 // 10)
        assert arena.arena_extend_strategy == 0
        assert arena.max_dead_bytes_per_chunk == 64 * 1024
        gpu.cuda_session_options(0.25)
        gpu.cuda_session_options(0.5)
        assert register.call_count == 3
    finally:
        gpu._register_arena.cache_clear()
