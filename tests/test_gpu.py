import ctypes
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.core import gpu
from app.main import app

from .conftest import FakeGapiring, wait_ready


@pytest.mark.parametrize("value", [None, "", "0", "-0.1", "1.01", "NaN", "inf", "25%"])
def test_gpu_mem_requires_a_fraction(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("GPU_MEM", raising=False)
    else:
        monkeypatch.setenv("GPU_MEM", value)
    with pytest.raises(ValidationError, match="GPU_MEM"):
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
        gpu.cuda_session_options(0.25)
        gpu.cuda_session_options(0.5)
        assert register.call_count == 3
    finally:
        gpu._register_arena.cache_clear()
