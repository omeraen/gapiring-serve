import ctypes
import logging
from functools import lru_cache

import onnxruntime as ort

logger = logging.getLogger("uvicorn.error")


def _total_cuda_memory() -> int:
    # Compose exposes the selected GPU as cuda:0 inside the container.
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    total = ctypes.c_size_t()

    def check(name: str, status: int) -> None:
        if status:
            raise RuntimeError(f"{name} failed with CUDA error {status}")

    check("cuInit", cuda.cuInit(0))
    check("cuDeviceGet", cuda.cuDeviceGet(ctypes.byref(device), 0))
    check("cuDeviceTotalMem", cuda.cuDeviceTotalMem_v2(ctypes.byref(total), device))
    return total.value


@lru_cache(maxsize=1)
def _register_arena(limit_bytes: int) -> None:
    # ORT retains only the most recently registered arena for this device.
    ort.preload_dlls(directory="")
    memory = ort.OrtMemoryInfo(
        "Cuda", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT
    )
    # Each K/V tensor grows by 4 KiB per frame. Exact-size extensions strand
    # smaller blocks. Grow in larger regions and split off reusable tails.
    arena = ort.OrtArenaCfg(
        {
            "max_mem": limit_bytes,
            "arena_extend_strategy": 0,  # kNextPowerOfTwo
            "max_dead_bytes_per_chunk": 64 * 1024,
        }
    )
    ort.create_and_register_allocator_v2("CUDAExecutionProvider", memory, {}, arena)


def cuda_session_options(fraction: float) -> ort.SessionOptions:
    total = _total_cuda_memory()
    budget = int(total * fraction)
    # Leave space for the CUDA context and allocations outside the ORT arena.
    reserve = max(256 * 1024**2, budget // 10)
    limit = budget - reserve
    if limit <= 0:
        raise ValueError(f"GPU_MEM={fraction} leaves no memory for ONNX Runtime")
    logger.info(
        "GPU_MEM=%s cuda:0 total_bytes=%d budget_bytes=%d reserve_bytes=%d ort_arena_bytes=%d",
        fraction,
        total,
        budget,
        reserve,
        limit,
    )
    _register_arena(limit)
    options = ort.SessionOptions()
    options.add_session_config_entry("session.use_env_allocators", "1")
    return options
