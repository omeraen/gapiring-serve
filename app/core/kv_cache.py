"""Reusable CUDA KV storage for Gapiring Large v2"""

import ctypes
import logging
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

_CUDA_DEVICE_TO_DEVICE = 3
logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class _KVLayout:
    names: tuple[tuple[str, str], ...]
    row_shape: tuple[int, int, int]
    row_bytes: int


def _kv_shape(states: list[dict]) -> list[int]:
    # A single CUDA allocation and one set of scatter indices serve all K/V tensors.
    shape = states[0].get("shape")
    if not isinstance(shape, list) or len(shape) != 4 or not all(type(d) is int for d in shape):
        raise ValueError(f"Invalid KV shape in bundle.json: {shape}")
    batch, heads, length, width = shape
    if batch != 1 or length != 0 or heads <= 0 or width <= 0:
        raise ValueError(f"Unsupported KV shape in bundle.json: {shape}")
    for state in states:
        if state.get("shape") != shape or state.get("dtype") != "float32":
            raise ValueError(f"Expected float32 KV tensor {state['input_name']} with shape {shape}")
    return shape


def _rewrite_backbone(model: onnx.ModelProto, manifest: list[dict]) -> _KVLayout:
    """Append only new positions. Keep the original attention and RoPE computations."""
    graph = model.graph
    states = [s for s in manifest if s["key"] in ("k", "v")]
    kv = {s["output_name"]: s["input_name"] for s in states}
    positions = {s["input_name"] for s in manifest if s["key"] == "pos"}
    position_outputs = {s["output_name"] for s in manifest if s["key"] == "pos"}
    # The old K/V tensors must have no other readers when the update aliases them.
    uses = Counter(arg for node in graph.node for arg in node.input)
    if not kv or any(uses[name] != 1 for name in kv.values()):
        raise ValueError("Expected one append per input KV tensor")
    # Physical layout [time, batch, head, width] makes a valid prefix contiguous.
    # Expose only this prefix to the graph. Shape and causal masks see its real length.
    kv_shape = _kv_shape(states)
    batch, heads, _, width = kv_shape
    row_shape = (batch, heads, width)
    shape = ["kv_length", *row_shape]
    inputs = [x for x in graph.input if x.name not in positions]
    outputs = [x for x in graph.output if x.name not in position_outputs]
    state_names = set(kv) | set(kv.values())
    for value in inputs + outputs:
        if value.name in state_names:
            tensor = value.type.tensor_type
            dims = [dim.dim_value for dim in tensor.shape.dim]
            if tensor.elem_type != TensorProto.FLOAT or dims != kv_shape:
                raise ValueError(f"KV tensor {value.name} does not match bundle.json")
            value.CopyFrom(helper.make_tensor_value_info(value.name, TensorProto.FLOAT, shape))
    inputs.extend(
        [
            helper.make_tensor_value_info("kv_rows", TensorProto.INT64, ["new", 1, 1, 1]),
            helper.make_tensor_value_info("kv_position", TensorProto.INT64, [1]),
        ]
    )
    del graph.input[:]
    del graph.output[:]
    graph.input.extend(inputs)
    graph.output.extend(outputs)

    nodes = []
    written = set()
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name in positions:
                node.input[i] = "kv_position"
            elif name in kv:
                node.input[i] = name + "_attention"
        out = node.output[0]
        if out not in kv:
            nodes.append(node)
            continue
        if (
            node.op_type != "Concat"
            or len(node.input) != 2
            or node.input[0] != kv[out]
            or not any(a.name == "axis" and a.i == 2 for a in node.attribute)
        ):
            raise ValueError(f"Unsupported KV update for {out}")
        nodes.append(
            helper.make_node("Transpose", [node.input[1]], [out + "_new"], perm=[2, 0, 1, 3])
        )
        if not written:
            # All layers append the same positions. Broadcast their indices only once.
            nodes.append(helper.make_node("Shape", [out + "_new"], ["kv_shape"]))
            nodes.append(helper.make_node("Expand", ["kv_rows", "kv_shape"], ["kv_indices"]))
        nodes.extend(
            [
                helper.make_node(
                    "ScatterElements",
                    [kv[out], "kv_indices", out + "_new"],
                    [out],
                    name="append_" + out,
                    axis=0,
                ),
                helper.make_node("Transpose", [out], [out + "_attention"], perm=[1, 2, 0, 3]),
            ]
        )
        written.add(out)
    if written != kv.keys():
        raise ValueError("Missing KV outputs in the Gapiring backbone")
    del graph.node[:]
    graph.node.extend(nodes)
    return _KVLayout(
        names=tuple((name, out) for out, name in kv.items()),
        row_shape=row_shape,
        row_bytes=heads * width * np.dtype(np.float32).itemsize,
    )


@dataclass
class _Buffer:
    storage: ort.OrtValue
    indices: ort.OrtValue
    capacity: int
    length: int = 0


class StaticKVCache:
    """One workspace per engine. The service serializes streams via CapacityLimiter(1)."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Static KV capacity must be positive")
        self._initial_capacity = capacity
        self._work: _Buffer | None = None

    def backbone(
        self, path: Path, manifest: list[dict], options: ort.SessionOptions
    ) -> ort.InferenceSession:
        model = onnx.load(path)
        self._layout = _rewrite_backbone(model, manifest)
        if len(self._layout.names) != 48:
            raise ValueError("Gapiring Large v2 requires 24 pairs of K/V tensors")
        self._cuda = ctypes.CDLL("libcudart.so.12")
        # Loading 1.2 GB as serialized bytes would keep another copy alive in ORT.
        with tempfile.TemporaryDirectory(prefix="gapiring-kv-") as folder:
            source = Path(folder) / "main.onnx"
            onnx.save_model(
                model,
                source,
                save_as_external_data=True,
                location="weights.bin",
                size_threshold=64 * 1024,
            )
            del model
            return ort.InferenceSession(str(source), options, providers=["CUDAExecutionProvider"])

    def _allocate(self, capacity: int) -> _Buffer:
        shape = [len(self._layout.names), capacity, *self._layout.row_shape]
        storage = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, "cuda")
        indices = ort.OrtValue.ortvalue_from_numpy(np.arange(capacity, dtype=np.int64), "cuda")
        return _Buffer(storage, indices, capacity)

    def _copy(self, source: _Buffer, target: _Buffer) -> None:
        # A strided device-to-device copy for all layers, once per piece.
        if not 0 < source.length <= min(source.capacity, target.capacity):
            raise ValueError("Invalid KV prefix length")
        row_bytes = self._layout.row_bytes
        status = self._cuda.cudaMemcpy2D(
            ctypes.c_void_p(target.storage.data_ptr()),
            ctypes.c_size_t(target.capacity * row_bytes),
            ctypes.c_void_p(source.storage.data_ptr()),
            ctypes.c_size_t(source.capacity * row_bytes),
            ctypes.c_size_t(source.length * row_bytes),
            ctypes.c_size_t(len(self._layout.names)),
            _CUDA_DEVICE_TO_DEVICE,
        )
        # ORT may run on a non-default stream.
        if not status:
            status = self._cuda.cudaStreamSynchronize(None)
        if status:
            raise RuntimeError(f"CUDA KV copy failed with error {status}")
        target.length = source.length

    def _copy_to_work(self, source: _Buffer, required: int) -> _Buffer:
        if self._work is None:
            capacity = max(self._initial_capacity, source.length)
        else:
            capacity = self._work.capacity
        if required > capacity:
            capacity = max(required, capacity * 2)
        if self._work is None or capacity > self._work.capacity:
            logger.info(
                "Allocating static KV cache, %d positions, %d bytes",
                capacity,
                capacity * self._layout.row_bytes * len(self._layout.names),
            )
            self._work = self._allocate(capacity)
        self._copy(source, self._work)
        return self._work

    def start(self, prefix: _Buffer, text_length: int) -> _Buffer:
        # Fit the prompt and the first generated frame before copying the voice prefix.
        return self._copy_to_work(prefix, prefix.length + text_length + 1)

    def run(
        self,
        session: ort.InferenceSession,
        sequence: ort.OrtValue,
        text: ort.OrtValue,
        state: _Buffer | None,
    ) -> tuple[ort.OrtValue, float, _Buffer]:
        count = sequence.shape()[1] + text.shape()[1]
        if state is None:  # Voice warm-up writes into its own compact, immutable prefix.
            state = self._allocate(count)
        end = state.length + count
        if end > state.capacity:
            state = self._copy_to_work(state, end)

        io = session.io_binding()
        io.bind_ortvalue_input("sequence", sequence)
        io.bind_ortvalue_input("text_embeddings", text)
        io.bind_output("conditioning", "cuda")
        io.bind_output("eos_logit", "cpu")
        # The first new row is also the offset for rotary embeddings.
        offset = state.indices.data_ptr() + state.length * np.dtype(np.int64).itemsize
        io.bind_input("kv_rows", "cuda", 0, np.int64, [count, 1, 1, 1], offset)
        io.bind_input("kv_position", "cuda", 0, np.int64, [1], offset)
        ptr = state.storage.data_ptr()
        shape = [end, *self._layout.row_shape]
        # ORT CUDA ScatterElements skips the input copy for identical pointers.
        # Keep the pitch at physical capacity even though the bound length grows.
        pitch = state.capacity * self._layout.row_bytes
        for input_name, output_name in self._layout.names:
            io.bind_input(input_name, "cuda", 0, np.float32, shape, ptr)
            io.bind_output(output_name, "cuda", 0, np.float32, shape, ptr)
            ptr += pitch
        session.run_with_iobinding(io)
        state.length = end
        # The remaining outputs already reside in the bound KV buffers.
        outputs = io.get_outputs_as_ortvaluevector()
        cond = ort.OrtValue(outputs[0])
        eos = ort.OrtValue(outputs[1])
        return cond, eos.numpy().item(), state
