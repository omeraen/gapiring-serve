"""Batched attention and reusable CUDA KV slots for Gapiring Large v2."""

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
    heads: int
    width: int

    @property
    def row_bytes(self) -> int:
        return self.heads * self.width * np.dtype(np.float32).itemsize


def _kv_shape(states: list[dict]) -> list[int]:
    # Validate the original single-sequence export before changing its interface.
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
    """Scatter into stable slots and gather just the current batch for attention."""
    graph = model.graph
    states = [s for s in manifest if s["key"] in ("k", "v")]
    kv = {s["output_name"]: s["input_name"] for s in states}
    positions = {s["input_name"] for s in manifest if s["key"] == "pos"}
    position_outputs = {s["output_name"] for s in manifest if s["key"] == "pos"}
    uses = Counter(arg for node in graph.node for arg in node.input)
    if not kv or any(uses[name] != 1 for name in kv.values()):
        raise ValueError("Expected one append per input KV tensor")
    kv_shape = _kv_shape(states)
    _, heads, _, width = kv_shape
    inputs = [x for x in graph.input if x.name not in positions]
    outputs = [x for x in graph.output if x.name not in position_outputs]
    state_names = set(kv) | set(kv.values())
    for value in inputs + outputs:
        tensor = value.type.tensor_type
        if value.name in state_names:
            if (
                tensor.elem_type != TensorProto.FLOAT
                or [d.dim_value for d in tensor.shape.dim] != kv_shape
            ):
                raise ValueError(f"KV tensor {value.name} does not match bundle.json")
            value.CopyFrom(
                helper.make_tensor_value_info(value.name, TensorProto.FLOAT, ["rows", heads, width])
            )
        else:
            tensor.shape.dim[0].dim_param = "batch"

    inputs.extend(
        [
            helper.make_tensor_value_info("write_rows", TensorProto.INT64, ["updates", 1, 1]),
            helper.make_tensor_value_info("read_rows", TensorProto.INT64, ["batch", "context"]),
            helper.make_tensor_value_info(
                "rope_positions", TensorProto.FLOAT, ["batch", "new", 1, 1]
            ),
            helper.make_tensor_value_info(
                "allowed", TensorProto.BOOL, ["batch", 1, "new", "context"]
            ),
        ]
    )
    del graph.input[:]
    del graph.output[:]
    graph.input.extend(inputs)
    graph.output.extend(outputs)
    graph.initializer.append(
        helper.make_tensor("flat_shape", TensorProto.INT64, [3], [-1, heads, width])
    )

    nodes = []
    written = set()
    masks = rotations = 0
    for node in graph.node:
        # These two subgraphs in the pinned export assume one shared offset.
        if node.op_type == "Where" and node.name.endswith("/self_attn/Where"):
            node.input[0] = "allowed"
            masks += 1
        for i, name in enumerate(node.input):
            if name.endswith("/self_attn/Reshape_1_output_0"):
                node.input[i] = "rope_positions"
                rotations += 1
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
        # [batch, heads, new, width] -> [batch * new, heads, width].
        nodes.extend(
            [
                helper.make_node("Transpose", [node.input[1]], [out + "_new"], perm=[0, 2, 1, 3]),
                helper.make_node("Reshape", [out + "_new", "flat_shape"], [out + "_flat"]),
            ]
        )
        if not written:
            nodes.append(helper.make_node("Shape", [out + "_flat"], ["update_shape"]))
            nodes.append(helper.make_node("Expand", ["write_rows", "update_shape"], ["indices"]))
        nodes.extend(
            [
                helper.make_node(
                    "ScatterElements",
                    [kv[out], "indices", out + "_flat"],
                    [out],
                    name="append_" + out,
                    axis=0,
                ),
                helper.make_node("Gather", [out, "read_rows"], [out + "_batch"], axis=0),
                helper.make_node(
                    "Transpose", [out + "_batch"], [out + "_attention"], perm=[0, 2, 1, 3]
                ),
            ]
        )
        written.add(out)
    if written != kv.keys():
        raise ValueError("Missing KV outputs in the Gapiring backbone")
    if masks != len(positions) or rotations != 2 * len(positions):
        raise ValueError("Unsupported attention mask or rotary positions in the Gapiring backbone")

    # Prune the replaced mask/position branches including obsolete state inputs.
    live = {x.name for x in graph.output}
    kept = []
    for node in reversed(nodes):
        if live.intersection(node.output):
            kept.append(node)
            live.update(node.input)
    if live.intersection(positions):
        raise ValueError("Unreplaced position input in Gapiring backbone")
    del graph.node[:]
    graph.node.extend(reversed(kept))
    return _KVLayout(tuple((name, out) for out, name in kv.items()), heads, width)


def _attention_inputs(
    slots: list[int], offsets: list[int], count: int, capacity: int
) -> dict[str, np.ndarray]:
    """Physical cache addresses, logical RoPE positions and causal padding mask."""
    bases = np.array(slots, np.int64)[:, None] * capacity
    positions = np.array(offsets, np.int64)[:, None] + np.arange(count, dtype=np.int64)
    last = positions[:, -1:]
    keys = np.arange(int(last.max()) + 1, dtype=np.int64)
    # Masked padding still participates in MatMul. Never read uninitialised
    # values (including NaNs) or the tail of a previous occupant.
    return {
        "write_rows": (bases + positions).reshape(-1, 1, 1),
        "read_rows": bases + np.minimum(keys, last),
        "rope_positions": positions.astype(np.float32)[:, :, None, None],
        "allowed": keys <= positions[:, None, :, None],
    }


@dataclass
class _Buffer:
    storage: ort.OrtValue
    capacity: int
    slots: int


class BatchedKVCache:
    """The scheduler owns slot indices. Pausing a slot leaves its rows untouched."""

    def __init__(self, capacity: int, slots: int) -> None:
        if capacity < 0 or slots < 1:
            raise ValueError("Invalid KV capacity or slot count")
        self._initial_capacity = capacity
        self._slots = slots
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
            # The change from one row to several can select lower-precision
            # matrix kernels. Keep the autoregressive backbone in FP32.
            return ort.InferenceSession(
                str(source), options, providers=[("CUDAExecutionProvider", {"use_tf32": 0})]
            )

    def _allocate(self, capacity: int, slots: int) -> _Buffer:
        shape = [len(self._layout.names), slots, capacity, self._layout.heads, self._layout.width]
        storage = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, "cuda")
        return _Buffer(storage, capacity, slots)

    def _copy(self, source: _Buffer, target: _Buffer, slot: int = 0) -> None:
        # Copy a compact voice prefix into one slot, or grow all slots at once.
        if source.capacity > target.capacity or not 0 <= slot <= target.slots - source.slots:
            raise ValueError("KV copy would exceed the destination")
        size = self._layout.row_bytes
        # [layer, slot, time, head, width]. For a voice, skip the other
        # slots in each layer. During growth each slot is a separate row.
        stride = target.slots if source.slots == 1 else 1
        status = self._cuda.cudaMemcpy2D(
            ctypes.c_void_p(target.storage.data_ptr() + slot * target.capacity * size),
            ctypes.c_size_t(target.capacity * size * stride),
            ctypes.c_void_p(source.storage.data_ptr()),
            ctypes.c_size_t(source.capacity * size),
            ctypes.c_size_t(source.capacity * size),
            ctypes.c_size_t(len(self._layout.names) * source.slots),
            _CUDA_DEVICE_TO_DEVICE,
        )
        if not status:
            status = self._cuda.cudaStreamSynchronize(None)
        if status:
            raise RuntimeError(f"CUDA KV copy failed with error {status}")

    def _ensure(self, required: int) -> _Buffer:
        if self._work is None or required > self._work.capacity:
            capacity = max(
                required, self._initial_capacity if self._work is None else 2 * self._work.capacity
            )
            logger.info(
                "Allocating KV cache, %d slots, %d positions, %d bytes",
                self._slots,
                capacity,
                self._slots * capacity * self._layout.row_bytes * len(self._layout.names),
            )
            new = self._allocate(capacity, self._slots)
            if self._work is not None:
                self._copy(self._work, new)
            self._work = new
        return self._work

    def start(self, slot: int, prefix: _Buffer, text_length: int) -> int:
        if not 0 <= slot < self._slots or prefix.slots != 1:
            raise ValueError("Invalid voice prefix or slot")
        work = self._ensure(prefix.capacity + text_length + 1)
        self._copy(prefix, work, slot)
        return prefix.capacity

    def run(
        self, session: ort.InferenceSession, sequence: ort.OrtValue, text: ort.OrtValue, state: None
    ) -> tuple[ort.OrtValue, float, _Buffer]:
        """PocketONNX.voice_state calls this once for each immutable voice prefix."""
        if state is not None:
            raise ValueError("Expected an empty voice state")
        prefix = self._allocate(text.shape()[1], 1)
        cond, eos = self._run(session, sequence, text, prefix, [0], [0])
        return cond, eos.item(), prefix

    def step(
        self,
        session: ort.InferenceSession,
        sequence: ort.OrtValue,
        text: ort.OrtValue,
        slots: list[int],
        offsets: list[int],
    ) -> tuple[ort.OrtValue, np.ndarray]:
        if (
            not slots
            or len(slots) != len(offsets)
            or len(set(slots)) != len(slots)
            or min(slots) < 0
            or max(slots) >= self._slots
            or min(offsets) < 0
            or sequence.shape()[0] != len(slots)
            or text.shape()[0] != len(slots)
        ):
            raise ValueError("Invalid batch slots or positions")
        work = self._ensure(max(offsets) + sequence.shape()[1] + text.shape()[1])
        return self._run(session, sequence, text, work, slots, offsets)

    def _run(
        self,
        session: ort.InferenceSession,
        sequence: ort.OrtValue,
        text: ort.OrtValue,
        buf: _Buffer,
        slots: list[int],
        offsets: list[int],
    ) -> tuple[ort.OrtValue, np.ndarray]:
        count = sequence.shape()[1] + text.shape()[1]
        inputs = _attention_inputs(slots, offsets, count, buf.capacity)
        io = session.io_binding()
        io.bind_ortvalue_input("sequence", sequence)
        io.bind_ortvalue_input("text_embeddings", text)
        tensors = {name: ort.OrtValue.ortvalue_from_numpy(x, "cuda") for name, x in inputs.items()}
        for name, tensor in tensors.items():
            io.bind_ortvalue_input(name, tensor)
        io.bind_output("conditioning", "cuda")
        io.bind_output("eos_logit", "cpu")
        ptr = buf.storage.data_ptr()
        rows = buf.slots * buf.capacity
        shape = [rows, self._layout.heads, self._layout.width]
        for input_name, output_name in self._layout.names:
            # CUDA ScatterElements skips the full cache copy for aliased buffers.
            io.bind_input(input_name, "cuda", 0, np.float32, shape, ptr)
            io.bind_output(output_name, "cuda", 0, np.float32, shape, ptr)
            ptr += rows * self._layout.row_bytes
        session.run_with_iobinding(io)
        outputs = io.get_outputs_as_ortvaluevector()
        return ort.OrtValue(outputs[0]), ort.OrtValue(outputs[1]).numpy().reshape(-1)

    def pack_frames(self, frames: list[ort.OrtValue]) -> ort.OrtValue:
        """Assemble one latent per ready slot on CUDA, in scheduling order."""
        if len(frames) == 1:
            return frames[0]
        width = frames[0].shape()[2]
        size = width * np.dtype(np.float32).itemsize
        packed = ort.OrtValue.ortvalue_from_shape_and_type(
            [len(frames), 1, width], np.float32, "cuda"
        )
        for i, frame in enumerate(frames):
            status = self._cuda.cudaMemcpyAsync(
                ctypes.c_void_p(packed.data_ptr() + i * size),
                ctypes.c_void_p(frame.data_ptr()),
                ctypes.c_size_t(size),
                _CUDA_DEVICE_TO_DEVICE,
                None,
            )
            if status:
                raise RuntimeError(f"CUDA frame copy failed with error {status}")
        if status := self._cuda.cudaStreamSynchronize(None):
            raise RuntimeError(f"CUDA frame synchronization failed with error {status}")
        return packed
