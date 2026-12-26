"""Exercise the graph rewrite on a one-layer FP32 backbone without CUDA."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper
from pydantic import ValidationError

from app.config import Settings
from app.core.kv_cache import _attention_inputs, _rewrite_backbone

# Deliberately use different head dimensions from Gapiring Large v2.
KV_SPEC = {"shape": [1, 3, 0, 8], "dtype": "float32"}
MANIFEST = [
    {"key": "k", "input_name": "k", "output_name": "out_k", **KV_SPEC},
    {"key": "v", "input_name": "v", "output_name": "out_v", **KV_SPEC},
    {"key": "pos", "input_name": "pos", "output_name": "out_pos", "shape": [1], "dtype": "int64"},
]


def _backbone() -> onnx.ModelProto:
    def tensor(name, length):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, length, 8])

    # Also read the updated keys and values in the original attention layout.
    graph = helper.make_graph(
        [
            helper.make_node("Concat", ["k", "k_new"], ["out_k"], axis=2),
            helper.make_node("Concat", ["v", "v_new"], ["out_v"], axis=2),
            helper.make_node("Add", ["out_k", "out_v"], ["sum"]),
            helper.make_node("Identity", ["pos"], ["out_pos"]),
            helper.make_node("Cast", ["pos"], ["old_mask"], to=TensorProto.BOOL),
            helper.make_node("Cast", ["pos"], ["old_pos"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["old_pos", "negative"], ["/self_attn/Reshape_1_output_0"]),
            helper.make_node("Identity", ["/self_attn/Reshape_1_output_0"], ["q_pos"]),
            helper.make_node("Identity", ["/self_attn/Reshape_1_output_0"], ["k_pos"]),
            helper.make_node(
                "Where", ["old_mask", "positive", "negative"], ["mask"], name="/self_attn/Where"
            ),
            helper.make_node("Add", ["q_pos", "k_pos"], ["offset"]),
        ],
        "backbone",
        [
            tensor("k", "past"),
            tensor("v", "past"),
            tensor("k_new", "new"),
            tensor("v_new", "new"),
            helper.make_tensor_value_info("pos", TensorProto.INT64, [1]),
        ],
        [
            tensor("sum", "end"),
            helper.make_tensor_value_info("offset", TensorProto.FLOAT, [1, "new", 1, 1]),
            helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, "new", "context"]),
            tensor("out_k", "end"),
            tensor("out_v", "end"),
            helper.make_tensor_value_info("out_pos", TensorProto.INT64, [1]),
        ],
        initializer=[
            helper.make_tensor("positive", TensorProto.FLOAT, [1, 1, 1, 1], [1.0]),
            helper.make_tensor("negative", TensorProto.FLOAT, [1, 1, 1, 1], [0.0]),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_kv_updates_only_new_rows_and_preserves_attention_layout() -> None:
    model = _backbone()
    onnx.checker.check_model(model)
    layout = _rewrite_backbone(model, MANIFEST)
    assert layout.names == (("k", "out_k"), ("v", "out_v"))
    assert (layout.heads, layout.width) == (3, 8)
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(23)
    capacity = 7
    expected = np.full((2, 3, capacity, 3, 8), np.nan, dtype=np.float32)
    assert layout.row_bytes == expected[0, 0, 0].nbytes
    storage = np.full_like(expected, np.nan)
    # Slot 2 joins slot 0. Slot 0 restarts with a shorter prompt.
    # Slot 1 is never scheduled and must remain untouched.
    for slots, offsets, count in [
        ([0], [0], 3),
        ([2], [0], 1),
        ([2, 0], [1, 3], 2),
        ([0], [5], 1),
        ([0, 2], [6, 3], 1),
        ([2, 0], [4, 0], 1),
    ]:
        update = rng.standard_normal((2, len(slots), count, 3, 8), dtype=np.float32)
        for row, (slot, start) in enumerate(zip(slots, offsets, strict=True)):
            expected[:, slot, start : start + count] = update[:, row]
        io = session.io_binding()
        for name, value in _attention_inputs(slots, offsets, count, capacity).items():
            io.bind_cpu_input(name, value)
        for name in ("sum", "offset", "mask"):
            io.bind_output(name)
        for i, name in enumerate(("k", "v")):
            buf = ort.OrtValue.ortvalue_from_numpy(storage[i].reshape(-1, 3, 8))
            io.bind_ortvalue_input(name, buf)
            io.bind_ortvalue_output("out_" + name, buf)
            io.bind_cpu_input(name + "_new", update[i].transpose(0, 2, 1, 3).copy())
        session.run_with_iobinding(io)
        total, position, mask, k, v = io.get_outputs()
        assert k.data_ptr() == storage[0].ctypes.data and v.data_ptr() == storage[1].ctypes.data
        np.testing.assert_array_equal(storage, expected)
        assert np.isfinite(total.numpy()).all()
        for row, (slot, start) in enumerate(zip(slots, offsets, strict=True)):
            end = start + count
            np.testing.assert_array_equal(
                total.numpy()[row, :, :end], expected[:, slot, :end].sum(axis=0).transpose(1, 0, 2)
            )
            np.testing.assert_array_equal(position.numpy()[row, :, 0, 0], 2 * np.arange(start, end))
            for q in range(count):
                np.testing.assert_array_equal(
                    mask.numpy()[row, 0, q], np.arange(max(offsets) + count) <= start + q
                )


def test_incompatible_backbone_fails_before_binding() -> None:
    k, v, pos = MANIFEST
    for shape in (None, [1, 3, 8], [1, 0, 0, 8], [1, 3, 0, -1]):
        with pytest.raises(ValueError, match="KV shape"):
            _rewrite_backbone(_backbone(), [k | {"shape": shape}, v, pos])
    for invalid in ({"shape": [1, 4, 0, 8]}, {"dtype": "float16"}):
        with pytest.raises(ValueError, match="KV tensor v"):
            _rewrite_backbone(_backbone(), [k, v | invalid, pos])
    model = _backbone()
    model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = 4
    with pytest.raises(ValueError, match="KV tensor k does not match"):
        _rewrite_backbone(model, MANIFEST)
    model = _backbone()
    model.graph.node[1].attribute[0].i = 1
    with pytest.raises(ValueError, match="Unsupported KV update"):
        _rewrite_backbone(model, MANIFEST)
    model = _backbone()
    model.graph.node[-2].name = "unrecognized_mask"
    with pytest.raises(ValueError, match="mask"):
        _rewrite_backbone(model, MANIFEST)
    model = _backbone()
    model.graph.node.append(helper.make_node("Identity", ["v"], ["extra_reader"]))
    with pytest.raises(ValueError, match="one append"):
        _rewrite_backbone(model, MANIFEST)


@pytest.mark.usefixtures("settings_env")
def test_kv_cache_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KV_CACHE_SIZE", raising=False)
    with pytest.raises(ValidationError, match="kv_cache_size"):
        Settings(_env_file=None)
    for size in (0, 512, 2048):
        monkeypatch.setenv("KV_CACHE_SIZE", str(size))
        assert Settings(_env_file=None).kv_cache_size == size
    monkeypatch.setenv("KV_CACHE_SIZE", "-1")
    with pytest.raises(ValidationError, match="kv_cache_size"):
        Settings(_env_file=None)
