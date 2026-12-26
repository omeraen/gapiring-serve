"""Exercise the graph rewrite on a one-layer FP32 backbone without CUDA."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper
from pydantic import ValidationError

from app.config import Settings
from app.core.kv_cache import _rewrite_backbone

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
            helper.make_node("Identity", ["out_pos"], ["offset"]),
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
            helper.make_tensor_value_info("offset", TensorProto.INT64, [1]),
            tensor("out_k", "end"),
            tensor("out_v", "end"),
            helper.make_tensor_value_info("out_pos", TensorProto.INT64, [1]),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_kv_updates_only_new_rows_and_preserves_attention_layout() -> None:
    model = _backbone()
    layout = _rewrite_backbone(model, MANIFEST)
    assert layout.names == (("k", "out_k"), ("v", "out_v"))
    assert layout.row_shape == (1, 3, 8)
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(23)
    expected = np.full((2, 7, *layout.row_shape), np.nan, dtype=np.float32)
    assert layout.row_bytes == expected[0, 0].nbytes
    storage = np.full_like(expected, np.nan)
    # Prefix, prompt, single frames and a shorter new piece reusing the same memory.
    for start, end in [(0, 2), (2, 5), (5, 6), (6, 7), (2, 3)]:
        update = expected[:, start:end]
        update[:] = rng.standard_normal(update.shape, dtype=np.float32)
        io = session.io_binding()
        rows = np.arange(start, end, dtype=np.int64)
        io.bind_cpu_input("kv_rows", rows[:, None, None, None])
        io.bind_cpu_input("kv_position", rows[:1])
        io.bind_output("sum")
        io.bind_output("offset")
        for i, name in enumerate(("k", "v")):
            buf = ort.OrtValue.ortvalue_from_numpy(storage[i, :end])
            io.bind_ortvalue_input(name, buf)
            io.bind_ortvalue_output("out_" + name, buf)
            values = expected[i, start:end].transpose(1, 2, 0, 3).copy()
            io.bind_cpu_input(name + "_new", values)
        session.run_with_iobinding(io)
        total, position, k, v = io.get_outputs()
        assert k.data_ptr() == storage[0].ctypes.data and v.data_ptr() == storage[1].ctypes.data
        np.testing.assert_array_equal(storage, expected)
        np.testing.assert_array_equal(
            total.numpy(), expected[:, :end].sum(axis=0).transpose(1, 2, 0, 3)
        )
        assert position.numpy().item() == start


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
    model.graph.node.append(helper.make_node("Identity", ["v"], ["extra_reader"]))
    with pytest.raises(ValueError, match="one append"):
        _rewrite_backbone(model, MANIFEST)


@pytest.mark.usefixtures("settings_env")
def test_kv_cache_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GAPIRING_KV_CACHE_SIZE", raising=False)
    with pytest.raises(ValidationError, match="kv_cache_size"):
        Settings(_env_file=None)
    for size in (0, 512, 2048):
        monkeypatch.setenv("GAPIRING_KV_CACHE_SIZE", str(size))
        assert Settings(_env_file=None).kv_cache_size == size
    monkeypatch.setenv("GAPIRING_KV_CACHE_SIZE", "-1")
    with pytest.raises(ValidationError, match="kv_cache_size"):
        Settings(_env_file=None)
