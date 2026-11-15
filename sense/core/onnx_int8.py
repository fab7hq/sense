"""ONNX export with int8 weights and float activations, and the session that reads it, shared by sense-d and sense-xs.

Every scale is fixed at export and the session keeps each weight's dequantization apart from its product, so no
row's answer depends on another row in its batch.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime as ort
import torch


def export_fp32(model: torch.nn.Module, outputs: list[str], fp32_onnx: Path) -> None:
    dummy_ids = torch.ones((1, 24), dtype=torch.long)
    dummy_mask = torch.ones((1, 24), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(fp32_onnx),
        input_names=["input_ids", "attention_mask"],
        output_names=outputs,
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            **{name: {0: "batch"} for name in outputs},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def int8_weights(weights: np.ndarray, axis: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8: one fixed scale per slice along `axis`, or one for the whole tensor."""
    other = tuple(i for i in range(weights.ndim) if i != axis) if axis is not None else None
    scale = np.abs(weights).max(axis=other) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    shaped = np.expand_dims(scale, other) if axis is not None else scale
    return np.clip(np.round(weights / shaped), -127, 127).astype(np.int8), scale


def dequantize_node(quantized: str, scale: str, output: str, axis: int | None) -> onnx.NodeProto:
    zero_point = f"{scale}_zero"
    attrs = {"axis": axis} if axis is not None else {}
    return onnx.helper.make_node("DequantizeLinear", [quantized, scale, zero_point], [output], **attrs)


def weight_axis(node: onnx.NodeProto) -> int:
    """The output-channel axis of a MatMul's [K, N] weight, or of a Gemm's (transposed when transB is set)."""
    trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
    return 0 if node.op_type == "Gemm" and trans_b else 1


def export_weight_int8(model: torch.nn.Module, outputs: list[str], out_path: Path, float_inputs: frozenset[str] = frozenset(),
                       defaults: dict[str, np.ndarray] | None = None) -> None:
    """int8 weights with float activations: every scale is fixed at export, so no row's answer depends on another's.

    MatMul and Gemm weights are dequantized per output channel before the product; the embedding table is
    gathered as int8 and its rows dequantized with one scale. The parameters named in `float_inputs` (an adapter's)
    stay float and become graph inputs a run can replace, their initializers the defaults, set from `defaults` when given.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_onnx = Path(tmpdir) / "model.fp32.onnx"
        export_fp32(model, outputs, fp32_onnx)
        graph_model = onnx.load(str(fp32_onnx))
    graph = graph_model.graph
    inits = {i.name: i for i in graph.initializer}
    missing = sorted(float_inputs - set(inits))
    if missing:
        raise ValueError(f"the export folded away {len(missing)} adapter tensors, such as {missing[0]}")
    matmul_axes = {n.input[1]: weight_axis(n) for n in graph.node
                   if n.op_type in ("MatMul", "Gemm") and n.input[1] in inits and n.input[1] not in float_inputs}
    tables = {n.input[0] for n in graph.node if n.op_type == "Gather" and n.input[0] in inits}

    added: list[onnx.TensorProto] = []

    def quantize(name: str, axis: int | None) -> tuple[str, str]:
        q, scale = int8_weights(onnx.numpy_helper.to_array(inits[name]), axis)
        added.extend([
            onnx.numpy_helper.from_array(q, f"{name}_int8"),
            onnx.numpy_helper.from_array(scale, f"{name}_scale"),
            onnx.numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), f"{name}_scale_zero"),
        ])
        graph.initializer.remove(inits[name])
        return f"{name}_int8", f"{name}_scale"

    nodes: list[onnx.NodeProto] = []
    for name, axis in matmul_axes.items():
        nodes.append(dequantize_node(*quantize(name, axis), name, axis))
    for node in graph.node:
        nodes.append(node)
        if node.op_type == "Gather" and node.input[0] in tables:
            quantized, scale = quantize(node.input[0], None)
            gathered = f"{node.output[0]}_int8"
            node.input[0], output = quantized, node.output[0]
            node.output[0] = gathered
            nodes.append(dequantize_node(gathered, scale, output, None))
    graph.initializer.extend(added)
    del graph.node[:]
    graph.node.extend(nodes)
    for name in sorted(float_inputs):
        init = inits[name]
        if defaults and name in defaults:
            value = np.ascontiguousarray(defaults[name], dtype=np.float32).reshape(tuple(init.dims))
            init.CopyFrom(onnx.numpy_helper.from_array(value, name))
        graph.input.append(onnx.helper.make_tensor_value_info(name, init.data_type, list(init.dims)))
    onnx.checker.check_model(graph_model)
    onnx.save(graph_model, str(out_path))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Otherwise ONNX Runtime fuses each weight's DequantizeLinear into a matmul that quantizes the
    # activations by batch, and a row's answer would move with its batch mates again.
    opts.add_session_config_entry("session.disable_quant_qdq", "1")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
