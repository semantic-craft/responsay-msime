#!/usr/bin/env python3
"""将项目已用的 6×256 自归一化模型转置为只读的离线端侧布局。只处理固定导出。
在构建机使用 Python 3.12、onnxruntime==1.24.4 及其 numpy、flatbuffers 依赖。
保留原模型的许可证、来源和 model.json 中的训练数据归属。产物不进源码库。
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import onnxruntime

MODEL = {
    "lm_step.ort": "e036febfb8f7bdf941f1637be127ff539ea95b937a4c2a27f4c6ab897138fc6c",
    "model.json": "33e2b903a0d576730488864a007e67d518d8c7123572e6f4f77a80487fb5eda5",
    "vocab.json": "d7fb2e70de9f0c2c65b822a8fbf604655bfef6d0dcd8f1975d73f1cd5ea7f038",
}


def pack(directory: Path) -> bytes:
    sources = {name: (directory / name).read_bytes() for name in MODEL}
    for name, value in sources.items():
        if hashlib.sha256(value).hexdigest() != MODEL[name]:
            raise ValueError(f"{name} 并非钉住的项目模型")
    sys.path.insert(0, str(Path(onnxruntime.__file__).parent / "tools/ort_format_model"))
    from ort_flatbuffers_py.fbs.InferenceSession import InferenceSession

    graph = InferenceSession.GetRootAs(sources["lm_step.ort"], 0).Model().Graph()
    weights = {}
    for i in range(graph.InitializersLength()):
        tensor = graph.Initializers(i)
        if not tensor.RawDataLength() or tensor.DataType() not in (1, 2):
            continue
        shape = tuple(tensor.Dims(k) for k in range(tensor.DimsLength()))
        dtype = {1: "<f4", 2: "u1"}[tensor.DataType()]
        weights[tensor.Name().decode()] = np.frombuffer(tensor.RawDataAsNumpy(), dtype).reshape(shape)
    matrices = {}
    for i in range(graph.NodesLength()):
        op = graph.Nodes(i)
        if op.OpType() == b"DynamicQuantizeMatMul":
            w, scale, zero, bias = [op.Inputs(k).decode() for k in range(1, 5)]
            matrices[bias] = weights[w], weights[scale], int(weights[zero])

    out = bytearray(b"MSQ8LM01")
    tokens = json.loads(sources["vocab.json"])["tokens"]
    ids = {ord(char): i for i, char in enumerate(tokens) if len(char) == 1}
    out.extend(struct.pack("<I", len(ids)))
    for code, index in sorted(ids.items()):
        out.extend(struct.pack("<II", code, index))
    for name in ("model.chars.weight", "model.positions.weight"):
        out.extend(struct.pack("<fI", weights[name + "_scale"], weights[name + "_zero_point"]))
        out.extend(weights[name + "_quantized"].tobytes())
    out.extend(weights["onnx::Add_846"].tobytes())

    def norm(name):
        for parameter in (".weight", ".bias"):
            out.extend(weights[name + parameter].tobytes())

    def matrix(name):
        w, scale, zero = matrices[name + ".bias"]
        k, n = w.shape
        out.extend(struct.pack("<fI", scale, zero))
        # W 的零点修正项与输入无关。按每块 16 个输出、一次 4 个输入连续储存。
        out.extend((k * zero - w.sum(axis=0, dtype=np.int32)).astype("<i4").tobytes())
        out.extend(weights[name + ".bias"].tobytes())
        out.extend(w.reshape(k // 4, 4, n // 16, 16).transpose(2, 0, 3, 1).tobytes())

    for layer in range(6):
        name = f"model.blocks.{layer}."
        norm(name + "ln1")
        matrix(name + "qkv")
        matrix(name + "proj")
        norm(name + "ln2")
        matrix(name + "mlp.0")
        matrix(name + "mlp.2")
    norm("model.ln_f")
    return bytes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pack(args.directory)
    with args.output.open("xb") as f:
        f.write(data)
    print(len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
