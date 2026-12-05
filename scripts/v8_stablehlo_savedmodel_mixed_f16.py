#!/usr/bin/env python3
"""Experimental f16 ABI / f32 layout core StableHLO -> SavedModel -> TFLite.

Conservatively workaround f16 tfl.transpose legalization by doing layout
operations in f32. Still manually authored; DOES NOT lower V6 IR automatically.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


CONFIG = {
    "01": {
        "input_size": 114688,
        "body": """    %a = stablehlo.reshape %arg0 : (tensor<114688xf32>) -> tensor<14x128x64xf32>
    %b = stablehlo.transpose %a, dims = [1, 0, 2] : (tensor<14x128x64xf32>) -> tensor<128x14x64xf32>
    %c = stablehlo.reshape %b : (tensor<128x14x64xf32>) -> tensor<114688xf32>
""",
    },
    "04": {
        "input_size": 16384,
        "body": """    %a = stablehlo.reshape %arg0 : (tensor<16384xf32>) -> tensor<128x2x64xf32>
    %b = stablehlo.transpose %a, dims = [1, 0, 2] : (tensor<128x2x64xf32>) -> tensor<2x128x64xf32>
    %c = stablehlo.broadcast_in_dim %b, dims = [0, 2, 3] : (tensor<2x128x64xf32>) -> tensor<2x7x128x64xf32>
    %d = stablehlo.reshape %c : (tensor<2x7x128x64xf32>) -> tensor<114688xf32>
""",
    },
}


def stablehlo_text(case: str) -> str:
    """F16 public ABI with F32-only layout operations in StableHLO."""
    entry = CONFIG[case]
    final = "%c" if case == "01" else "%d"
    n = entry["input_size"]
    # Keep all reshape/transpose/broadcast ops in f32, where TF 2.20's
    # TFLite legalization has already been verified in the user's environment.
    core = entry["body"].replace("%arg0", "%f32_input")
    return (
        "module {\n"
        f"  func.func @main(%arg0: tensor<{n}xf16>) -> tensor<114688xf16> {{\n"
        f"    %f32_input = stablehlo.convert %arg0 : (tensor<{n}xf16>) -> tensor<{n}xf32>\n"
        + core
        + f"    %f16_result = stablehlo.convert {final} : (tensor<114688xf32>) -> tensor<114688xf16>\n"
        + "    return %f16_result : tensor<114688xf16>\n"
        + "  }\n}\n"
    )


def reference(case: str, x: np.ndarray) -> np.ndarray:
    if case == "01":
        return x.reshape(14, 128, 64).transpose(1, 0, 2).reshape(-1)
    if case == "04":
        transposed = x.reshape(128, 2, 64).transpose(1, 0, 2)
        return np.broadcast_to(transposed[:, None, :, :], (2, 7, 128, 64)).reshape(-1)
    raise AssertionError(case)


def convert_one(case: str, root: Path, rounds: int):
    # Load MLIR native bindings before TensorFlow to avoid library symbol conflicts.
    from mlir import ir
    from mlir.dialects import stablehlo, func  # noqa: F401
    import tensorflow as tf
    from mlir.stablehlo.savedmodel.stablehlo_to_tf_saved_model import (
        InputLocation,
        stablehlo_to_tf_saved_model,
    )

    root.mkdir(parents=True, exist_ok=True)
    mlir_path = root / f"case_{case}.stablehlo.mlir"
    saved_model_dir = root / f"case_{case}_saved_model"
    tflite_path = root / f"case_{case}.tflite"
    mlir_path.write_text(stablehlo_text(case))
    print(f"[{case}] StableHLO source: {mlir_path}", flush=True)

    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        module = ir.Module.parse(mlir_path.read_text())
        assert module.operation.verify(), "StableHLO verifier failed"
        print(f"[{case}] PASS StableHLO MLIR verification", flush=True)

        # Use the serializer version documented by the OpenXLA tutorial.
        stablehlo_to_tf_saved_model(
            module,
            saved_model_dir=str(saved_model_dir),
            input_locations=[InputLocation.input_arg(position=0)],
            state_dict={},
            target_version="1.8.5",
        )

    print(f"[{case}] PASS SavedModel export: {saved_model_dir}", flush=True)
    # The SavedModel contains XlaCallModule, not converted TF primitives.
    restored = tf.saved_model.load(str(saved_model_dir))
    rng = np.random.default_rng(2026 + int(case))
    n = CONFIG[case]["input_size"]
    x = rng.normal(size=n).astype(np.float16)
    expected = reference(case, x)
    restored_out = restored.f(tf.constant(x, dtype=tf.float16))
    if isinstance(restored_out, (list, tuple)):
        assert len(restored_out) == 1
        restored_out = restored_out[0]
    np.testing.assert_array_equal(restored_out.numpy().reshape(-1), expected)
    print(f"[{case}] PASS SavedModel runtime vs NumPy", flush=True)

    # Require genuine TFLite builtins, not Flex or custom fallbacks.
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.allow_custom_ops = False
    model_bytes = converter.convert()
    tflite_path.write_bytes(model_bytes)
    print(f"[{case}] PASS TFLite export: {tflite_path} ({len(model_bytes)} B)", flush=True)

    interpreter = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError(f"Expected one input/output, got {len(inputs)}/{len(outputs)}")
    assert inputs[0]["dtype"] == np.float16
    assert outputs[0]["dtype"] == np.float16
    assert tuple(inputs[0]["shape"]) == (n,)
    assert tuple(outputs[0]["shape"]) == (114688,)
    for trial in range(rounds):
        inp = rng.normal(size=n).astype(np.float16)
        interpreter.set_tensor(inputs[0]["index"], inp)
        interpreter.invoke()
        got = interpreter.get_tensor(outputs[0]["index"])
        np.testing.assert_array_equal(got.reshape(-1), reference(case, inp))
    ops = [o["op_name"] for o in interpreter._get_ops_details()]
    print(f"[{case}] PASS TFLite numerical validation: {rounds}/{rounds}", flush=True)
    print(f"[{case}] TFLite ops: {ops}", flush=True)
    report = {"case": case, "tensorflow": tf.__version__, "rounds": rounds,
              "model_bytes": len(model_bytes), "ops": ops, "result": "PASS"}
    (root / f"case_{case}.report.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["01", "04", "both"], default="01")
    parser.add_argument("--out", type=Path,
                        default=Path("results/qwen_metadata/stablehlo_v8_poc"))
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    for case in (["01", "04"] if args.case == "both" else [args.case]):
        convert_one(case, args.out, args.rounds)


if __name__ == "__main__":
    main()
