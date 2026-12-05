#!/usr/bin/env python3
"""Export actual SiLU StableHLO IR to TFLite and compare against GPU and NumPy."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
N = 622592
CASES = ("01", "17")
KERNEL = "triton_poi_fused__unsafe_view_mul_silu_6"


def adapt_ir(text):
    # The observed outputs have a one-line function signature and a pure body.
    # Remove compiler metadata and the unused xnumel argument at the export ABI.
    lines = text.strip().splitlines()
    if len(lines) < 5 or lines[0].strip() != "module {":
        raise ValueError("Unexpected module format")
    header = lines[1].strip()
    if not re.fullmatch(
        rf"func\.func public @{KERNEL}\(%arg0: tensor<{N}xf16> "
        rf"\{{[^{{}}]*\}}, %arg1: tensor<{N}xf16> "
        rf"\{{[^{{}}]*\}}, %arg2: i32 \{{[^{{}}]*\}}\) "
        rf"-> tensor<{N}xf16> attributes \{{[^{{}}]*\}} \{{",
        header,
    ):
        raise ValueError("Unexpected SiLU function ABI: " + header)
    if any(re.search(r"%arg2\b", line) for line in lines[2:]):
        raise ValueError("xnumel is not unused; refusing ABI adaptation")
    if [line.strip() for line in lines[-2:]] != ["}", "}"]:
        raise ValueError("Unexpected module ending")
    lines[1] = (
        f"  func.func public @main(%arg0: tensor<{N}xf16>, "
        f"%arg1: tensor<{N}xf16>) -> tensor<{N}xf16> {{"
    )
    return "\n".join(lines) + "\n"


def as_array(value):
    import numpy as np
    if isinstance(value, (tuple, list)):
        if len(value) != 1:
            raise ValueError("Expected one output")
        value = value[0]
    if isinstance(value, dict):
        if len(value) != 1:
            raise ValueError("Expected one output")
        value = next(iter(value.values()))
    return np.asarray(value)


def measure(got, expected):
    import numpy as np
    if got.shape != (N,) or got.dtype != np.float16:
        raise AssertionError(f"Unexpected output ABI: {got.shape}, {got.dtype}")
    if expected.shape != got.shape or expected.dtype != got.dtype:
        raise AssertionError("Reference ABI differs")
    if not (np.isfinite(got).all() and np.isfinite(expected).all()):
        raise AssertionError("Nonfinite output")
    a, b = got.astype(np.float32), expected.astype(np.float32)
    diff = np.abs(a - b)
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "bit_mismatches": int(np.count_nonzero(
            got.view(np.uint16) != expected.view(np.uint16))),
        "outside_tolerance": int(np.count_nonzero(
            diff > (2e-4 + 2e-3 * np.abs(b)))),
    }


def compare(label, got, expected):
    stats = measure(got, expected)
    print(label, json.dumps(stats), flush=True)
    if stats["outside_tolerance"]:
        raise AssertionError(label + " failed numerical tolerance")
    return stats


def numpy_reference(x, z):
    import numpy as np
    a, b = x.astype(np.float32), z.astype(np.float32)
    return ((a / (np.float32(1) + np.exp(-a))) * b).astype(np.float16)


def export(out, ir_dir):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    from mlir import ir
    from mlir.dialects import stablehlo, func  # noqa: F401
    import tensorflow as tf
    from mlir.stablehlo.savedmodel.stablehlo_to_tf_saved_model import (
        InputLocation, stablehlo_to_tf_saved_model,
    )
    print("TensorFlow:", tf.__version__, flush=True)
    for case in CASES:
        src = ir_dir / f"case_{case}_stablehlo.mlir"
        adapted = adapt_ir(src.read_text())
        dst = out / f"case_{case}"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "export.mlir").write_text(adapted)
        saved = dst / "saved_model"
        with ir.Context() as ctx:
            stablehlo.register_dialect(ctx)
            module = ir.Module.parse(adapted)
            if not module.operation.verify():
                raise RuntimeError("StableHLO verifier failed")
            stablehlo_to_tf_saved_model(
                module,
                saved_model_dir=str(saved),
                input_locations=[
                    InputLocation.input_arg(position=0),
                    InputLocation.input_arg(position=1),
                ],
                state_dict={},
                target_version="1.8.5",
            )
        print(f"case_{case}: SavedModel PASS", flush=True)

        # Name the two inputs explicitly to avoid relying on interpreter order.
        restored = tf.saved_model.load(str(saved))
        class NamedABI(tf.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            @tf.function(input_signature=[
                tf.TensorSpec([N], tf.float16, name="x"),
                tf.TensorSpec([N], tf.float16, name="z"),
            ])
            def run(self, x, z):
                result = self.model.f(x, z)
                if isinstance(result, (list, tuple)):
                    if len(result) != 1:
                        raise ValueError("Expected one output")
                    result = result[0]
                return {"y": result}

        named = NamedABI(restored)
        concrete = named.run.get_concrete_function()
        named_saved = dst / "named_saved_model"
        tf.saved_model.save(
            named, str(named_saved), signatures={"serving_default": concrete}
        )
        converter = tf.lite.TFLiteConverter.from_saved_model(str(named_saved))
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        converter.allow_custom_ops = False
        data = converter.convert()
        (dst / "model.tflite").write_bytes(data)
        # Record the exported names, without relying on input index order.
        interpreter = tf.lite.Interpreter(model_content=data, num_threads=1)
        print(f"case_{case}: signatures:", interpreter.get_signature_list(),
              flush=True)
        print(f"case_{case}: TFLite export PASS ({len(data)} bytes)", flush=True)


def reference(out, wrapper, rounds):
    import numpy as np
    import torch
    if not wrapper.is_file():
        raise FileNotFoundError(f"Missing original Inductor wrapper: {wrapper}")
    spec = importlib.util.spec_from_file_location("silu_original_wrapper", wrapper)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    kernel = getattr(mod, KERNEL)
    rng = np.random.default_rng(2026)
    refdir = out / "reference"
    refdir.mkdir(parents=True, exist_ok=True)
    for i in range(rounds):
        scale = (0.1, 1.0, 3.0)[i % 3]
        x = (rng.normal(size=N) * scale).astype(np.float16)
        z = (rng.normal(size=N) * scale).astype(np.float16)
        gx = torch.from_numpy(x.copy()).cuda()
        gz = torch.from_numpy(z.copy()).cuda()
        kernel.run(gx, gz, N, stream=torch.cuda.current_stream(gx.device).cuda_stream)
        torch.cuda.synchronize()
        y = gx.cpu().numpy()
        expected = numpy_reference(x, z)
        compare(f"trial {i}: original GPU vs NumPy", y, expected)
        np.savez(refdir / f"trial_{i:02d}.npz", x=x, z=z, gpu=y, numpy=expected)
    print("Original GPU reference PASS:", rounds, "trials", flush=True)


def verify(out, rounds):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    report = {}
    for case in CASES:
        interpreter = Interpreter(
            model_path=str(out / f"case_{case}" / "model.tflite"),
            num_threads=1,
        )
        interpreter.allocate_tensors()
        signatures = interpreter.get_signature_list()
        print(f"case_{case}: signatures:", signatures, flush=True)
        matches = [
            key for key, sig in signatures.items()
            if set(sig["inputs"]) == {"x", "z"} and sig["outputs"] == ["y"]
        ]
        if len(matches) != 1:
            raise RuntimeError("Cannot identify unambiguous x/z/y signature")
        run = interpreter.get_signature_runner(matches[0])
        details = run.get_input_details()
        for name in ("x", "z"):
            if tuple(details[name]["shape"]) != (N,) or details[name]["dtype"] != np.float16:
                raise AssertionError(f"Wrong input ABI: {name}: {details[name]}")
        report[case] = []
        for i in range(rounds):
            with np.load(out / "reference" / f"trial_{i:02d}.npz") as data:
                y = as_array(run(x=data["x"], z=data["z"])["y"])
                stats_gpu = compare(f"case_{case} trial {i}: LiteRT vs GPU",
                                    y, data["gpu"])
                stats_np = compare(f"case_{case} trial {i}: LiteRT vs NumPy",
                                   y, data["numpy"])
            report[case].append({"trial": i, "gpu": stats_gpu, "numpy": stats_np})
        print(f"case_{case}: LiteRT numerical PASS ({rounds}/{rounds})", flush=True)
    (out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["export", "reference", "verify"])
    p.add_argument("--out", type=Path, default=ROOT / "results/silu_litert")
    p.add_argument("--ir-dir", type=Path, default=ROOT / "results/silu_elementwise_test")
    p.add_argument("--wrapper", type=Path, default=ROOT / ".cache" /
                   "inductor_qwen_metadata_20261109_120729" / "sb" /
                   "csbo3bu3mnlmp23tymcufey5jvnwmz4e6eovtq6nomrnah2o4zw4.py")
    p.add_argument("--rounds", type=int, default=6)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("--rounds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "export":
        export(args.out, args.ir_dir)
    elif args.stage == "reference":
        reference(args.out, args.wrapper, args.rounds)
    else:
        verify(args.out, args.rounds)


if __name__ == "__main__":
    main()
