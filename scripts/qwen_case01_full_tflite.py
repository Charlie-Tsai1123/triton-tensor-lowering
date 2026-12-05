#!/usr/bin/env python3
"""
Case 01 Whole-Kernel TFLite Proof of Concept.

This is NOT a general MLIR-to-TFLite converter.

Qwen V5 Case 01:
    triton_poi_fused_clone_transpose_view_4

Input shape:
    [14, 128, 64]

Output shape:
    [1, 128, 14, 64]

Grid:
    224 programs * 512 elements = 114688 elements

The output index mapping was manually derived from
the Case 01 MLIR:

    output[t] = input[
        (t // 896) * 64
        + ((t // 64) % 14) * 8192
        + (t % 64)
    ]

This is equivalent to:

    x.reshape(14, 128, 64)
     .transpose(1, 0, 2)
     .reshape(-1)

Two TFLite implementations are generated:

1. GATHER:
    Full permutation indices + tf.gather

2. TRANSPOSE:
    tf.reshape + tf.transpose + tf.reshape

The original Qwen dtype is float16.
The TFLite model uses float32 input/output.
Float16 conversion happens at the host boundary.
"""

from __future__ import annotations

import argparse
import json
import re

from pathlib import Path

import numpy as np


# ============================================================
# Case 01 configuration
# ============================================================

ROWS_IN = 14
COLS_IN = 128
WIDTH = 64

BLOCK = 512
GRID = 224

N = ROWS_IN * COLS_IN * WIDTH


# ============================================================
# 1. Validate the input MLIR
# ============================================================

def check_ir(path: Path) -> None:

    text = path.read_text()

    requirements = {
        "exact Qwen kernel":
            r"@triton_poi_fused_clone_transpose_view_4",

        "tensor.gather":
            r"tensor\.gather[^\n]*"
            r"gather_dims\(\[0\]\)[^\n]*"
            r"\(tensor<114688xf16>, "
            r"tensor<512x1xi32>\)"
            r"\s*->\s*tensor<512xf16>",

        "whole grid with 224 programs":
            r"scf\.forall\s*\([^\n]*\)"
            r"\s*in\s*\(224\)",

        "512-element insertion":
            r"tensor\.parallel_insert_slice"
            r"[^\n]*\[512\]\s*\[1\]",

        "stride 8192":
            r"arith\.constant 8192\s*:\s*i32",

        "group span 896":
            r"arith\.constant 896\s*:\s*i32",

        "transpose dimension 14":
            r"arith\.constant 14\s*:\s*i32",

        "inner width 64":
            r"arith\.constant 64\s*:\s*i32",

        "program block 512":
            r"arith\.constant 512\s*:\s*i32",
    }

    missing = []

    for name, pattern in requirements.items():
        if not re.search(pattern, text):
            missing.append(name)

    gather_count = len(
        re.findall(r"\btensor\.gather\b", text)
    )

    if gather_count != 1:
        missing.append(
            "exactly one tensor.gather"
        )

    # Reject unconverted memory operations.
    unconverted = (
        r"\btts\.(?:gather|scatter|load|store)\b"
        r"|!tt\.ptr<"
    )

    if re.search(unconverted, text):
        missing.append(
            "unconverted pointer/memory operations"
        )

    if missing:
        raise ValueError(
            "IR is not the supported V5 Case 01 pattern:\n"
            + "\n".join(f"- {x}" for x in missing)
        )


# ============================================================
# 2. Construct the full output permutation
# ============================================================

def full_indices() -> np.ndarray:

    t = np.arange(N, dtype=np.int64)

    indices = (
        (t // (ROWS_IN * WIDTH)) * WIDTH
        + ((t // WIDTH) % ROWS_IN)
        * (COLS_IN * WIDTH)
        + t % WIDTH
    )

    return indices.astype(np.int32)


# ============================================================
# 3. Validate Gather == Transpose
# ============================================================

def validate_mapping(indices: np.ndarray) -> None:

    # Unique integer values make incorrect permutations
    # easy to detect.
    source = np.arange(N, dtype=np.int64)

    via_gather = source[indices]

    via_transpose = (
        source
        .reshape(ROWS_IN, COLS_IN, WIDTH)
        .transpose(1, 0, 2)
        .reshape(-1)
    )

    np.testing.assert_array_equal(
        via_gather,
        via_transpose
    )

    assert indices.shape == (GRID * BLOCK,)

    assert indices.min() == 0
    assert indices.max() == N - 1

    # Verify the mapping is a permutation.
    assert np.unique(indices).size == N, (
        "Output indexing is not a permutation"
    )


# ============================================================
# 4. Export a TFLite model
# ============================================================

def export_model(
    mode: str,
    indices: np.ndarray,
    output: Path
) -> bytes:

    import tensorflow as tf

    if mode == "gather":

        class Model(tf.Module):

            @tf.function(
                input_signature=[
                    tf.TensorSpec(
                        [N],
                        tf.float32,
                        name="parent"
                    )
                ]
            )
            def __call__(self, parent):

                # Full output permutation.
                index_tensor = tf.constant(
                    indices,
                    dtype=tf.int32
                )

                return tf.gather(
                    parent,
                    index_tensor,
                    axis=0
                )

    elif mode == "transpose":

        class Model(tf.Module):

            @tf.function(
                input_signature=[
                    tf.TensorSpec(
                        [N],
                        tf.float32,
                        name="parent"
                    )
                ]
            )
            def __call__(self, parent):

                x = tf.reshape(
                    parent,
                    [ROWS_IN, COLS_IN, WIDTH]
                )

                x = tf.transpose(
                    x,
                    perm=[1, 0, 2]
                )

                return tf.reshape(
                    x,
                    [N]
                )

    else:
        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    model = Model()

    concrete = (
        model.__call__.get_concrete_function()
    )

    converter = (
        tf.lite.TFLiteConverter
        .from_concrete_functions(
            [concrete],
            model
        )
    )

    # Only allow standard TFLite built-in ops.
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    model_bytes = converter.convert()

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_bytes(model_bytes)

    return model_bytes


# ============================================================
# 5. Execute TFLite and verify numerical correctness
# ============================================================

def verify_model(
    model_bytes: bytes,
    rounds: int,
    seed: int
) -> list[str]:

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(
        model_content=model_bytes,
        num_threads=1
    )

    interpreter.allocate_tensors()

    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()

    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(
            "Expected exactly one input and one output"
        )

    inp = inputs[0]
    out = outputs[0]

    # Verify model interface.
    if (
        tuple(inp["shape"]) != (N,)
        or tuple(out["shape"]) != (N,)
        or inp["dtype"] != np.float32
        or out["dtype"] != np.float32
    ):
        raise ValueError(
            "Unexpected TFLite model signature"
        )

    rng = np.random.default_rng(seed)

    for trial in range(rounds):

        # Test 0: deterministic values.
        if trial == 0:

            source = (
                np.arange(N, dtype=np.int64)
                % 2048 - 1024
            ).astype(np.float16)

        # Test 1: random integers.
        elif trial == 1:

            source = rng.integers(
                -1000,
                1000,
                size=N
            ).astype(np.float16)

        # Remaining tests: random floating-point values.
        else:

            source = rng.normal(
                0,
                2,
                size=N
            ).astype(np.float16)

        # Independent NumPy reference.
        expected = (
            source
            .reshape(ROWS_IN, COLS_IN, WIDTH)
            .transpose(1, 0, 2)
            .reshape(-1)
        )

        # Qwen f16 -> TFLite f32.
        model_input = source.astype(np.float32)

        interpreter.set_tensor(
            inp["index"],
            model_input
        )

        interpreter.invoke()

        actual = interpreter.get_tensor(
            out["index"]
        )

        # TFLite f32 -> Qwen f16.
        actual = actual.astype(np.float16)

        np.testing.assert_array_equal(
            actual,
            expected,
            err_msg=(
                f"Whole-kernel test {trial} mismatch"
            )
        )

    # Inspect the generated TFLite operations.
    if hasattr(interpreter, "_get_ops_details"):

        return [
            str(op.get("op_name"))
            for op in interpreter._get_ops_details()
        ]

    return []


# ============================================================
# 6. Main
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--ir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "results/qwen_metadata/tflite_poc"
        )
    )

    parser.add_argument(
        "--mode",
        choices=(
            "gather",
            "transpose",
            "both"
        ),
        default="both"
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=10
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026
    )

    parser.add_argument(
        "--inspect-only",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.ir.is_file():
        parser.error(
            f"MLIR file not found: {args.ir}"
        )

    if args.rounds < 1:
        parser.error(
            "--rounds must be at least 1"
        )

    # Step 1: Inspect the actual V5 MLIR.
    check_ir(args.ir)

    # Step 2: Construct the full output mapping.
    indices = full_indices()

    # Step 3: Verify all output positions.
    validate_mapping(indices)

    print(
        f"Case 01 IR signatures matched: "
        f"{GRID} programs x {BLOCK} = {N} elements"
    )

    print(
        "PASS: Full output mapping matches "
        "NumPy transpose"
    )

    print(
        "Original dtype: f16; "
        "TFLite model dtype: f32"
    )

    print(
        "NOTE: Index mapping was manually derived "
        "from Case 01 IR."
    )

    print(
        "NOTE: This is not a generic "
        "MLIR-to-TFLite compiler."
    )

    if args.inspect_only:
        return

    args.out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.mode == "both":
        modes = ("gather", "transpose")
    else:
        modes = (args.mode,)

    # ========================================================
    # Report
    # ========================================================

    report = {
        "source_ir": str(args.ir),

        "status":
            "case01_whole_kernel_graph_export"
            "_and_numpy_reference_passed",

        "kind":
            "case-specific reconstruction",

        "source_shape": [
            ROWS_IN,
            COLS_IN,
            WIDTH
        ],

        "output_shape": [
            1,
            COLS_IN,
            ROWS_IN,
            WIDTH
        ],

        "original_dtype": "f16",
        "model_dtype": "f32",

        "programs": GRID,
        "elements_per_program": BLOCK,

        "rounds": args.rounds,

        "limitations": [
            "No generic linalg/scf to TFLite lowering",
            "Index formula was manually derived",
            "Output buffer assumed fully overwritten",
            "No independent Triton GPU numerical test",
            "No NPU delegate compatibility test"
        ],

        "models": {}
    }

    # ========================================================
    # Export and verify each model
    # ========================================================

    for mode in modes:

        output_path = (
            args.out_dir
            / f"case01_full_{mode}.tflite"
        )

        model_bytes = export_model(
            mode,
            indices,
            output_path
        )

        ops = verify_model(
            model_bytes,
            args.rounds,
            args.seed
        )

        report["models"][mode] = {
            "path": str(output_path),
            "bytes": len(model_bytes),
            "ops": ops,
            "rounds_passed": args.rounds
        }

        print()
        print(
            f"PASS {mode}: "
            f"{args.rounds}/{args.rounds} "
            f"numerical tests"
        )

        print(
            f"Model size: {len(model_bytes)} bytes"
        )

        print(f"TFLite ops: {ops}")
        print(f"Model: {output_path}")

    # ========================================================
    # Save the report
    # ========================================================

    report_path = (
        args.out_dir
        / "case01_full.report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ) + "\n"
    )

    print()
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
