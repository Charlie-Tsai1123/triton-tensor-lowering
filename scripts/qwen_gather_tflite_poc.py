#!/usr/bin/env python3
"""Export one supported MLIR tensor.gather as an independently executable TFLite subgraph.

This is an OPERATOR-LEVEL feasibility test, NOT a general MLIR->TFLite compiler.
It reads the exact tensor.gather op signature from V5 final MLIR, then builds an
independent TF tf.gather graph with the same parent/indices/result semantics.

Supported: unmasked, source rank-1, gather_dims([0]), static shapes, i32/i64
indices, and f16/f32/i32/i64 data. For f16, use f16->f32->f16 casts unless
--f16-policy=direct; this explicitly tests whether a builtin-only TFLite
model can preserve f16 gather semantics using casts.

Usage:
  python qwen_gather_tflite_poc.py --ir /path/to/07_final_abi.mlir --inspect-only
  python qwen_gather_tflite_poc.py --ir /path/to/07_final_abi.mlir --out /tmp/qwen01_gather.tflite
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

_PATTERN = re.compile(
    r'tensor\.gather\s+%[\w.$-]+\s*\[\s*%[\w.$-]+\s*\]'
    r'\s*gather_dims\(\s*\[\s*(?P<dims>[^\]]*)\s*\]\s*\)'
    r'\s*(?:unique\s*)?:\s*\(\s*tensor<(?P<parent>[^>]+)>'
    r'\s*,\s*tensor<(?P<coordinates>[^>]+)>\s*\)'
    r'\s*->\s*tensor<(?P<result>[^>]+)>',
    re.M,
)

_TYPES = {
    'f16': np.float16,
    'f32': np.float32,
    'i32': np.int32,
    'i64': np.int64,
}


@dataclass(frozen=True)
class GatherSpec:
    parent_shape: tuple[int, ...]
    indices_coordinate_shape: tuple[int, ...]
    result_shape: tuple[int, ...]
    parent_dtype: str
    indices_dtype: str
    gather_dims: tuple[int, ...]
    source_line: str

    @property
    def indices_shape(self) -> tuple[int, ...]:
        # Drops the trailing coordinate dimension of size 1.
        return self.indices_coordinate_shape[:-1]


def _parse_type(t: str) -> tuple[tuple[int, ...], str]:
    parts = [s.strip() for s in t.strip().split('x')]
    if not parts or parts[-1] not in _TYPES:
        raise ValueError(f'Unsupported tensor element type: tensor<{t}>')
    dims = parts[:-1]
    if not dims or any(not p.isdigit() or int(p) <= 0 for p in dims):
        raise ValueError(f'Only nonempty positive static tensor shapes supported: {t}')
    return tuple(map(int, dims)), parts[-1]


def extract_specs(ir_text: str) -> list[GatherSpec]:
    results = []
    for m in _PATTERN.finditer(ir_text):
        p_shape, p_dtype = _parse_type(m.group('parent'))
        i_shape, i_dtype = _parse_type(m.group('coordinates'))
        o_shape, o_dtype = _parse_type(m.group('result'))
        dims_s = m.group('dims').strip()
        dims = tuple(map(int, re.findall(r'\d+', dims_s)))
        # A fully correct tensor.gather->tf.gather mapping depends on rank,
        # gather dims, and any remaining slice dims; restrict intentionally.
        if len(p_shape) != 1 or dims != (0,):
            raise ValueError('Only rank-1 parent with gather_dims([0]) is supported')
        if len(i_shape) < 2 or i_shape[-1] != 1:
            raise ValueError('Expected indices coordinate tensor <...x1xi32/i64>')
        if o_dtype != p_dtype or o_shape != i_shape[:-1]:
            raise ValueError('Result shape/dtype does not match scalar 1-D gather')
        if i_dtype not in ('i32', 'i64'):
            raise ValueError('Indices must be i32 or i64')
        line = ir_text.rfind('\n', 0, m.start()) + 1
        end = ir_text.find('\n', m.start())
        if end < 0:
            end = len(ir_text)
        results.append(GatherSpec(p_shape, i_shape, o_shape, p_dtype,
                                  i_dtype, dims, ir_text[line:end].strip()))
    return results


def export_and_verify(spec: GatherSpec, model_path: Path, f16_policy: str,
                      seed: int, rounds: int) -> dict[str, Any]:
    try:
        import tensorflow as tf
    except ImportError as e:
        raise RuntimeError(
            'TensorFlow is missing in this Python environment. Install tensorflow-cpu '
            'in a separate Python 3.11/3.12 virtual environment, not in .venv-shared.'
        ) from e

    tf_types = {
        'f16': tf.float16,
        'f32': tf.float32,
        'i32': tf.int32,
        'i64': tf.int64,
    }

    # Keep f16 casts outside the TFLite subgraph.
    boundary_cast = (
        spec.parent_dtype == 'f16'
        and f16_policy == 'cast'
    )

    model_dtype = (
        tf.float32 if boundary_cast
        else tf_types[spec.parent_dtype]
    )
    idx_dtype = tf_types[spec.indices_dtype]

    class GatherModule(tf.Module):
        @tf.function(input_signature=[
            tf.TensorSpec(
                spec.parent_shape,
                model_dtype,
                name='parent'
            ),
            tf.TensorSpec(
                spec.indices_shape,
                idx_dtype,
                name='indices'
            ),
        ])
        def __call__(self, parent, indices):
            return tf.gather(
                parent, indices, axis=0
            )

    obj = GatherModule()
    concrete = obj.__call__.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], obj)
    # Reject SELECT_TF_OPS/Flex: we want genuine TFLite builtins.
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    model_bytes = converter.convert()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(model_bytes)

    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 2 or len(output_details) != 1:
        raise RuntimeError('Expected two TFLite inputs and one output')

    rng = np.random.default_rng(seed)
    numel = spec.parent_shape[0]
    for trial in range(rounds):
        if spec.parent_dtype in ('f16', 'f32'):
            parent = rng.normal(0, 2, numel).astype(_TYPES[spec.parent_dtype])
        else:
            parent = rng.integers(-1000, 1000, numel,
                                  dtype=_TYPES[spec.parent_dtype])
        idx = rng.integers(0, numel, size=spec.indices_shape,
                           dtype=_TYPES[spec.indices_dtype])
        # Exercise duplicate and boundary indices deterministically.
        flat = idx.reshape(-1)
        if flat.size >= 1:
            flat[0] = 0
        if flat.size >= 2:
            flat[1] = numel - 1
        if flat.size >= 3:
            flat[2] = flat[0]


        model_parent = (
            parent.astype(np.float32)
            if boundary_cast else parent
        )
        candidates = [model_parent, idx]
        assigned = [False, False]
        for detail in input_details:
            slot = None
            for j, array in enumerate(candidates):
                if (not assigned[j] and
                    tuple(detail['shape']) == array.shape and
                    detail['dtype'] == array.dtype):
                    slot = j
                    break
            if slot is None:
                raise RuntimeError('Cannot map TFLite inputs to parent and indices: '
                                   + str(input_details))
            assigned[slot] = True
            interpreter.set_tensor(detail['index'], candidates[slot])
        interpreter.invoke()
        got = interpreter.get_tensor(output_details[0]['index'])
        expected = parent[idx]

        if boundary_cast:
            assert got.dtype == np.float32, got.dtype
            got = got.astype(np.float16)

        np.testing.assert_array_equal(
            got, expected,
            err_msg=f'Trial {trial} mismatch'
        )

    ops = []
    # Diagnostic only; private API may change across TF versions.
    if hasattr(interpreter, '_get_ops_details'):
        ops = [str(op.get('op_name')) for op in interpreter._get_ops_details()]
    report = {
        'status': 'operator_level_tflite_export_and_numeric_check_passed',
        'source': 'tensor.gather signature extracted from V5 MLIR',
        'not_verified': [
            'MLIR linalg/scf and indices-computation conversion',
            'end-to-end Qwen kernel equivalence',
            'TFL dialect direct MLIR legalization',
            'NPU delegate support',
        ],
        'spec': asdict(spec),
        'f16_policy': f16_policy,
        'rounds_passed': rounds,
        'tflite_op_names': ops,
        'model_file': str(model_path),
        'model_bytes': len(model_bytes),
        'tensorflow_version': tf.__version__,
    }
    report_path = model_path.with_suffix('.report.json')
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ir', type=Path, required=True, help='V5 07_final_abi.mlir')
    p.add_argument('--out', type=Path, default=Path('/tmp/qwen_gather_operator.tflite'))
    p.add_argument('--index', type=int, default=0, help='Which tensor.gather in the IR')
    p.add_argument('--inspect-only', action='store_true',
                   help='Only parse and show extracted IR signatures (no TensorFlow needed)')
    p.add_argument('--f16-policy', choices=('cast', 'direct'), default='cast',
                   help='cast: f16→f32→f16 around Gather; direct: try native f16 Gather')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--rounds', type=int, default=5)
    args = p.parse_args()
    if args.rounds < 1:
        p.error('--rounds must be positive')
    if not args.ir.is_file():
        p.error(f'IR file not found: {args.ir}')
    try:
        specs = extract_specs(args.ir.read_text())
        if not specs:
            raise ValueError('No supported tensor.gather found in IR')
        print(f'Found {len(specs)} supported tensor.gather op(s) in {args.ir}')
        for i, spec in enumerate(specs):
            print(f'  [{i}] parent=tensor<{spec.parent_shape}x{spec.parent_dtype}> '
                  f'indices={spec.indices_shape}/{spec.indices_dtype} '
                  f'result={spec.result_shape}/{spec.parent_dtype}')
        if args.inspect_only:
            return
        if not 0 <= args.index < len(specs):
            raise ValueError(f'--index must be between 0 and {len(specs)-1}')
        report = export_and_verify(specs[args.index], args.out,
                                   args.f16_policy, args.seed, args.rounds)
        print(f'PASS: {args.rounds} numerical tests against NumPy')
        print('TFLite ops:', report['tflite_op_names'])
        print('Model:', report['model_file'])
        print('Report:', str(args.out.with_suffix('.report.json')))
        print('NOTE: This is ONE Gather subgraph, NOT the complete Qwen kernel.')
    except (ValueError, RuntimeError, AssertionError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
