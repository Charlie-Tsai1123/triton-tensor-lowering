#!/usr/bin/env python3
"""Restricted V7 bridge for V6 WholeGridToTensor MLIR (NOT general MLIR lowering).

Understands a single straight-line function containing:
 tensor.expand_shape -> linalg.transpose -> [linalg.broadcast]
 -> tensor.collapse_shape, plus tensor.empty initializers.
Takes the actual dimensions, permutation, and broadcast axis from MLIR.
Exports float32 TFLite (float16 is converted at the host boundary).
Verifies TFLite numerics against independent V5 .npy Gather indices.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

SSA = r'%[\w.$-]+'
TENSOR = r'tensor<([0-9x]+)x(f16|f32)>'


def parse_shape(number_text):
    return tuple(int(x) for x in number_text.split('x'))


def csv_numbers(text):
    return tuple(int(v.strip()) for v in text.split(','))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_ir(path):
    text = path.read_text()
    require(len(re.findall(r'\bfunc\.func\b', text)) == 1, 'Require exactly one function')
    require('!tt.ptr<' not in text, 'Pointer-typed input is not supported')
    header = re.search(
        r'\bfunc\.func\s+(?:public\s+|private\s+)?@([\w.$-]+)\('
        r'([^\n]*)\)\s*->\s*' + TENSOR, text)
    require(header is not None, 'Unsupported function signature')
    function, args_text, output_dims, output_dtype = header.groups()
    arg_match = re.search(r'(' + SSA + r')\s*:\s*' + TENSOR, args_text)
    require(arg_match is not None, 'Missing flat tensor input')
    input_name, input_dims, input_dtype = arg_match.groups()
    input_shape = parse_shape(input_dims)
    output_shape = parse_shape(output_dims)
    require(len(input_shape) == len(output_shape) == 1, 'Only flattened function I/O supported')
    require(input_dtype == output_dtype == 'f16', 'V7 bridge currently supports f16 IR')

    values = {input_name: input_shape}
    instructions = []
    output_value = None
    returned = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('//') or line.startswith('#') or line in {'module {', '}', '};'}:
            continue
        if line.startswith('func.func '):
            continue
        if line.startswith('return '):
            m = re.fullmatch(r'return\s+(' + SSA + r')\s*:\s*' + TENSOR, line)
            require(m is not None, 'Unsupported return')
            name, dims, dtype = m.groups()
            require(name in values and values[name] == parse_shape(dims) and dtype == 'f16',
                    'Return SSA/type mismatch')
            output_value = name
            returned = True
            continue
        m = re.fullmatch(r'(' + SSA + r')\s*=\s*(.*)', line)
        require(m is not None and not returned, f'Unexpected IR line: {line}')
        name, expr = m.groups()
        require(name not in values, 'Duplicate SSA name: ' + name)

        empty = re.fullmatch(r'tensor\.empty\(\)\s*:\s*' + TENSOR, expr)
        if empty:
            dims, dtype = empty.groups()
            require(dtype == 'f16', 'Unsupported empty dtype')
            values[name] = parse_shape(dims)
            instructions.append(('empty', name, None))
            continue

        expand = re.fullmatch(
            r'tensor\.expand_shape\s+(' + SSA + r')\s+\[\[([\d, ]+)\]\]'
            r'\s+output_shape\s+\[([\d, ]+)\]\s*:\s*'
            + TENSOR + r'\s+into\s+' + TENSOR, expr)
        if expand:
            src, group, declared, srcdims, srcdtype, dstdims, dstdtype = expand.groups()
            shape = parse_shape(dstdims)
            require(src in values and values[src] == parse_shape(srcdims), 'Expand source mismatch')
            require(srcdtype == dstdtype == 'f16', 'Expand dtype mismatch')
            require(csv_numbers(group) == tuple(range(len(shape))), 'Non-contiguous expand unsupported')
            require(csv_numbers(declared) == shape, 'Expand output_shape mismatch')
            require(np.prod(shape) == np.prod(values[src]), 'Expand element count mismatch')
            values[name] = shape
            instructions.append(('reshape', name, (src, shape)))
            continue

        transpose = re.fullmatch(
            r'linalg\.transpose\s+ins\((' + SSA + r')\s*:\s*' + TENSOR + r'\)'
            r'\s+outs\((' + SSA + r')\s*:\s*' + TENSOR + r'\)'
            r'\s+permutation\s*=\s*\[([\d, ]+)\]', expr)
        if transpose:
            src, srcdims, srctype, empty_name, dstdims, dsttype, permstr = transpose.groups()
            perm = csv_numbers(permstr)
            srcshape, dstshape = parse_shape(srcdims), parse_shape(dstdims)
            require(src in values and values[src] == srcshape, 'Transpose source mismatch')
            require(empty_name in values and values[empty_name] == dstshape,
                    'Transpose output initializer mismatch')
            require(srctype == dsttype == 'f16', 'Transpose dtype mismatch')
            require(sorted(perm) == list(range(len(srcshape))), 'Invalid permutation')
            require(tuple(srcshape[i] for i in perm) == dstshape, 'Transpose shape mismatch')
            values[name] = dstshape
            instructions.append(('transpose', name, (src, perm)))
            continue

        broadcast = re.fullmatch(
            r'linalg\.broadcast\s+ins\((' + SSA + r')\s*:\s*' + TENSOR + r'\)'
            r'\s+outs\((' + SSA + r')\s*:\s*' + TENSOR + r'\)'
            r'\s+dimensions\s*=\s*\[([\d, ]+)\]', expr)
        if broadcast:
            src, srcdims, srctype, empty_name, dstdims, dsttype, dimstr = broadcast.groups()
            dims = csv_numbers(dimstr)
            srcshape, dstshape = parse_shape(srcdims), parse_shape(dstdims)
            require(src in values and values[src] == srcshape, 'Broadcast source mismatch')
            require(empty_name in values and values[empty_name] == dstshape,
                    'Broadcast output initializer mismatch')
            require(srctype == dsttype == 'f16', 'Broadcast dtype mismatch')
            require(len(dstshape) == len(srcshape) + len(dims), 'Broadcast rank mismatch')
            require(len(set(dims)) == len(dims) and all(0 <= d < len(dstshape) for d in dims),
                    'Invalid broadcast dimensions')
            require(tuple(x for i, x in enumerate(dstshape) if i not in dims) == srcshape,
                    'Broadcast dimensions do not match input shape')
            values[name] = dstshape
            instructions.append(('broadcast', name, (src, dstshape, tuple(sorted(dims)))))
            continue

        collapse = re.fullmatch(
            r'tensor\.collapse_shape\s+(' + SSA + r')\s+\[\[([\d, ]+)\]\]'
            r'\s*:\s*' + TENSOR + r'\s+into\s+' + TENSOR, expr)
        if collapse:
            src, groups, srcdims, srctype, dstdims, dsttype = collapse.groups()
            srcshape, dstshape = parse_shape(srcdims), parse_shape(dstdims)
            require(src in values and values[src] == srcshape, 'Collapse source mismatch')
            require(srctype == dsttype == 'f16', 'Collapse dtype mismatch')
            require(csv_numbers(groups) == tuple(range(len(srcshape))), 'Non-flat collapse unsupported')
            require(len(dstshape) == 1 and np.prod(srcshape) == dstshape[0], 'Collapse size mismatch')
            values[name] = dstshape
            instructions.append(('reshape', name, (src, dstshape)))
            continue
        raise ValueError('Unsupported operation (fail closed): ' + line)

    require(returned and output_value is not None and values[output_value] == output_shape,
            'Missing or inconsistent return')
    kinds = [kind for kind, _, _ in instructions if kind != 'empty']
    require(kinds in (["reshape", "transpose", "reshape"],
                      ["reshape", "transpose", "broadcast", "reshape"]),
            'Unexpected sequence of operations')
    require(output_value == instructions[-1][1], 'Return is not final graph value')
    return dict(function=function, input_name=input_name, input_shape=input_shape,
                output_shape=output_shape, return_value=output_value, instructions=instructions)


def execute_numpy(graph, values):
    environment = {graph['input_name']: values}
    for kind, target, args in graph['instructions']:
        if kind == 'empty':
            continue
        src = environment[args[0]]
        if kind == 'reshape':
            environment[target] = src.reshape(args[1])
        elif kind == 'transpose':
            environment[target] = src.transpose(args[1])
        elif kind == 'broadcast':
            _, dest_shape, dims = args
            for d in dims:
                src = np.expand_dims(src, axis=d)
            environment[target] = np.broadcast_to(src, dest_shape)
        else:
            raise AssertionError(kind)
    return environment[graph['return_value']]


def export_tflite(graph, output):
    import tensorflow as tf

    class Module(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec(graph['input_shape'], tf.float32, name='parent')])
        def __call__(self, parent):
            env = {graph['input_name']: parent}
            for kind, name, args in graph['instructions']:
                if kind == 'empty':
                    continue
                src = env[args[0]]
                if kind == 'reshape':
                    env[name] = tf.reshape(src, args[1])
                elif kind == 'transpose':
                    env[name] = tf.transpose(src, perm=args[1])
                elif kind == 'broadcast':
                    _, dest_shape, dims = args
                    for axis in dims:
                        src = tf.expand_dims(src, axis=axis)
                    env[name] = tf.broadcast_to(src, dest_shape)
                else:
                    raise AssertionError(kind)
            return env[graph['return_value']]

    module = Module()
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [module.__call__.get_concrete_function()], module)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    data = converter.convert()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return data


def verify(graph, reference_indices, model_bytes, rounds):
    import tensorflow as tf
    idx = np.load(reference_indices)
    require(idx.shape == graph['output_shape'], 'Reference output shape mismatch')
    require(np.issubdtype(idx.dtype, np.integer), 'Reference must be integer indices')
    require(idx.min() >= 0 and idx.max() < graph['input_shape'][0], 'Invalid reference indices')
    # Independent check using unique integer input prevents accidental float16 collisions.
    sentinel = np.arange(graph['input_shape'][0], dtype=np.int64)
    np.testing.assert_array_equal(execute_numpy(graph, sentinel).reshape(-1), sentinel[idx])

    interpreter = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
    interpreter.allocate_tensors()
    ins, outs = interpreter.get_input_details(), interpreter.get_output_details()
    require(len(ins) == len(outs) == 1, 'Expected one TFLite input/output')
    require(tuple(ins[0]['shape']) == graph['input_shape'] and ins[0]['dtype'] == np.float32,
            'Unexpected TFLite input type/shape')
    require(tuple(outs[0]['shape']) == graph['output_shape'] and outs[0]['dtype'] == np.float32,
            'Unexpected TFLite output type/shape')

    rng = np.random.default_rng(2026)
    for n in range(rounds):
        data = (np.arange(graph['input_shape'][0]) % 1000 - 500).astype(np.float16) if n == 0 \
               else rng.standard_normal(graph['input_shape'][0]).astype(np.float16)
        interpreter.set_tensor(ins[0]['index'], data.astype(np.float32))
        interpreter.invoke()
        got = interpreter.get_tensor(outs[0]['index']).astype(np.float16).reshape(-1)
        np.testing.assert_array_equal(got, data[idx], err_msg=f'round={n}')
    ops = [op['op_name'] for op in interpreter._get_ops_details()]
    return ops


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ir', type=Path, required=True)
    p.add_argument('--indices', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--inspect-only', action='store_true')
    p.add_argument('--rounds', type=int, default=10)
    args = p.parse_args()
    require(args.rounds > 0, '--rounds must be positive')
    graph = parse_ir(args.ir)
    idx = np.load(args.indices)
    require(idx.shape == graph['output_shape'], 'Reference output shape mismatch')
    require(idx.min() >= 0 and idx.max() < graph['input_shape'][0], 'Reference index out of bounds')
    sentinel = np.arange(graph['input_shape'][0], dtype=np.int64)
    np.testing.assert_array_equal(execute_numpy(graph, sentinel).reshape(-1), sentinel[idx])
    print('PASS MLIR-to-NumPy mapping:', graph['function'], graph['input_shape'],
          '->', graph['output_shape'])
    print('Detected ops:', [kind for kind, _, _ in graph['instructions'] if kind != 'empty'])
    if args.inspect_only:
        return
    model = export_tflite(graph, args.out)
    ops = verify(graph, args.indices, model, args.rounds)
    report = dict(input_ir=str(args.ir), input_indices=str(args.indices),
                  output_model=str(args.out), model_bytes=len(model),
                  tflite_ops=ops, rounds_passed=args.rounds,
                  note='Restricted MLIR text bridge, float16 casts outside TFLite model; '
                       'not a general dialect conversion')
    report_path = args.out.with_suffix('.report.json')
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(f'PASS LiteRT/TFLite numerical tests: {args.rounds}/{args.rounds}')
    print('TFLite builtins/ops:', ops)
    print('Model:', args.out, 'bytes:', len(model))
    print('Report:', report_path)


if __name__ == '__main__':
    main()
