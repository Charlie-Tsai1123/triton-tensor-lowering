#!/usr/bin/env python3
"""Case 14: validate both outputs of the compiler-generated multi-output IR.
Uses the direct converter and numerical measurement from qwen_rmsnorm_litert.py.
The disjoint-buffer contract is checked on test launches, not inferred for Qwen.
"""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import re
import sys

from qwen_rmsnorm_litert import direct_export, measure, sha, ATOL, RTOL

ROOT = Path(__file__).resolve().parents[1]
ROWS, WIDTH = 128, 896
N = ROWS * WIDTH
KERNEL = 'triton_per_fused__to_copy__unsafe_view_add_mean_mul_pow_rsqrt_12'
DIMS = [N] * 5 + [WIDTH]
NAMES = [f'arg{i}' for i in range(6)]
OUTPUT_ARGS = [0, 6]


def adapt_ir(text):
    lines = text.strip().splitlines()
    if len(lines) < 4 or lines[0].strip() != 'module {' or lines[-1].strip() != '}':
        raise ValueError('Unexpected module structure')
    args = [rf'%arg{i}: tensor<{n}xf16>\s*\{{[^{{}}]*\}}'
            for i, n in enumerate(DIMS + [N])]
    args += [rf'%arg{i}: i32\s*\{{[^{{}}]*\}}' for i in (7, 8)]
    returns = f'(tensor<{N}xf16>, tensor<{N}xf16>)'
    pattern = (rf'func\.func public @{KERNEL}\(' + ', '.join(args)
               + r'\) -> ' + re.escape(returns)
               + r' attributes \{([^{}]*)\} \{')
    m = re.fullmatch(pattern, lines[1].strip())
    if not m:
        raise ValueError('Unexpected original ABI: ' + lines[1])
    if not re.search(r'\btts\.assume_disjoint_args\b', m[1]):
        raise ValueError('Missing disjoint-buffer contract')
    if not re.search(r'tts\.output_args\s*=\s*array<i64:\s*0,\s*6>', m[1]):
        raise ValueError('Unexpected output mapping')
    body = '\n'.join(lines[2:])
    for i in (6, 7, 8):
        if re.search(rf'%arg{i}\b', body):
            raise ValueError(f'Refusing to remove live %arg{i}')
    args = ', '.join(f'%arg{i}: tensor<{n}xf16>' for i, n in enumerate(DIMS))
    lines[1] = f'  func.func public @main({args}) -> {returns} {{'
    return '\n'.join(lines) + '\n'


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def export(args):
    dst = args.out / 'direct'
    dst.mkdir(parents=True, exist_ok=True)
    model = dst / 'model.tflite'
    model.unlink(missing_ok=True)
    adapted = adapt_ir(args.ir.read_text())
    (dst / 'export.mlir').write_text(adapted)
    data = direct_export(adapted, dst)
    if data[4:8] != b'TFL3':
        raise ValueError('Missing TFL3 identifier')
    model.write_bytes(data)
    write_json(dst / 'export.json', {'model_sha256': sha(data), 'ir_sha256': sha(adapted.encode()),
                                     'output_args': OUTPUT_ARGS, 'bytes': len(data)})
    print(f'Direct export PASS: {len(data)} bytes; outputs -> original args {OUTPUT_ARGS}')


def check_disjoint(buffers):
    """Conservative exact byte-range test for contiguous CUDA FP16 tensors."""
    import torch
    if len(buffers) != 7:
        raise ValueError('Expected seven pointer arguments')
    spans = []
    for i, (t, n) in enumerate(zip(buffers, DIMS + [N])):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or t.device != buffers[0].device:
            raise ValueError(f'arg{i}: expected same-device CUDA tensor')
        if t.dtype != torch.float16 or not t.is_contiguous() or t.numel() != n:
            raise ValueError(f'arg{i}: unsupported layout/dtype/size')
        start = t.data_ptr()
        spans.append((start, start + n * t.element_size()))
    for i, (a, b) in enumerate(spans):
        for j in range(i + 1, len(spans)):
            c, d = spans[j]
            if max(a, c) < min(b, d):
                raise ValueError(f'Overlapping byte ranges: arg{i}, arg{j}')
    return True


def wrapper_path(args):
    if args.wrapper is not None:
        return args.wrapper
    p = ROOT / 'dumps/inductor/qwen05b_annotated_grid_v2/annotation_report.json'
    return ROOT / json.loads(p.read_text())['wrapper']


def calls(args):
    path = wrapper_path(args)
    source = path.read_text()
    tree = ast.parse(source)
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == 'run'
            and isinstance(n.func.value, ast.Name) and n.func.value.id == KERNEL]
    hits.sort(key=lambda n: n.lineno)
    print('Wrapper:', path)
    for n in hits:
        print(f'Line {n.lineno}: {ast.get_source_segment(source, n)}')
    print('Static launch sites:', len(hits))
    if not hits:
        raise ValueError('No matching static calls found')
    print('Static call listing only; runtime alias contract not proven.')


def numpy_outputs(inputs):
    import numpy as np
    x = inputs[0].astype(np.float32).reshape(ROWS, WIDTH)
    for a in inputs[1:5]:
        x = x + a.astype(np.float32).reshape(ROWS, WIDTH)
    mean = np.sum(x * x, axis=1, keepdims=True, dtype=np.float32) / np.float32(WIDTH)
    factor = np.float32(1) / np.sqrt(mean + np.float32(1e-6))
    y = inputs[5].astype(np.float32) * (x * factor)
    return x.astype(np.float16).reshape(-1), y.astype(np.float16).reshape(-1)


def reference(args):
    import numpy as np
    import torch
    path = wrapper_path(args)
    spec = importlib.util.spec_from_file_location('multi_original_wrapper', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    kernel = getattr(mod, KERNEL)
    dst = args.out / 'reference'
    dst.mkdir(parents=True, exist_ok=True)
    (dst / 'reference.json').unlink(missing_ok=True)
    rng = np.random.default_rng(2040)
    results = []
    for trial in range(args.rounds):
        scale = (0.1, 1., 3., 0.001, 0., 1.)[trial % 6]
        inputs = [(rng.normal(size=N) * scale * (1 + i * 0.2)).astype(np.float16)
                  for i in range(5)]
        inputs.append(rng.normal(1., 0.3, size=WIDTH).astype(np.float16))
        g = [torch.from_numpy(x.copy()).cuda() for x in inputs]
        y = torch.full((N,), float('nan'), device=g[0].device, dtype=torch.float16)
        check_disjoint(g + [y])
        if trial == 0:
            # No aliased GPU kernel is launched: test only the guard.
            for label, overlap in [('same pointer', g[0]), ('shifted overlap', None)]:
                test = list(g)
                if overlap is None:
                    backing = torch.empty(N + 1, device=g[0].device, dtype=torch.float16)
                    test[0], overlap = backing[:-1], backing[1:]
                try:
                    check_disjoint(test + [overlap])
                except ValueError as exc:
                    if 'Overlapping byte ranges' not in str(exc):
                        raise
                    print(f'Guard negative test PASS ({label}): {exc}')
                else:
                    raise AssertionError('Guard accepted overlapping buffers')
        kernel.run(*g, y, ROWS, WIDTH, stream=torch.cuda.current_stream(g[0].device).cuda_stream)
        torch.cuda.synchronize(g[0].device)
        gpu = (g[0].cpu().numpy().copy(), y.cpu().numpy().copy())
        for i in range(1, 6):
            if not np.array_equal(g[i].cpu().numpy().view(np.uint16), inputs[i].view(np.uint16)):
                raise AssertionError(f'Read-only arg{i} changed')
        expected = numpy_outputs(inputs)
        stats = {str(a): measure(x, e) for a, x, e in zip(OUTPUT_ARGS, gpu, expected)}
        print(f'Trial {trial} GPU vs NumPy: {json.dumps(stats)}', flush=True)
        if any(s['outside_tolerance'] for s in stats.values()):
            raise AssertionError('GPU reference outside tolerance')
        np.savez(dst / f'trial_{trial:02d}.npz', **dict(zip(NAMES, inputs)),
                 gpu0=gpu[0], gpu6=gpu[1], numpy0=expected[0], numpy6=expected[1])
        results.append(stats)
    write_json(dst / 'reference.json', {'rounds': args.rounds, 'disjoint_guard': 'PASS',
                                        'guard_negative_tests': 2, 'trials': results})
    print(f'GPU reference PASS: {args.rounds} trials, both outputs')


def verify(args):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    dst = args.out / 'direct'
    (dst / 'validation.json').unlink(missing_ok=True)
    ref = args.out / 'reference'
    if json.loads((ref / 'reference.json').read_text())['rounds'] != args.rounds:
        raise ValueError('Reference round count mismatch')
    model = dst / 'model.tflite'
    exported = json.loads((dst / 'export.json').read_text())
    if exported['model_sha256'] != sha(model.read_bytes()) or exported['ir_sha256'] != sha(adapt_ir(args.ir.read_text()).encode()):
        raise ValueError('Stale or modified model; re-export')
    interpreter = Interpreter(model_path=str(model), num_threads=1)
    interpreter.allocate_tensors()
    ins, outs = interpreter.get_input_details(), interpreter.get_output_details()
    print('Inputs:', [(d['name'], int(d['index'])) for d in ins])
    print('Outputs (subgraph order):', [(d['name'], int(d['index'])) for d in outs])
    if len(ins) != 6 or len(outs) != 2:
        raise ValueError('Expected six inputs and two outputs')
    if [d['name'] for d in ins] != NAMES:
        raise ValueError('Unexpected input name/order; inspect ABI before proceeding')
    for d, n in zip(ins + outs, DIMS + [N, N]):
        if tuple(d['shape']) != (n,) or d['dtype'] != np.float16:
            raise ValueError(f'Unexpected ABI: {d}')
    trials, distinct = [], False
    for trial in range(args.rounds):
        with np.load(ref / f'trial_{trial:02d}.npz') as data:
            for d, name in zip(ins, NAMES):
                interpreter.set_tensor(d['index'], data[name])
            interpreter.invoke()
            got = [interpreter.get_tensor(d['index']) for d in outs]
            stats = {str(a): {'gpu': measure(x, data[f'gpu{a}']),
                              'numpy': measure(x, data[f'numpy{a}'])}
                     for a, x in zip(OUTPUT_ARGS, got)}
            distinct |= (measure(data['gpu0'], data['gpu6'])['outside_tolerance'] > 0 and
                         measure(data['gpu6'], data['gpu0'])['outside_tolerance'] > 0)
        trials.append({'trial': trial, 'outputs': stats})
        print(f'Trial {trial}: {json.dumps(stats)}', flush=True)
    passed = distinct and all(not s['outside_tolerance'] for t in trials
                              for o in t['outputs'].values() for s in o.values())
    write_json(dst / 'validation.json', {'status': 'PASS' if passed else 'FAIL',
              'atol': ATOL, 'rtol': RTOL, 'output_args': OUTPUT_ARGS,
              'output_names': [d['name'] for d in outs], 'distinct_output_control': distinct,
              'model_sha256': exported['model_sha256'], 'trials': trials})
    print(f'Multi-output numerical {"PASS" if passed else "FAIL"} ({args.rounds} trials, two outputs each)')
    if not passed:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['export', 'reference', 'verify', 'calls'])
    p.add_argument('--out', type=Path, default=ROOT / 'results/multi_output_litert/case_14')
    p.add_argument('--ir', type=Path, default=ROOT / 'results/multi_output_probe/case_14/09_stablehlo.mlir')
    p.add_argument('--wrapper', type=Path)
    p.add_argument('--rounds', type=int, default=6)
    args = p.parse_args()
    if args.rounds < 1:
        p.error('--rounds must be positive')
    globals()[args.stage](args)


if __name__ == '__main__':
    main()
