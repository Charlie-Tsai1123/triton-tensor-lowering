#!/usr/bin/env python3
"""Direct LiteRT validation of compiler-generated Qwen embedding kernels.
The full embedding table is a runtime input, shared across synthetic trials.
No invalid GPU kernel or unguarded LiteRT invocation is performed.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import traceback

from qwen_rmsnorm_litert import direct_export, measure, sha, ATOL, RTOL

ROOT = Path(__file__).resolve().parents[1]
ROWS, WIDTH, VOCAB = 128, 896, 151936
N, TABLE = ROWS * WIDTH, VOCAB * WIDTH
# Input ABI and residual evaluation order verified against the original TTIR.
CASES = {
    '03': ('triton_per_fused__to_copy__unsafe_view_add_embedding_mean_mul_pow_rsqrt_8',
           1, (0, 3, 4), 5, (0, 6)),
    '09': ('triton_per_fused__to_copy__unsafe_view_add_embedding_mean_mul_pow_rsqrt_5',
           0, (2,), 3, (4,)),
    '10': ('triton_per_fused__to_copy__unsafe_view_add_embedding_mean_mul_pow_rsqrt_7',
           0, (2, 3), 4, (5,)),
    '12': ('triton_per_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0',
           0, (), 2, (3,)),
}


def abi(case):
    _, idx, residual, weight, outputs = CASES[case]
    dims = {idx: (ROWS, 'i64'), idx + 1: (TABLE, 'f16'),
            weight: (WIDTH, 'f16'), **{i: (N, 'f16') for i in residual}}
    assert sorted(dims) == list(range(weight + 1))
    return [dims[i] for i in range(weight + 1)], outputs


def adapt_ir(text, case):
    kernel, idx, _, _, _ = CASES[case]
    dims, outputs = abi(case)
    lines = text.strip().splitlines()
    if not lines or lines[0].strip() != 'module {' or lines[-1].strip() != '}':
        raise ValueError('Unexpected module structure')
    original = dims + [(N, 'f16')]
    args = [rf'%arg{i}: tensor<{n}x{ty}>\s*\{{[^{{}}]*\}}'
            for i, (n, ty) in enumerate(original)]
    args += [rf'%arg{i}: i32\s*\{{[^{{}}]*\}}'
             for i in range(len(original), len(original) + 2)]
    ret = f'tensor<{N}xf16>'
    if len(outputs) == 2:
        ret = f'({ret}, {ret})'
    m = re.fullmatch(rf'func\.func public @{kernel}\(' + ', '.join(args)
                     + r'\) -> ' + re.escape(ret) + r' attributes \{([^{}]*)\} \{',
                     lines[1].strip())
    if not m:
        raise ValueError(f'case_{case}: unexpected ABI: {lines[1]}')
    attrs = m[1]
    for attr in ('tts.assume_disjoint_args', 'tts.assume_valid_embedding_indices',
                 f'tts.embedding_index_arg = {idx} : i64',
                 f'tts.embedding_vocab_size = {VOCAB} : i64'):
        if attr not in attrs:
            raise ValueError(f'Missing expected attribute: {attr}')
    outmap = re.search(r'tts\.output_args\s*=\s*array<i64:\s*([0-9, ]+)>', attrs)
    if outmap and tuple(map(int, outmap[1].split(','))) != outputs:
        raise ValueError('Unexpected output mapping')
    if len(outputs) == 2 and not outmap:
        raise ValueError('Missing multi-output mapping')
    body = '\n'.join(lines[2:])
    if len(re.findall(r'^\s*%[\w.]+\s*=\s*"?stablehlo\.gather"?\s*\(', body, re.M)) != 1:
        raise ValueError('Expected one recovered StableHLO gather')
    for i in range(len(dims), len(original) + 2):
        if re.search(rf'%arg{i}\b', body):
            raise ValueError(f'Refusing to remove live argument %arg{i}')
    args = ', '.join(f'%arg{i}: tensor<{n}x{ty}>' for i, (n, ty) in enumerate(dims))
    lines[1] = f'  func.func public @main({args}) -> {ret} {{'
    return '\n'.join(lines) + '\n'


def legalize_gather_for_litert(text):
    """Rewrite only the recovered row gather, keeping its original FP16 SSA result.

    This is an export-only, deliberately narrow textual adapter for the
    compiler's current generic MLIR printer output, not a general MLIR pass.
    The converter parses and verifies the resulting IR before lowering.
    """
    table_ty = f'tensor<{VOCAB}x{WIDTH}xf16>'
    index_ty = f'tensor<{ROWS}x1xi64>'
    result_ty = f'tensor<{ROWS}x{WIDTH}xf16>'
    table_bits_ty = f'tensor<{VOCAB}x{WIDTH}xi16>'
    result_bits_ty = f'tensor<{ROWS}x{WIDTH}xi16>'
    value = r'%[A-Za-z0-9_.$-]+'
    pattern = re.compile(
        rf'^(?P<indent>[ \t]*)(?P<result>{value})\s*=\s*'
        rf'"stablehlo\.gather"\((?P<table>{value}),\s*(?P<indices>{value})\)\s*'
        rf'(?P<attrs><\{{[^{{}}]*\}}>)\s*:\s*'
        rf'\({re.escape(table_ty)},\s*{re.escape(index_ty)}\)\s*'
        rf'->\s*{re.escape(result_ty)}[ \t]*$', re.M)
    matches = list(pattern.finditer(text))
    if len(matches) != 1 or text.count('"stablehlo.gather"') != 1:
        raise ValueError('Expected exactly one recovered FP16 row gather')
    m = matches[0]
    # Check the actual row-gather configuration, but preserve its spelling.
    expected = ('<{dimension_numbers = #stablehlo.gather<offset_dims = [1], '
                'collapsed_slice_dims = [0], start_index_map = [0], '
                'index_vector_dim = 1>, indices_are_sorted = false, '
                f'slice_sizes = array<i64: 1, {WIDTH}>}}' + '>')
    if re.sub(r'\s+', '', m['attrs']) != re.sub(r'\s+', '', expected):
        raise ValueError('Unsupported row-gather dimension numbers or attributes')
    table_bits = '%litert_embedding_table_bits'
    result_bits = '%litert_embedding_result_bits'
    if table_bits in text or result_bits in text:
        raise ValueError('Bitcast SSA name collision')
    i = m['indent']
    replacement = '\n'.join([
        f'{i}{table_bits} = "stablehlo.bitcast_convert"({m["table"]}) : '
        f'({table_ty}) -> {table_bits_ty}',
        f'{i}{result_bits} = "stablehlo.gather"({table_bits}, {m["indices"]}) '
        f'{m["attrs"]} : ({table_bits_ty}, {index_ty}) -> {result_bits_ty}',
        f'{i}{m["result"]} = "stablehlo.bitcast_convert"({result_bits}) : '
        f'({result_bits_ty}) -> {result_ty}',
    ])
    return text[:m.start()] + replacement + text[m.end():]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def src_ir(args, case):
    return args.ir_dir / f'case_{case}' / '09_stablehlo.mlir'


def export(args):
    for case in args.cases:
        dst = args.out / 'direct' / f'case_{case}'
        dst.mkdir(parents=True, exist_ok=True)
        for name in ('model.tflite', 'export.json', 'validation.json',
                     'export_before_legalization.mlir', 'export.mlir',
                     'converted_tfl.mlir'):
            (dst / name).unlink(missing_ok=True)
        source = src_ir(args, case).read_text()
        adapted = adapt_ir(source, case)
        (dst / 'export_before_legalization.mlir').write_text(adapted)
        legalized = legalize_gather_for_litert(adapted)
        (dst / 'export.mlir').write_text(legalized)
        data = direct_export(legalized, dst)
        if data[4:8] != b'TFL3':
            raise ValueError('Missing TFL3 identifier')
        (dst / 'model.tflite').write_bytes(data)
        write_json(dst / 'export.json', {'source_sha256': sha(source.encode()),
                   'adapted_sha256': sha(adapted.encode()),
                   'legalization': 'fp16-i16-bitcast-gather',
                   'legalized_sha256': sha(legalized.encode()), 'model_sha256': sha(data),
                   'output_args': abi(case)[1], 'bytes': len(data)})
        print(f'case_{case}: bitcast direct export PASS ({len(data)} bytes)', flush=True)


def check_indices(x):
    import numpy as np
    if x.dtype != np.int64 or x.size != ROWS or not x.flags.c_contiguous:
        raise ValueError('Expected contiguous int64 token IDs of length 128')
    lo, hi = int(x.min()), int(x.max())
    if lo < 0 or hi >= VOCAB:
        raise ValueError(f'Index bounds violation: [{lo}, {hi}], expected [0, {VOCAB-1}]')


def check_launch(case, buffers):
    import torch
    dims, _ = abi(case)
    dims = dims + [(N, 'f16')]
    if len(buffers) != len(dims):
        raise ValueError('Unexpected pointer count')
    spans = []
    for i, (t, (n, ty)) in enumerate(zip(buffers, dims)):
        dtype = torch.int64 if ty == 'i64' else torch.float16
        if (not isinstance(t, torch.Tensor) or not t.is_cuda or
                t.device != buffers[0].device or t.dtype != dtype or
                t.numel() != n or not t.is_contiguous()):
            raise ValueError(f'arg{i}: unsupported device/layout/dtype/size')
        s = t.data_ptr()
        spans.append((s, s + n * t.element_size()))
    for i, (a, b) in enumerate(spans):
        for j in range(i + 1, len(spans)):
            c, d = spans[j]
            if max(a, c) < min(b, d):
                raise ValueError(f'Overlapping byte ranges: arg{i}, arg{j}')
    check_indices(buffers[CASES[case][1]].detach().cpu().numpy())
    return True


def negative_indices(ids):
    for label, invalid in [('negative', -1), ('upper-bound', VOCAB)]:
        bad = ids.copy()
        bad.reshape(-1)[0] = invalid
        try:
            check_indices(bad)
        except ValueError as exc:
            if 'Index bounds violation' not in str(exc):
                raise
            print(f'Bounds guard negative test PASS ({label}): {exc}')
        else:
            raise AssertionError('Bounds guard accepted invalid token')


def wrapper_path(args):
    if args.wrapper:
        return args.wrapper
    p = ROOT / 'dumps/inductor/qwen05b_annotated_grid_v2/annotation_report.json'
    return ROOT / json.loads(p.read_text())['wrapper']


def load_wrapper(args):
    path = wrapper_path(args)
    spec = importlib.util.spec_from_file_location('embedding_original_wrapper', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def make_table(path):
    import numpy as np
    # Deterministic full-size FP16 table, chunked generation to limit RAM.
    rng = np.random.default_rng(3917)
    m = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=(TABLE,))
    a = m.reshape(VOCAB, WIDTH)
    for i in range(0, VOCAB, 1024):
        end = min(i + 1024, VOCAB)
        a[i:end] = rng.standard_normal((end - i, WIDTH), dtype=np.float32) * np.float32(0.4)
    a[1] = 0
    a[2] *= np.float16(0.001)
    m.flush()
    del a, m


def numpy_outputs(case, inputs):
    import numpy as np
    _, idx, residual, weight, outputs = CASES[case]
    ids = inputs[idx]
    check_indices(ids)
    x = inputs[idx + 1].reshape(VOCAB, WIDTH)[ids.reshape(-1)].astype(np.float32)
    for i in residual:
        x = x + inputs[i].astype(np.float32).reshape(ROWS, WIDTH)
    mean = np.sum(x * x, axis=1, keepdims=True, dtype=np.float32) / np.float32(WIDTH)
    factor = np.float32(1) / np.sqrt(mean + np.float32(1e-6))
    y = (inputs[weight].astype(np.float32) * (x * factor)).astype(np.float16).reshape(-1)
    return [x.astype(np.float16).reshape(-1), y] if len(outputs) == 2 else [y]


def reference(args):
    import numpy as np
    import torch
    mod = load_wrapper(args)
    base = args.out / 'reference'
    base.mkdir(parents=True, exist_ok=True)
    table_path = base / 'embedding_table.npy'
    for case in args.cases:
        (base / f'case_{case}' / 'reference.json').unlink(missing_ok=True)
    # Reusing an existing deterministic table avoids hundreds of MB per trial.
    if not table_path.exists():
        tmp = base / 'embedding_table.tmp.npy'
        make_table(tmp)
        tmp.replace(table_path)
    table = np.load(table_path, mmap_mode='r', allow_pickle=False)
    if table.shape != (TABLE,) or table.dtype != np.float16:
        raise ValueError('Unexpected shared table ABI')
    table_sha = file_hash(table_path)
    # One GPU allocation, reused across all four cases.
    gtable = torch.from_numpy(np.array(table, copy=True)).cuda()
    for case in args.cases:
        name, idx, residual, weight, outputs = CASES[case]
        kernel = getattr(mod, name)
        dims, _ = abi(case)
        dst = base / f'case_{case}'
        dst.mkdir(exist_ok=True)
        rng = np.random.default_rng(2026 + int(case))
        trials, distinct = [], False
        for trial in range(args.rounds):
            t = trial % 6
            ids = rng.integers(0, VOCAB, size=ROWS, dtype=np.int64)
            if t == 1:
                ids[:6] = [0, VOCAB-1, 0, VOCAB-1, 2, 1]
            elif t == 2:
                ids[:] = VOCAB-1
            elif t == 3:
                ids[:] = 2
            elif t == 4:
                ids[:] = 1
            elif t == 5:
                ids = np.linspace(0, VOCAB-1, ROWS, dtype=np.int64)[::-1].copy()
            scale = (0.1, 1., 3., 0.001, 0., 1.)[t]
            inputs = {idx: ids, idx+1: table,
                      weight: rng.normal(1., 0.3, size=WIDTH).astype(np.float16)}
            for i in residual:
                inputs[i] = (rng.normal(size=N) * scale * (1 + i * 0.2)).astype(np.float16)
            g = [gtable if i == idx+1 else torch.from_numpy(inputs[i].copy()).cuda()
                 for i in range(len(dims))]
            y = torch.full((N,), float('nan'), device=gtable.device, dtype=torch.float16)
            check_launch(case, g + [y])
            if trial == 0:
                negative_indices(ids)
                # Case 03 has an in-place residual input and an equally sized output.
                if case == '03':
                    for label in ('same pointer', 'shifted overlap'):
                        bad = list(g) + [y]
                        if label == 'same pointer':
                            bad[-1] = bad[0]
                        else:
                            backing = torch.empty(N+1, device=y.device, dtype=y.dtype)
                            bad[0], bad[-1] = backing[:-1], backing[1:]
                        try:
                            check_launch(case, bad)
                        except ValueError as exc:
                            if 'Overlapping byte ranges' not in str(exc):
                                raise
                            print(f'Alias guard negative test PASS ({label}): {exc}')
                        else:
                            raise AssertionError('Alias guard accepted overlapping buffers')
            expected = numpy_outputs(case, inputs)
            kernel.run(*g, y, ROWS, WIDTH, stream=torch.cuda.current_stream(y.device).cuda_stream)
            torch.cuda.synchronize(y.device)
            gpu = [g[0].cpu().numpy().copy(), y.cpu().numpy().copy()] if len(outputs)==2 else [y.cpu().numpy().copy()]
            for i in inputs:
                if i != idx+1 and i not in outputs:
                    if not np.array_equal(g[i].cpu().numpy(), inputs[i]):
                        raise AssertionError(f'Read-only arg{i} changed')
            stats = {str(a): measure(x, e) for a, x, e in zip(outputs, gpu, expected)}
            if len(outputs)==2:
                distinct |= bool(measure(gpu[0], gpu[1])['outside_tolerance'])
            print(f'case_{case} trial {trial} GPU vs NumPy: {json.dumps(stats)}', flush=True)
            if any(s['outside_tolerance'] for s in stats.values()):
                raise AssertionError('GPU reference outside tolerance')
            payload = {f'arg{i}': x for i,x in inputs.items() if i!=idx+1}
            for a, x, e in zip(outputs, gpu, expected):
                payload[f'gpu{a}'], payload[f'numpy{a}'] = x,e
            np.savez(dst / f'trial_{trial:02d}.npz', **payload)
            trials.append(stats)
        if len(outputs)==2 and not distinct:
            raise AssertionError('Output mapping test not discriminative')
        write_json(dst / 'reference.json', {'rounds': args.rounds, 'table_sha256': table_sha,
                   'wrapper_sha256': file_hash(wrapper_path(args)), 'trials': trials,
                   'bounds_guard': 'PASS', 'alias_guard': 'PASS', 'output_args': outputs})
        print(f'case_{case}: GPU reference PASS', flush=True)


def verify(args):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    base = args.out / 'reference'
    table_path = base / 'embedding_table.npy'
    table = np.load(table_path, mmap_mode='r', allow_pickle=False)
    table_sha = file_hash(table_path)
    for case in args.cases:
        _, idx, _, _, outputs = CASES[case]
        dims, _ = abi(case)
        dst = args.out / 'direct' / f'case_{case}'
        ref = base / f'case_{case}'
        (dst / 'validation.json').unlink(missing_ok=True)
        reference_meta = json.loads((ref / 'reference.json').read_text())
        if reference_meta['rounds'] != args.rounds or reference_meta['table_sha256'] != table_sha:
            raise ValueError('Stale reference or table')
        model = dst / 'model.tflite'
        exported = json.loads((dst / 'export.json').read_text())
        if (exported['model_sha256'] != file_hash(model) or
                exported['source_sha256'] != sha(src_ir(args, case).read_text().encode())):
            raise ValueError('Stale model or IR')
        if (exported.get('legalization') != 'fp16-i16-bitcast-gather' or
                exported.get('legalized_sha256') != file_hash(dst / 'export.mlir')):
            raise ValueError('Missing or stale bitcast export; run export again')
        interpreter = Interpreter(model_path=str(model), num_threads=1)
        interpreter.allocate_tensors()
        ins, outs = interpreter.get_input_details(), interpreter.get_output_details()
        names = [f'arg{i}' for i in range(len(dims))]
        print(f'case_{case}: inputs {[(d["name"], str(d["dtype"])) for d in ins]}', flush=True)
        print(f'case_{case}: outputs {[d["name"] for d in outs]}', flush=True)
        if [d['name'] for d in ins] != names or len(outs) != len(outputs):
            raise ValueError('Unexpected FlatBuffer ABI; inspect before proceeding')
        for d, (n, ty) in zip(ins + outs, dims + [(N,'f16')]*len(outputs)):
            if tuple(d['shape']) != (n,) or d['dtype'] != (np.int64 if ty=='i64' else np.float16):
                raise ValueError(f'Unexpected shape/dtype: {d}')
        # The table is unchanged across trials; set once per interpreter.
        interpreter.set_tensor(ins[idx+1]['index'], table)
        trials = []
        for trial in range(args.rounds):
            with np.load(ref / f'trial_{trial:02d}.npz', allow_pickle=False) as data:
                check_indices(data[f'arg{idx}'])
                for i,d in enumerate(ins):
                    if i != idx+1:
                        interpreter.set_tensor(d['index'], data[f'arg{i}'])
                interpreter.invoke()
                stats = {}
                for a,d in zip(outputs, outs):
                    got = interpreter.get_tensor(d['index'])
                    stats[str(a)] = {'gpu': measure(got, data[f'gpu{a}']),
                                     'numpy': measure(got, data[f'numpy{a}'])}
                print(f'case_{case} trial {trial}: {json.dumps(stats)}', flush=True)
                if any(s['outside_tolerance'] for v in stats.values() for s in v.values()):
                    raise AssertionError('LiteRT result outside tolerance')
                trials.append(stats)
        write_json(dst / 'validation.json', {'status':'PASS', 'atol':ATOL, 'rtol':RTOL,
                   'model_sha256':exported['model_sha256'], 'table_sha256':table_sha,
                   'legalization':exported['legalization'],
                   'legalized_sha256':exported['legalized_sha256'],
                   'output_args':outputs, 'trials':trials})
        del interpreter
        print(f'case_{case}: numerical PASS ({args.rounds} trials, {len(outputs)} outputs)', flush=True)


def calls(args):
    path = wrapper_path(args)
    source = path.read_text()
    tree = ast.parse(source)
    for case in args.cases:
        name = CASES[case][0]
        hits = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute) and n.func.attr=='run'
                       and isinstance(n.func.value, ast.Name) and n.func.value.id==name),
                      key=lambda n:n.lineno)
        print(f'case_{case}: {len(hits)} static launch sites')
        for n in hits:
            print(f'Line {n.lineno}: {ast.get_source_segment(source,n)}')
        if not hits:
            raise ValueError('No matching launch sites')
    print('Static call listing only; actual wrapper contracts not yet proven.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['export','reference','verify','calls'])
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    p.add_argument('--rounds', type=int, default=6)
    p.add_argument('--out', type=Path, default=ROOT/'results/embedding_litert')
    p.add_argument('--ir-dir', type=Path, default=ROOT/'results/embedding_recovery_test')
    p.add_argument('--wrapper', type=Path)
    args = p.parse_args()
    if args.rounds < 1:
        p.error('--rounds must be positive')
    try:
        globals()[args.stage](args)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
