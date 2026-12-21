#!/usr/bin/env python3
"""E9.10: test distinct, unmodified vLLM kernel functions through E9.
Run with the existing Triton CPU venv in e9-tile-lowering. No vLLM import.
Each case stops at its first failed stage; all cases get attempted.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback

import numpy as np
import torch
import triton
from capture_scaled_launch import capture

CASES = {
    'awq': ('model_executor/layers/quantization/awq_triton.py', 'awq_dequantize_kernel'),
    'logsoftmax': ('model_executor/determinism/batch_invariant.py', '_log_softmax_kernel'),
}


def extract_kernel(root, case, out):
    rel, name = CASES[case]
    path = root / rel
    raw = path.read_bytes()
    source = raw.decode('utf-8')
    fn, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    start = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
    text = 'import triton\nimport triton.language as tl\n\n' + ''.join(source.splitlines(keepends=True)[start-1:fn.end_lineno]) + '\n'
    dst = out / 'original_kernel.py'
    dst.write_text(text)
    got, = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)]
    if ast.dump(fn) != ast.dump(got):
        raise ValueError('extracted function differs from source')
    module_name = f'e9_probe_{case}'
    spec = importlib.util.spec_from_file_location(module_name, dst)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    print('Source:', path, 'AST identical: True', flush=True)
    return getattr(module, name), {'source_file': str(path), 'source_file_sha256': hashlib.sha256(raw).hexdigest(), 'function_ast_identical': True}


def pack_awq(x):
    # vLLM reverse AWQ order: logical column i occupies nibble order[i].
    order = np.array([0, 4, 1, 5, 2, 6, 3, 7], dtype=np.uint64)
    words = (x.reshape(x.shape[0], -1, 8).astype(np.uint64) << (4 * order)).sum(axis=-1, dtype=np.uint64)
    return words.astype(np.uint32).view(np.int32)


def make_case(case):
    rng = np.random.default_rng(42)
    if case == 'awq':
        rows, cols, group = 256, 512, 32
        bx, by = 32, 32
        q = rng.integers(0, 16, (rows, cols), dtype=np.int32)
        z = rng.integers(0, 16, (rows // group, cols), dtype=np.int32)
        scales = (rng.integers(1, 17, (rows // group, cols)).astype(np.float32) / 128).astype(np.float16)
        qw, zw, sc = map(torch.from_numpy, (pack_awq(q), pack_awq(z), scales))
        result = torch.empty((rows, cols), dtype=torch.float16)
        ref = ((q - np.repeat(z, group, axis=0)).astype(np.float32) * np.repeat(scales.astype(np.float32), group, axis=0)).astype(np.float16)
        grid = (triton.cdiv(cols // 8, bx), triton.cdiv(rows, by))
        args = (qw, sc, zw, group, result, cols // 8, rows)
        kwargs = dict(BLOCK_SIZE_X=bx, BLOCK_SIZE_Y=by)
        return grid, args, kwargs, result, ref, 'result_ptr', 1e-3, 1e-3
    rows, cols, block = 64, 2048, 1024
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    data = torch.from_numpy(x)
    result = torch.empty_like(data)
    # Independent FP64 reference.
    xd = x.astype(np.float64)
    shifted = xd - xd.max(axis=1, keepdims=True)
    ref = (shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))).astype(np.float32)
    return (rows,), (data, result, data.stride(0), result.stride(0), cols), dict(BLOCK_SIZE=block), result, ref, 'output_ptr', 1e-4, 1e-4


def verify(actual, ref, rtol, atol, label):
    if actual.shape != ref.shape or actual.dtype != ref.dtype:
        raise ValueError(f'{label}: shape/dtype mismatch: {actual.shape} {actual.dtype} vs {ref.shape} {ref.dtype}')
    err = np.abs(actual.astype(np.float64) - ref.astype(np.float64))
    ok = np.isfinite(actual).all() and np.allclose(actual, ref, rtol=rtol, atol=atol)
    print(f'{label}: shape={actual.shape} dtype={actual.dtype} max_error={err.max():.9g} mean_error={err.mean():.9g} correct={bool(ok)}', flush=True)
    if not ok:
        raise ValueError(f'{label}: numerical mismatch')


def command(out, stage, cmd, timeout=120):
    print(f'=== {stage} ===', flush=True)
    log = out / (stage + '.log')
    with log.open('w') as f:
        try:
            rc = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 124
            f.write('\nTIMEOUT\n')
    content = log.read_text(errors='replace')
    if content:
        print(content, end='' if content.endswith('\n') else '\n', flush=True)
    if rc:
        raise RuntimeError(f'{stage}: exit {rc}; log={log}')


def run_case(a, case):
    out = (a.output / case).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Never mistake stale downstream artifacts for a fresh success.
    for name in ('captured.ttir','launch.json','annotated.ttir','annotation_report.json','01_structured.mlir','02_midopt.mlir','03_unstructured.mlir','04_linalg.mlir','05_tile.mlir','06_flow.mlir','model.vmfb','result.npy','status.json'):
        (out / name).unlink(missing_ok=True)
    stage = 'capture'
    try:
        print(f'\n=== {case}: {stage} ===', flush=True)
        kernel, provenance = extract_kernel(a.vllm_root, case, out)
        grid, args, kwargs, result, ref, output_name, rtol, atol = make_case(case)
        options = {'num_cpu_threads': 8}
        meta = capture(kernel, grid, args, kwargs, options)
        meta.update(provenance)
        # Save argument data before the launch, in TTIR-source argument order.
        for arg, record in zip(args, meta['arguments']):
            if isinstance(arg, torch.Tensor) and record['name'] != output_name:
                np.save(out / (record['name'] + '.npy'), arg.numpy())
        np.save(out / 'reference.npy', ref)
        compiled = kernel[grid](*args, **kwargs, **options)
        ttir = compiled.asm['ttir']
        meta['ttir_sha256'] = hashlib.sha256(ttir.encode()).hexdigest()
        meta['triton_version'] = triton.__version__
        (out / 'captured.ttir').write_text(ttir)
        (out / 'launch.json').write_text(json.dumps(meta, indent=2) + '\n')
        print('Grid:', meta['grid'], flush=True)
        verify(result.numpy(), ref, rtol, atol, 'Triton CPU')
        stage = 'annotation'
        command(out, stage, [sys.executable, a.annotator, out/'captured.ttir', out/'launch.json', '-o', out/'annotated.ttir', '--report', out/'annotation_report.json'])
        report = json.loads((out/'annotation_report.json').read_text())
        opt = a.shared_opt
        for stage, src, dest, flags in [
            ('structured', 'annotated.ttir','01_structured.mlir',['--triton-to-structured']),
            ('midopt','01_structured.mlir','02_midopt.mlir',['--canonicalize','--cse']),
            ('unstructured','02_midopt.mlir','03_unstructured.mlir',['--triton-to-unstructured']),
            ('linalg','03_unstructured.mlir','04_linalg.mlir',['--triton-arith-to-linalg=pids-to-func-args=false tt-to-func-func=false']),
            ('tile','04_linalg.mlir','05_tile.mlir',[f'--tile-access-analysis=nonnull-arg={report["nonnull_arg"]} rewrite-tile=true','--canonicalize','--cse','--tile-int-accumulation','--remove-dead-values','--canonicalize','--cse']),
        ]:
            command(out, stage, [opt, out/src, *flags, '--verify-each', '-o', out/dest])
        stage = 'flow'
        command(out, stage, [sys.executable, a.adapter, out/'05_tile.mlir','--entry','run_kernel','-o',out/'06_flow.mlir'])
        # Read actual ABI emitted by the existing tile pass, not kernel-specific ordering.
        tile = (out/'05_tile.mlir').read_text()
        input_match = re.search(r'tts\.tile_input_args\s*=\s*array<i64:\s*([0-9, ]+)>',tile)
        output_match = re.search(r'tts\.tile_output_arg\s*=\s*(\d+)\s*:\s*i64',tile)
        if not input_match or not output_match:
            raise ValueError('missing tile ABI metadata')
        names = {m['ttir_arg_index']:m['name'] for m in report['argument_mapping']}
        inputs = [names[int(i)] for i in input_match[1].split(',')]
        if names[int(output_match[1])] != output_name:
            raise ValueError('unexpected output ABI mapping')
        files = [out/(name+'.npy') for name in inputs]
        if not all(p.is_file() for p in files):
            raise ValueError('missing runtime input file')
        stage = 'iree_compile'
        command(out,stage,[a.iree_bin/'iree-compile',out/'06_flow.mlir','--iree-hal-target-backends=llvm-cpu','--iree-llvmcpu-target-cpu=host','--iree-opt-level=O2','--iree-opt-data-tiling=false','--iree-llvmcpu-disable-distribution=true','-o',out/'model.vmfb'])
        stage = 'iree_run'
        command(out,stage,[a.iree_bin/'iree-run-module',f'--module={out/"model.vmfb"}','--device=local-task','--task_topology_group_count=8','--function=run_kernel',*[f'--input=@{p}' for p in files],f'--output=@{out/"result.npy"}'],60)
        stage = 'correctness'
        verify(np.load(out/'result.npy',allow_pickle=False),ref,rtol,atol,'IREE')
        status = {'case':case,'status':'PASS','stage':'correctness'}
    except Exception as exc:
        traceback.print_exc()
        status = {'case':case,'status':'FAIL','stage':stage,'error':str(exc)}
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print('RESULT:',json.dumps(status),flush=True)
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vllm-root',type=Path,required=True,help='installed vllm package directory')
    p.add_argument('--shared-opt',type=Path,required=True)
    p.add_argument('--iree-bin',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('kernel_probe'))
    p.add_argument('--annotator',type=Path,default=Path('annotate_captured_ttir_v2.py'))
    p.add_argument('--adapter',type=Path,default=Path('tile_to_iree.py'))
    p.add_argument('--case',choices=['all',*CASES],default='all')
    a=p.parse_args()
    for x in ('vllm_root','shared_opt','iree_bin','output','annotator','adapter'):
        setattr(a,x,getattr(a,x).resolve())
    triton.runtime.driver.set_active_to_cpu()
    torch.set_num_threads(8)
    results=[run_case(a,c) for c in (CASES if a.case=='all' else [a.case])]
    print('\n=== Summary ===',flush=True)
    for r in results: print(json.dumps(r),flush=True)
    return int(any(r['status']!='PASS' for r in results))

if __name__=='__main__':
    sys.exit(main())
