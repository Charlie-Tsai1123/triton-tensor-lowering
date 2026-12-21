#!/usr/bin/env python3
"""Quick E9 comparison; run in Triton CPU venv from e9-tile-lowering."""
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent
IREE = ROOT.parent / '.venv-iree/bin/iree-benchmark-module'
GEMM_SOURCE = ROOT.parent / 'e7-scaled-gemm/diagnose_scale_load/vllm_scaled_kernel.py'
GEMM_FILES = dict(zip(('a_ptr','b_ptr','scale_a_ptr','scale_b_ptr','bias_ptr'), ('i8_A.npy','i8_B.npy','i8_SA.npy','i8_SB.npy','i8_Bias.npy')))
CASES = [
    ('gemm_1024', 'capture_i8', '../e7-scaled-gemm', 'scaled_i8_flow_clean.vmfb'),
    ('gemm_rect', 'generality/rect', 'generality/data_rect', 'generality/rect/model.vmfb'),
    ('gemm_small_k', 'generality/small_k', 'generality/data_small_k', 'generality/small_k/model.vmfb'),
    ('gemm_tile64', 'generality/different_tile', 'generality/data_small_k', 'generality/different_tile/model.vmfb'),
    ('awq_large', 'kernel_probe_v2/awq', 'kernel_probe_v2/awq', 'kernel_probe_v2/awq/model_stack128k.vmfb'),
    ('awq_small', 'kernel_probe_small_tile/awq', 'kernel_probe_small_tile/awq', 'kernel_probe_small_tile/awq/model.vmfb'),
]

def load_kernel(path, name, label):
    modname = 'e9_bench_' + label
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, name)

def triton_bench(label, capture, data, is_gemm):
    meta = json.loads((capture / 'launch.json').read_text())
    kernel = load_kernel(GEMM_SOURCE if is_gemm else capture / 'original_kernel.py', meta['kernel'], label)
    actual_hash = hashlib.sha256(inspect.getsource(kernel.fn).encode()).hexdigest()
    if actual_hash != meta['kernel_source_sha256']:
        raise ValueError('kernel source differs from captured launch')
    ref = np.load(data / ('i8_Ref.npy' if is_gemm else 'reference.npy'), allow_pickle=False)
    output_name = 'c_ptr' if is_gemm else 'result_ptr'
    files = GEMM_FILES if is_gemm else {n:n+'.npy' for n in ('qweight_ptr','scales_ptr','zeros_ptr')}
    args = {}
    for rec in meta['arguments']:
        name = rec['name']
        if rec['kind'] == 'tensor':
            a = np.empty_like(ref) if name == output_name else np.load(data / files[name], allow_pickle=False)
            t = torch.from_numpy(a)
            if list(t.shape) != rec['shape'] or list(t.stride()) != rec['strides'] or str(t.dtype) != rec['dtype']:
                raise ValueError(f'captured tensor metadata mismatch: {name}')
            args[name] = t
        elif rec['kind'] == 'constexpr':
            args[name] = getattr(tl, rec['value'])
        else:
            args[name] = rec['value']
    # The captures use positional runtime args and keyword constexpr args.
    pos = [args[r['name']] for r in meta['arguments'] if not r['constexpr']]
    kw = {r['name']: args[r['name']] for r in meta['arguments'] if r['constexpr']}
    grid = tuple(meta['grid'])
    options = dict(meta['backend_options'])
    if options.get('num_cpu_threads') != 8:
        raise ValueError('expected eight Triton CPU threads')
    launch = kernel[grid]
    def run():
        launch(*pos, **kw, **options)
    run()  # JIT, excluded from timing
    out = args[output_name].numpy()
    tol = 1e-4 if is_gemm else 1e-3
    if not np.isfinite(out).all() or not np.allclose(out, ref, rtol=tol, atol=tol):
        raise ValueError('Triton correctness failed')
    for _ in range(10): run()
    t = time.perf_counter()
    for _ in range(10): run()
    estimate = max((time.perf_counter()-t)/10, 1e-7)
    n = max(10, min(100000, math.ceil(0.25/estimate)))
    samples = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(n): run()
        samples.append((time.perf_counter()-t)*1000/n)
    print('Triton CPU batch means (ms):', [round(x,6) for x in samples], flush=True)
    return statistics.median(samples)

def iree_bench(label, data, module, is_gemm, logs):
    names = list(GEMM_FILES.values()) if is_gemm else ['qweight_ptr.npy','scales_ptr.npy','zeros_ptr.npy']
    cmd = [str(IREE), f'--module={module}', '--device=local-task', '--task_topology_group_count=8', '--task_worker_stack_size=1048576', '--function='+('scaled_mm' if is_gemm else 'run_kernel'), *[f'--input=@{data/n}' for n in names], '--benchmark_min_time=0.25s', '--benchmark_repetitions=3']
    log = logs / (label + '_iree.log')
    with log.open('w') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=60, check=True)
    text = log.read_text()
    for line in text.splitlines():
        if 'real_time_median' in line: print(line, flush=True)
    m = re.search(r'^\S*real_time_median\s+([\d.]+)\s+(ns|us|µs|ms|s)\b', text, re.M)
    if not m:
        raise ValueError(f'cannot parse IREE median, see {log}')
    return float(m[1])*{'ns':1e-6,'us':1e-3,'µs':1e-3,'ms':1,'s':1000}[m[2]]

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--triton-only':
        label = sys.argv[2]
        _, capture, data, _ = next(c for c in CASES if c[0] == label)
        triton.runtime.driver.set_active_to_cpu()
        torch.set_num_threads(8)
        t = triton_bench(label, (ROOT/capture).resolve(), (ROOT/data).resolve(), label.startswith('gemm'))
        print(f'TRITON_MEDIAN_MS={t:.12g}', flush=True)
        return 0
    logs = ROOT / 'e9_benchmark_results'
    logs.mkdir(exist_ok=True)
    results = []
    for label, capture, data, module in CASES:
        print(f'\n=== {label} ===', flush=True)
        try:
            capture, data, module = [(ROOT / p).resolve() for p in (capture,data,module)]
            if not module.is_file(): raise FileNotFoundError(module)
            is_gemm = label.startswith('gemm')
            # Separate process so Triton worker threads cannot compete with IREE.
            log = logs / (label + '_triton.log')
            with log.open('w') as f:
                subprocess.run([sys.executable, str(Path(__file__).resolve()), '--triton-only', label], stdout=f, stderr=subprocess.STDOUT, timeout=90, check=True)
            text = log.read_text()
            for line in text.splitlines():
                if 'batch means' in line: print(line, flush=True)
            m = re.search(r'^TRITON_MEDIAN_MS=([0-9.eE+-]+)$', text, re.M)
            if not m: raise ValueError(f'missing Triton median, see {log}')
            t = float(m[1])
            i = iree_bench(label,data,module,is_gemm,logs)
            r = dict(case=label,triton_cpu_ms=t,iree_ms=i,speedup=t/i,status='PASS')
            print(f'Triton CPU {t:.6f} ms | IREE {i:.6f} ms | speedup {t/i:.3f}x',flush=True)
        except Exception as e:
            r = dict(case=label,triton_cpu_ms='',iree_ms='',speedup='',status=f'FAIL: {e}')
            print(r['status'],flush=True)
        results.append(r)
        with (logs/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(r)); w.writeheader(); w.writerows(results)
    print('\n=== SUMMARY ===',flush=True)
    print((logs/'summary.csv').read_text(),end='',flush=True)
    return int(any(r['status']!='PASS' for r in results))

if __name__ == '__main__':
    sys.exit(main())
