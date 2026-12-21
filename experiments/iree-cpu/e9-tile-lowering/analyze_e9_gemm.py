#!/usr/bin/env python3
"""E9 controlled source ablation + IREE codegen artifacts. Run from E9 directory."""
import argparse, ast, csv, hashlib, inspect, json, math, os, re, shutil, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl
from benchmark_e9_success import load_kernel, iree_bench, GEMM_FILES

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'e7-scaled-gemm'
OUT = ROOT / 'e9_codegen_analysis'
IREE = ROOT.parent / '.venv-iree/bin'
VARIANTS = ('A_i64_original', 'B_i32_original', 'C_i64_1dscale', 'D_i32_1dscale')
SCALE_EDITS = [('tl.load(scale_a_ptrs[:, None], masks_scale_a)', 'tl.load(scale_a_ptrs, masks_scale_am)[:, None]'), ('tl.load(scale_b_ptrs[:, None], masks_scale_b)', 'tl.load(scale_b_ptrs, masks_scale_bn)[:, None]')]

def func_ast(s):
    return ast.dump(next(n for n in ast.parse(s).body if isinstance(n, ast.FunctionDef) and n.name == 'scaled_mm_kernel'))

def sources(s):
    assert s.count('.to(tl.int64)') == 7, 'unexpected original index source'
    i32 = s.replace('.to(tl.int64)', '.to(tl.int32)')
    def scales(t):
        for a,b in SCALE_EDITS:
            assert t.count(a) == 1, a
            t = t.replace(a,b)
        return t
    return [s, i32, scales(s), scales(i32)]

def prepare():
    orig = (DATA/'vllm_scaled_kernel.py').read_text()
    diag = (DATA/'diagnose_scale_load/vllm_scaled_kernel.py').read_text()
    texts = sources(orig)
    assert func_ast(texts[-1]) == func_ast(diag), 'unexpected diagnostic AST difference'
    texts[-1] = diag # use exactly the captured source including comments
    for label,s in zip(VARIANTS,texts):
        p = OUT/label
        p.mkdir(parents=True,exist_ok=True)
        (p/'kernel.py').write_text(s)
    (OUT/'input_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*(DATA/n for n in GEMM_FILES.values()),DATA/'i8_Ref.npy']},indent=2))
    print('Verified D AST matches two edits to A',flush=True)

def disassemble(p):
    if not shutil.which('objdump'): return
    with p.open('rb') as f:
        if f.read(4) != b'\x7fELF': return
    with p.with_suffix(p.suffix+'.disasm').open('w') as f:
        subprocess.run(['objdump','-d','-M','intel',str(p)],stdout=f,stderr=subprocess.STDOUT,check=False)

def child(label):
    triton.runtime.driver.set_active_to_cpu()
    torch.set_num_threads(8)
    p=OUT/label
    kernel=load_kernel(p/'kernel.py','scaled_mm_kernel',label)
    meta=json.loads((ROOT/'capture_i8/launch.json').read_text())
    source_hash=hashlib.sha256(inspect.getsource(kernel.fn).encode()).hexdigest()
    if label==VARIANTS[-1]: assert source_hash==meta['kernel_source_sha256']
    ref=np.load(DATA/'i8_Ref.npy',allow_pickle=False)
    args={}
    for r in meta['arguments']:
        n=r['name']
        if r['kind']=='tensor':
            a=np.empty_like(ref) if n=='c_ptr' else np.load(DATA/GEMM_FILES[n],allow_pickle=False)
            t=torch.from_numpy(a)
            assert (list(t.shape),list(t.stride()),str(t.dtype))==(r['shape'],r['strides'],r['dtype']),n
            args[n]=t
        elif r['kind']=='constexpr': args[n]=getattr(tl,r['value'])
        else: args[n]=r['value']
    pos=[args[r['name']] for r in meta['arguments'] if not r['constexpr']]
    kw={r['name']:args[r['name']] for r in meta['arguments'] if r['constexpr']}
    opts=meta['backend_options']; assert opts['num_cpu_threads']==8
    launch=kernel[tuple(meta['grid'])]
    def run(): return launch(*pos,**kw,**opts)
    compiled=run()
    out=args['c_ptr'].numpy()
    assert np.isfinite(out).all() and np.allclose(out,ref,rtol=1e-4,atol=1e-4)
    keys=list(compiled.asm.keys())
    print('asm keys:',keys,flush=True)
    for key in keys:
        value=compiled.asm[key]
        filename=p/('kernel.'+re.sub(r'[^a-zA-Z0-9_.-]','_',str(key)))
        if isinstance(value,str): filename.write_text(value)
        elif isinstance(value,(bytes,bytearray,memoryview)):
            filename.write_bytes(bytes(value)); disassemble(filename)
    (p/'compile_info.json').write_text(json.dumps({'source_sha256':source_hash,'triton_version':triton.__version__,'asm_keys':keys,'metadata':str(compiled.metadata),'affinity':sorted(os.sched_getaffinity(0)),'launch':meta['grid'],'options':opts},indent=2))
    for _ in range(10): run()
    t=time.perf_counter()
    for _ in range(10): run()
    n=max(10,min(100000,math.ceil(.5/max((time.perf_counter()-t)/10,1e-7))))
    samples=[]
    for _ in range(5):
        t=time.perf_counter()
        for _ in range(n): run()
        samples.append((time.perf_counter()-t)*1000/n)
    print('max_error=',np.max(np.abs(out-ref)), 'batch_ms=',samples,flush=True)
    print(f'MEDIAN_MS={statistics.median(samples):.12g}',flush=True)

def logged(cmd,log,timeout=180):
    with log.open('w') as f:
        print('COMMAND:', ' '.join(map(str,cmd)),file=f,flush=True)
        subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,timeout=timeout,check=True)
    return log.read_text()

def triton_cases(rows):
    prepare()
    for label in VARIANTS:
        p=OUT/label
        text=logged([sys.executable,__file__,'--child',label],p/'benchmark.log',timeout=180)
        print(label,text.split('asm keys:')[-1],flush=True)
        ms=float(re.search(r'^MEDIAN_MS=([\d.eE+-]+)$',text,re.M)[1])
        rows.append((label,ms))

def iree_cases(rows):
    for label,src,flags in [
        ('E_tile',ROOT/'capture_i8/06_flow.mlir',['--iree-opt-data-tiling=false','--iree-llvmcpu-disable-distribution=true']),
        ('W_whole_off',DATA/'scaled_i8.mlir',['--iree-opt-data-tiling=false']),
        ('W_whole_on',DATA/'scaled_i8.mlir',['--iree-opt-data-tiling=true'])]:
        p=OUT/label; p.mkdir(exist_ok=True)
        dump=p/'dump'; dump.mkdir(exist_ok=True)
        shutil.copyfile(src,p/'input.mlir')
        module=p/'model.vmfb'
        logged([IREE/'iree-compile',p/'input.mlir','--iree-hal-target-backends=llvm-cpu','--iree-llvmcpu-target-cpu=host','--iree-opt-level=O2',*flags,f'--iree-hal-dump-executable-files-to={dump}', '-o',module],p/'compile.log')
        for f in list(dump.rglob('*')):
            if f.is_file(): disassemble(f)
        logged([IREE/'iree-run-module',f'--module={module}','--device=local-task','--task_topology_group_count=8','--task_worker_stack_size=1048576','--function=scaled_mm',*[f'--input=@{DATA/n}' for n in GEMM_FILES.values()],f'--output=@{p}/result.npy'],p/'run.log',timeout=60)
        ref=np.load(DATA/'i8_Ref.npy',allow_pickle=False); out=np.load(p/'result.npy',allow_pickle=False)
        assert out.shape==ref.shape and out.dtype==ref.dtype and np.isfinite(out).all() and np.allclose(out,ref,rtol=1e-4,atol=1e-4),label
        print(label,'correct, max_error=',np.max(np.abs(out-ref)),flush=True)
        ms=iree_bench(label,DATA,module,True,p)
        rows.append((label,ms))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--child',choices=VARIANTS); ap.add_argument('--phase',choices=['triton','iree','all'],default='all'); a=ap.parse_args()
    if a.child: child(a.child); return
    OUT.mkdir(exist_ok=True)
    rows=[]
    # Keep existing results if the other phase has already run.
    result=OUT/'summary.csv'
    if result.exists() and a.phase!='all':
        with result.open() as f:
            rows=[(r['case'],float(r['median_ms'])) for r in csv.DictReader(f) if (r['case'] in VARIANTS)!=(a.phase=='triton')]
    try:
        if a.phase in ('triton','all'): triton_cases(rows)
        if a.phase in ('iree','all'): iree_cases(rows)
    finally:
        with result.open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['case','median_ms']); w.writerows(rows)
        print(result.read_text(),flush=True)
if __name__=='__main__': main()
