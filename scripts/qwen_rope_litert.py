#!/usr/bin/env python3
"""Validate recovered RoPE cases 07 and 15 against GPU and independent NumPy.
Export-only gather bitcast and select widening legalization; no changes to recovered compiler artifacts.
The shared original GPU launcher is not forced to a particular specialization.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import re
import sys

from qwen_rmsnorm_litert import direct_export, measure, ATOL, RTOL

ROOT = Path(__file__).resolve().parents[1]
KERNEL = 'triton_poi_fused__to_copy_add_bmm_cat_clone_expand_mul_neg_slice_transpose_unsqueeze_view_1'
N = 114688
CASES = {'07': 112, '15': 224}
INPUTS = ((N, 'f16'), (32, 'f32'), (16384, 'f16'))
TRIALS = ('random', 'zero_frequency', 'zero_inputs', 'position_sensitive',
          'signed_frequency', 'small_values', 'cancellation', 'large_values')

def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def adapt_ir(text, case):
    lines = text.strip().splitlines()
    require(lines[0].strip() == 'module {' and lines[-1].strip() == '}', 'Unexpected module')
    dims = INPUTS + ((N, 'f16'), (N, 'f16'))
    args = [rf'%arg{i}: tensor<{n}x{ty}>\s*\{{[^{{}}]*\}}' for i,(n,ty) in enumerate(dims)]
    args += [r'%arg5: i32\s*\{[^{}]*\}']
    ret = f'(tensor<{N}xf16>, tensor<{N}xf16>)'
    m = re.fullmatch(r'func\.func public @'+ re.escape(KERNEL) + r'\(' + ', '.join(args)
                     + r'\) -> '+re.escape(ret)+r' attributes \{([^{}]*)\} \{', lines[1].strip())
    require(m is not None, 'Unexpected recovered ABI')
    attrs = m[1]
    for attr in ('tts.assume_disjoint_args', 'tts.static_fusion_recovered',
                 'tts.output_args = array<i64: 3, 4>', f'tts.grid = array<i64: {CASES[case]}, 1, 1>'):
        require(attr in attrs, f'Missing {attr}')
    body = '\n'.join(lines[2:])
    require(not re.search(r'%arg[345]\b', body), 'Cannot remove live output or scalar argument')
    require(body.count('"stablehlo.gather"') == 5, 'Expected five flat gathers')
    lines[1] = '  func.func public @main(' + ', '.join(f'%arg{i}: tensor<{n}x{ty}>' for i,(n,ty) in enumerate(INPUTS)) + f') -> {ret} {{'
    return '\n'.join(lines)+'\n'


def legalize_gather(text):
    """Only rewrite exact flat FP16 gathers; share one bitcast per input.
    Preserve result SSA names, index values, masks, dimension numbers and math.
    Verify constant gather indices are in range before export.
    """
    import numpy as np
    ssa = r'%[\w.$-]+'
    pat = re.compile(rf'^(?P<indent>[ \t]*)(?P<result>{ssa}) = "stablehlo\.gather"\((?P<src>%arg[02]), (?P<idx>{ssa})\) (?P<attrs><\{{[^{{}}]*\}}>) : \(tensor<(?P<n>114688|16384)xf16>, tensor<114688x1xi32>\) -> tensor<114688xf16>[ \t]*$', re.M)
    ms = list(pat.finditer(text))
    require(len(ms) == 5 and text.count('"stablehlo.gather"') == 5, 'Unexpected gather form/count')
    attr = '<{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}>'
    seen = set()
    for j,m in enumerate(ms):
        src,n,idx = m['src'], int(m['n']),m['idx']
        require(n == (N if src == '%arg0' else 16384), 'Wrong gather source extent')
        require(m['attrs'] == attr, 'Unexpected gather dimensions')
        require(idx not in seen, 'Unexpected shared index map')
        seen.add(idx)
        c = re.search(rf'^[ \t]*{re.escape(idx)} = stablehlo\.constant dense<"0x([0-9a-fA-F]+)"> : tensor<114688x1xi32>[ \t]*$',text[:m.start()],re.M)
        require(c is not None, 'Gather index is not a captured static constant')
        indices = np.frombuffer(bytes.fromhex(c[1]),dtype='<i4')
        require(indices.shape == (N,) and np.all((indices>=0)&(indices<n)), 'Gather index outside source bounds')
    require(sum(m['src']=='%arg0' for m in ms)==2, 'Wrong Q/K gather count')
    require('%litert_rope_' not in text, 'Generated SSA name collision')
    pieces=[]; pos=0; emitted=set()
    for j,m in enumerate(ms):
        i,src,n = m['indent'],m['src'],m['n']
        bits = '%litert_rope_bits_'+src[1:]
        res = f'%litert_rope_gather_{j}'
        lines=[]
        if src not in emitted:
            lines.append(f'{i}{bits} = "stablehlo.bitcast_convert"({src}) : (tensor<{n}xf16>) -> tensor<{n}xi16>')
            emitted.add(src)
        lines += [f'{i}{res} = "stablehlo.gather"({bits}, {m["idx"]}) {m["attrs"]} : (tensor<{n}xi16>, tensor<114688x1xi32>) -> tensor<114688xi16>',
                  f'{i}{m["result"]} = "stablehlo.bitcast_convert"({res}) : (tensor<114688xi16>) -> tensor<114688xf16>']
        pieces += [text[pos:m.start()], '\n'.join(lines)]
        pos=m.end()
    return ''.join(pieces)+text[pos:]


def legalize_fp16_select(text):
    """Commute widening conversion through the four masked FP16 selects.

    Only accept a select of a gathered value and +0, with exactly one use,
    an immediately following f16->f32 convert. No floating arithmetic is moved.
    The selected f32 value is unchanged; no narrowing conversion is introduced.
    """
    ssa = r'%[\w.$-]+'
    f16, f32, pred = (f'tensor<{N}x{t}>' for t in ('f16','f32','i1'))
    pat = re.compile(
        rf'^(?P<i>[ \t]*)(?P<sel>{ssa}) = stablehlo\.select (?P<mask>{ssa}), (?P<yes>{ssa}), (?P<zero>{ssa}) : {re.escape(pred)}, {re.escape(f16)}[ \t]*\n'
        rf'[ \t]*(?P<out>{ssa}) = stablehlo\.convert (?P=sel) : \({re.escape(f16)}\) -> {re.escape(f32)}[ \t]*$', re.M)
    matches = list(pat.finditer(text))
    require(len(matches)==4, 'Expected four masked FP16 selects followed by widening conversion')
    require('%litert_rope_select_' not in text, 'Generated select SSA name collision')
    fp16_selects = [l for l in text.splitlines() if 'stablehlo.select ' in l and f16 in l]
    require(len(fp16_selects)==4, 'Unexpected FP16 select count')
    zero = matches[0]['zero']
    require(re.search(rf'^[ \t]*{re.escape(zero)} = stablehlo\.constant dense<0\.000000e\+00> : {re.escape(f16)}[ \t]*$',text,re.M), 'Expected positive-zero FP16 fallback')
    for m in matches:
        require(m['zero']==zero, 'Unexpected masked fallback')
        require(len(re.findall(re.escape(m['sel'])+r'(?![\w.$-])',text))==2, 'Masked FP16 select has another use')
        require(re.search(rf'^[ \t]*{re.escape(m["yes"])} = "stablehlo\.bitcast_convert"\(%litert_rope_gather_\d+\) : \(tensor<{N}xi16>\) -> {re.escape(f16)}[ \t]*$',text[:m.start()],re.M), 'Expected restored FP16 gather value')
    pieces=[]; pos=0
    for j,m in enumerate(matches):
        i=m['i']; wide=f'%litert_rope_select_value_{j}'
        z='%litert_rope_select_zero'
        lines=[]
        if j==0:
            lines.append(f'{i}{z} = stablehlo.convert {zero} : ({f16}) -> {f32}')
        lines.extend([f'{i}{wide} = stablehlo.convert {m["yes"]} : ({f16}) -> {f32}',
                      f'{i}{m["out"]} = stablehlo.select {m["mask"]}, {wide}, {z} : {pred}, {f32}'])
        pieces.extend([text[pos:m.start()], '\n'.join(lines)])
        pos=m.end()
    result=''.join(pieces)+text[pos:]
    require(not any('stablehlo.select ' in l and f16 in l for l in result.splitlines()), 'Residual FP16 select')
    return result


def ir_path(a, case):
    return a.ir_dir/f'case_{case}'/'09_stablehlo.mlir'


def export(a):
    for case in a.cases:
        d=a.out/'direct'/f'case_{case}'
        d.mkdir(parents=True, exist_ok=True)
        for name in ('export.json','validation.json','model.tflite','converted_tfl.mlir','pre_legalization.mlir','export.mlir','error.log'):
            (d/name).unlink(missing_ok=True)
        try:
            original=ir_path(a,case).read_text()
            adapted=adapt_ir(original,case)
            legalized=legalize_fp16_select(legalize_gather(adapted))
            (d/'pre_legalization.mlir').write_text(adapted)
            (d/'export.mlir').write_text(legalized)
            data=direct_export(legalized,d)
            require(data[4:8]==b'TFL3','Invalid FlatBuffer')
            converted=(d/'converted_tfl.mlir').read_text()
            # Reject residual StableHLO gathers (the runtime may lack them).
            require(not re.search(r'\b(?:stablehlo[._]gather|vhlo\.gather_v\d+)\b',converted), 'Residual StableHLO gather')
            (d/'model.tflite').write_bytes(data)
            write_json(d/'export.json',dict(status='PASS',case=case,bytes=len(data),original_sha256=sha(original.encode()),adapted_sha256=sha(adapted.encode()),legalized_sha256=sha(legalized.encode()),model_sha256=sha(data),output_args=[3,4],legalization='five flat FP16 gathers via shared INT16 input bitcasts; four masked selects widened to FP32 before selection'))
            print(f'case_{case}: bitcast + select widening direct export PASS ({len(data)} bytes)',flush=True)
        except Exception as e:
            (d/'error.log').write_text(str(e)+'\n')
            write_json(d/'export.json',dict(status='FAIL',case=case,error=str(e)))
            raise


def inputs(i):
    import numpy as np
    rng=np.random.default_rng(20261206+i)
    q=rng.normal(0,.5,N).astype(np.float16)
    k=rng.normal(0,.5,16384).astype(np.float16)
    f=np.exp(-np.log(10000.)*np.arange(32)/32).astype(np.float32)
    if i==1: f[:]=0
    elif i==2: q[:]=0; k[:]=0
    elif i==3:
        q=(np.arange(N)%97/48-1).astype(np.float16)
        k=(np.arange(16384)%71/35-1).astype(np.float16)
        f=np.linspace(.003,1.2,32,dtype=np.float32)
    elif i==4: f=rng.uniform(-1,1,32).astype(np.float32)
    elif i==5: q=(q*np.float16(.001)).astype(np.float16); k=(k*np.float16(.001)).astype(np.float16)
    elif i==6:
        q=q.reshape(-1,64); q[:,32:]=q[:,:32]; q=q.reshape(-1)
        k=k.reshape(-1,64); k[:,32:]=k[:,:32]; k=k.reshape(-1)
        f[:]=np.float32(np.pi/4)
    elif i==7: q=(q*np.float16(8)).astype(np.float16); k=(k*np.float16(8)).astype(np.float16)
    return q,f,k


def numpy_reference(q,f,k):
    """Independent shaped RoPE, not a replay of the recovered gather arrays."""
    import numpy as np
    angle=np.arange(128,dtype=np.float32)[:,None]*f[None,:]
    angle=np.concatenate((angle,angle),axis=1)[:,None,:]
    cs,sn=np.cos(angle),np.sin(angle)
    def rotate(x):
        x=x.astype(np.float32)
        half=np.concatenate((-x[...,32:],x[...,:32]),axis=-1)
        return (x*cs+half*sn).astype(np.float16)
    qo=rotate(q.reshape(128,14,64)).transpose(1,0,2).copy().reshape(-1)
    ko=rotate(k.reshape(128,2,64)).transpose(1,0,2)[:,None,:,:]
    ko=np.broadcast_to(ko,(2,7,128,64)).copy().reshape(-1)
    return qo,ko


def check_buffers(buf):
    import torch
    specs=((N,torch.float16),(32,torch.float32),(16384,torch.float16),(N,torch.float16),(N,torch.float16))
    require(len(buf)==5,'Wrong pointer count')
    spans=[]
    for t,(n,dt) in zip(buf,specs):
        require(t.is_cuda and t.dtype==dt and t.numel()==n and t.is_contiguous() and t.device==buf[0].device,'Invalid pointer ABI')
        spans.append((t.data_ptr(),t.data_ptr()+n*t.element_size()))
    for (i,x),(j,y) in itertools.combinations(enumerate(spans),2):
        require(not(x[0]<y[1] and y[0]<x[1]),f'Overlapping byte ranges: arg{i}, arg{j}')


def reference(a):
    import numpy as np
    import torch
    wrapper=a.wrapper
    if wrapper is None:
        wrapper=ROOT/json.loads((ROOT/'dumps/inductor/qwen05b_annotated_grid_v2/annotation_report.json').read_text())['wrapper']
    spec=importlib.util.spec_from_file_location('rope_original_wrapper',wrapper)
    mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
    kernel=getattr(mod,KERNEL)
    d=a.out/'reference'; d.mkdir(parents=True,exist_ok=True)
    (d/'reference.json').unlink(missing_ok=True)
    records=[]
    with torch.inference_mode():
        for i,name in enumerate(TRIALS):
            q,f,k=inputs(i)
            g=[torch.from_numpy(v.copy()).cuda() for v in (q,f,k)]
            outs=[torch.full((N,),float('nan'),dtype=torch.float16,device=g[0].device) for _ in range(2)]
            check_buffers(g+outs)
            kernel.run(*g,*outs,N,stream=torch.cuda.current_stream(g[0].device).cuda_stream)
            torch.cuda.synchronize(g[0].device)
            gpu=[v.cpu().numpy().copy() for v in outs]
            for v,orig in zip(g,(q,f,k)):
                require(np.array_equal(v.cpu().numpy().view(np.uint8),orig.view(np.uint8)), 'Read-only input modified')
            ref=numpy_reference(q,f,k)
            stats={str(j):measure(y,z) for j,y,z in zip((3,4),gpu,ref)}
            path=d/f'trial_{i:02d}.npz'
            np.savez(path,arg0=q,arg1=f,arg2=k,gpu3=gpu[0],gpu4=gpu[1],numpy3=ref[0],numpy4=ref[1])
            records.append(dict(trial=i,name=name,outputs=stats,data_sha256=sha(path.read_bytes())))
            print(f'{name}: GPU vs NumPy {json.dumps(stats)}',flush=True)
    ok=all(not r['outside_tolerance'] for trial in records for r in trial['outputs'].values())
    write_json(d/'reference.json',dict(status='PASS' if ok else 'FAIL',wrapper=str(wrapper),wrapper_sha256=sha(wrapper.read_bytes()),tile_forced=False,finite_inputs_only=True,trials=records))
    print('GPU reference','PASS' if ok else 'FAIL')
    return ok


def verify(a):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    ref=a.out/'reference'; report=(ref/'reference.json').read_bytes(); r=json.loads(report)
    require(r['status']=='PASS' and [x['name'] for x in r['trials']]==list(TRIALS),'Invalid reference report')
    ok=True
    for case in a.cases:
        d=a.out/'direct'/f'case_{case}'; (d/'validation.json').unlink(missing_ok=True)
        e=json.loads((d/'export.json').read_text()); model=d/'model.tflite'
        require(e['status']=='PASS' and e['case']==case and e['output_args']==[3,4] and e['model_sha256']==sha(model.read_bytes()) and e['original_sha256']==sha(ir_path(a,case).read_bytes()),'Stale or mismatched export')
        it=Interpreter(model_path=str(model),num_threads=1); it.allocate_tensors()
        ins,outs=it.get_input_details(),it.get_output_details()
        require(len(ins)==3 and len(outs)==2,'Wrong input/output count')
        for i,(detail,(n,ty)) in enumerate(zip(ins,INPUTS)):
            require(detail['name']==f'arg{i}' and tuple(detail['shape'])==(n,) and detail['dtype']==(np.float16 if ty=='f16' else np.float32),f'Unexpected input ABI {detail}')
        for detail in outs:
            require(tuple(detail['shape'])==(N,) and detail['dtype']==np.float16,f'Unexpected output ABI {detail}')
        print(f'case_{case}: outputs {[x["name"] for x in outs]}',flush=True)
        records=[]
        for i,name in enumerate(TRIALS):
            path=ref/f'trial_{i:02d}.npz'; require(r['trials'][i]['data_sha256']==sha(path.read_bytes()),'Reference data hash mismatch')
            with np.load(path) as data:
                for j,detail in enumerate(ins): it.set_tensor(detail['index'],data[f'arg{j}'])
                it.invoke()
                stats={}
                for j,detail in zip((3,4),outs):
                    y=it.get_tensor(detail['index'])
                    stats[str(j)]={tag:measure(y,data[f'{tag}{j}']) for tag in ('gpu','numpy')}
            records.append(dict(trial=i,name=name,outputs=stats))
            print(json.dumps(records[-1]),flush=True)
        passed=all(not m['outside_tolerance'] for trial in records for out in trial['outputs'].values() for m in out.values())
        write_json(d/'validation.json',dict(status='PASS' if passed else 'FAIL',case=case,model_sha256=e['model_sha256'],reference_sha256=sha(report),gpu_tile_forced=False,finite_inputs_only=True,atol=ATOL,rtol=RTOL,trials=records))
        print(f'case_{case}: numerical {"PASS" if passed else "FAIL"}',flush=True)
        ok &= passed
    return ok


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['export','reference','verify'])
    p.add_argument('--cases',nargs='+',choices=tuple(CASES),default=list(CASES))
    p.add_argument('--out',type=Path,default=ROOT/'results/rope_litert')
    p.add_argument('--ir-dir',type=Path,default=ROOT/'results/rope_recovery_test')
    p.add_argument('--wrapper',type=Path)
    a=p.parse_args()
    sys.exit(1 if globals()[a.stage](a) is False else 0)

if __name__=='__main__': main()
