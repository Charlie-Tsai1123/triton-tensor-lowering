#!/usr/bin/env python3
"""Cross-check static access maps in captured TTIR and stage-07 TTS/Linalg.

This is a deliberately narrow text-IR analysis for the captured workload,
not the compiler pass or a substitute for MLIR verification. It evaluates
integer SSA over every lane of the fixed grid, and refuses unknown address
producers. No GPU is required.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np

N = 114688
PARENTS = (N, 32, 16384, N, N)
SSA = r'%[\w.\-]+'


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def refs(s):
    return re.findall(SSA, s)


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype='<i8').tobytes()).hexdigest()


def evaluate(op, args, dtype=None, pred=None):
    a = args[0]
    if op in ('arith.index_cast', 'arith.extsi'):
        return a.copy()
    b = args[1]
    if op == 'arith.addi':
        r = a+b
    elif op == 'arith.muli':
        r = a*b
    elif op in ('arith.divsi', 'arith.remsi'):
        require(np.all(b != 0), 'zero divisor')
        require(not np.any((a == -(2**31)) & (b == -1)), 'signed division overflow')
        q = (np.abs(a)//np.abs(b))*np.sign(a)*np.sign(b)
        r = q if op == 'arith.divsi' else a-q*b
    elif op == 'arith.cmpi':
        require(pred in ('slt', 'sge'), f'unsupported comparison {pred}')
        return (a < b if pred == 'slt' else a >= b).astype(np.int64)
    else:
        raise ValueError(f'unknown integer producer {op}')
    if dtype == 'i32':
        require(np.all((r >= -(2**31)) & (r < 2**31)), 'i32 overflow')
    return r


class Accesses:
    def __init__(self, grid, tile):
        require(grid*tile == N, 'grid does not cover full domain')
        self.grid, self.tile = grid, tile
        self.x = np.arange(N, dtype=np.int64)
        self.values = {}
        self.ptr = {}
        self.reads = []
        self.writes = []

    def put_const(self, key, val):
        self.values[key] = np.full(N, val, dtype=np.int64)

    def val(self, name):
        require(name in self.values, f'unresolved static value {name}')
        return self.values[name]

    def access(self, kind, arg, idx, mask=None):
        require(0 <= arg < len(PARENTS), 'bad parent')
        mask = np.ones(N, dtype=bool) if mask is None else mask.astype(bool)
        require(idx.shape == mask.shape == (N,), 'bad map shape')
        active = idx[mask]
        require(active.size > 0, 'empty active domain')
        require(np.all((active >= 0) & (active < PARENTS[arg])), f'{kind} arg{arg}: active OOB')
        if kind == 'store':
            require(arg in (3,4), 'write to input')
            require(np.all(mask) and len(np.unique(active)) == PARENTS[arg] == N, 'not a bijective full write')
        else:
            require(arg in (0,1,2), 'read from output')
        safe = np.where(mask, idx, 0)
        record = dict(kind=kind, arg=arg, active=int(mask.sum()), minimum=int(active.min()),
                      maximum=int(active.max()), unique=int(np.unique(active).size),
                      index_sha256=digest(safe), mask_sha256=digest(mask),
                      inactive_oob=int(np.sum(~mask & ((idx < 0) | (idx >= PARENTS[arg])))))
        (self.reads if kind == 'load' else self.writes).append((record, safe, mask))


def ttir(text):
    grid = int(re.search(r'tts.grid = array<i64: (\d+), 1, 1>', text)[1])
    tile = int(re.search(r'tt.make_range \{end = (\d+) : i32, start = 0 : i32\}', text)[1])
    a = Accesses(grid, tile)
    args = {name: i for i, name in enumerate((' %in_ptr0', ' %in_ptr1', ' %in_ptr2', ' %out_ptr0', ' %out_ptr1'))}
    args = {k.strip(): v for k,v in args.items()}
    for raw in text.splitlines():
        line = raw.strip().split(' loc(')[0]
        m = re.match(rf'({SSA}) = (.*)', line)
        if m:
            key, body = m.groups()
            c = re.fullmatch(r'arith.constant (?:dense<(-?\d+)> : tensor<\d+xi(?:32|64)>|(-?\d+) : i32)', body)
            if c:
                a.put_const(key, int(c[1] or c[2])); continue
            if body.startswith('tt.get_program_id x'):
                a.values[key] = a.x//tile; continue
            if body.startswith('tt.make_range'):
                a.values[key] = a.x%tile; continue
            if body.startswith('tt.splat '):
                source = refs(body)[0]
                if source in args:
                    a.ptr[key] = (args[source], np.zeros(N,dtype=np.int64))
                elif source in a.values:
                    a.values[key] = a.val(source).copy()
                continue
            if body.startswith('tt.addptr '):
                base, idx = refs(body)
                arg, off = a.ptr[base]
                a.ptr[key] = arg, off+a.val(idx); continue
            if body.startswith('tt.load '):
                operands=refs(body.split(':')[0]); arg, idx=a.ptr[operands[0]]
                require(len(operands) in (1,3), 'unknown TTIR load ABI')
                if len(operands)==3:
                    # Captured masked loads must use the literal FP16 zero.
                    require(re.search(rf'^\s*{re.escape(operands[2])} = arith.constant dense<0\.000000e\+00> : tensor<\d+xf16>', text,re.M) is not None,'nonzero/unknown default')
                a.access('load',arg,idx,a.val(operands[1]) if len(operands)==3 else None); continue
            op=body.split()[0]
            if op in ('arith.addi','arith.muli','arith.divsi','arith.remsi','arith.extsi','arith.cmpi'):
                operands=refs(body.split(':')[0]); dtype='i32' if re.search(r'xi32>\s*$',body) else 'i64'
                pred=body.split()[1].rstrip(',') if op=='arith.cmpi' else None
                a.values[key]=evaluate(op,[a.val(v) for v in operands],dtype,pred)
        elif line.startswith('tt.store '):
            operands=refs(line.split(':')[0]); require(len(operands)==2,'masked TTIR store')
            arg,idx=a.ptr[operands[0]]; a.access('store',arg,idx)
    return a


def stage7(text):
    grid=int(re.search(r'tts.grid = array<i64: (\d+), 1, 1>',text)[1])
    tile=int(re.search(r'tts.make_tptr .*?sizes: \[(\d+)\]',text)[1])
    a=Accesses(grid,tile)
    lines=text.splitlines(); i=0
    while i<len(lines):
        line=lines[i].strip(); i+=1
        m=re.match(rf'({SSA}) = (.*)',line)
        if m:
            key,body=m.groups()
            c=re.fullmatch(r'arith.constant (-?\d+) : (?:i32|i64|index)',body)
            if c:
                a.put_const(key,int(c[1])); continue
            if body.startswith('tt.get_program_id x'):
                a.values[key]=a.x//tile; continue
            op=body.split()[0]
            if op in ('arith.muli','arith.index_cast'):
                a.values[key]=evaluate(op,[a.val(v) for v in refs(body.split(':')[0])],'i32'); continue
            if body.startswith('linalg.fill '):
                operand=refs(body)[0]; a.values[key]=a.val(operand).copy(); continue
            if body.startswith('linalg.generic '):
                inputs=re.search(r'ins\((.*?) :',body)
                inputs=refs(inputs[1]) if inputs else []
                block=[]
                while i<len(lines) and not lines[i].strip().startswith('} ->'):
                    block.append(lines[i].strip()); i+=1
                require(i<len(lines),'unterminated generic')
                result=lines[i].strip(); i+=1
                if not re.search(r'tensor<\d+xi(?:1|32|64)>$',result):
                    continue
                if not inputs:
                    require(len(block)==4 and 'linalg.index 0' in block[1] and 'arith.index_cast' in block[2], 'unknown iota region')
                    a.values[key]=a.x%tile; continue
                require(len(block)==3,'complex integer region')
                names=refs(block[0]); sm=re.match(rf'{SSA} = (.*)',block[1]); require(sm is not None,'bad scalar op')
                scalar=sm[1]; op=scalar.split()[0]; operands=refs(scalar.split(':')[0]); mapping=dict(zip(names,inputs))
                a.values[key]=evaluate(op,[a.val(mapping[v]) for v in operands], 'i32' if result.endswith('xi32>') else 'i64', scalar.split()[1].rstrip(',') if op=='arith.cmpi' else None)
                continue
            if body.startswith('tts.make_tptr '):
                p=re.match(rf'tts.make_tptr %arg(\d+) to sizes: \[(\d+)\], strides: \[1\], offsets: \[({SSA})\], shape: \[(0|{SSA})\], order: \[\]',body)
                require(p is not None,'unsupported structured pointer')
                arg,sz,offset,period=p.groups(); arg,sz=int(arg),int(sz)
                require(sz==tile,'wrong pointer tile'); base=a.val(offset)
                require(np.array_equal(base,(a.x//tile)*tile),'not a contiguous tile base')
                if period!='0':
                    per=a.val(period)
                    require(np.all(per==PARENTS[arg]) and tile%PARENTS[arg]==0,'unsupported wraparound period')
                    idx=(base+a.x%tile)%per
                else: idx=base+a.x%tile
                a.ptr[key]=arg,idx; continue
            if body.startswith('"tts.load"('):
                require('array<i32: 1, 0, 0>' in body and 'static_mask_dims = array<i64>' in body,'masked structured load')
                arg,idx=a.ptr[refs(body)[0]]; a.access('load',arg,idx); continue
            if body.startswith('tts.gather '):
                p=re.match(rf'tts.gather %arg(\d+)\[({SSA})\](?: mask = ({SSA}) default = ({SSA}))? :',body)
                require(p is not None,'unsupported gather'); arg,idx,mask,default=p.groups()
                if mask:
                    require(re.search(rf'^\s*{re.escape(default)} = arith.constant 0\.000000e\+00 : f16$',text,re.M) is not None,'unknown gather default')
                a.access('load',int(arg),a.val(idx),a.val(mask) if mask else None); continue
        elif line.startswith('tts.scatter '):
            p=re.match(rf'tts.scatter {SSA} into %arg(\d+)\[({SSA})\] :',line)
            require(p is not None,'unknown scatter'); a.access('store',int(p[1]),a.val(p[2])); continue
        elif line.startswith('"tts.store"('):
            require('static_mask_dims = array<i64>' in line,'masked structured store')
            arg,idx=a.ptr[refs(line)[0]]; a.access('store',arg,idx)
    return a


def compare(a,b):
    require(len(a.reads)==len(b.reads)==7 and len(a.writes)==len(b.writes)==2,'unexpected number of accesses')
    for (ar,ai,am),(br,bi,bm) in zip(a.reads+a.writes,b.reads+b.writes):
        require(ar['arg']==br['arg'] and ar['kind']==br['kind'] and np.array_equal(ai,bi) and np.array_equal(am,bm),f'TTIR/TTS mismatch {ar} / {br}')
    x=a.x; s=x//896; h=x//64%14; d=x%64
    require(np.array_equal(b.writes[0][1], h*8192+s*64+d),'scatter is not [128,14,64] -> [14,128,64]')
    require(np.array_equal(b.writes[1][1],x),'second store is not identity')
    require(np.array_equal(b.reads[1][1],x%32),'frequency wraparound mismatch')
    return [r for r,_,_ in b.reads+b.writes]


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); a=p.parse_args()
    root=a.root; ttirs=sorted((root/'dumps/inductor/qwen05b_annotated_grid_v2').rglob('*.ttir'))
    require(len(ttirs)==20,'expected 20 TTIR instances')
    reports={}; first=None
    for case in (7,15):
        original=ttirs[case-1].read_text()
        stage=(root/f'results/qwen_coverage_audit_softmax_stage3/case_{case:02d}/07_final_abi.mlir').read_text()
        a1=ttir(original); b=stage7(stage); maps=compare(a1,b)
        if first is None: first=maps
        else:
            require(first==maps,'whole-grid access maps differ across tilings')
        reports[f'case_{case:02d}']=dict(status='PASS',grid=b.grid,tile=b.tile,accesses=maps)
        print(f'case_{case:02d}: {b.grid} x {b.tile}; 7 loads + 2 stores; all maps match TTIR')
        for r in maps:
            print(f"  {r['kind']} arg{r['arg']}: active={r['active']}; bounds=[{r['minimum']},{r['maximum']}]; unique={r['unique']}; inactive OOB={r['inactive_oob']}")
    out=root/'results/rope_static_index_probe/index_report.json'; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(reports,indent=2)+'\n')
    print('PASS: identical whole-grid access maps across two tilings;',out)

if __name__=='__main__': main()
