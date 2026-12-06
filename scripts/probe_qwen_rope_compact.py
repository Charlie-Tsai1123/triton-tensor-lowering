#!/usr/bin/env python3
"""Experimental compact layout rewrite of the verified RoPE stage-1 IR.
Not a general compiler pass: requires the exact captured graph (except grid).
Keeps the original recovery artifacts and reference data untouched.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import sys
import numpy as np
import qwen_rope_litert as rope

N=114688
ROOT=Path(__file__).resolve().parents[1]
GRAPH_SHA='37c68e8304191e6409e7d81bf0910dfe55cfab3e7e60460bf53a2eb915571409'


def require(ok,msg):
    if not ok: raise ValueError(msg)


def prove_maps(text):
    x=np.arange(N,dtype=np.int64); d=x%64
    k=(x//57344)*64+(x//64%128)*128+d
    expected={'%c':np.where(d>=32,k-32,0),'%c_0':np.where(d<32,k+32,0),
              '%c_1':x//64%128,'%c_2':d>=32,'%c_3':np.where(d>=32,x-32,0),
              '%c_4':d<32,'%c_5':np.where(d<32,x+32,0),'%c_6':x//896,'%c_7':k}
    found={}
    for name,h,typ in re.findall(r'(%\w+) = stablehlo.constant dense<"0x([0-9A-Fa-f]+)"> : tensor<([^>]+)>',text):
        require(name in expected and name not in found,'Unexpected dense constant')
        raw=bytes.fromhex(h)
        arr=np.frombuffer(raw,dtype='<i4' if typ.endswith('i32') else 'u1')
        require(arr.shape==(N,) and np.array_equal(arr,expected[name]),f'Index/mask mismatch {name}')
        found[name]=True
    require(found.keys()==expected.keys(),'Missing static maps')
    return expected


def compact(text,case):
    normalized=re.sub(r'tts.grid = array<i64: \d+, 1, 1>','tts.grid = array<i64: GRID, 1, 1>',text)
    require(hashlib.sha256(normalized.encode()).hexdigest()==GRAPH_SHA,'Unexpected stage-1 IR graph; no rewrite')
    prove_maps(text)
    adapted=rope.adapt_ir(text,case)
    # Only the proved graph is rewritten. Retain all original trig and
    # arithmetic operations and output casts in their original order.
    pos='['+', '.join(str(i) for i in range(128))+']'
    key=[
      '%key_f32 = stablehlo.convert %arg2 : (tensor<16384xf16>) -> tensor<16384xf32>',
      '%key_shaped = stablehlo.reshape %key_f32 : (tensor<16384xf32>) -> tensor<128x2x64xf32>',
      '%key_transposed = stablehlo.transpose %key_shaped, dims = [1, 0, 2] : (tensor<128x2x64xf32>) -> tensor<2x128x64xf32>',
      '%key_broadcast = stablehlo.broadcast_in_dim %key_transposed, dims = [0, 2, 3] : (tensor<2x128x64xf32>) -> tensor<2x7x128x64xf32>',
      '%4 = stablehlo.reshape %key_broadcast : (tensor<2x7x128x64xf32>) -> tensor<114688xf32>']
    qp=[f'%positions = stablehlo.constant dense<{pos}> : tensor<128xi32>',
      '%positions_f = stablehlo.convert %positions : (tensor<128xi32>) -> tensor<128xf32>',
      '%qpositions = stablehlo.broadcast_in_dim %positions_f, dims = [0] : (tensor<128xf32>) -> tensor<128x896xf32>',
      '%5 = stablehlo.reshape %qpositions : (tensor<128x896xf32>) -> tensor<114688xf32>']
    kp=['%kpositions = stablehlo.broadcast_in_dim %positions_f, dims = [1] : (tensor<128xf32>) -> tensor<14x128x64xf32>',
        '%20 = stablehlo.reshape %kpositions : (tensor<14x128x64xf32>) -> tensor<114688xf32>']
    def rotate(prefix,src,dst):
        return [f'%{prefix}_shape = stablehlo.reshape {src} : (tensor<114688xf32>) -> tensor<1792x64xf32>',
                f'%{prefix}_lo = stablehlo.slice %{prefix}_shape [0:1792, 0:32] : (tensor<1792x64xf32>) -> tensor<1792x32xf32>',
                f'%{prefix}_hi = stablehlo.slice %{prefix}_shape [0:1792, 32:64] : (tensor<1792x64xf32>) -> tensor<1792x32xf32>',
                f'%{prefix}_neg = stablehlo.negate %{prefix}_hi : tensor<1792x32xf32>',
                f'%{prefix}_cat = stablehlo.concatenate %{prefix}_neg, %{prefix}_lo, dim = 1 : (tensor<1792x32xf32>, tensor<1792x32xf32>) -> tensor<1792x64xf32>',
                f'{dst} = stablehlo.reshape %{prefix}_cat : (tensor<1792x64xf32>) -> tensor<114688xf32>']
    replace={3:key,5:qp,9:rotate('qrot','%0','%16'),20:kp,24:rotate('krot','%4','%31')}
    skip={4,*range(10,17),*range(25,32)}
    result=[]
    for line in adapted.splitlines():
        if ' = stablehlo.constant ' in line: continue
        m=re.match(r'\s*%(\d+) = ',line)
        n=int(m[1]) if m else -1
        if n in replace: result.extend('    '+v for v in replace[n])
        elif n not in skip: result.append(line)
    out='\n'.join(result)+'\n'
    require('stablehlo.gather' not in out and 'stablehlo.select' not in out,'Incomplete compact rewrite')
    return out


def export(a):
    for case in a.cases:
        d=a.out/'direct'/f'case_{case}'; d.mkdir(parents=True,exist_ok=True)
        for name in ('model.tflite','validation.json','export.json','export.mlir','converted_tfl.mlir','error.log'):
            (d/name).unlink(missing_ok=True)
        try:
            original=rope.ir_path(a,case).read_text(); ir=compact(original,case)
            (d/'export.mlir').write_text(ir)
            data=rope.direct_export(ir,d)
            require(data[4:8]==b'TFL3','Invalid FlatBuffer')
            (d/'model.tflite').write_bytes(data)
            rope.write_json(d/'export.json',dict(status='PASS',case=case,bytes=len(data),original_sha256=rope.sha(original.encode()),model_sha256=rope.sha(data),output_args=[3,4],compact_sha256=rope.sha(ir.encode()),prototype=True,baseline_bytes=3676788,ir_bytes=len(ir.encode())))
            print(f'case_{case}: compact export PASS: {len(data)} bytes; IR {len(ir.encode())} bytes; reduction {(1-len(data)/3676788)*100:.2f}%')
        except Exception as e:
            (d/'error.log').write_text(str(e)+'\n'); raise
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['analyze','export','verify'])
    p.add_argument('--cases',nargs='+',choices=('07','15'),default=['07','15'])
    p.add_argument('--ir-dir',type=Path,default=ROOT/'results/rope_recovery_test')
    p.add_argument('--out',type=Path,default=ROOT/'results/rope_compact_litert')
    p.add_argument('--reference',type=Path,default=ROOT/'results/rope_litert/reference')
    a=p.parse_args()
    if a.stage=='analyze':
        for case in a.cases:
            original=rope.ir_path(a,case).read_text(); ir=compact(original,case)
            d=a.out/'direct'/f'case_{case}'; d.mkdir(parents=True,exist_ok=True)
            (d/'compact_preview.mlir').write_text(ir)
            print(f'case_{case}: 9 maps PASS; IR {len(original.encode())} -> {len(ir.encode())} bytes')
        return
    if a.stage=='export': export(a); return
    require((a.reference/'reference.json').is_file(),'Missing original GPU reference')
    a.out.mkdir(parents=True,exist_ok=True); link=a.out/'reference'
    if not link.exists(): link.symlink_to(a.reference.resolve(),target_is_directory=True)
    require(link.resolve()==a.reference.resolve(),'Reference path mismatch')
    sys.exit(1 if rope.verify(a) is False else 0)

if __name__=='__main__': main()
