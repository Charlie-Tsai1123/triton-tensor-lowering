#!/usr/bin/env python3
"""Restricted static whole-grid pointwise recovery from verified E9 tile IR.

Input: canonical custom-format tile function produced by TileAccessAnalysis
(rewrite-tile=true), matching launch.json and annotation_report.json.
Supported: contiguous rank-2 logical I/O, rank-1 full tiles, rectangular
unit-stride read slices, one disjoint fully covered output, and identity-map
pointwise linalg.generic with a whitelisted scalar operation.
This is a prototype, not a general MLIR parser or a replacement for the
native memory proof. Rejects unsupported constructs instead of guessing.
"""
import argparse
import itertools
import json
import math
import re
from pathlib import Path

SSA = r"%[\w.$-]+"
ELEM = r"f(?:16|32|64)"
TILE_TY = rf"tensor<([1-9]\d*)x({ELEM})>"
FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
INT_TY = r"(?:index|i32|i64)"
POINTWISE = {
    "arith.extf": 1, "arith.truncf": 1, "arith.negf": 1,
    "math.exp": 1, "arith.addf": 2, "arith.subf": 2,
    "arith.mulf": 2, "arith.divf": 2, "arith.minnumf": 2,
    "arith.maxnumf": 2, "arith.minimumf": 2, "arith.maximumf": 2,
}

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def parse(pattern, s):
    m = re.fullmatch(pattern, s)
    check(m, f"Unsupported syntax: {s}")
    return m

def arr(attrs, name):
    m = re.search(r"\b" + re.escape(name) + r" = array<i64: ([0-9, ]+)>", attrs)
    check(m, f"Missing {name}")
    return tuple(map(int, m[1].split(",")))

def one_input_type(s, n):
    m = parse(TILE_TY, s)
    check(int(m[1]) == n, f"Unexpected tile width: {s}")
    return m[2]

def split(s):
    return [x.strip() for x in s.split(",")] if s.strip() else []

def raise_grid(src, manifest, annotation):
    lines = [l.strip() for l in src.splitlines() if l.strip()]
    mm = parse(r"(#\w+) = affine_map<\(d0\) -> \(d0\)>", lines[0])
    amap = mm[1]
    check(lines[1] == "module {" and lines[-2:] == ["}", "}"],
          "Expected one function in a canonical tile module")
    h = parse(r"func\.func @(\w+)\((.*)\) -> \(([^()]*)\) attributes \{(.*)\} \{", lines[2])
    fn, args, results, attrs = h.groups()
    check(fn == manifest["kernel"]+"_tile" and manifest["kernel"]==annotation["kernel"], "Kernel identity mismatch")
    check(re.search(r"\btts\.assume_disjoint_args\b", attrs), "Missing disjointness contract")
    grid = arr(attrs, "tts.grid")
    in_ids = arr(attrs, "tts.tile_input_args")
    out_ids = re.search(r"tts\.tile_output_arg = (\d+) : i64", attrs)
    check(out_ids, "Missing output arg")
    out_id = int(out_ids[1])
    check(len(grid)==3 and all(x>0 for x in grid) and math.prod(grid)<=100000,
          "Unsupported grid")
    check(list(grid)==manifest["grid"]==annotation["grid"], "Grid mismatch")
    check(manifest["host_contracts"]["contiguous_nonempty_cpu_tensors"]
          and manifest["host_contracts"]["disjoint_tensor_byte_ranges_at_capture"],
          "Missing capture host contracts")
    check(len(set(in_ids))==len(in_ids) and out_id not in in_ids,
          "Require unique read-only inputs and one write-only output")
    mapping = {a["ttir_arg_index"]: a["source_arg_index"]
               for a in annotation["argument_mapping"]}
    source_args = {a["source_arg_index"]: a for a in manifest["arguments"]}
    def logical(arg):
        a = source_args[mapping[arg]]
        shape = tuple(a["shape"])
        check(a["kind"]=="tensor" and a["contiguous"] and a["nonnull"]
              and a["storage_offset"]==0, "Unsupported input storage")
        check(len(shape)==2 and all(d>0 for d in shape)
              and tuple(a["strides"])==(shape[1],1), "Require row-major rank-2 tensor")
        dtype = {"torch.float16":"f16", "torch.float32":"f32",
                 "torch.float64":"f64"}.get(a["dtype"])
        check(dtype, f"Unsupported dtype: {a['dtype']}")
        return shape, dtype

    params = [parse(rf"({SSA}): (index|{TILE_TY})", a) for a in split(args)]
    check(len(params)==len(in_ids)+3, "Unexpected tile ABI")
    pids = [p[1] for p in params[-3:]]
    check(all(p[2]=="index" for p in params[-3:]), "Expected PID arguments")
    inputs = {}
    for p, arg in zip(params, in_ids):
        sh, ty = logical(arg)
        check(p[2] == f"tensor<{math.prod(sh)}x{ty}>", "Input physical ABI mismatch")
        inputs[p[1]] = (sh, ty)
    out_shape, out_elem = logical(out_id)
    rows, cols = out_shape
    ret_ty, coord_ty = split(results)
    match = parse(TILE_TY, ret_ty)
    width = int(match[1])
    check(coord_ty=="index" and match[2]==out_elem, "Unsupported result ABI")
    check(arr(attrs, "tts.tile_output_shape") == (rows*cols,), "Output physical ABI mismatch")
    check(cols%width==0 and math.prod(grid)*width==rows*cols, "Non-full output tiles")
    programs = list(itertools.product(*(range(n) for n in grid)))
    values = {p: [v[i] for v in programs] for i,p in enumerate(pids)}
    # All evaluated integer expressions must remain nonnegative and fit i32.
    # This restricted domain makes the admitted casts/adds/multiplies exact.
    def define(v, xs):
        check(v not in values, f"Duplicate scalar: {v}")
        check(all(0<=x<2**31 for x in xs), "Integer range not proven")
        values[v]=xs

    body = lines[3:-2]
    ret = parse(rf"return ({SSA}), ({SSA}) : {re.escape(ret_ty)}, index", body[-1])
    returned, out_offset = ret.groups()
    float_consts = {}
    tensors = {}
    operations = []
    loads = []
    def tensor(v, typ):
        check(v in tensors and tensors[v]==typ, f"Unknown tensor/type: {v}: {typ}")
        one_input_type(typ,width)
    def widen_type(t):
        return f"tensor<{rows}x{cols}x{one_input_type(t,width)}>"
    def widen(s):
        return re.sub(TILE_TY, lambda m:widen_type(m[0]), s)
    i=0
    while i<len(body)-1:
        s=body[i]
        m=re.fullmatch(rf"({SSA}) = arith.constant (\d+) : {INT_TY}",s)
        if m:
            define(m[1],[int(m[2])]*len(programs)); i+=1; continue
        m=re.fullmatch(rf"({SSA}) = arith\.(index_cast|extsi) ({SSA}) : {INT_TY} to {INT_TY}",s)
        if m:
            define(m[1],values[m[3]].copy()); i+=1; continue
        m=re.fullmatch(rf"({SSA}) = arith\.(addi|muli) ({SSA}), ({SSA}) : {INT_TY}",s)
        if m:
            define(m[1],[(a+b if m[2]=="addi" else a*b)
                         for a,b in zip(values[m[3]],values[m[4]])]); i+=1; continue
        m=re.fullmatch(rf"({SSA}) = arith.constant ({FLOAT}) : ({ELEM})",s)
        if m:
            float_consts[m[1]]=m[3]
            operations.append(s); i+=1; continue
        m=re.fullmatch(rf"({SSA}) = tensor.empty\(\) : (tensor<\d+x{ELEM}>)",s)
        if m:
            tensors[m[1]]=m[2]; operations.append(widen(s)); i+=1; continue
        m=re.fullmatch(rf"({SSA}) = tensor.extract_slice ({SSA})\[({SSA})\] \[(\d+)\] \[1\] : (tensor<\d+x{ELEM}>) to (tensor<\d+x{ELEM}>)",s)
        if m:
            v,p,off,n,src_ty,dst_ty=m.groups()
            check(p in inputs and off in values and int(n)==width, "Unsupported read slice")
            sh,ty=inputs[p]
            check(src_ty==f"tensor<{math.prod(sh)}x{ty}>" and one_input_type(dst_ty,width)==ty,
                  "Read slice type mismatch")
            tensors[v]=dst_ty
            loads.append((v,p,off))
            operations.append(("slice",v,p,off)); i+=1; continue
        m=re.fullmatch(rf"({SSA}) = linalg.fill ins\(({SSA}) : ({ELEM})\) outs\(({SSA}) : (tensor<\d+x{ELEM}>)\) -> (tensor<\d+x{ELEM}>)",s)
        if m:
            v,c,ct,o,ot,rt=m.groups()
            tensor(o,ot)
            check(ot==rt and float_consts.get(c)==ct==one_input_type(ot,width),"Fill mismatch")
            tensors[v]=rt; operations.append(widen(s)); i+=1; continue
        m=re.fullmatch(rf"({SSA}) = linalg.generic \{{indexing_maps = \[([^]]+)\], iterator_types = \[\"parallel\"\]\}} ins\(([^:]+) : ([^)]+)\) outs\(({SSA}) : (tensor<\d+x{ELEM}>)\) \{{",s)
        if m:
            v,maps,ins,itypes,o,ot=m.groups()
            ins,itypes=split(ins),split(itypes)
            check(len(ins)==len(itypes)>0 and split(maps)==[amap]*(len(ins)+1),"Non-identity maps")
            for a,t in zip(ins,itypes): tensor(a,t)
            tensor(o,ot)
            check(i+4<len(body)-1, "Incomplete generic region")
            bb=parse(r"\^bb0\((.*)\):",body[i+1])
            bargs=[parse(rf"({SSA}): ({ELEM})",a).groups() for a in split(bb[1])]
            check([t for _,t in bargs]==[one_input_type(t,width) for t in itypes+[ot]], "Block ABI mismatch")
            scalar=parse(rf"({SSA}) = ([\w.]+) (.+) : (.+)",body[i+2])
            sv,op,operands,sty=scalar.groups()
            operands=split(operands)
            check(op in POINTWISE and len(operands)==POINTWISE[op]
                  and all(a in dict(bargs[:-1]) for a in operands),
                  "Non-pointwise or captured scalar operation")
            y=parse(rf"linalg.yield ({SSA}) : ({ELEM})",body[i+3])
            end=parse(rf"\}} -> (tensor<\d+x{ELEM}>)",body[i+4])
            check(y[1]==sv and y[2]==one_input_type(ot,width) and end[1]==ot,"Yield mismatch")
            if op in ("arith.extf","arith.truncf"):
                check(sty==dict(bargs)[operands[0]]+" to "+y[2],"Cast type mismatch")
            else:
                check(sty==y[2] and all(dict(bargs)[a]==sty for a in operands),"Scalar type mismatch")
            tensors[v]=ot
            operations.extend([widen(s).replace('iterator_types = ["parallel"]','iterator_types = ["parallel", "parallel"]'),
                               "  "+body[i+1],"    "+body[i+2],"    "+body[i+3],
                               widen(body[i+4])])
            i+=5; continue
        raise ValueError(f"Unsupported tile operation: {s}")

    tensor(returned,ret_ty)
    check(out_offset in values and loads, "Missing verified output offset or loads")
    output_bases=values[out_offset]
    check(sorted(output_bases)==list(range(0,rows*cols,width)),
          "Output tiles not unique and contiguous full cover")
    check(all(b%cols+width<=cols for b in output_bases), "Output tile crosses row")
    recovered={}
    for v,p,off in loads:
        sh,ty=inputs[p]
        ir,ic=sh
        deltas=set()
        for ob,ib in zip(output_bases,values[off]):
            r,c=divmod(ob,cols)
            sr,sc=divmod(ib,ic)
            check(sr<ir and sc+width<=ic, "Read tile out of bounds or crosses row")
            deltas.add((sr-r,sc-c))
        check(len(deltas)==1,f"Read {v} is not a global rectangular slice")
        dr,dc=deltas.pop()
        check(0<=dr and 0<=dc and dr+rows<=ir and dc+cols<=ic,"Global slice out of bounds")
        recovered[v]=(dr,dc)
        print(f"Read {v}: {p}[{dr}, {dc}] [{rows}, {cols}] verified over {len(programs)} programs")
    print(f"Output: {rows}x{cols}; {len(programs)} tiles of width {width}; full disjoint coverage")
    newargs=", ".join(f"{v}: tensor<{sh[0]}x{sh[1]}x{t}>" for v,(sh,t) in inputs.items())
    outtype=f"tensor<{rows}x{cols}x{out_elem}>"
    result=[f"{amap} = affine_map<(d0, d1) -> (d0, d1)>","module {",
            f"  func.func @run_kernel({newargs}) -> {outtype} {{"]
    for op in operations:
        if isinstance(op,tuple):
            _,v,p,_=op
            sh,ty=inputs[p]
            dr,dc=recovered[v]
            op=f"{v} = tensor.extract_slice {p}[{dr}, {dc}] [{rows}, {cols}] [1, 1] : tensor<{sh[0]}x{sh[1]}x{ty}> to tensor<{rows}x{cols}x{ty}>"
        result.append("    "+op)
    result += [f"    return {returned} : {outtype}","  }","}"]
    return "\n".join(result)+"\n"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tile",type=Path)
    p.add_argument("--launch",type=Path,required=True)
    p.add_argument("--annotation",type=Path,required=True)
    p.add_argument("-o","--output",type=Path,required=True)
    a=p.parse_args()
    text=raise_grid(a.tile.read_text(),json.loads(a.launch.read_text()),json.loads(a.annotation.read_text()))
    a.output.write_text(text)
    print(f"Whole-grid pointwise recovery: PASS; wrote {a.output}")
if __name__=="__main__":
    main()
