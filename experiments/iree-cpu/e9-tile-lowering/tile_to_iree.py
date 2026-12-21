#!/usr/bin/env python3
"""Serialize the restricted, verified E9 tile-function ABI to IREE Flow.
Consumes canonical custom-format MLIR printed by E9.3, not arbitrary MLIR.
The native pass must have proved memory geometry and output independence.
"""
import argparse
import re
from pathlib import Path

SSA = r'%[A-Za-z0-9_.$-]+(?:#[0-9]+)?'
TENSOR = r'tensor<(?:[0-9]+x)+(?:[su]?i[0-9]+|f[0-9]+|bf16)>'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def shape_type(t):
    require(re.fullmatch(TENSOR, t), f'unsupported tensor type: {t}')
    *dims, elem = t[7:-1].split('x')
    dims = tuple(map(int, dims))
    require(all(d > 0 for d in dims), 'empty tensor unsupported')
    return dims, elem

def ints(s):
    return tuple(int(x.strip()) for x in s.split(','))

def metadata(attrs, name):
    m = re.search(r'\b' + re.escape(name) + r'\s*=\s*array<i64:\s*([0-9, ]+)>', attrs)
    require(m, f'missing {name}')
    return ints(m[1])

def dispatch_type(t, access):
    return f'!iree_tensor_ext.dispatch.tensor<{access}:{t}>'

def convert(src, entry):
    require(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', entry), 'invalid entry name')
    require('%e9_' not in src, 'reserved SSA prefix e9_ already used')
    lines = src.strip().splitlines()
    module_lines = [i for i,l in enumerate(lines) if l.strip() == 'module {']
    require(len(module_lines) == 1, 'expected a plain module')
    mi = module_lines[0]
    require(all(re.fullmatch(r'#[A-Za-z0-9_.$-]+\s*=\s*affine_map<.*>', l.strip()) for l in lines[:mi] if l.strip()), 'unsupported module preamble')
    header = re.fullmatch(r'  func\.func @([\w.$-]+)\((.*)\) -> \(([^()]*)\) attributes \{(.*)\} \{', lines[mi+1])
    require(header, 'expected E9.3 single-line tile function header')
    name, args, returns, attrs = header.groups()
    require(name.endswith('_tile'), 'expected E9.3 tile function')
    require(re.search(r'\btts\.assume_disjoint_args\b', attrs), 'missing host disjointness contract')
    grid = metadata(attrs, 'tts.grid')
    out_shape = metadata(attrs, 'tts.tile_output_shape')
    input_ids = metadata(attrs, 'tts.tile_input_args')
    output_id = re.search(r'\btts\.tile_output_arg\s*=\s*(\d+)\s*:\s*i64', attrs)
    require(output_id and int(output_id[1]) not in input_ids, 'output must be write-only')
    require(len(grid) == 3 and all(x>0 for x in grid), 'invalid grid')
    require(len(set(input_ids)) == len(input_ids), 'duplicate input argument mapping')
    params = []
    for a in args.split(','):
        m = re.fullmatch(r'\s*('+SSA+r'):\s*(index|'+TENSOR+r')\s*', a)
        require(m, f'unsupported argument: {a}')
        params.append(m.groups())
    require(len(params) == len(input_ids)+3 and len(input_ids)>0, 'unexpected input ABI')
    inputs, pids = params[:-3], params[-3:]
    require(all(t!='index' for _,t in inputs) and all(t=='index' for _,t in pids), 'expected tensors followed by 3 PIDs')
    require(len(set(v for v,_ in params))==len(params), 'duplicate argument names')
    result_types = [x.strip() for x in returns.split(',')]
    tile = result_types[0]
    tile_shape, elem = shape_type(tile)
    rank = len(out_shape)
    require(rank in (1,2) and rank==len(tile_shape) and result_types[1:]==['index']*rank, 'invalid output ABI')
    require(all(0<s<=d for s,d in zip(tile_shape,out_shape)), 'invalid tile shape')
    require(__import__('math').prod(grid)*__import__('math').prod(tile_shape)==__import__('math').prod(out_shape), 'grid/tile coverage size mismatch')
    output = 'tensor<'+'x'.join(map(str,out_shape))+'x'+elem+'>'
    require(lines[-2:] == ['  }','}'], 'expected one function only')
    body = lines[mi+2:-2]
    require(body and body[-1].startswith('    return '), 'missing tile return')
    ret = re.fullmatch(r'    return (.*?)\s*:\s*(.*)', body[-1])
    require(ret and [x.strip() for x in ret[2].split(',')]==result_types, 'unexpected tile return types')
    values = [x.strip() for x in ret[1].split(',')]
    require(len(values)==rank+1 and all(re.fullmatch(SSA,v) for v in values), 'invalid return operands')
    in_map = {v:(i,t) for i,(v,t) in enumerate(inputs)}
    slice_pat = re.compile(r'^(\s*)('+SSA+r') = tensor\.extract_slice ('+SSA+r')\[([^]]*)\]\s*\[([^]]*)\]\s*\[([^]]*)\]\s*:\s*('+TENSOR+r')\s+to\s+('+TENSOR+r')\s*$')
    input_tokens = re.compile(r'(?<![\w.$-])(?:'+ '|'.join(re.escape(v) for v in in_map)+r')(?![\w.$-])')
    out_lines = []
    loads = 0
    for l in body[:-1]:
        if not l.strip():
            continue
        require(not re.search(r'\b(?:tt|tts)\.|!tt\.',l), 'remaining Triton IR')
        m = slice_pat.fullmatch(l)
        if m and m[3] in in_map:
            indent, res, arg, offs, sizes, strides, parent, sub = m.groups()
            i, typ = in_map[arg]
            pd, pe = shape_type(parent)
            sd, se = shape_type(sub)
            offsets = [x.strip() for x in offs.split(',')]
            require(parent==typ and pe==se and len(pd)==len(sd) and len(pd) in (1,2), 'invalid parent slice type')
            require(ints(sizes)==sd and ints(strides)==(1,)*len(sd), 'unsupported slice sizes/strides')
            require(all(s<=d for s,d in zip(sd,pd)) and len(offsets)==len(sd), 'invalid slice geometry')
            require(all(re.fullmatch(SSA,x) or re.fullmatch(r'\d+',x) for x in offsets), 'unsupported slice offset')
            require(not input_tokens.search(offs), 'tensor used as offset')
            out_lines.append(f'{indent}{res} = iree_tensor_ext.dispatch.tensor.load %e9_in{i}, offsets = [{offs}], sizes = [{sizes}], strides = [{strides}] : {dispatch_type(parent,"readonly")} -> {sub}')
            loads += 1
        else:
            require(not input_tokens.search(l), 'parent tensor use outside supported extract_slice: '+l.strip())
            require(not re.match(r'\s*(?:func\.|return\b|flow\.|iree_|memref\.)',l), 'unexpected operation in tile body')
            out_lines.append(l)
    require(loads>0, 'no parent slices rewritten')
    require(not any(input_tokens.search(v) for v in values), 'parent tensor returned directly')
    hargs = ', '.join(f'%e9_host{i}: {t}' for i,(_,t) in enumerate(inputs))
    host_vals = ', '.join(f'%e9_host{i}' for i in range(len(inputs)))
    host_types = ', '.join(t for _,t in inputs)
    dispatch_args = ', '.join([f'%e9_in{i}: {dispatch_type(t,"readonly")}' for i,(_,t) in enumerate(inputs)]+[f'%e9_out: {dispatch_type(output,"writeonly")}'])
    result = lines[:mi] + ['module {', f'  func.func @{entry}({hargs}) -> {output} {{', f'    %e9_result = flow.dispatch.workgroups({host_vals}) : ({host_types}) -> {output} = ({dispatch_args}) {{']
    result += [f'      {v} = flow.dispatch.workgroup.id[{i}] : index' for i,(v,_) in enumerate(pids)]
    result += ['  '+l for l in out_lines]
    result += [f'      iree_tensor_ext.dispatch.tensor.store {values[0]}, %e9_out, offsets = [{", ".join(values[1:])}], sizes = [{", ".join(map(str,tile_shape))}], strides = [{", ".join(["1"]*rank)}] : {tile} -> {dispatch_type(output,"writeonly")}', '      flow.return', '    } count() -> (index, index, index) {']
    result += [f'      %e9_count{i} = arith.constant {d} : index' for i,d in enumerate(grid)]
    result += ['      flow.return %e9_count0, %e9_count1, %e9_count2 : index, index, index','    }',f'    return %e9_result : {output}','  }','}']
    return '\n'.join(result)+'\n', (name, grid, input_ids, int(output_id[1]), loads, output)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('-o','--output',type=Path,required=True)
    p.add_argument('--entry',default='run_kernel')
    a=p.parse_args()
    text, info=convert(a.input.read_text(),a.entry)
    a.output.write_text(text)
    name,grid,inputs,out,loads,typ=info
    print(f'Converted @{name} -> @{a.entry}; grid={grid}')
    print(f'Input original arg IDs={inputs}; output original arg ID={out}')
    print(f'Dispatch loads={loads}; stores=1; output={typ}')
    print(f'Wrote {a.output}')

if __name__=='__main__':
    main()
