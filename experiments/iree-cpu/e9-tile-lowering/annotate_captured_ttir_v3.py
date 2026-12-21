#!/usr/bin/env python3
"""E9.7: specialize captured Triton TTIR using checked launch metadata.
Restricted to the named, single-entry Triton 3.8 custom assembly emitted by
capture_scaled_launch.py; not a general MLIR parser or runtime guard.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dense(values):
    return 'array<i64: ' + ', '.join(map(str, values)) + '>'


def split_args(s):
    # Split only top-level commas, not commas in attribute dictionaries/types.
    stack, out, start = [], [], 0
    pairs = {'(': ')', '[': ']', '{': '}', '<': '>'}
    tokens = re.finditer(r'"(?:\\.|[^"\\])*"|[()\[\]{}<>,]', s)
    for t in tokens:
        c = t.group()
        if c in pairs:
            stack.append(pairs[c])
        elif c in pairs.values():
            require(stack and stack.pop() == c, 'unbalanced argument syntax')
        elif c == ',' and not stack:
            out.append(s[start:t.start()].strip())
            start = t.end()
    require(not stack, 'unbalanced argument syntax')
    out.append(s[start:].strip())
    return out


HEADER = re.compile(r'(?m)^(?P<indent>[ \t]*)tt\.func public @(?P<name>[\w.$-]+)\((?P<args>[^\n]*)\) attributes \{(?P<attrs>[^{}\n]*)\} \{[ \t]*$')
ARG = re.compile(r'(?P<ssa>%[\w.$-]+)\s*:\s*(?P<type>!tt\.ptr<(?:i8|i16|i32|i64|f16|bf16|f32|f64)>|i32|i64)(?:\s+\{(?P<attrs>[^{}]*)\})?\s+loc\("(?P<name>[A-Za-z_][A-Za-z_0-9]*)"\(#[\w.$-]+\)\)')
DTYPES = {'torch.int8': ('i8', 1), 'torch.int16': ('i16', 2), 'torch.int32': ('i32', 4), 'torch.int64': ('i64', 8), 'torch.float16': ('f16', 2), 'torch.bfloat16': ('bf16', 2), 'torch.float32': ('f32', 4), 'torch.float64': ('f64', 8)}
TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|%[\w.$-]+')


def annotate(text, meta, nonnull_name):
    require(meta.get('triton_version') == '3.8.0', 'only captured Triton 3.8.0 format supported')
    require(hashlib.sha256(text.encode()).hexdigest() == meta.get('ttir_sha256'), 'TTIR/metadata hash mismatch')
    require(len(re.findall(r'(?m)^\s*tt\.func\b', text)) == 1, 'requires exactly one tt.func')
    h = HEADER.search(text)
    require(h is not None and h['name'] == meta.get('kernel'), 'unsupported function header or kernel mismatch')
    require('tts.' not in h['attrs'], 'already annotated function')
    contracts = meta['host_contracts']
    require(contracts.get('contiguous_nonempty_cpu_tensors') is True and contracts.get('disjoint_tensor_byte_ranges_at_capture') is True, 'missing capture-time host contracts')
    grid = meta['grid']
    require(len(grid) == 3 and all(type(x) is int and 0 < x < 2**31 for x in grid), 'invalid static grid')
    records = meta['arguments']
    by_name = {r['name']: r for r in records}
    require(len(by_name) == len(records) and [r['source_arg_index'] for r in records] == list(range(len(records))), 'invalid capture argument records')
    seen, new_args, mapping, replacements, constants = set(), [], [], {}, []
    all_ssa = {t.group() for t in TOKENS.finditer(text) if t.group().startswith('%')}
    nonnull = -1
    for i, arg in enumerate(split_args(h['args'])):
        a = ARG.fullmatch(arg)
        require(a is not None, f'unsupported argument syntax: {arg}')
        name, ssa, ty = a['name'], a['ssa'], a['type']
        require(name in by_name and name not in seen, f'unknown/duplicate location name: {name}')
        r = by_name[name]
        require(r['constexpr'] is False, f'constexpr remains in TTIR signature: {name}')
        seen.add(name)
        attrs = a['attrs'] or ''
        require('tts.' not in attrs, f'{name}: already annotated argument')
        if ty.startswith('!tt.ptr<'):
            require(r['kind'] == 'tensor' and r.get('dtype') in DTYPES, f'{name}: not a supported tensor')
            elem, nbytes = DTYPES[r['dtype']]
            require(ty == f'!tt.ptr<{elem}>' and r.get('element_bytes') == nbytes, f'{name}: dtype mismatch')
            shape, strides = r['shape'], r['strides']
            require(len(shape) in (1, 2) and all(type(x) is int and x > 0 for x in shape), f'{name}: unsupported shape')
            expected = [math.prod(shape[j+1:]) for j in range(len(shape))]
            require(strides == expected and r.get('contiguous') is True and r.get('nonnull') is True and r.get('device') == 'cpu' and r.get('storage_offset') == 0, f'{name}: requires dense nonnull zero-offset CPU tensor')
            require(math.prod(shape) < 2**63, f'{name}: shape too large')
            extra = 'tts.parent_shape = ' + dense([math.prod(shape)]) + ', tts.parent_strides = ' + dense([1]) + ', tts.logical_shape = ' + dense(shape)
            if a['attrs'] is not None:
                start, end = a.span('attrs')
                arg = arg[:start] + (attrs + ', ' if attrs else '') + extra + arg[end:]
            else:
                end = a.end('type')
                arg = arg[:end] + ' {' + extra + '}' + arg[end:]
            if name == nonnull_name:
                nonnull = i
        else:
            v = r.get('value')
            require(r['kind'] == 'scalar' and type(v) is int, f'{name}: requires integer scalar')
            bits = int(ty[1:])
            require(-(2**(bits-1)) <= v < 2**(bits-1), f'{name}: value out of range for {ty}')
            div = re.search(r'\btt\.divisibility\s*=\s*(\d+)\s*:', attrs)
            if div:
                require(int(div[1]) > 0 and v % int(div[1]) == 0, f'{name}: divisibility contract violated')
            c = f'%host_{name}'
            require(c not in all_ssa, f'SSA collision: {c}')
            all_ssa.add(c)
            replacements[ssa] = c
            constants.append(f'{h["indent"]}  {c} = arith.constant {v} : {ty}')
        new_args.append(arg)
        mapping.append({'ttir_arg_index': i, 'source_arg_index': r['source_arg_index'], 'name': name, 'type': ty})
    # For this exact JIT version, the observed omitted non-constexpr args are
    # integer ones (unit strides). Reject any other missing runtime arg.
    omitted = []
    for r in records:
        if r['name'] in seen or r['constexpr']:
            continue
        require(r['kind'] == 'scalar' and type(r.get('value')) is int and r['value'] == 1, f'unexplained missing runtime argument: {r["name"]}')
        omitted.append(r['name'])
    require(nonnull_name is None or nonnull >= 0, 'nonnull specialization must name a captured pointer')
    body = text[h.end():]
    # Triton reductions have explicit region block labels. Accept only the
    # simple single-line form, and reject any binding of a specialized SSA
    # name in those blocks or in operation/loop result definitions.
    labels = re.findall(r'(?m)^[ \t]*\^[^\n]*', body)
    for label in labels:
        m = re.fullmatch(r'\s*\^[\w.$-]+(?:\((.*)\))?\s*:\s*(?://.*)?', label)
        require(m is not None, f'unsupported block label: {label}')
        # Nested loc(callsite(...)) is valid in printed MLIR block arguments.
        # Validate balanced delimiters and named bindings; retain original text.
        if m[1] and m[1].strip():
            for arg in split_args(m[1]):
                require(re.fullmatch(r'%[\w.$-]+\s*:\s*.+', arg),
                        f'unsupported block argument: {arg}')
    for ssa in replacements:
        token = re.escape(ssa) + r'(?![\w.$-])'
        require(not re.search(token + r'\s*=', body), f'shadowed SSA value: {ssa}')
        require(not any(re.search(token + r'\s*:', label) for label in labels),
                f'shadowed block argument: {ssa}')
        # For other named region bindings (e.g. scf.for induction), reject
        # any exact name directly followed by a binding marker.
        require(not re.search(r'\b(?:scf\.for|scf\.forall)\s+' + token + r'\b', body),
                f'shadowed induction variable: {ssa}')
    body = TOKENS.sub(lambda t: replacements.get(t.group(), t.group()), body)
    attrs = h['attrs'].strip()
    attrs = (attrs + ', ' if attrs else '') + 'tts.grid = ' + dense(grid) + ', tts.assume_disjoint_args'
    header = h['indent'] + 'tt.func public @' + h['name'] + '(' + ', '.join(new_args) + ') attributes {' + attrs + '} {'
    result = text[:h.start()] + header + ('\n' + '\n'.join(constants) + '\n' if constants else '') + body
    report = {'kernel': h['name'], 'grid': grid, 'argument_mapping': mapping, 'omitted_unit_scalars': omitted, 'nonnull_arg': nonnull, 'specialized_scalars': {k: by_name[next(m['name'] for m in mapping if m['name'] in seen and '%host_' + m['name'] == c)]['value'] for k,c in replacements.items()}}
    return result, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ttir', type=Path)
    p.add_argument('metadata', type=Path)
    p.add_argument('--nonnull-name')
    p.add_argument('-o', '--output', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    text = a.ttir.read_bytes().decode('utf-8')
    result, report = annotate(text, json.loads(a.metadata.read_text()), a.nonnull_name)
    a.output.write_text(result)
    a.report.write_text(json.dumps(report, indent=2) + '\n')
    for m in report['argument_mapping']:
        print(f'TTIR arg {m["ttir_arg_index"]} <- source arg {m["source_arg_index"]}: {m["name"]} ({m["type"]})')
    print('Omitted unit scalar args:', report['omitted_unit_scalars'])
    print('Grid:', report['grid'], 'nonnull TTIR arg:', report['nonnull_arg'])
    print('Wrote', a.output, 'and', a.report)


if __name__ == '__main__':
    main()
