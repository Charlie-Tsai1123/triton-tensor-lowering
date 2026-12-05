#!/usr/bin/env bash

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 input.mlir_or_ttir"
    exit 1
fi

INPUT=$(realpath "$1")

ROOT="$HOME/workspace/triton-ratio"
OPT="${TRITON_SHARED_OPT_PATH:-}"

# If the environment variable is not available (for example after reboot),
# automatically locate the previously built triton-shared-opt.
if [ -z "$OPT" ] || [ ! -x "$OPT" ]; then
    OPT=$(
        find "$ROOT/triton/build" \
            -type f \
            -name 'triton-shared-opt' \
            2>/dev/null \
            | head -n 1
    )
fi

if [ -z "$OPT" ] || [ ! -x "$OPT" ]; then
    echo "ERROR: triton-shared-opt could not be found."
    echo
    echo "Expected under:"
    echo "  $ROOT/triton/build"
    echo
    echo "Or set:"
    echo "  export TRITON_SHARED_OPT_PATH=/path/to/triton-shared-opt"
    exit 1
fi

BASE=$(basename "$INPUT")
NAME="${BASE%.*}"
PARENT=$(basename "$(dirname "$INPUT")")

OUTDIR="$ROOT/results/micro/${PARENT}__${NAME}"

mkdir -p "$OUTDIR"

echo "Input:"
echo "  $INPUT"
echo

# ------------------------------------------------------------
# Stage 0: Original TTIR
# ------------------------------------------------------------
"$OPT" \
    "$INPUT" \
    -o "$OUTDIR/00_original.mlir"

# ------------------------------------------------------------
# Stage 1: TritonToStructured
# ------------------------------------------------------------
"$OPT" \
    --triton-to-structured \
    "$INPUT" \
    -o "$OUTDIR/01_structured.mlir"

# ------------------------------------------------------------
# Stage 2: Structured first, then Unstructured fallback
# ------------------------------------------------------------
"$OPT" \
    --triton-to-structured \
    --triton-to-unstructured \
    "$INPUT" \
    -o "$OUTDIR/02_unstructured.mlir"


# ------------------------------------------------------------
# Count remaining original Triton memory operations
# ------------------------------------------------------------
count_tt_memory_ops() {
    python - "$1" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()

pattern = re.compile(
    r'(?<![A-Za-z0-9_])'
    r'tt\.(?:load|store|atomic_rmw|atomic_cas)\b'
)

print(len(pattern.findall(text)))
PY
}


# ------------------------------------------------------------
# Inspect 01_structured.mlir.
#
# Classify structured memory operations by the pointer
# constructor feeding them:
#
#   tts.make_tptr
#       -> Regular Structured
#
#   tts.make_gather_scatter_tptr
#       -> Gather/Scatter Structured
#
# Supported structured memory operations:
#   tts.load
#   tts.store
#   tts.atomic_rmw
#   tts.atomic_cas
# ------------------------------------------------------------
read REGULAR_STRUCTURED GATHER_STRUCTURED < <(
    python - "$OUTDIR/01_structured.mlir" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
lines = text.splitlines()

ssa = r'%[-A-Za-z0-9_.$]+'
ssa_re = re.compile(ssa)

make_gs_re = re.compile(
    rf'^\s*({ssa})\s*=\s*tts\.make_gather_scatter_tptr\b'
)

make_regular_re = re.compile(
    rf'^\s*({ssa})\s*=\s*tts\.make_tptr\b'
)

# Match both quoted generic form and custom assembly form.
mem_op_re = re.compile(
    r'(?:"tts\.(?:load|store|atomic_rmw|atomic_cas)"'
    r'|\btts\.(?:load|store|atomic_rmw|atomic_cas)\b)'
)

ptr_kind = {}

regular = 0
gather = 0

# Process in textual order.
#
# This is important because SSA names may be reused in nested
# regions. A pointer constructor should only affect operations
# appearing after that definition.
for line in lines:

    # First record pointer constructors.
    m = make_gs_re.search(line)
    if m:
        ptr_kind[m.group(1)] = "gather"
        continue

    m = make_regular_re.search(line)
    if m:
        ptr_kind[m.group(1)] = "regular"
        continue

    # Then inspect structured memory operations.
    m = mem_op_re.search(line)
    if not m:
        continue

    # Only inspect SSA operands after the operation name.
    # This avoids mistaking an SSA result on the LHS for
    # a pointer operand, and also works for resultless stores.
    op_text = line[m.end():]
    operands = ssa_re.findall(op_text)

    ptr = next(
        (operand for operand in operands if operand in ptr_kind),
        None
    )

    if ptr is None:
        continue

    if ptr_kind[ptr] == "regular":
        regular += 1
    elif ptr_kind[ptr] == "gather":
        gather += 1

print(regular, gather)
PY
)


# ------------------------------------------------------------
# Count explicit generic unstructured operations generated
# after TritonToUnstructured.
# ------------------------------------------------------------
GENERIC_UNSTRUCTURED_OPS=$(
    python - "$OUTDIR/02_unstructured.mlir" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()

pattern = re.compile(
    r'\btts\.(?:'
    r'gather|'
    r'scatter|'
    r'unstructured_atomic_rmw|'
    r'unstructured_atomic_cas'
    r')\b'
)

print(len(pattern.findall(text)))
PY
)


TOTAL=$(count_tt_memory_ops "$OUTDIR/00_original.mlir")
AFTER_STRUCTURED=$(count_tt_memory_ops "$OUTDIR/01_structured.mlir")
AFTER_UNSTRUCTURED=$(count_tt_memory_ops "$OUTDIR/02_unstructured.mlir")

STRUCTURED_COVERAGE=$((TOTAL - AFTER_STRUCTURED))
UNSTRUCTURED_FALLBACK=$((AFTER_STRUCTURED - AFTER_UNSTRUCTURED))
UNSUPPORTED=$AFTER_UNSTRUCTURED

CLASSIFIED_STRUCTURED=$((REGULAR_STRUCTURED + GATHER_STRUCTURED))
OTHER_STRUCTURED=$((STRUCTURED_COVERAGE - CLASSIFIED_STRUCTURED))

percentage() {
    awk \
        -v value="$1" \
        -v total="$TOTAL" \
        'BEGIN {
            if (total == 0)
                printf "0.00";
            else
                printf "%.2f", value * 100.0 / total;
        }'
}


echo "========================================"
echo " Triton Shared Memory Access Analysis"
echo "========================================"
echo
echo "Original TT memory ops              : $TOTAL"
echo "Remaining after Structured          : $AFTER_STRUCTURED"
echo "Remaining after Unstructured        : $AFTER_UNSTRUCTURED"
echo

echo "----------------------------------------"
echo " Pass routing"
echo "----------------------------------------"
echo "Structured-pass coverage            : $STRUCTURED_COVERAGE ($(percentage "$STRUCTURED_COVERAGE")%)"
echo "Unstructured fallback               : $UNSTRUCTURED_FALLBACK ($(percentage "$UNSTRUCTURED_FALLBACK")%)"
echo "Unsupported                         : $UNSUPPORTED ($(percentage "$UNSUPPORTED")%)"
echo

echo "----------------------------------------"
echo " Access-pattern classification"
echo "----------------------------------------"
echo "Regular Structured                  : $REGULAR_STRUCTURED ($(percentage "$REGULAR_STRUCTURED")%)"
echo "Gather/Scatter Structured           : $GATHER_STRUCTURED ($(percentage "$GATHER_STRUCTURED")%)"
echo "Other/Unclassified Structured       : $OTHER_STRUCTURED ($(percentage "$OTHER_STRUCTURED")%)"
echo "Generic Unstructured                : $UNSTRUCTURED_FALLBACK ($(percentage "$UNSTRUCTURED_FALLBACK")%)"
echo "Unsupported                         : $UNSUPPORTED ($(percentage "$UNSUPPORTED")%)"
echo

echo "Explicit tts.gather/scatter/atomic  : $GENERIC_UNSTRUCTURED_OPS"
echo

if [ "$GENERIC_UNSTRUCTURED_OPS" -ne "$UNSTRUCTURED_FALLBACK" ]; then
    echo "NOTE:"
    echo "  Generic-unstructured routing count and explicit"
    echo "  tts.gather/scatter count differ."
    echo "  Inspect 02_unstructured.mlir manually."
    echo
fi

if [ "$OTHER_STRUCTURED" -lt 0 ]; then
    echo "WARNING:"
    echo "  Structured textual classification exceeded"
    echo "  pass-routing coverage."
    echo "  The textual SSA classifier needs inspection."
    echo
fi

echo "IR outputs:"
echo "  $OUTDIR/00_original.mlir"
echo "  $OUTDIR/01_structured.mlir"
echo "  $OUTDIR/02_unstructured.mlir"
