#!/usr/bin/env bash

set -u
set -o pipefail

ROOT="$HOME/workspace/triton-ratio"

DUMP_ROOT="$ROOT/dumps/vllm/qwen05b_prefill_seq128"

OUT="$ROOT/results/unsupported_review/qwen05b_prefill_seq128"

TSOPT="$ROOT/triton/build/cmake.linux-x86_64-cpython-3.14/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt"

rm -rf "$OUT"
mkdir -p "$OUT"

# ------------------------------------------------------------
# Check required passes
# ------------------------------------------------------------

HELP="$("$TSOPT" --help 2>&1)"

for p in canonicalize cse; do
    if ! grep -q -- "--$p" <<< "$HELP"; then
        echo "ERROR: --$p not found in triton-shared-opt"
        exit 1
    fi
done

CLEAN=(--canonicalize --cse)

if grep -q -- "--sccp" <<< "$HELP"; then
    CLEAN+=(--sccp)
fi

CLEAN+=(--canonicalize)

echo "Cleanup pipeline:"
printf '  %s\n' "${CLEAN[@]}"
echo


# ------------------------------------------------------------
# Count raw Triton memory operations
# ------------------------------------------------------------

count_raw_memops() {
    local file="$1"

    if [ ! -f "$file" ]; then
        echo "-1"
        return
    fi

    grep -Eo \
        '"?tt\.(load|store|atomic_rmw|atomic_cas)"?' \
        "$file" 2>/dev/null \
        | wc -l
}


# ------------------------------------------------------------
# Manifest
# ------------------------------------------------------------

MANIFEST="$OUT/manifest.tsv"

printf \
"source\toriginal\tbaseline_after_structured\tbaseline_unsupported\tpreclean_original\tpreclean_after_structured\tpreclean_unsupported\tfullclean_unsupported\n" \
> "$MANIFEST"


# ------------------------------------------------------------
# Process every TTIR
# ------------------------------------------------------------

find "$DUMP_ROOT" -type f -name '*.ttir' -print0 |
while IFS= read -r -d '' SRC; do

    REL="${SRC#$DUMP_ROOT/}"

    REL_DIR="$(dirname "$REL")"
    BASE="$(basename "$SRC" .ttir)"

    CASE="$OUT/$REL_DIR/$BASE"

    mkdir -p "$CASE"

    echo "============================================================"
    echo "$REL"
    echo "============================================================"

    cp "$SRC" "$CASE/00_original.ttir"

    ORIGINAL=$(count_raw_memops "$CASE/00_original.ttir")


    # ========================================================
    # A. BASELINE
    # ========================================================

    "$TSOPT" \
        "$CASE/00_original.ttir" \
        --triton-to-structured \
        > "$CASE/A1_structured.mlir" \
        2> "$CASE/A1_structured.log"

    A1=$?

    if [ "$A1" -eq 0 ]; then
        "$TSOPT" \
            "$CASE/00_original.ttir" \
            --triton-to-structured \
            --triton-to-unstructured \
            > "$CASE/A2_unstructured.mlir" \
            2> "$CASE/A2_unstructured.log"

        A2=$?
    else
        A2=1
    fi

    if [ "$A1" -eq 0 ]; then
        BASE_R1=$(count_raw_memops "$CASE/A1_structured.mlir")
    else
        BASE_R1=-1
    fi

    if [ "$A2" -eq 0 ]; then
        BASE_R2=$(count_raw_memops "$CASE/A2_unstructured.mlir")
    else
        BASE_R2=-1
    fi


    # ========================================================
    # B. PRE-CLEAN ONLY
    # ========================================================

    "$TSOPT" \
        "$CASE/00_original.ttir" \
        "${CLEAN[@]}" \
        > "$CASE/B0_cleaned.mlir" \
        2> "$CASE/B0_cleaned.log"

    B0=$?

    if [ "$B0" -eq 0 ]; then

        CLEAN_TOTAL=$(count_raw_memops "$CASE/B0_cleaned.mlir")

        "$TSOPT" \
            "$CASE/B0_cleaned.mlir" \
            --triton-to-structured \
            > "$CASE/B1_structured.mlir" \
            2> "$CASE/B1_structured.log"

        B1=$?

        "$TSOPT" \
            "$CASE/B0_cleaned.mlir" \
            --triton-to-structured \
            --triton-to-unstructured \
            > "$CASE/B2_unstructured.mlir" \
            2> "$CASE/B2_unstructured.log"

        B2=$?

    else

        CLEAN_TOTAL=-1
        B1=1
        B2=1

    fi

    if [ "$B1" -eq 0 ]; then
        PRE_R1=$(count_raw_memops "$CASE/B1_structured.mlir")
    else
        PRE_R1=-1
    fi

    if [ "$B2" -eq 0 ]; then
        PRE_R2=$(count_raw_memops "$CASE/B2_unstructured.mlir")
    else
        PRE_R2=-1
    fi


    # ========================================================
    # C. FULL CLEANUP BETWEEN PASSES
    # ========================================================

    "$TSOPT" \
        "$CASE/00_original.ttir" \
        "${CLEAN[@]}" \
        --triton-to-structured \
        "${CLEAN[@]}" \
        --triton-to-unstructured \
        "${CLEAN[@]}" \
        > "$CASE/C_fullclean.mlir" \
        2> "$CASE/C_fullclean.log"

    C=$?

    if [ "$C" -eq 0 ]; then
        FULL_R2=$(count_raw_memops "$CASE/C_fullclean.mlir")
    else
        FULL_R2=-1
    fi


    # ========================================================
    # Save unsupported excerpts
    # ========================================================

    if [ "$A2" -eq 0 ]; then

        grep -nE \
            'tt\.(load|store|atomic_rmw|atomic_cas)' \
            "$CASE/A2_unstructured.mlir" \
            > "$CASE/A_unsupported_ops.txt" || true

        grep -nE \
            -B 10 -A 15 \
            'tt\.(load|store|atomic_rmw|atomic_cas)' \
            "$CASE/A2_unstructured.mlir" \
            > "$CASE/A_unsupported_context.txt" || true

    fi


    if [ "$B2" -eq 0 ]; then

        grep -nE \
            'tt\.(load|store|atomic_rmw|atomic_cas)' \
            "$CASE/B2_unstructured.mlir" \
            > "$CASE/B_unsupported_ops.txt" || true

        grep -nE \
            -B 10 -A 15 \
            'tt\.(load|store|atomic_rmw|atomic_cas)' \
            "$CASE/B2_unstructured.mlir" \
            > "$CASE/B_unsupported_context.txt" || true

    fi


    # ========================================================
    # Summary per kernel
    # ========================================================

    {
        echo "Source: $REL"
        echo
        echo "Original memory ops:            $ORIGINAL"
        echo
        echo "A. Baseline"
        echo "  after Structured:             $BASE_R1"
        echo "  Unsupported after Unstructured: $BASE_R2"
        echo
        echo "B. Pre-clean"
        echo "  memory ops after cleanup:     $CLEAN_TOTAL"
        echo "  after Structured:             $PRE_R1"
        echo "  Unsupported after Unstructured: $PRE_R2"
        echo
        echo "C. Full-clean"
        echo "  Unsupported after Unstructured: $FULL_R2"
    } > "$CASE/summary.txt"


    printf \
"%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
"$REL" \
"$ORIGINAL" \
"$BASE_R1" \
"$BASE_R2" \
"$CLEAN_TOTAL" \
"$PRE_R1" \
"$PRE_R2" \
"$FULL_R2" \
>> "$MANIFEST"

done


echo
echo "Finished."
echo
echo "Results:"
echo "$OUT"
echo
echo "Manifest:"
echo "$MANIFEST"