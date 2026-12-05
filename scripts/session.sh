#!/usr/bin/env bash
# Triton Ratio project session helper
# Load with:
#   source ~/workspace/triton-ratio/scripts/session.sh

TRITON_RATIO_ROOT="${TRITON_RATIO_ROOT:-$HOME/workspace/triton-ratio}"
export TRITON_RATIO_ROOT

export TRITON_SHARED_OPT_PATH="$(
    find "$TRITON_RATIO_ROOT/triton/build" -type f -name 'triton-shared-opt' 2>/dev/null | head -n 1
)"

_tr_deactivate() {
    if declare -F deactivate >/dev/null 2>&1; then
        deactivate
    fi
}

use_inductor() {
    _tr_deactivate
    source "$TRITON_RATIO_ROOT/.venv-inductor/bin/activate"
    unset VLLM_CACHE_ROOT VLLM_USE_FLASHINFER_SAMPLER VLLM_DISABLE_COMPILE_CACHE VLLM_USE_AOT_COMPILE
    echo "[triton-ratio] Inductor venv activated"
    python --version
}

use_vllm() {
    _tr_deactivate
    source "$TRITON_RATIO_ROOT/.venv-vllm/bin/activate"
    export VLLM_USE_FLASHINFER_SAMPLER=0
    export VLLM_DISABLE_COMPILE_CACHE=1
    export VLLM_USE_AOT_COMPILE=0
    echo "[triton-ratio] vLLM venv activated"
    python --version
}

setup_inductor_dump() {
    [[ $# -eq 1 ]] || { echo "Usage: setup_inductor_dump <experiment_name>"; return 1; }
    local name="$1"
    local dump="$TRITON_RATIO_ROOT/dumps/inductor/$name"
    local cache="$TRITON_RATIO_ROOT/cache/inductor/$name"

    rm -rf "$dump" "$cache"
    mkdir -p "$dump" "$cache"

    export TRITON_KERNEL_DUMP=1
    export TRITON_ALWAYS_COMPILE=1
    export TRITON_DUMP_DIR="$dump"
    export TORCHINDUCTOR_CACHE_DIR="$cache"

    echo "TRITON_DUMP_DIR=$TRITON_DUMP_DIR"
    echo "TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"
}

setup_vllm_dump() {
    [[ $# -eq 1 ]] || { echo "Usage: setup_vllm_dump <experiment_name>"; return 1; }
    local name="$1"
    local dump="$TRITON_RATIO_ROOT/dumps/vllm/$name"
    local cache="$TRITON_RATIO_ROOT/cache/vllm/$name"

    rm -rf "$dump" "$cache"
    mkdir -p "$dump" "$cache/inductor" "$cache/vllm"

    export TRITON_KERNEL_DUMP=1
    export TRITON_ALWAYS_COMPILE=1
    export TRITON_DUMP_DIR="$dump"
    export TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
    export VLLM_CACHE_ROOT="$cache/vllm"

    export VLLM_USE_FLASHINFER_SAMPLER=0
    export VLLM_DISABLE_COMPILE_CACHE=1
    export VLLM_USE_AOT_COMPILE=0

    echo "TRITON_DUMP_DIR=$TRITON_DUMP_DIR"
    echo "TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"
    echo "VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT"
}

analyze_dump() {
    [[ $# -ge 2 && $# -le 3 ]] || {
        echo "Usage: analyze_dump <inductor|vllm> <experiment_name> [csv_name]"
        return 1
    }

    local backend="$1"
    local name="$2"
    local csv="${3:-$name.csv}"

    python "$TRITON_RATIO_ROOT/scripts/analyze_directory.py"         "$TRITON_RATIO_ROOT/dumps/$backend/$name"         --output "$TRITON_RATIO_ROOT/results/$csv"
}

count_ttir() {
    [[ $# -eq 2 ]] || { echo "Usage: count_ttir <inductor|vllm> <experiment_name>"; return 1; }
    find "$TRITON_RATIO_ROOT/dumps/$1/$2" -type f -name '*.ttir' | wc -l
}

list_ttir() {
    [[ $# -eq 2 ]] || { echo "Usage: list_ttir <inductor|vllm> <experiment_name>"; return 1; }
    find "$TRITON_RATIO_ROOT/dumps/$1/$2" -type f -name '*.ttir' -printf '%f\n' | sort
}

triton_ratio_status() {
    echo "ROOT=$TRITON_RATIO_ROOT"
    echo "VIRTUAL_ENV=${VIRTUAL_ENV:-<none>}"
    echo "TRITON_SHARED_OPT_PATH=${TRITON_SHARED_OPT_PATH:-<unset>}"
    echo "TRITON_DUMP_DIR=${TRITON_DUMP_DIR:-<unset>}"
    echo "TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-<unset>}"
    echo "VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-<unset>}"
    echo "VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-<unset>}"
    echo "VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-<unset>}"
    echo "VLLM_USE_AOT_COMPILE=${VLLM_USE_AOT_COMPILE:-<unset>}"
}

triton_ratio_help() {
    cat <<'EOF'

After reboot:
  cd ~/workspace/triton-ratio
  source scripts/session.sh

Switch venv:
  use_inductor
  use_vllm

Create CLEAN dump/cache directories:
  setup_inductor_dump qwen05b_seq128
  setup_vllm_dump qwen05b_prefill_seq128

Analyze existing dumps:
  analyze_dump inductor qwen05b_seq128 qwen05b_seq128.csv
  analyze_dump vllm qwen05b_prefill_seq128 qwen05b_vllm_prefill_seq128.csv

Inspect dumps:
  count_ttir vllm qwen05b_prefill_seq128
  list_ttir vllm qwen05b_prefill_seq128

Current state:
  triton_ratio_status

NOTE:
  setup_*_dump deletes that experiment's old dump/cache directories.
  Do not run setup_*_dump when you only want to analyze existing results.

EOF
}

echo "[triton-ratio] session loaded"
echo "  root: $TRITON_RATIO_ROOT"
echo "  opt : ${TRITON_SHARED_OPT_PATH:-NOT FOUND}"
echo "Run: triton_ratio_help"
export TSOPT="$TRITON_RATIO_ROOT/triton/build/cmake.linux-x86_64-cpython-3.14/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt"