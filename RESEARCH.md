# Triton Tensor Lowering 研究紀錄與實驗重現指南

最後更新：2026-12-21。本文件是整個研究專案的統一紀錄，CPU、NPU 的實驗指令、結果、分析、限制都更新在這裡；不另外替每個實驗建立一份研究 Markdown。原本 repository 的 README.md 可以保留作為專案簡介。

## 0. 要如何使用這份文件？

| 情況 | 要做的步驟 |
|---|---|
| 從頭重建實驗環境並跑完整 CPU 實驗 | 路徑 A：A1–A4，再執行共用步驟 C1–C4 |
| 下次回到目前已經建好的環境，要重現 CPU 實驗 | 路徑 B：B1，再執行共用步驟 C1–C4 |
| 只是想重新測量原本產生好的 IR | 直接執行 C4 的 benchmark 部分，不重新 capture 或 lowering |

完整重現指從已保存的 Triton、Triton Shared 原始碼、vLLM kernel、輸入資料和相容的 LLVM/MLIR build dependency 開始，重建 Python 實驗環境、重新編譯我們的 pass，再從 Triton kernel 重新產生 TTIR、Tensor IR、Flow IR、VMFB 並驗證和測量。2026-12-21 已以此方式成功重現。**不是從一台完全空白的機器重新編譯整套 LLVM/MLIR**：本次重用原本相容的 LLVM、CMake build tree 與 build 用的 .venv-shared；全新 checkout 的 bootstrap 和 build dependency 安裝仍待另外驗證。

指令以 Ubuntu 的 Bash 為例。請在同一個終端機照順序執行，後面的指令會用到先前的環境變數。文件將此次成功執行的指令整理成可重複使用的區塊，增加日期備份、路徑與退出狀態檢查；這些整理過的區塊已做 shell 語法檢查，但不代表每一個新命名或防護分支已在研究電腦執行。

## 1. 研究目標與目前在測什麼

### 1.1 動機

給定一個現有的、通常是針對 GPU 設計的 Triton kernel，以及一個目標硬體和其工具鏈。在沒有原始高階 model graph 的情況下，透過 MLIR 恢復 structured memory access 和 tensor 語意，使 kernel 能夠重用 MLIR 生態系中的編譯器、最佳化與硬體部署能力。

```text
                    現有 GPU-oriented Triton kernel（例如 vLLM）
                                     |
                             MLIR 語意恢復
                            /               \
              有可用的 native Triton SPMD     目標工具鏈無 native Triton SPMD
                   （CPU 情境）                    （Genio 720 NPU 情境）
                       |                                  |
                 Tensor/Linalg/Flow                 Tensor -> StableHLO
                       |                                  |
                 IREE LLVM CPU                    converter -> TFLite -> LiteRT
                       |                                  |
              重用既有 compiler 最佳化              驗證 vendor delegate / NPU
```

CPU 情境可以與 Triton CPU 比較正確性、效能，並分析既有 tiling、packing、vectorization 和指令選擇如何發揮作用。NPU 情境側重原本無法直接執行 Triton kernel 的工具鏈，能否透過 graph/runtime 接通，以及實際硬體 delegation。效能不是唯一目標；有變慢的 kernel 同樣應該記錄原因和限制。

### 1.2 現階段 CPU 實驗的問題

1. 能否把 vLLM 的手寫 Triton kernel 自動轉換成 IREE 能執行的 tile-preserving Flow IR？
2. 從重建環境、重新編譯 pass 到重新 capture/轉換，是否可以得到相同的 IR 和正確的結果？
3. Triton CPU 原始版本與為 lowering 相容性修改的版本，效能差多少？
4. 如果保留原來的 Triton tile，IREE 還能做哪些最佳化？
5. 如果可提供 whole tensor contraction 表示，IREE 的 data tiling/packing 是否能進一步改善結果？

第 1、2 點目前已完成。第 5 點是手動 whole tensor IR 的對照實驗，用於證明最佳化重用的可能性，**不是已完成的自動 global contraction recovery**。

## 2. 專案架構、檔案用途與版本

### 2.1 Repository 位置

```text
~/workspace/triton-tensor-lowering/
├── RESEARCH.md                   # 本文件：全部研究、指令與結果
├── README.md                     # 原有專案簡介
├── triton/                       # Triton submodule、編譯器 build
├── triton_shared/                # Triton Shared 與自訂 C++ Pass
├── stablehlo-src/                # StableHLO 與自訂 tensor-to-StableHLO conversion
├── scripts/, workloads/, examples/
├── results/                      # 過去語意恢復、StableHLO/LiteRT 的實驗產物
└── experiments/
    ├── iree-cpu/
    │   ├── .venv-iree -> .venv-iree-repro
    │   ├── .venv-triton-cpu -> .venv-triton-cpu-repro
    │   ├── .venv-iree-repro/       # Python 3.12 IREE compiler/runtime
    │   ├── .venv-triton-cpu-repro/ # Python 3.12 Triton CPU/PyTorch
    │   ├── reproduction/         # 套件版本、build、capture、lowering log
    │   ├── e1-gemm/ ... e6-kernel-survey/ # 先前探索性實驗
    │   ├── e7-scaled-gemm/       # vLLM kernel、輸入與參考值、whole tensor IR
    │   ├── e8-tiling-ablation/   # 先前手寫 tiling ablation
    │   └── e9-tile-lowering/     # 目前正式 CPU reproduction
    └── npu/                     # 下一階段 Genio 720 NPU 實驗
```

注意：目前保留舊研究目錄作為備份，但新 .venv-iree-repro 與 .venv-triton-cpu-repro 已實際建立在新專案內。上方短名稱使用相對 symbolic link，避免修改既有 benchmark scripts，同時不再依賴原先 triton-iree-study 的 Python venv。舊的 .venv-*-old-link 仍是備份連結。

舊目錄遷移已完成：將 ~/workspace/triton-iree-study/e*/ 複製至 experiments/iree-cpu/，保留原始資料；新位置的 IREE migration smoke test 已 PASS，最大誤差 1.9073486e-06。遷移不需要重做，若將來要清理舊目錄，先確認還有哪些相依腳本或備份，不要直接刪除。

Git repository 與此次測試時的版本：

| Repository | Commit / Branch |
|---|---|
| [triton-tensor-lowering](https://github.com/Charlie-Tsai1123/triton-tensor-lowering) | fe098cb（main） |
| Triton submodule | 142586f90aac9b917af1081e4697b085027e13b2 |
| [Triton Shared](https://github.com/Charlie-Tsai1123/triton-shared/tree/d87ca23a693b0e95a9888c5df28dea97e81724c4) | d87ca23a693b0e95a9888c5df28dea97e81724c4；research/tile-preserving-iree |
| [StableHLO](https://github.com/Charlie-Tsai1123/stablehlo/tree/0184516fa17afe4905c07b365b24d671a0d20a9b) | 0184516fa17afe4905c07b365b24d671a0d20a9b |

**重要：** 此次 TileAccessAnalysisPass.cpp、TileIntAccumulationPass.cpp、測試及 pass registration 在 Git working tree 中有未提交變更；單獨 clone 上面的 commit 不會取得這些新 Pass。請保留現有原始碼，之後需要提交到正確 submodule branch 及更新上層 submodule pin，或另存 source patch，才能在另一台機器完整取得相同實作。不要執行 git reset --hard、git clean 或用 submodule update 覆蓋修改。新增 Git commit 之前，先排除 venv、NPY 大型資料、vmfb、codegen dump、備份與 build artifacts。

### 2.2 vLLM 測試檔案用途

測試來源是 vLLM 的手寫 Triton kernel：`vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py` 中的 `scaled_mm_kernel`（相對於 vLLM Python package）。

| 路徑（相對 experiments/iree-cpu） | 檔案用途 |
|---|---|
| e7-scaled-gemm/vllm_scaled_kernel.py | 本地保存的原始 vLLM Scaled GEMM kernel，作為原始 Triton CPU baseline |
| e7-scaled-gemm/diagnose_scale_load/vllm_scaled_kernel.py | 為 Triton Shared 相容性調整的 kernel：七處 i64 index cast 改 i32、兩個 2D scale load 改 1D load 再 expand |
| e7-scaled-gemm/bench_scaled.py | 之前的 Scaled GEMM 測試程式 |
| e7-scaled-gemm/i8_A.npy、i8_B.npy | INT8 GEMM 兩個輸入矩陣 |
| e7-scaled-gemm/i8_SA.npy、i8_SB.npy、i8_Bias.npy | FP32 row scale、column scale 與 bias |
| e7-scaled-gemm/i8_Ref.npy | 數值正確性參考結果 |
| e7-scaled-gemm/scaled_i8.mlir | **手寫**等價 whole tensor Linalg matmul + scaling/bias epilogue 的對照 IR |
| e9-tile-lowering/capture_scaled_launch.py | 執行 Triton kernel 並取得實際的 TTIR、launch metadata、正確性 |
| e9-tile-lowering/annotate_captured_ttir.py | 讀取 host launch metadata，將 shape、stride、grid、scalar contract 加入 TTIR |
| e9-tile-lowering/tile_to_iree.py | 讀取受限且已驗證的 tensor tile-function ABI，生成 IREE Flow；是 Python adapter，不是通用 MLIR pass |
| e9-tile-lowering/benchmark_e9_success.py | 共用 benchmark helper，提供載入 kernel、IREE benchmark 與資料檔案 mapping |
| e9-tile-lowering/analyze_e9_gemm.py | 建立四個 Triton source variants、編譯三個 IREE variants，執行正確性驗證、benchmark、輸出 IR/LLVM/assembly |
| e9-tile-lowering/capture_i8/ | 目前從最新實驗自動生成的各階段 IR 與 launch.json |
| e9-tile-lowering/e9_codegen_analysis/ | 最新七組 benchmark 結果、compile/run log、IR 和機器碼 |
| reproduction/requirements-iree.txt | IREE Python 環境的完整套件清單 |
| reproduction/requirements-triton-cpu.txt | Triton CPU 環境的完整套件清單，包含 Triton CPU wheel URL |
| reproduction/shared_build.log、compiler_hashes.txt | 此次新編譯 pass 的 log 與原始碼、binary SHA-256 |
| reproduction/capture.log、lowering.log | 此次重新 capture 和轉換的 log |

輸入固定為 M=N=K=1024、A/B signed i8、i32 accumulator、FP32 scale/bias/output，bias 非 null，contiguous row-major、捕捉時 input/output 不重疊。BLOCK_SIZE_M/N/K = 32/128/32，grid = [256,1,1]，每個 program 有 32 個 K iterations。等價輸出：

`C[m,n] = float(sum_k(A[m,k]*B[k,n])) * SA[m] * SB[n] + Bias[n]`

在相同 shape、launch、參考值和數值容忍度下比較，不能將修改版直接報成完全未修改的 vLLM kernel。

## 3. Compiler 流程及 Pass 的實作位置

### 3.1 保留 Triton tiling 的自動化路徑

```text
vLLM adapted scaled_mm_kernel + wrapper 取得的 launch metadata
    │ capture_scaled_launch.py
    ▼
captured.ttir + launch.json
    │ annotate_captured_ttir.py
    ▼
annotated.ttir
    │ --triton-to-structured
    ▼
01_structured.mlir
    │ --canonicalize --cse
    ▼
02_midopt.mlir
    │ --triton-to-unstructured
    ▼
03_unstructured.mlir
    │ --triton-arith-to-linalg
    ▼
04_linalg.mlir (tt.func、TTS pointer/load/store、Linalg、SCF)
    │ --tile-access-analysis="... rewrite-tile=true"
    │ --canonicalize --cse
    │ --tile-int-accumulation
    │ --remove-dead-values --canonicalize --cse
    ▼
05_tile.mlir (Tensor/Linalg/SCF tile function)
    │ tile_to_iree.py
    ▼
06_flow.mlir (flow.dispatch.workgroups)
    │ iree-compile，llvm-cpu backend
    ▼
IREE Flow / Stream / HAL / CPU Codegen / VM
    ▼
VMFB + embedded CPU machine code
    │ iree-run-module / iree-benchmark-module
    ▼
IREE local-task Runtime → CPU
```

### 3.2 Pass 實作位置

下表 C++ 路徑皆相對於根目錄的 `triton_shared/`。

| Pass | 位置 | 功能 |
|---|---|---|
| --triton-to-structured | lib/Conversion/TritonToStructured/ | 分析指標算術，恢復 structured memory access，建立 TTS 表示 |
| --canonicalize、--cse | 上游 MLIR 標準 transforms | 簡化 IR、消除共用子表達式 |
| --triton-to-unstructured | lib/Conversion/TritonToUnstructured/ | 將剩餘的非結構化 access 表示化 |
| --triton-arith-to-linalg | lib/Conversion/TritonArithToLinalg/ | 將計算轉為 Linalg，包括 dot 到 tile-local matmul |
| --tile-access-analysis | lib/Conversion/StructuredToTensor/TileAccessAnalysisPass.cpp | 我們新增的 pass；檢查靜態 access geometry、full masks、邊界、互不重疊且完整的輸出寫入（依賴 host contracts），恢復為 tensor tile function |
| --tile-int-accumulation | lib/Conversion/StructuredToTensor/TileIntAccumulationPass.cpp | 我們新增的 pass；將已識別的 signed i8 matmul 與 modular i32 累加正規化為 destination-style accumulation |
| --remove-dead-values | 上游 MLIR 標準 transforms | 移除不再需要的 SSA value 和 loop-carried state |
| Pass 定義與註冊 | include/triton-shared/Conversion/StructuredToTensor/Passes.td、StructuredToTensor.h；lib/Conversion/StructuredToTensor/CMakeLists.txt | 定義 pass options、註冊、加入 build |

舊版 StructuredToTensorPass.cpp、UnstructuredToTensorPass.cpp、ArgToTensorPass.cpp、WholeGridToTensorPass.cpp 同樣位於 StructuredToTensor 目錄，仍用於既有 tensor/lifting 研究，但**不是這個 E9 tile-preserving pipeline 所有實際呼叫的 passes**。不要因為 repository 內有 WholeGridToTensorPass，就宣稱它已將本次 GEMM 自動恢復成 whole tensor。

### 3.3 我們的 tile rewrite 與 IREE 介接

此次 TileAccessAnalysis 實際檢查 256 programs：

- arg0 (A) 讀取 [32,32]，共 8192 次；arg1 (B) 讀取 [32,128]，共 8192 次。
- arg2 row scale [32]、arg3 column scale [128]、arg5 bias [128]，各 256 次。
- arg4 (C) 寫入 [32,128]，共 256 次；coverage 1,048,576 / 1,048,576。
- PASS: full masks, in-bounds slices, disjoint full output writes（under host contracts）。共 238080 scalar steps。
- TileIntAccumulation normalized=1。

`05_tile.mlir` 的 tile function 接收五個完整 input tensors 和三個 program ID index，回傳一個 tensor<32x128xf32> 及輸出座標。其內部維持 scf.for K reduction、tensor.extract_slice 和 linalg.matmul，並執行 FP32 scaling/bias epilogue。這並沒有消除原本 GPU-oriented tile。

Python Flow adapter 會：
1. 建立 host entry @scaled_mm。
2. 將 program ID 改成 flow.dispatch.workgroup.id。
3. 將 tensor slices 映射成 iree_tensor_ext.dispatch.tensor.load。
4. 將輸出 tile 和座標映射成 iree_tensor_ext.dispatch.tensor.store。
5. 保留 256 個 workgroups，其中有 5 個靜態 load op 與 1 個 store op。

**IREE 入口是帶有 Flow op 的 MLIR module**。我們仍以正常 `iree-compile` pipeline 編譯（沒有指定 --compile-from=flow），只是已經設立 dispatch 邊界。後續 Stream、HAL、CPU Codegen、LLVM 與 VM 由 IREE 原本的 compiler 處理。

IREE compiler/runtime 由 wheel 安裝，本專案並未 build IREE compiler source。可在 `e9_codegen_analysis/<case>/dump/` 查看 configured_module_*.mlir、*.codegen.ll、*.optimized.ll、*.s 和 *.disasm，確認 IREE 選擇的 pipeline/IR，而不是將 IREE 既有 optimization 誤認為我們自己寫的 pass。

### 3.4 Whole tensor 對照路徑

```text
（目前手寫）e7-scaled-gemm/scaled_i8.mlir
    ↓ Tensor/Linalg 完整 1024×1024×1024 contraction
正常 IREE pipeline（由 IREE 建立 dispatch）
    ├── --iree-opt-data-tiling=false → W_whole_off
    └── --iree-opt-data-tiling=true  → W_whole_on
```

兩個 whole tensor case 的 MLIR 完全相同，只切換 data tiling。E_tile 與 W_whole 的 dispatch 形式及 distribution flags 不相同，所以 E_tile vs W_whole 不是純粹只改 detile 的單因子實驗。

## 4. 環境資訊

| 項目 | 驗證過的設定 |
|---|---|
| CPU | AMD Ryzen 7 260，Zen 4、8 physical cores / 16 logical CPUs |
| SIMD | AVX2、AVX-512、VNNI |
| Cache | L1d 32 KiB/core、L2 1 MiB/core、L3 16 MiB shared |
| Python | 3.12.14（兩個 benchmark 虛擬環境） |
| uv | 0.13.9 |
| Triton CPU | 3.8.0+cpu（triton.__version__ 輸出 3.8.0） |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.5 |
| IREE | 3.14.0rc20261115 @ 5332c68297a68fafd596277d7686f91009ebf1cb，LLVM 24.0.0git |
| Triton Shared build | TritonRelBuildWithAsserts、/usr/bin/clang++、Ninja |
| 用來 build Triton 的 LLVM | ~/.triton/llvm/llvm-b010a18d-ubuntu-x64-1/lib/cmake/llvm |
| Build 用 Python | ~/workspace/triton-ratio/.venv-shared/bin/python（現有 build prerequisite） |
| IREE CPU target | host (znver4)，O2 |
| CPU affinity / threads | 12/21 實測 0,1,2,3,4,5,6,7；Triton num_cpu_threads=8、IREE local-task 8 topology groups |
| 磁碟 | 重新建置前 /home 約剩 17 GiB；既有 Triton build 約 5.3 GiB |

Triton Shared 使用的 LLVM 預編譯資源與 IREE wheel 內的 LLVM 是不同 compiler dependency，不應混為一談。

---

## 5. 路徑 A：從環境建置到完整重現

**適用情況：** 已有研究原始碼與相容的 CMake/LLVM dependency，想重新建置實驗用虛擬環境、重新編譯我們的 passes、重新從 kernel 產生 IR 並測量。此次於 2026-12-21 走的就是這個流程。

以下 A1–A4 完成後接第 7 節共用步驟 C1–C4。

### A1. 確認研究 repository、build dependency 和磁碟

原機器上的工具已存在，沒有必要再下載整套 LLVM。先確認專案與工具位置，避免在錯誤的 repository build。

```bash
export ROOT="$HOME/workspace/triton-tensor-lowering"
export STUDY="$ROOT/experiments/iree-cpu"

cd "$ROOT"
git log -1 --oneline
git submodule status
git -C triton_shared branch --show-current
git -C triton_shared status --short
command -v uv cmake ninja clang++ python3 objdump taskset
uv --version
df -h "$ROOT"
du -sh "$ROOT"/triton/build/* 2>/dev/null
```

功能：列出 repository/submodule 版本、未提交變更、編譯工具和剩餘空間。原始碼應包括表 3.2 的兩個自訂 pass。

若是另一台完全空白的機器，需要先取得完整研究原始碼（包含未提交的新 pass、scripts 和 e7 輸入資料），安裝相容 LLVM/MLIR、CMake/Ninja/Clang、uv、Python 和 build dependencies，才能使用本流程。現有 repository 可以用 git clone --recurse-submodules 取得基礎版本，但**目前 clone 並不能取得未提交的最新 pass 和未追蹤實驗資料**。尚未驗證全新 LLVM/CMake bootstrap，不能把下列既有 build 的重用流程宣稱為 fresh-machine clean build。避免在這個只有十幾 GB 剩餘空間的環境複製另一整套 LLVM。

### A2. 準備已驗證的精確套件清單

現有專案已有檔案。最初使用 uv pip freeze 從可正常執行的舊環境取得版本；下面提供相同版本清單，萬一檔案遺失可以重建。使用既有清單時不應改成最新版。

```bash
cd "$STUDY"
mkdir -p reproduction

# 僅在缺少清單時建立，保留原始版本紀錄。
if [ ! -f reproduction/requirements-iree.txt ]; then
    cat > reproduction/requirements-iree.txt <<'REQ'
iree-base-compiler==3.14.0
iree-base-runtime==3.14.0
ml-dtypes==0.7.0
mpmath==1.3.0
numpy==2.5.5
sympy==1.14.0
REQ
fi

if [ ! -f reproduction/requirements-triton-cpu.txt ]; then
    cat > reproduction/requirements-triton-cpu.txt <<'REQ'
filelock==4.2.4
fsspec==2026.9.0
jinja2==3.1.6
markupsafe==3.0.3
mpmath==1.3.0
networkx==3.7
numpy==2.5.5
setuptools==78.1.0
sympy==1.14.0
torch==2.15.0+cpu
triton @ https://github.com/triton-lang/triton-cpu/releases/download/v3.8.0/triton-3.8.0+cpu-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
typing-extensions==4.16.0
REQ
fi

grep -v '^torch==' reproduction/requirements-triton-cpu.txt \
    > reproduction/requirements-triton-cpu-no-torch.txt
```

功能：保留兩套已驗證環境的完整 package pins。Torch 使用 PyTorch CPU wheel index；Triton CPU 使用指定 release wheel，不能以普通 PyPI Triton 直接取代。

如果已存在可用的舊環境，也可以執行 `uv pip freeze --python .venv-iree/bin/python`、`uv pip freeze --python .venv-triton-cpu/bin/python` 比對，不必覆蓋上方清單。

### A3. 建立兩個獨立的新虛擬環境

第一次成功重現時使用 .venv-iree-repro 與 .venv-triton-cpu-repro。若現在這兩個已經存在，以下做法改用帶日期的新目錄，以保留目前可用環境。Python venv 不能隨意搬移，因此建立完成後只切換 symbolic link，不將實體 venv 改名。

```bash
cd "$STUDY"

(
    set -euo pipefail

    STAMP=$(date +%Y%m%d_%H%M%S)
    IREE_ENV=.venv-iree-repro
    TRITON_ENV=.venv-triton-cpu-repro

    if [ -e "$IREE_ENV" ] || [ -L "$IREE_ENV" ]; then
        IREE_ENV="${IREE_ENV}_$STAMP"
    fi
    if [ -e "$TRITON_ENV" ] || [ -L "$TRITON_ENV" ]; then
        TRITON_ENV="${TRITON_ENV}_$STAMP"
    fi
    test ! -e "$IREE_ENV"
    test ! -e "$TRITON_ENV"

    # 建立 IREE Python 環境，安裝固定版本 compiler/runtime 與相依套件。
    uv venv --python 3.12.14 "$IREE_ENV"
    uv pip install --python "$IREE_ENV/bin/python" \
        --no-cache --no-deps -r reproduction/requirements-iree.txt
    uv pip check --python "$IREE_ENV/bin/python"
    "$IREE_ENV/bin/iree-compile" --version

    # 建立 Triton CPU Python 環境，先從官方 CPU index 安裝 Torch。
    uv venv --python 3.12.14 "$TRITON_ENV"
    uv pip install --python "$TRITON_ENV/bin/python" \
        --no-cache --no-deps 'torch==2.15.0+cpu' \
        --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python "$TRITON_ENV/bin/python" \
        --no-cache --no-deps \
        -r reproduction/requirements-triton-cpu-no-torch.txt
    uv pip check --python "$TRITON_ENV/bin/python"

    # 驗證 Triton CPU backend 可用，不會誤用 GPU 版本。
    TRITON_DEFAULT_BACKEND=cpu "$TRITON_ENV/bin/python" - <<'PY'
import numpy, torch, triton
triton.runtime.driver.set_active_to_cpu()
target = triton.runtime.driver.active.get_current_target()
print("Torch:", torch.__version__)
print("Triton:", triton.__version__)
print("NumPy:", numpy.__version__)
print("Target:", target)
assert target.backend == "cpu"
assert torch.__version__ == "2.15.0+cpu"
assert triton.__version__ == "3.8.0"
assert numpy.__version__ == "2.5.5"
PY

    # 只有舊名稱是 symbolic link 或不存在才允許切換。
    for NAME in .venv-iree .venv-triton-cpu; do
        if [ -e "$NAME" ] || [ -L "$NAME" ]; then
            test -L "$NAME" || { echo "$NAME 是實體目錄，停止切換"; exit 1; }
            test ! -e "${NAME}_backup_$STAMP"
            test ! -L "${NAME}_backup_$STAMP"
        fi
    done
    for NAME in .venv-iree .venv-triton-cpu; do
        if [ -L "$NAME" ]; then
            mv "$NAME" "${NAME}_backup_$STAMP"
        fi
    done
    ln -s "$IREE_ENV" .venv-iree
    ln -s "$TRITON_ENV" .venv-triton-cpu

    realpath .venv-iree
    realpath .venv-triton-cpu
    uv pip freeze --python .venv-iree/bin/python > reproduction/installed-iree.txt
    uv pip freeze --python .venv-triton-cpu/bin/python > reproduction/installed-triton-cpu.txt
)
```

功能：使用 uv 建立兩個相互獨立的 Python 環境、安裝已固定的版本、檢查 package dependency、確認 backend=cpu，再切換舊名稱。--no-cache 避免暫存大量 wheel；--no-deps 是因為已完整固定相依套件，最後用 uv pip check 檢查。

此次重建 6 個 IREE 套件與 12 個 Triton CPU 套件均通過 uv pip check。安裝時有 hardlink fallback 執行 copy 的 warning，但安裝成功，不是 benchmark runtime 錯誤。

### A4. 驗證舊 CMake 路徑並強制重新編譯自訂 Pass

雖然專案更名，CMake cache 仍紀錄 `~/workspace/triton-ratio/triton`，TRITON_PLUGIN_DIRS 也指向 `triton-ratio/triton_shared`。已確認 ~/workspace/triton-ratio 是指向 triton-tensor-lowering 的 symbolic link，兩份 source directory 和 TileAccessAnalysisPass.cpp 是同一份實體檔案，並非另一個 checkout。

**不要直接刪除舊 symbolic link、CMake cache 或重新建置 LLVM。** 先確認 source identity，並用 cache 記錄的 build 路徑執行 Ninja/CMake。

```bash
export OLD="$HOME/workspace/triton-ratio"
export BUILD="$OLD/triton/build/cmake.linux-x86_64-cpython-3.14"
export SHARED_OPT="$BUILD/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt"
export PASS_DIR="$ROOT/triton_shared/lib/Conversion/StructuredToTensor"

(
    set -euo pipefail
    test "$ROOT/triton" -ef "$OLD/triton"
    test "$ROOT/triton_shared" -ef "$OLD/triton_shared"
    test "$PASS_DIR/TileAccessAnalysisPass.cpp" -ef \
        "$OLD/triton_shared/lib/Conversion/StructuredToTensor/TileAccessAnalysisPass.cpp"
    test "$PASS_DIR/TileIntAccumulationPass.cpp" -ef \
        "$OLD/triton_shared/lib/Conversion/StructuredToTensor/TileIntAccumulationPass.cpp"
    test -f "$BUILD/CMakeCache.txt"

    grep -E '^(CMAKE_HOME_DIRECTORY|CMAKE_CACHEFILE_DIR|CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|LLVM_DIR|TRITON_PLUGIN_DIRS|Python3_EXECUTABLE):' \
        "$BUILD/CMakeCache.txt"
    # 只查看真正的 object compilation source 行，避免印出數萬字的 link command。
    grep -m 1 -E '^build .*TileAccessAnalysisPass\.cpp\.o:' "$BUILD/build.ninja" | cut -c1-400

    mkdir -p "$STUDY/reproduction"
    # 強制重新編譯我們的兩個 C++ pass；touch 不更改原始碼內容。
    touch "$PASS_DIR/TileAccessAnalysisPass.cpp" "$PASS_DIR/TileIntAccumulationPass.cpp"
    cmake --build "$BUILD" --target triton-shared-opt --parallel 4 \
        2>&1 | tee "$STUDY/reproduction/shared_build.log"

    "$SHARED_OPT" --help | grep -E 'tile-access-analysis|tile-int-accumulation'
    sha256sum "$PASS_DIR/TileAccessAnalysisPass.cpp" \
        "$PASS_DIR/TileIntAccumulationPass.cpp" "$SHARED_OPT" \
        | tee "$STUDY/reproduction/compiler_hashes.txt"
)
```

功能：檢查 cache 和原始碼 identity；使兩個 C++ source mtime 更新，要求 Ninja 重新 compile 兩個 object 並 link triton-shared-opt；確認 pass 已註冊，存下 source/binary hash。

2026-12-21 實際結果：

```text
[1/3] Building CXX object .../TileAccessAnalysisPass.cpp.o
[2/3] Building CXX object .../TileIntAccumulationPass.cpp.o
[3/3] Linking CXX executable .../triton-shared-opt
Build status: 0
```

| 檔案 | 本次實際 SHA-256 |
|---|---|
| TileAccessAnalysisPass.cpp | 376fac70ca33671035dfa63cc68523b7537f6c0617fe6df04574982117f0e6da |
| TileIntAccumulationPass.cpp | 63602ce0ce45af8298111e300f879ed84110d166c51dc046d3b2156c58d52c8c |
| triton-shared-opt | 68d3bd18c0903df695aafd906b05ceb0550864a520e25f33f0690e7227e7d3e1 |

重新 link 的 binary hash 未必跨機器相同；source hash、執行的 pass 及生成 IR 是更重要的證據。

如果 source identity 不同、舊 build/cache 或 .venv-shared 不存在，立即停止此區塊，必須從正確 source root 重新配置 CMake（沿用相容的預編譯 LLVM/MLIR，使用正確 TRITON_PLUGIN_DIRS、LLVM_DIR、build flags 與 build Python）。這個全新 configure 尚未在本次驗證。為後續新機器重現，可額外保存現有 cache 的配置、build Python package pins 與未提交 source patch（這是準備步驟，不是已完成的 fresh build）：

```bash
mkdir -p "$STUDY/reproduction"
cmake -LAH -N "$BUILD" > "$STUDY/reproduction/cmake-options.txt"
uv pip freeze --python "$ROOT/.venv-shared/bin/python" \
    > "$STUDY/reproduction/requirements-shared-build.txt"
git -C "$ROOT/triton_shared" diff HEAD --binary \
    > "$STUDY/reproduction/triton-shared-tracked.patch"
# git diff 不包含未追蹤的新 source，因此還必須保存以下新檔與測試。
git -C "$ROOT/triton_shared" ls-files --others --exclude-standard
```

目前 working-tree patch、兩個新 C++ 檔與 tests 需要一起保存/commit。不要把上述 tracked.patch 當成包含全部 source 的完整 patch。

**完成 A4 後直接接 C1–C4，不必再執行 B1。**

---

## 6. 路徑 B：回到目前環境後重新執行實驗

**適用情況：** repository、兩個虛擬環境、原本 CMake build 和相容 LLVM 都已建立。不需要再次下載套件或重建 venv。

### B1. 設定變數、確認環境、incremental build

```bash
export ROOT="$HOME/workspace/triton-tensor-lowering"
export STUDY="$ROOT/experiments/iree-cpu"
export OLD="$HOME/workspace/triton-ratio"
export BUILD="$OLD/triton/build/cmake.linux-x86_64-cpython-3.14"
export SHARED_OPT="$BUILD/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt"
export PASS_DIR="$ROOT/triton_shared/lib/Conversion/StructuredToTensor"

(
    set -euo pipefail
    test "$ROOT/triton" -ef "$OLD/triton"
    test "$ROOT/triton_shared" -ef "$OLD/triton_shared"
    cd "$STUDY"
    realpath .venv-iree
    realpath .venv-triton-cpu
    .venv-iree/bin/iree-compile --version
    TRITON_DEFAULT_BACKEND=cpu .venv-triton-cpu/bin/python - <<'PY'
import torch, triton, numpy
triton.runtime.driver.set_active_to_cpu()
target = triton.runtime.driver.active.get_current_target()
print(torch.__version__, triton.__version__, numpy.__version__, target)
assert target.backend == "cpu"
PY
    # 如果 source 有變動，CMake/Ninja 會增量重編譯需要的檔案。
    cmake --build "$BUILD" --target triton-shared-opt --parallel 4
    "$SHARED_OPT" --help | grep -E 'tile-access-analysis|tile-int-accumulation'
)
```

功能：回到同一個研究環境，確認使用正確的 Python/CPU backend、compiler binary 與 source directory，若有新修改則增量 build。若要明確強制重編譯兩個自訂 pass，執行 A4 的 touch + build。不需再重新安裝 Python 套件。

**完成 B1 後直接接 C1–C4。**

若只想重測既有 VMFB/IR 的效能，不重現 lowering，可以直接執行 C4 的 benchmark 區塊（但不應把該次稱為從 source 重新完成整個 pipeline 的重現）。

---

## 7. 共用步驟 C：從 kernel 到 benchmark（A、B 都需執行）

### C1. 固定參考資料與 CPU affinity

```bash
cd "$STUDY/e9-tile-lowering"
mkdir -p "$STUDY/reproduction"

export CPU8=$(lscpu -p=CPU,CORE,SOCKET | \
    awk -F, '!/^#/ && !seen[$2 FS $3]++ {print $1}' | paste -sd, -)
echo "CPU affinity: $CPU8"

# 固定此次正式實驗的六個 NPY 資料檔，不重新生成亂數資料。
(
    cd ../e7-scaled-gemm
    sha256sum -c <<'HASHES'
3550d38defc15ceebde5f5faa6f6837860baec47a0a0d987d5652281d7b1ba39  i8_A.npy
d1ec01ad1904d7a76caf9340c90f46a20016f63dd5b96b1063ec6e6d1da65e9f  i8_B.npy
e5a7e70bcbb649b9f1d6e482d907c856ed191f82d05eb0260a0a0e87c7430be3  i8_SA.npy
0650bca4b884ea2c64285015b3007a0422b96640ee594f9c8244b721292cd13e  i8_SB.npy
b3bfeee4010867b0202b11de00159006f0b2c892eff7f0b560023e91621f58f6  i8_Bias.npy
2098a2d26d4c1c32dd48db31fb6bfbbfae9c396727d09758112519445d266a6e  i8_Ref.npy
HASHES
)
```

功能：選擇每個 physical core 的第一個 logical CPU 作為執行 affinity，避免同一 core 跑多個 thread。此次為 0,1,2,3,4,5,6,7；在不同 CPU 拓樸的機器不要照抄。SHA-256 確保所有 variant 使用相同已保存的 input/ref 檔案。若有失敗先確認資料，不要用新的隨機資料覆蓋。這些 NPY 是現有的實驗 dependency，尚未驗證另一台機器重新產生 byte-identical inputs。

### C2. 重新從 vLLM kernel 取得 TTIR 與 launch metadata

```bash
cd "$STUDY/e9-tile-lowering"

export STAMP=$(date +%Y%m%d_%H%M%S)
export R="capture_i8_repro_$STAMP"
export TRITON_CACHE_DIR=$(mktemp -d "$STUDY/reproduction/triton-cache-XXXXXX")

(
    set -euo pipefail
    test ! -e "$R"

    TRITON_DEFAULT_BACKEND=cpu \
        OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE \
        timeout -k 5s 120s taskset -c "$CPU8" \
        ../.venv-triton-cpu/bin/python capture_scaled_launch.py \
        --data ../e7-scaled-gemm \
        --kernel-dir ../e7-scaled-gemm/diagnose_scale_load \
        --bm 32 --bn 128 --bk 32 \
        --output "$R" \
        2>&1 | tee "$STUDY/reproduction/capture_$STAMP.log"

    test -s "$R/captured.ttir"
    test -s "$R/launch.json"
)
```

功能：用 adapted vLLM kernel、已保存的 input data、相同 block sizes 重新執行 Triton CPU；從實際 host launch 輸出 TTIR、參數/shape/stride、grid 等 metadata，而不是手動假設 pointer shape。新的 TRITON_CACHE_DIR 使 capture 不直接使用舊 kernel cache。成功須顯示 Correct: True、Grid: [256,1,1]，並產生兩個檔案。

12/21 已完成，source hash = a7a41dcddac6072b2e6c6a3083092fea399b06c5db276f73131b5301be5e85fd（舊 capture 的已知值，新舊 source hash 已比對相同）。舊 TTIR 與新 TTIR 的 location 字串可能因路徑變動而不同，不要求 TTIR 本身 byte-identical。

### C3. 執行完整 Triton Shared + 自訂 recovery passes + Flow adapter

```bash
cd "$STUDY/e9-tile-lowering"

(
    set -euo pipefail

    # 1. 根據 host metadata 恢復/標記 tensor shape、stride、grid、scalar contract。
    python3 annotate_captured_ttir.py \
        "$R/captured.ttir" "$R/launch.json" \
        --nonnull-name bias_ptr \
        -o "$R/annotated.ttir" --report "$R/annotation_report.json"

    # 2. 恢復 structured pointer geometry。
    "$SHARED_OPT" "$R/annotated.ttir" \
        --triton-to-structured --verify-each -o "$R/01_structured.mlir"

    # 3. IR 清理和共用子表達式消除。
    "$SHARED_OPT" "$R/01_structured.mlir" \
        --canonicalize --cse --verify-each -o "$R/02_midopt.mlir"

    # 4. 表示其餘不規則的 memory access。
    "$SHARED_OPT" "$R/02_midopt.mlir" \
        --triton-to-unstructured --verify-each -o "$R/03_unstructured.mlir"

    # 5. Triton 算術轉為 Linalg，保留 tt.func 和 program ID。
    "$SHARED_OPT" "$R/03_unstructured.mlir" \
        --triton-arith-to-linalg="pids-to-func-args=false tt-to-func-func=false" \
        --verify-each -o "$R/04_linalg.mlir"

    # 6. 取得已知 nonnull bias 的 TTIR argument index。
    NONNULL_ARG=$(python3 - "$R/annotation_report.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    print(json.load(f)["nonnull_arg"])
PY
    )

    # 7. 我們的 access 分析、tensor tile recovery、i32 matmul 累加正規化。
    "$SHARED_OPT" "$R/04_linalg.mlir" \
        --tile-access-analysis="nonnull-arg=$NONNULL_ARG rewrite-tile=true" \
        --canonicalize --cse --tile-int-accumulation \
        --remove-dead-values --canonicalize --cse \
        --verify-each -o "$R/05_tile.mlir"

    # 8. 轉換受限的 tile-function ABI 至 IREE Flow entry。
    ../.venv-iree/bin/python tile_to_iree.py "$R/05_tile.mlir" \
        --entry scaled_mm -o "$R/06_flow.mlir"
    test -s "$R/06_flow.mlir"

) 2>&1 | tee "$STUDY/reproduction/lowering_$STAMP.log"

echo "Lowering status: ${PIPESTATUS[0]}"
```

功能：依序產生每一層 IR，--verify-each 檢查 MLIR validity，保留中間檔以便定位錯誤。請確認 lowering status=0，並且 TileAccessAnalysis 的 PASS、coverage、rewrite 與 TileIntAccumulation normalized=1 都有出現。12/21 實際成功。Triton Shared 曾在 GetStructuredStateOp rewrite 發出 warning，後續 lowering 仍成功，輸出 Flow IR 和舊版本相同，最終數值正確性通過；不能把 warning 當作所有其他 kernel 都可以成功的保證。

**比對新舊 capture、確認 Flow 後再切換 active experiment input。** 若 metadata 或 Flow 出現差異必須先查看，不要強行覆蓋原版本。新路徑中的 capture_i8 會使用新產物，因為 benchmark script 的 input path 固定為 capture_i8/06_flow.mlir。

```bash
cd "$STUDY/e9-tile-lowering"
(
    set -euo pipefail
    test -s "$R/06_flow.mlir"

    # 原有 capture 必須保持相同 source、grid、參數和 host contracts。
    if [ -d capture_i8 ]; then
        python3 - "$R" <<'PY'
import json, sys
from pathlib import Path
old = json.loads(Path("capture_i8/launch.json").read_text())
new = json.loads((Path(sys.argv[1]) / "launch.json").read_text())
for key in ("kernel_source_sha256", "grid", "arguments",
            "backend_options", "host_contracts"):
    assert old[key] == new[key], key
    print(key, "PASS")
PY
        cmp capture_i8/06_flow.mlir "$R/06_flow.mlir"
        echo "Flow IR: byte-identical"
        test ! -e "capture_i8_backup_$STAMP"
        mv capture_i8 "capture_i8_backup_$STAMP"
    else
        echo "沒有舊 capture，無法做新舊 byte comparison；仍需數值驗證。"
    fi
    mv "$R" capture_i8
)
```

2026-12-21 實際結果：五組 metadata 全部 PASS，diff -u 無任何差異，產生的新版 06_flow.mlir byte-identical。此結果證明重新擷取 TTIR 和重新編譯 pass 後，能重新得到之前相同的自動 tile-preserving IR。

### C4. 編譯並重跑七組 benchmark

先確認 `capture_i8/06_flow.mlir` 是這次 C3 成功生成的 IR；若只要比較既有 IR，可跳過 C2–C3 並標示使用 saved IR。

```bash
cd "$STUDY/e9-tile-lowering"
(
    set -euo pipefail

    test -s capture_i8/06_flow.mlir
    test -s ../e7-scaled-gemm/scaled_i8.mlir
    test -f analyze_e9_gemm.py
    test -f benchmark_e9_success.py

    STAMP=$(date +%Y%m%d_%H%M%S)
    # 保存前一次分析與數據，防止被重跑覆蓋。
    if [ -d e9_codegen_analysis ]; then
        test ! -e "e9_codegen_analysis_backup_$STAMP"
        mv e9_codegen_analysis "e9_codegen_analysis_backup_$STAMP"
    fi
    mkdir -p e9_codegen_analysis

    CPU8=$(lscpu -p=CPU,CORE,SOCKET | \
        awk -F, '!/^#/ && !seen[$2 FS $3]++ {print $1}' | paste -sd, -)
    export TRITON_CACHE_DIR=$(mktemp -d "$STUDY/reproduction/benchmark-cache-XXXXXX")

    # 編譯、執行、比對 reference、warmup、benchmark，保存 IR 與 Assembly。
    TRITON_DEFAULT_BACKEND=cpu \
        OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE \
        timeout -k 5s 900s taskset -c "$CPU8" \
        ../.venv-triton-cpu/bin/python -u analyze_e9_gemm.py --phase all \
        2>&1 | tee e9_codegen_analysis/reproduce.log

    # 確認七組 case 全部成功產出，避免把不完整 CSV 當成成功。
    python3 - <<'PY'
import csv
with open("e9_codegen_analysis/summary.csv") as f:
    rows = list(csv.DictReader(f))
expected = {"A_i64_original","B_i32_original","C_i64_1dscale","D_i32_1dscale",
            "E_tile","W_whole_off","W_whole_on"}
assert len(rows) == 7 and {row["case"] for row in rows} == expected
assert all(float(row["median_ms"]) > 0 for row in rows)
print("All seven benchmark cases: PASS")
PY
    column -s, -t e9_codegen_analysis/summary.csv
)
```

功能：
- --phase all：先跑四組 Triton CPU source ablation，再編譯與執行三組 IREE case。另有 --phase triton 與 --phase iree。
- 每組先驗證輸出 shape、dtype、finite、數值正確性（rtol=1e-4、atol=1e-4），再 benchmark。Triton CPU 使用 warmup 和五次 batch 平均的 median；IREE 使用 local-task、8 topology groups 與三次 benchmark repetitions 的 median。
- fresh TRITON_CACHE_DIR：避免用之前的 kernel cache。
- timeout：限制最長實驗時間；taskset：固定 CPU affinity；tee：留存 log。
- summary.csv 為結果表；reproduce.log 為實驗紀錄。compile/run/benchmark log 及 codegen dump 保存在各 case 資料夾。不將失敗或漏測視為成功。

IREE 共同編譯參數（在分析程式中）：

`--iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=host --iree-opt-level=O2 --iree-hal-dump-executable-files-to=<case>/dump`

| Case | IREE input | 額外 flags |
|---|---|---|
| E_tile | capture_i8/06_flow.mlir | --iree-opt-data-tiling=false --iree-llvmcpu-disable-distribution=true |
| W_whole_off | ../e7-scaled-gemm/scaled_i8.mlir | --iree-opt-data-tiling=false |
| W_whole_on | 同樣的 whole tensor MLIR | --iree-opt-data-tiling=true |

IREE correctness runner 設定：--device=local-task --task_topology_group_count=8 --task_worker_stack_size=1048576 --function=scaled_mm，依次傳 A、B、SA、SB、Bias 的 NPY，寫入結果 NPY，再與 reference 比較。實際完整編譯與執行指令見各 case 的 compile.log、run.log、*_iree.log 以及 benchmark helper。

---

## 8. CPU 實驗結果

### 8.1 正式 Scaled GEMM source / lowering ablation

所有數字均為 latency median（ms，越小越好），輸入 M=N=K=1024、INT8/INT8 → INT32 → FP32，8 cores。

| Case | 定義 | 12/17 初次 | 12/21 舊環境重跑 | **12/21 新環境 + pass + TTIR 完整重現** | 新環境 Max abs error |
|---|---|---:|---:|---:|---:|
| A_i64_original | 原始 vLLM kernel，i64 index、原本 scale load | 7.781125 | 7.757741 | **7.744322** | 0 |
| B_i32_original | 只改 7 處 i64→i32 cast | 7.916451 | 7.983555 | **8.435693** | 0 |
| C_i64_1dscale | 只改 scale load 形狀 | 11.099403 | 11.136800 | **10.995401** | 0 |
| D_i32_1dscale | 兩項皆改（adapted vLLM） | 11.416531 | 11.816792 | **11.262812** | 0 |
| E_tile | 自動 tile-preserving Flow → IREE | 3.67 | 3.73 | **3.34** | 1.9073486e-06 |
| W_whole_off | 手寫 whole tensor + data tiling off | 4.32 | 3.45 | **3.68** | 1.9073486e-06 |
| W_whole_on | 手寫 whole tensor + data tiling on | 1.16 | 0.966 | **1.01** | 1.9073486e-06 |

12/21 最終完整重現的 log 驗證：
- 兩個新 Python 虛擬環境安裝成功、dependency check 通過、CPU backend 正確。
- 確認舊 CMake source path 是同一 repository，兩個 custom pass 重新 compile 並 link 成功。
- 重新 capture kernel 正確；五組 metadata 一致；完整 lowering status 0；06_flow.mlir 與之前 byte-identical。
- 比對 adapted source AST 僅包含已確認的兩項修改。
- 七組 benchmark Exit status: 0，全部通過 correctness；原始版本與修改版本的 scale/index 影響有被分開測量。

最新結果可寫成以下對照（ratio = 較慢基準 latency / 比較目標 latency）：
- D vs E：11.262812 / 3.34 = **3.37×**。相同 adapted vLLM source 經不同 compiler route，是我們目前自動化路徑的重要比較。
- A vs E：7.744322 / 3.34 = **2.32×**。A 是原始 kernel，E 是 adapted 路線；不能稱為完全相同 source。
- W-off vs W-on：3.68 / 1.01 = **3.64×**。同一份 whole tensor IR，只切換 IREE data tiling，最適合呈現 optimization reuse。
- E vs W-on：3.34 / 1.01 = **3.31×**。這組不只改 detile，還有不同 dispatch、distribution、data tiling；不能將全部改善歸因於 detile。
- E vs W-off：E 為 3.34 ms，W-off 為 3.68 ms。在不同日期兩者快慢互換，因此單純 detile 並沒有穩定效能優勢。

### 8.2 IR、Tiling、Packing 與 VNNI 分析

這些是 12/17 舊 codegen artifacts 中實際觀察到的現象，需重新檢查 12/21 最新 dump 才能直接宣稱最新 codegen 亦相同。

| Case | IREE 選擇的 compilation pipeline | 主要 contraction | VNNI 指令觀察 |
|---|---|---|---|
| E_tile | DoubleTilingExpert | tile-local linalg.matmul | 未觀察到 VPDPWSSD/VPDPBUSD |
| W_whole_off | DoubleTilingExpert | whole contraction，未進入此 packing path | 未觀察到 |
| W_whole_on | Mmt4dTilingExpert | linalg.mmt4d（packed operands） | 有 vpdpwssd |

W-on 的 A/B packed layout 為 tensor<64x512x16x2xi8>，accumulator 為 tensor<64x64x16x16xi32>，inner contraction 16×16×2，輸出再 unpack 成完整 tensor。上述 packing 和 microtile 是 IREE 選擇的設定，不是我們在 Triton kernel 中指定。舊 Assembly 的 W-on 有 16 個靜態 vpdpwssd 指令位置，該指令可累加一對 signed i16 product（本例 i8 先擴展至 i16）。這支持使用較適合暫存器的 microtile、packing、vectorization 和 VNNI 指令選擇的解釋；並未獨立分離每一種 optimization 的貢獻。

檢查新版 codegen 的指令：

```bash
cd "$STUDY/e9-tile-lowering"
for CASE in E_tile W_whole_off W_whole_on; do
    echo "=== $CASE ==="
    grep -nE 'translation_info|linalg\.mmt4d|linalg\.matmul|linalg\.unpack' \
        e9_codegen_analysis/"$CASE"/dump/configured_module_scaled_mm_dispatch_0.mlir \
        | cut -c1-350
    grep -Ein '\bvpdp(wssd|busd|wssds|busds)\b' \
        e9_codegen_analysis/"$CASE"/dump/*.s | head -n 20 || true
done
```

之前的 Triton CPU A→D slowdown 主要與 scale load shape 變更相關；i64→i32 本身不能解釋所有效能下降。兩個版本都使用 SIMD。先前 LLVM/Assembly 分析發現不同 stack allocation、alignment、unaligned SIMD moves 有關聯，尚未以獨立 alignment ablation 或 hardware counters 證明因果。Stack frame 大小也不等於實際 spill/reload traffic。

IREE latency 包含整個 compiled module 的執行，包含有需要的 packing dispatch（並非只計 isolated microkernel）。兩種 runtime API measurement harness 的 overhead 可能不同，不能將所有差異完全歸因於 tiling 或 detile。

### 8.3 先前額外 kernel / shape 實驗

以下為 12/14–12/17 的探索數據，與正式 12/21 ablation 分開使用：

| case | Triton CPU (ms) | IREE tile-preserving (ms) | Triton/IREE |
|---|---:|---:|---:|
| gemm_1024 | 11.761947 | 3.610 | 3.26× |
| gemm_rect | 11.593335 | 3.990 | 2.91× |
| gemm_small_k | 1.507542 | 0.498 | 3.03× |
| gemm_tile64 | 1.433525 | 0.467 | 3.07× |
| awq_large | 0.009085 | 0.032 | 0.284× |
| awq_small | 0.010058 | 0.038 | 0.265× |

這六種 configurations 正確性均通過；不是六種不同 kernel，而是 Scaled GEMM 和 AWQ dequantization 兩種 kernel 的不同條件。AWQ 為 vLLM 的 `awq_triton.py` 中的 `awq_dequantize_kernel`，當時檢查原始 kernel function AST 未變更。較大 tile 曾需要調高 stack limit，較小 tile 可用預設 stack；兩者結果均正確。AWQ 較慢是好的 negative case，但尚未證明 slowdown 完全來自 dispatch overhead，不可把推測當成結論。

先前手動等價 IR 的其他探索：
- Softmax 1024×1024：Triton CPU 最佳 0.0667 ms，IREE 0.120 ms。
- Softmax 1024×4096：Triton CPU 1.5064 ms，IREE 1.62 ms。
- Attention 1×1024×64：Triton CPU 0.938 ms，IREE 8.86 ms。
這些是先前分開的手動 structured IR 探索，不是自動 E9 lowering 成果。

### 8.4 CPU 結論與限制

- 已完成同一條 adapted vLLM kernel → TTIR → custom recovery → Flow → IREE CPU 的從環境重建、pass 重編譯到 benchmark 的可重現驗證。
- 自動化的是 tile-preserving recovery；whole tensor Scaled GEMM 目前手寫，用作 IREE optimization reuse 的概念驗證。真正自動 global contraction recovery 仍是後續工作。
- 原始 vLLM kernel 與 adapted kernel 有相容性修改。效能比較必須標記 source 版本；不能聲稱未修改原始 kernel 已自動經過同一 lowering。
- Current static analysis 依賴已知 shape、full masks、範圍、output disjointness 等 host contracts。動態 shape、一般 alias 或任意 mask、複雜 kernel 全面支援尚未證明。
- Flow bridge 是針對受限 tile ABI 的 Python adapter，並非整合進正式的 IREE importer 或完整 MLIR pass。
- 測量限於此 Zen 4 CPU 與此版本 compiler/backend，不宣稱比所有 tuned Triton CPU、vLLM native CPU kernel 或外部 BLAS library 快。
- 使用原本 LLVM/MLIR、CMake build tree 與 build venv。若要讓另一台機器完全從零重現，還需提交/封存 pass 與 build dependency、保存原始 input artifacts 和完成 fresh configure 驗證。

## 9. 下一階段：MediaTek NPU / LiteRT

### 9.1 研究問題

在目標工具鏈未提供 native Triton SPMD backend 的情況下，能否重用之前的語意恢復工作，使既有 Triton kernel 可以經由 StableHLO / TFLite / LiteRT，真正部署到 NPU？主要證據是**實際 NPU delegation/offload、數值正確性和能執行的 workload**，不是只產生 TFLite 或在 Android CPU 上執行。

### 9.2 已知道的裝置與進度（12/21）

ADB 已連線：
- ro.product.model = aiot8391p2_64_bsp
- ro.board.platform = mt8189
- Android 15
- aarch64

之前的研究已在 CPU 上執行生成的 TFLite（研究者先前回報），實際 NPU offload 尚未確認。根目錄 results/ 有已生成的模型，例如：

| 路徑（相對 repository root） | 用途 |
|---|---|
| results/silu_litert/case_01/model.tflite | SiLU 候選 |
| results/rmsnorm_litert/direct/case_04/model.tflite | RMSNorm 候選 |
| results/rope_litert/direct/case_07/model.tflite | RoPE 候選 |
| results/softmax_litert/direct/case_16/model.tflite | Softmax 候選 |
| results/embedding_litert/direct/case_09/model.tflite | Embedding 候選 |
| results/qwen_metadata/ | 歷史 Qwen metadata recovery 與 TFLite artifacts |

這些檔案存在，但尚未確認其中每一個的 I/O shape、數值、NPU op support 或是否源自指定 vLLM handmade kernel，需在實驗時辨識 metadata 和原始 source。

### 9.3 待執行順序

1. 在 Genio 720 上辨識既有可用 LiteRT runtime、benchmark 工具、vendor delegate/SDK 與支援的 op/dtype，選擇等價的 native TFLite 基準。
2. 先驗證一個能確定跑在 NPU 的原生 TFLite model，記錄 delegate graph coverage 和實際 delegate/driver 證據，避免 CPU fallback。
3. 從現有 Triton kernel 重新跑 tensor recovery、StableHLO conversion、TFLite conversion；保留中間 IR、shape、dtype、reference。
4. 讓恢復後的 TFLite model 使用已確認的 NPU 路徑，驗證結果；如有 native TFLite 等價模型，加做延遲比較以評估額外 overhead。
5. 擴張至足夠涵蓋研究情境的代表 kernel，記錄成功、失敗及其原因。

CPU 正式重現已完成；接下來所有 NPU 的具體指令、環境、執行 log、成功與失敗、實驗數據，繼續追加在本文件，不另開研究 Markdown。

## 10. 新 Triton Kernel 的 IREE Lowering 流程

### 10.1 準備輸入

當有新的 Triton kernel 需要轉換至 IREE 時，需要準備：

- captured.ttir：Triton kernel IR。
- launch.json：wrapper 傳入的 grid、shape、stride、
  constexpr 和 scalar arguments 等資訊。

目前使用的是保留原始 Triton tiling 的自動化路徑。

```bash
export ROOT="$HOME/workspace/triton-tensor-lowering"
export STUDY="$ROOT/experiments/iree-cpu"
export E9="$STUDY/e9-tile-lowering"

export BUILD="$ROOT/triton/build/cmake.linux-x86_64-cpython-3.14"

export SHARED_OPT="$BUILD/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt"

export IREE="$STUDY/.venv-iree/bin"

cd "$E9"

mkdir -p new_kernel

# 修改為實際輸入檔案路徑
cp /path/to/captured.ttir new_kernel/
cp /path/to/launch.json new_kernel/
```

### 10.2 執行完整 Lowering Pipeline

```bash
(
    set -euo pipefail

    R=new_kernel

    # 加入 host launch metadata
    python3 annotate_captured_ttir_v3.py \
        "$R/captured.ttir" \
        "$R/launch.json" \
        -o "$R/annotated.ttir" \
        --report "$R/annotation_report.json"

    # Triton Shared：恢復 structured memory access
    "$SHARED_OPT" "$R/annotated.ttir" \
        --triton-to-structured \
        --verify-each \
        -o "$R/01_structured.mlir"

    # IR 簡化及共用子表達式消除
    "$SHARED_OPT" "$R/01_structured.mlir" \
        --canonicalize --cse \
        --verify-each \
        -o "$R/02_midopt.mlir"

    # 處理其餘 unstructured memory access
    "$SHARED_OPT" "$R/02_midopt.mlir" \
        --triton-to-unstructured \
        --verify-each \
        -o "$R/03_unstructured.mlir"

    # Triton arithmetic operations 轉換至 Linalg
    "$SHARED_OPT" "$R/03_unstructured.mlir" \
        --triton-arith-to-linalg="pids-to-func-args=false tt-to-func-func=false" \
        --verify-each \
        -o "$R/04_linalg.mlir"

    # 取得已知 nonnull argument
    NONNULL_ARG=$(python3 -c \
        'import json; print(json.load(open("new_kernel/annotation_report.json"))["nonnull_arg"])')

    # 我們的 Tile Recovery Pass
    "$SHARED_OPT" "$R/04_linalg.mlir" \
        --tile-access-analysis="nonnull-arg=$NONNULL_ARG rewrite-tile=true" \
        --canonicalize \
        --cse \
        --tile-int-accumulation \
        --remove-dead-values \
        --canonicalize \
        --cse \
        --verify-each \
        -o "$R/05_tile.mlir"

    # 將 Tensor Tile IR 轉換至 IREE Flow
    "$IREE/python" tile_to_iree.py \
        "$R/05_tile.mlir" \
        --entry run_kernel \
        -o "$R/06_flow.mlir"
)
```

若 kernel 有確定非 null 的指標，例如 bias_ptr，
可以在 annotation 指令加上：

`--nonnull-name bias_ptr`

### 10.3 IREE Flow 編譯

```bash
"$IREE/iree-compile" \
    new_kernel/06_flow.mlir \
    --iree-hal-target-backends=llvm-cpu \
    --iree-llvmcpu-target-cpu=host \
    --iree-opt-level=O2 \
    --iree-opt-data-tiling=false \
    --iree-llvmcpu-disable-distribution=true \
    --iree-hal-dump-executable-files-to=new_kernel/dump \
    -o new_kernel/model.vmfb
```

### 10.4 執行及效能測試

先查看 entry function 的 input/output signature：

```bash
grep 'func.func @run_kernel' new_kernel/06_flow.mlir
```

根據 signature 準備對應的 NPY 檔案，並依實際輸入
數量及順序調整以下指令：

```bash
"$IREE/iree-run-module" \
    --module=new_kernel/model.vmfb \
    --device=local-task \
    --function=run_kernel \
    --input=@new_kernel/input0.npy \
    --input=@new_kernel/input1.npy \
    --output=@new_kernel/output.npy
```

先與原始 kernel 的 reference output 比較，
確認數值正確後再進行 benchmark。

```bash
"$IREE/iree-benchmark-module" \
    --module=new_kernel/model.vmfb \
    --device=local-task \
    --task_topology_group_count=8 \
    --function=run_kernel \
    --input=@new_kernel/input0.npy \
    --input=@new_kernel/input1.npy \
    --benchmark_min_time=0.5s \
    --benchmark_repetitions=3
```

### 10.5 目前限制

- TTIR 需要搭配正確的 host launch metadata。
- TileAccessAnalysis 必須能驗證 memory access 的安全性。
- Flow adapter 目前只支援特定 tensor tile-function ABI。
- 此流程保留原始 Triton tiling，並非自動 Detile。
- 尚未保證支援任意 Triton kernel。
- 新 kernel 必須另外驗證數值正確性。
- 此處為新 kernel 的轉換指令範本，尚未另行執行。



## NPU 實驗紀錄：2026-12-21（N1–N3）

### 研究目標與目前結論

本階段目標不是保證比所有 native kernel 快，而是讓既有 GPU-oriented Triton kernel 在沒有 native Triton SPMD compiler/runtime 的平台上，仍可以透過 MLIR semantic raising 重用現成的 tensor compiler、runtime 與硬體 accelerator。

目前有兩條路徑：

~~~text
Existing Triton kernel + host launch metadata
  → TTIR
  → Triton Shared：structured memory access + Linalg tile computation
  → 自訂 tile access analysis / tensor recovery
     ├─ 保留 program grid / tile → IREE Flow → LLVM CPU（E9）
     └─ 恢復 whole-grid tensor
          → StableHLO → TensorFlow SavedModel → TFLite
          → Genio 720 LiteRT/TFLite runtime
             ├─ CPU
             └─ MediaTek NNAPI delegate + CPU fallback（N3）
~~~

CPU 路徑已有 vLLM Scaled GEMM 的復現結果；NPU 路徑已用 vLLM 原始手寫 SwiGLU kernel 驗證端到端數值正確性與部分 delegation。N3 不是完整 vLLM 模型執行，也沒有在實體 GPU 執行作對照。N3 的 whole-grid pointwise recovery 和 LiteRT slice legalization 暫時是 Python prototype，而非已完成的通用 C++ pass。

### NPU-A：從環境建置／原始碼重新開始

先完成本文件前面 CPU 路徑 A 的環境安裝與 Triton Shared 建置。NPU 路徑需要同樣的 Triton CPU Python 環境、移植後的自訂 pass、StableHLO 自訂 pass、TensorFlow converter 環境與 Genio 720 上的 benchmark executable。

以下是已使用的版本和位置：

| 元件 | 版本／位置 |
|---|---|
| Triton CPU | 3.8.0+cpu，Python 3.12.14 |
| IREE / NumPy 驗證環境 | IREE 3.14.0rc20261115，NumPy 2.5.5 |
| Triton Shared | 基礎 commit d87ca23a693b0e95a9888c5df28dea97e81724c4，加上本機 E9 自訂 pass |
| StableHLO | 基礎 commit 0184516fa17afe4905c07b365b24d671a0d20a9b，加上 N3 patch |
| Converter | .venv-stablehlo（Python 3.12、TensorFlow 2.20.0，含 MLIR Python bindings） |
| vLLM source | .venv-vllm/lib/python3.12/site-packages/vllm |
| 裝置 | aiot8391p2_64_bsp，mt8189，Android 15，aarch64 |
| Accelerator | mtk-neuron_shim（NNAPI） |
| 裝置 benchmark | /data/local/tmp/benchmark_model（已存在） |

**重現範圍：** 以下是依已成功的終端紀錄整理的重現流程。CPU、StableHLO 的 source build 依賴既有工作目錄、LLVM/MLIR toolchain 與 CMake 設定。N3 的 converter 與 vLLM 環境沒有在全新機器 clean-room 安裝驗證過，不應只根據 Python 版本宣稱可完全從零安裝。應保留環境套件清單、實際 Git commit 與未提交 patch。不要用 upstream StableHLO 或 Triton Shared 直接取代具有自訂 pass 的版本。

#### A1. 設定路徑（以下 B 路徑也需要執行）

~~~bash
cd ~/workspace/triton-tensor-lowering

export ROOT="$PWD"
export NPU="$ROOT/experiments/npu"
export N3="$NPU/n3-vllm-swiglu"
export STUDY="$ROOT/experiments/iree-cpu"
export E9="$STUDY/e9-tile-lowering"
export TS_BUILD="$ROOT/triton/build/cmake.linux-x86_64-cpython-3.14"
export SH_BUILD="$HOME/workspace/stablehlo-build"
export SHARED_OPT="$TS_BUILD/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt"
export SHOPT="$SH_BUILD/bin/stablehlo-opt"
export TRITONPY="$STUDY/.venv-triton-cpu/bin/python"
export NPY="$STUDY/.venv-iree/bin/python"
export CONVERTER="$ROOT/.venv-stablehlo/bin/python"
export VLLM="$ROOT/.venv-vllm/lib/python3.12/site-packages/vllm"
export BENCH=/data/local/tmp/benchmark_model

export CPU8=$(lscpu -p=CPU,CORE,SOCKET | \
    awk -F, '!/^#/ && !seen[$2 FS $3]++ {print $1}' | \
    paste -sd, -)

set -o pipefail
~~~

CPU8 固定在每個實體核心選一個 logical CPU，讓 host Triton reference 的執行條件與 E9 一致。此設定不控制 Android 上的 CPU 核心。

#### A2. 保存環境與原始碼資訊

下列指令紀錄目前可工作的環境，以便未來重建。這是建議新增的保存步驟；不要把尚未保存的 freeze 清單當作已存在。

~~~bash
mkdir -p "$NPU/reproduction"

uv pip freeze --python "$CONVERTER" \
    > "$NPU/reproduction/requirements-converter.txt"

uv pip freeze --python "$ROOT/.venv-vllm/bin/python" \
    > "$NPU/reproduction/requirements-vllm.txt"

for repo in triton triton_shared stablehlo-src; do
    git -C "$ROOT/$repo" rev-parse HEAD
    git -C "$ROOT/$repo" status --short
    git -C "$ROOT/$repo" diff HEAD \
        > "$NPU/reproduction/$repo-working-tree.patch"
done

# git diff 不會包含未追蹤的檔案；額外列出並保存自訂 pass。
git -C "$ROOT/triton_shared" ls-files --others --exclude-standard
ls -lh "$ROOT/triton_shared/lib/Conversion/StructuredToTensor/"Tile*Pass.cpp

sha256sum "$VLLM/model_executor/layers/activation.py" \
    "$N3/capture.py" "$N3/raise_pointwise_grid.py" \
    "$N3/export_n3_swiglu.py" "$N3/n3_v8_slice_minnum.patch" \
    > "$NPU/reproduction/n3-source-sha256.txt"
~~~

若之後建立新 converter venv，可先使用 uv venv --python 3.12 建立獨立環境，再依 freeze 清單和原先安裝來源裝套件；MLIR bindings 必須和現有 converter 所需的版本相容，不能以任意名稱相似的 pip MLIR package 替代。vLLM 此實驗只需要 package 中的原始 kernel 檔案，不需要在 Genio 安裝 vLLM。capture.py 目前使用固定的 .venv-vllm 路徑。

#### A3. 重編譯自訂 passes

~~~bash
# 檢查舊 CMake source path 是否仍指向同一個 repository。
# 過去 triton-ratio 是 triton-tensor-lowering 的 symlink。
grep -E '^CMAKE_HOME_DIRECTORY:|^CMAKE_CACHEFILE_DIR:' \
    "$TS_BUILD/CMakeCache.txt" "$SH_BUILD/CMakeCache.txt"

# 編譯 Triton Shared 與 E9 自訂 pass。
cmake --build "$TS_BUILD" \
    --target triton-shared-opt --parallel 4

"$SHARED_OPT" --help | grep -A 4 'tile-access-analysis'
"$SHARED_OPT" --help | grep 'tile-int-accumulation'

# 如果是未套用過 N3 patch 的 StableHLO source 才套用。
# 若 reverse --check 成功，表示相同 patch 已存在，不需要再套用。
(
    set -euo pipefail
    cd "$ROOT/stablehlo-src"
    if git apply --reverse --check "$N3/n3_v8_slice_minnum.patch" 2>/dev/null; then
        echo "N3 patch already applied"
    else
        git apply --check "$N3/n3_v8_slice_minnum.patch"
        git apply "$N3/n3_v8_slice_minnum.patch"
    fi
)

# 編譯 V8 Tensor/Linalg → StableHLO pass。
cmake --build "$SH_BUILD" \
    --target stablehlo-opt --parallel 2

"$SHOPT" --help | grep 'v8-tensor-to-stablehlo'
~~~

如果 patch check 失敗，停止並檢查現有修改，不要 reset 或強制覆蓋。StableHLO patch 新增靜態、rank-preserving tensor.extract_slice，以及 arith.minnumf / arith.maxnumf 的轉換。原版 V8 不支援這些操作。

#### A4. 裝置與環境檢查

~~~bash
"$TRITONPY" -c 'import triton,torch; print(triton.__version__,torch.__version__)'
"$NPY" -c 'import numpy; print(numpy.__version__)'
"$CONVERTER" -c 'from mlir import ir; import tensorflow as tf; print(tf.__version__)'

adb devices -l
adb shell getprop ro.product.model
adb shell getprop ro.board.platform
adb shell getprop ro.build.version.release
adb shell uname -m

adb shell ls -l "$BENCH"
adb shell 'service list | grep -iE "neuron|neural|npu|apu"'
adb shell 'ls /vendor/lib64 | grep -iE "neuron|apu|tflite"'
adb shell "$BENCH" --help 2>&1 | grep -E \
    'nnapi_accelerator_name|disable_nnapi_cpu|input_layer_value_files|output_filepath|print_preinvoke_state'
~~~

裝置必須已由 USB 或其他合法 ADB 方式連線，並具備 MediaTek driver 和可執行的 ARM64 benchmark_model。這次未重新安裝 firmware、driver 或 benchmark executable。原本 /data/local/tmp 已經有 benchmark_model、benchmark_model_neuron 和 MobileNet 測試模型。不要把主機 x86_64 執行檔推到 aarch64 裝置執行。

### NPU-B：回到現有環境後重現

如果 repository、venv、native build 和裝置都維持不變，只需先執行 A1（設定變數）和 A4（檢查），必要時執行 A3 incremental build。接著選擇重現 N1、N2 或完整 N3。

建議研究主線直接執行 N3；N1/N2 是早期環境與 delegate 行為診斷，不是每次都必須先跑。

### N1：確認 Genio 720 的 native accelerator 路徑

目的：獨立確認測試裝置與 NNAPI accelerator 能工作，排除 Triton raising 造成的影響。

使用裝置原先存在的 quantized MobileNet V1 model，分別用 CPU 和 MediaTek NNAPI delegate 執行。

~~~bash
cd "$NPU"
mkdir -p n1-native-npu
MODEL=/data/local/tmp/mobilenet_v1_1.0_224_quant.tflite
STAMP=$(date +%Y%m%d_%H%M%S)

(
    set -euo pipefail
    adb shell ls -l "$MODEL"
    for target in cpu npu; do
        FLAGS=(--use_nnapi=false)
        if [ "$target" = npu ]; then
            FLAGS=(--use_nnapi=true
                   --nnapi_accelerator_name=mtk-neuron_shim
                   --disable_nnapi_cpu=true)
        fi
        adb shell "$BENCH" \
            --graph="$MODEL" \
            --use_xnnpack=false --num_threads=4 \
            --warmup_runs=3 --num_runs=10 \
            --enable_op_profiling=true \
            "${FLAGS[@]}" 2>&1 | tee "n1-native-npu/mobilenet_v1_$(echo "$target")_$STAMP.log"
    done
)
~~~

歷史結果：CPU 54.2016 ms，delegate 0.909391 ms，原始 31 個節點全部 delegate，形成 1 個 delegate kernel，約 59.6x speedup。這只是裝置可用性檢查，並非 Triton kernel 成果；當時使用 benchmark 自動產生的資料，沒有驗證兩端輸入完全相同或輸出數值，不能作為嚴謹的模型精度／效能對照。

### N2：利用現有 raised TFLite models 測試

目的：了解從 Tensor IR / StableHLO 轉成 TFLite 後，有多少算子能 delegate，以及 CPU fallback 的影響。此處使用先前研究產生的模型，與 N3 的原始 vLLM 手寫 kernel 來源證據區分。

| 案例 | 既有模型位置（相對於 ROOT） |
|---|---|
| SiLU + multiply | results/silu_litert/case_01/model.tflite |
| RMSNorm | results/rmsnorm_litert/direct/case_04/model.tflite |
| Softmax（早期 probe） | results/softmax_litert/direct/case_16/model.tflite |

當時 benchmark_model 自動產生 FP16 input 的功能不支援 FLOAT16，出現 Populating tensor ... of type FLOAT16 is disabled。解法不是改 kernel datatype，而是讓主機產生固定的 little-endian FP16 raw binaries，使用 --input_layer_value_files 傳入。CPU 與 NPU delegate 必須使用相同檔案。Softmax 沒有完成修正後的 benchmark，因此不列速度或正確性結果。

#### N2.1 產生固定測資（已有檔案時可略過）

~~~bash
cd "$NPU"
"$NPY" - <<'PY'
import numpy as np
from pathlib import Path

p = Path("n2-raised-kernels/silu_data")
p.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
x = rng.standard_normal(622592).astype("<f2")
y = rng.standard_normal(622592).astype("<f2")
x32, y32 = x.astype(np.float32), y.astype(np.float32)
ref = ((x32 / (1.0 + np.exp(-x32))) * y32).astype("<f2")
x.tofile(p / "x.bin")
y.tofile(p / "y.bin")
np.save(p / "reference.npy", ref)

p = Path("n2-raised-kernels/rmsnorm_data")
p.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
M, N = 128, 896
xs = [rng.standard_normal((M, N)).astype("<f2") for _ in range(3)]
w = rng.uniform(0.5, 1.5, N).astype("<f2")
s = xs[0].astype(np.float32) + xs[1].astype(np.float32) + xs[2].astype(np.float32)
mean_square = np.mean(s * s, axis=1, keepdims=True)
ref = (w.astype(np.float32) * (s * (1.0 / np.sqrt(
    mean_square + np.float32(1e-6))))).astype("<f2").reshape(-1)
for i, x in enumerate(xs):
    x.tofile(p / f"arg{i}.bin")
w.tofile(p / "arg3.bin")
np.save(p / "reference.npy", ref)
PY
~~~

#### N2.2 同一組輸入進行 CPU 與 delegate benchmark

新建遠端／本機輸出目錄，避免覆蓋歷史 benchmark。

~~~bash
cd "$NPU"
STAMP=$(date +%Y%m%d_%H%M%S)

(
    set -euo pipefail
    for CASE in silu rmsnorm; do
        DATA="$NPU/n2-raised-kernels/$(echo "$CASE")_data"
        OUT="$NPU/n2-raised-kernels/repro_$STAMP/$CASE"
        REMOTE="/data/local/tmp/triton_npu/n2_$STAMP/$CASE"
        mkdir -p "$OUT"
        adb shell mkdir -p "$REMOTE"

        if [ "$CASE" = silu ]; then
            MODEL="$ROOT/results/silu_litert/case_01/model.tflite"
            adb push "$DATA/x.bin" "$DATA/y.bin" "$REMOTE/"
            INPUTS=(
                --input_layer=x,y
                --input_layer_shape=622592:622592
                "--input_layer_value_files=x:$REMOTE/x.bin,y:$REMOTE/y.bin")
        else
            MODEL="$ROOT/results/rmsnorm_litert/direct/case_04/model.tflite"
            adb push "$DATA/arg0.bin" "$DATA/arg1.bin" \
                "$DATA/arg2.bin" "$DATA/arg3.bin" "$REMOTE/"
            INPUTS=(
                --input_layer=arg0,arg1,arg2,arg3
                --input_layer_shape=114688:114688:114688:896
                "--input_layer_value_files=arg0:$REMOTE/arg0.bin,arg1:$REMOTE/arg1.bin,arg2:$REMOTE/arg2.bin,arg3:$REMOTE/arg3.bin")
        fi
        adb push "$MODEL" "$REMOTE/model.tflite"

        for target in cpu npu; do
            FLAGS=(--use_nnapi=false)
            if [ "$target" = npu ]; then
                FLAGS=(--use_nnapi=true
                       --nnapi_accelerator_name=mtk-neuron_shim
                       --disable_nnapi_cpu=true)
            fi
            adb shell "$BENCH" \
                --graph="$REMOTE/model.tflite" \
                "${INPUTS[@]}" \
                --output_filepath="$REMOTE/$target.bin" \
                --use_xnnpack=false --num_threads=4 \
                --warmup_runs=3 --num_runs=10 \
                --enable_op_profiling=true --print_preinvoke_state=true \
                "${FLAGS[@]}" 2>&1 | tee "$OUT/$target.log"
            adb pull "$REMOTE/$target.bin" "$OUT/$target.bin"
        done

        "$NPY" - "$DATA" "$OUT" <<'PY'
from pathlib import Path
import sys
import numpy as np
data, outdir = map(Path, sys.argv[1:])
ref = np.load(data / "reference.npy")
outputs = {}
for tag in ("cpu", "npu"):
    out = np.fromfile(outdir / f"{tag}.bin", dtype="<f2")
    assert out.size == ref.size
    out = out.reshape(ref.shape)
    err = np.abs(out.astype(np.float32) - ref.astype(np.float32))
    print(tag, "max", err.max(), "mean", err.mean())
    assert np.isfinite(out).all()
    assert np.allclose(out, ref, rtol=2e-3, atol=2e-4)
    outputs[tag] = out
print("CPU / delegate max difference:",
      np.max(np.abs(outputs["cpu"].astype(np.float32) -
                    outputs["npu"].astype(np.float32))))
PY
    done
)
~~~

備註：以上重現指令統一使用 N3 的數值門檻；原始 N2 log 請保留作為當時的驗證依據。Android benchmark 的 num_runs 是最少執行次數，還受 min_secs 等條件控制。不要只將 num_runs=10 理解為恰好 10 次。

### N3：使用 vLLM 原始手寫 SwiGLU kernel 完整重現

#### N3.1 輸入、語意及測試範圍

來源：vllm/model_executor/layers/activation.py，函式 _swiglustep_and_mul_kernel。capture.py 從安裝的 vLLM source 擷取函式及 decorator 並以 AST 比對，結果 Original kernel AST identical: True。沒有像 E9 Scaled GEMM 診斷那樣修改 index width 或 load 寫法。

- 輸入 x：tensor<16x4096xf16>。
- 輸出 o：tensor<16x2048xf16>。
- M = 16，D = 2048，BLOCK_SIZE = 1024，limit = 7.0。
- Grid = (16, 2, 1)，共 32 個 programs。
- x 左半是 gate，右半是 up；FP16 load 後轉 FP32 做運算，最後轉回 FP16。
- 公式：output = min(gate * sigmoid(gate), 7) * clamp(up, -7, 7)（minnum/maxnum 的 NaN 規則需保留）。
- 固定 seed 42 的 finite input，範圍約 [-12,12]；這會涵蓋 clamp 的生效情況。
- 擷取 wrapper 所需要的實際 launch shape、stride、constexpr 和 grid。使用自訂 harness 呼叫原始函式，而非執行完整 vLLM wrapper / 模型。
- host Triton CPU 輸出與 PyTorch reference max error = 0。

#### N3.2 建立獨立重現目錄並重新擷取 TTIR

此步不依賴先前生成的 04 或 08 IR。重新用原始 kernel 產生 TTIR，而不是直接沿用已轉好的 StableHLO。

~~~bash
export RUN="$NPU/n3-vllm-swiglu-repro-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN/lowering"

cp "$N3/capture.py" "$N3/raise_pointwise_grid.py" \
   "$N3/export_n3_swiglu.py" "$N3/n3_v8_slice_minnum.patch" "$RUN/"

cd "$RUN"
export TRITON_CACHE_DIR=$(mktemp -d "$RUN/cache-XXXXXX")

(
    set -euo pipefail
    TRITON_DEFAULT_BACKEND=cpu OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE \
    timeout -k 5s 120s taskset -c "$CPU8" \
        "$TRITONPY" -u capture.py 2>&1 | tee capture.log

    python3 "$E9/annotate_captured_ttir_v3.py" \
        captured.ttir launch.json \
        -o annotated.ttir --report annotation_report.json
)
~~~

capture.py 依相對路徑找 project root，因此重現目錄放在 experiments/npu/ 下，維持原本目錄深度。預期 AST identical: True、Grid: (16, 2)、Capture: PASS。若來源版本／參數不相符應停止，不要略過 AST 比對。

#### N3.3 Triton Shared lowering

~~~bash
cd "$RUN"

(
    set -euo pipefail
    "$SHARED_OPT" annotated.ttir \
        --triton-to-structured --verify-each \
        -o lowering/01_structured.mlir

    "$SHARED_OPT" lowering/01_structured.mlir \
        --canonicalize --cse --verify-each \
        -o lowering/02_midopt.mlir

    "$SHARED_OPT" lowering/02_midopt.mlir \
        --triton-to-unstructured --verify-each \
        -o lowering/03_unstructured.mlir

    "$SHARED_OPT" lowering/03_unstructured.mlir \
        --triton-arith-to-linalg="pids-to-func-args=false tt-to-func-func=false" \
        --verify-each -o lowering/04_linalg.mlir
)
~~~

這段與 E9 IREE 分支共用：把 Triton pointer arithmetic 整理為 tts.make_tptr / tts.load / tts.store，加上 Linalg tensor computation，但保留 program ID 和記憶體存取分析所需的資訊。此步驟尚未得到 whole tensor。

#### N3.4 Tile access analysis 與 flat view

原 pass 會失敗：unsupported rank or TTS shape/order。原因不是 SwiGLU 的 index 不合法，而是 logical tensor metadata 為 rank 2（16x4096 或 16x2048），每個 program 的 TTS access 為 rank 1（1024 elements），現有分析要求 rank 一致。

暫時使用 flat view，前提是 host tensor contiguous 且 storage_offset = 0。只修改供分析使用的 metadata 副本，並不改實際資料、dtype、kernel source 或 launch.json 原始 shape。這個診斷步驟之後應併入通用 C++ pass，避免依賴文字替換。

~~~bash
cd "$RUN"
python3 - <<'PY'
from pathlib import Path
import math, re, json

meta = json.loads(Path("launch.json").read_text())
for arg in meta["arguments"]:
    if arg["kind"] == "tensor":
        assert arg["contiguous"] and arg["storage_offset"] == 0

def flatten(m):
    shape = [int(x.strip()) for x in m[1].split(",")]
    n = math.prod(shape)
    print("Logical view:", shape, "->", [n])
    return f"tts.logical_shape = array<i64: {n}>"

src = Path("lowering/04_linalg.mlir")
dst = Path("lowering/04_linalg_flat_view.mlir")
s, count = re.subn(r"tts\.logical_shape = array<i64: ([0-9, ]+)>",
                  flatten, src.read_text())
assert count == 2
dst.write_text(s)
PY

(
    set -euo pipefail
    "$SHARED_OPT" lowering/04_linalg_flat_view.mlir \
        --tile-access-analysis --verify-each \
        -o lowering/04_flat_analyzed.mlir \
        2>&1 | tee lowering/flat_analysis.log

    "$SHARED_OPT" lowering/04_linalg_flat_view.mlir \
        --tile-access-analysis="rewrite-tile=true" \
        --canonicalize --cse --remove-dead-values --verify-each \
        -o lowering/05_flat_tile.mlir \
        2>&1 | tee lowering/flat_rewrite.log
)
~~~

預期：32 programs；兩個 load 均為 1024-element contiguous tile，各 32 instances；輸出 store 32 instances；coverage = 32768/32768；full masks、in bounds、disjoint full output writes；scalar steps = 1664。

#### N3.5 Whole-grid pointwise semantic raising

~~~bash
cd "$RUN"
(
    set -euo pipefail
    python3 raise_pointwise_grid.py lowering/05_flat_tile.mlir \
        --launch launch.json \
        --annotation annotation_report.json \
        -o lowering/06_whole_tensor.mlir

    "$SHARED_OPT" lowering/06_whole_tensor.mlir \
        --canonicalize --cse --verify-each \
        -o lowering/07_whole_tensor_opt.mlir
)
~~~

此 Python prototype 透過逐 program 檢查 tile 記憶體座標，再將符合條件的 pointwise computation 擴大到完整 logical output shape。它不是依 kernel name 直接手寫 SwiGLU op，但目前只支援有限子集合（靜態 rank-2 logical input/output、rank-1 full contiguous tile、可恢復 rectangular slice、identity-map pointwise Linalg 等），還需要 native pass 與其他 kernel 的 regression tests。

預期取得：

~~~mlir
func.func @run_kernel(%arg0: tensor<16x4096xf16>)
    -> tensor<16x2048xf16> {
  // 兩個 logical rectangular slice。
  %gate = tensor.extract_slice %arg0[0, 0] [16, 2048] [1, 1]
      : tensor<16x4096xf16> to tensor<16x2048xf16>
  %up = tensor.extract_slice %arg0[0, 2048] [16, 2048] [1, 1]
      : tensor<16x4096xf16> to tensor<16x2048xf16>
  // ... 完整 tensor 上的 FP32 pointwise 計算及 FP16 output ...
}
~~~

不再需要 program ID、原始 grid 或顯式 tile loop 描述整個算子。原始 mask、read/write coverage 及獨立性須先驗證，不是直接刪掉原本 BLOCK_SIZE。

#### N3.6 Tensor/Linalg → StableHLO（native V8 pass）

需先完成 A3 的 StableHLO patch 及編譯。

~~~bash
cd "$RUN"
"$SHOPT" lowering/07_whole_tensor_opt.mlir \
    --v8-tensor-to-stablehlo --verify-each \
    -o lowering/08_stablehlo.mlir \
    2>&1 | tee lowering/stablehlo.log

grep -E 'stablehlo.slice|stablehlo.convert|stablehlo.minimum|stablehlo.maximum|stablehlo.select' \
    lowering/08_stablehlo.mlir
~~~

原版 pass 不支援 tensor.extract_slice 與 minnumf/maxnumf。N3 patch 新增：

- 靜態 rank-preserving tensor.extract_slice → stablehlo.slice，計算 exclusive limits 並檢查範圍。
- arith.minnumf/maxnumf → StableHLO minimum/maximum 加上 compare/select，以保留遇到單側 NaN 時選擇數值的行為。此次只以有限值測試，NaN、signed zero 等特殊值尚需 regression tests，不宣稱全面證明 IEEE 邊界語意。

另一條診斷：直接將 07_whole_tensor_opt.mlir 交給 IREE CPU 編譯發生 fmaxf undefined symbol 的 linker 問題。這不表示 tensor recovery 本身數值錯誤，後續使用 StableHLO SavedModel reference 成功驗證。

#### N3.7 LiteRT legalization：FP32 conversion 移到 slice 之前

第一次匯出 SavedModel 的結果與 PyTorch / Triton CPU 完全一致，但 TFLite converter 無法合法化 FP16 tfl.strided_slice，出現 failed to legalize operation 'tfl.strided_slice' that was explicitly marked illegal。

原因與處理方式：原本是先 FP16 slice，再將每段轉到 FP32；對於純 elementwise dtype widening，改為先把整個 input 轉 FP32，再做兩個 FP32 slices。原本 FP32 計算及 FP16 input/output ABI 都不改變。這是目前 N3 固定形狀的保守目標端 legalization prototype，不是通用 compiler pass。

~~~bash
cd "$RUN"

python3 - <<'PY'
from pathlib import Path
import re

src = Path("lowering/08_stablehlo.mlir")
dst = Path("lowering/08b_stablehlo_litert.mlir")
s = src.read_text()

pattern = re.compile(
    r'(?m)^    (%[\w.$-]+) = stablehlo\.slice (%arg0) '
    r'(\[[^\n]+\]) : \(tensor<16x4096xf16>\) -> tensor<16x2048xf16>\n'
    r'    (%[\w.$-]+) = stablehlo\.convert \1 : '
    r'\(tensor<16x2048xf16>\) -> tensor<16x2048xf32>$'
)
matches = list(pattern.finditer(s))
assert len(matches) == 2

for m in matches:
    assert len(re.findall(re.escape(m[1]) + r'(?![\w.$-])', s)) == 2
assert "%litert_x_f32" not in s

def rewrite(m):
    return (
        f"    {m[4]} = stablehlo.slice "
        f"%litert_x_f32 {m[3]} : "
        "(tensor<16x4096xf32>) -> tensor<16x2048xf32>"
    )

s, n = pattern.subn(rewrite, s)
assert n == 2

header = (
    "  func.func @run_kernel"
    "(%arg0: tensor<16x4096xf16>)"
    " -> tensor<16x2048xf16> {"
)
assert s.count(header) == 1
s = s.replace(
    header,
    header + "\n"
    "    %litert_x_f32 = stablehlo.convert %arg0 : "
    "(tensor<16x4096xf16>) -> tensor<16x4096xf32>",
    1
)
dst.write_text(s)
print("Rewritten slices:", n)
PY

"$SHOPT" lowering/08b_stablehlo_litert.mlir \
    --verify-each -o lowering/08b_stablehlo_litert_verified.mlir

grep -E 'stablehlo.slice|stablehlo.convert' \
    lowering/08b_stablehlo_litert_verified.mlir
~~~

預期：1 個整體 FP16→FP32 conversion、2 個 FP32 slices，最後 FP32→FP16 conversion。若改用其他 kernel 或 shape，這段 regex 會故意 assert fail，不能把它當成一般化的 legalization。

#### N3.8 匯出 SavedModel / TFLite 並在 host 驗證

~~~bash
cd "$RUN"

"$CONVERTER" -u export_n3_swiglu.py \
    --ir lowering/08b_stablehlo_litert_verified.mlir \
    --data . --out export_n3_f32_slice \
    2>&1 | tee export_n3_f32_slice.log

ls -lh export_n3_f32_slice/model.tflite \
       export_n3_f32_slice/x.bin \
       export_n3_f32_slice/host_output.npy
~~~

成功時：SavedModel export PASS；SavedModel vs PyTorch/Triton CPU max error = 0；TFLite BUILTINS export PASS（本次 model 3112 bytes）；Host TFLite max error = 0.0009765625、mean error = 3.16795e-8。x.bin = 131072 bytes。TFLite model input/output 為 FP16；內部運算仍以原 kernel 的 FP32 precision 為主。

#### N3.9 Genio 720 執行及輸出擷取

如果只想重現裝置執行、不重編譯，可以在執行以下指令前設定 RUN="$N3"，使用原始成功的 export_n3_f32_slice 目錄。以下 benchmark 使用新本機輸出目錄及新遠端目錄，不會覆蓋原始結果。

~~~bash
cd "$RUN"
export TAG=$(date +%Y%m%d_%H%M%S)
export REMOTE="/data/local/tmp/triton_npu/n3_swiglu_$TAG"
export DEVICE_OUT="$RUN/device_repro_$TAG"
mkdir -p "$DEVICE_OUT"

(
    set -euo pipefail
    adb devices -l
    adb shell mkdir -p "$REMOTE"
    adb push export_n3_f32_slice/model.tflite "$REMOTE/"
    adb push export_n3_f32_slice/x.bin "$REMOTE/"

    for target in cpu npu; do
        FLAGS=(--use_nnapi=false)
        if [ "$target" = npu ]; then
            FLAGS=(
                --use_nnapi=true
                --nnapi_accelerator_name=mtk-neuron_shim
                --disable_nnapi_cpu=true
            )
        fi

        adb shell "$BENCH" \
            --graph="$REMOTE/model.tflite" \
            --input_layer=x \
            --input_layer_shape=16,4096 \
            --input_layer_value_files="x:$REMOTE/x.bin" \
            --output_filepath="$REMOTE/$target.bin" \
            --use_xnnpack=false --num_threads=4 \
            --warmup_runs=3 --num_runs=10 \
            --enable_op_profiling=true --print_preinvoke_state=true \
            "${FLAGS[@]}" 2>&1 | tee "$DEVICE_OUT/$target.log"

        adb pull "$REMOTE/$target.bin" "$DEVICE_OUT/$target.bin"
    done
)
~~~

參數說明：use_nnapi 選擇是否使用 NNAPI delegate；nnapi_accelerator_name 指定 MediaTek accelerator；disable_nnapi_cpu 排除 NNAPI CPU device，不代表排除整個 TFLite CPU fallback。use_xnnpack=false 固定本次 CPU baseline（不是最強 CPU baseline）。print_preinvoke_state 顯示哪些原始節點被 delegate，enable_op_profiling 顯示執行計畫和時間。

#### N3.10 端到端數值驗證

~~~bash
cd "$RUN"
"$NPY" - "$DEVICE_OUT" <<'PY'
from pathlib import Path
import sys
import numpy as np

p = Path(sys.argv[1])
refs = {
    "PyTorch": np.load("reference.npy"),
    "Triton CPU": np.load("triton_output.npy"),
    "Host TFLite": np.load("export_n3_f32_slice/host_output.npy"),
}
outputs = {}
for target in ("cpu", "npu"):
    path = p / f"{target}.bin"
    assert path.stat().st_size == 16 * 2048 * 2
    out = np.fromfile(path, dtype="<f2").reshape(16, 2048)
    assert np.isfinite(out).all()
    outputs[target] = out
    print("\n=== Genio 720", target.upper(), "===")
    for name, ref in refs.items():
        assert out.shape == ref.shape
        err = np.abs(out.astype(np.float32) - ref.astype(np.float32))
        correct = np.allclose(out, ref, rtol=2e-3, atol=2e-4)
        print(name, "max", err.max(), "mean", err.mean(), "correct", correct)
        assert correct
err = np.abs(outputs["cpu"].astype(np.float32) -
             outputs["npu"].astype(np.float32))
print("CPU vs delegate max error:", err.max(), "mean error:", err.mean())
print("Exactly equal:", np.array_equal(outputs["cpu"], outputs["npu"]))
assert np.allclose(outputs["cpu"], outputs["npu"], rtol=2e-3, atol=2e-4)
print("N3 end-to-end numerical validation: PASS")
PY

grep -E 'Inference timings|delegated [0-9]+ nodes|not delegated' \
    "$DEVICE_OUT/"*.log
~~~

以上比對 reference，並額外要求 device CPU 和 delegate 彼此 allclose。如果要檢查原始歷史輸出，使用 RUN="$N3" 和 DEVICE_OUT="$N3/export_n3_f32_slice" 後執行數值驗證；原始 benchmark log 為 N3/n3_cpu.log 與 N3/n3_npu.log，不在 DEVICE_OUT 內。

### NPU 實驗檔案說明

| 檔案／目錄（相對 N3） | 功能 |
|---|---|
| capture.py | 擷取原始 vLLM kernel、建立固定測資、執行 Triton CPU、保存 TTIR 和 launch metadata |
| original_kernel.py | 自 vLLM 擷取的原始 kernel，AST 相同 |
| captured.ttir | Triton compiler 生成的原始 TTIR |
| launch.json | 實際 shape、stride、grid、constexpr、host contracts |
| annotation_report.json | TTIR arguments 與 launch metadata 的對應紀錄 |
| annotated.ttir | 加上 host contract 的 TTIR |
| x.npy / reference.npy / triton_output.npy | 原始 FP16 輸入、PyTorch reference、Triton CPU reference |
| lowering/01_structured.mlir | pointer arithmetic 恢復成 structured memory ops |
| lowering/02_midopt.mlir | canonicalize / CSE 後的 IR |
| lowering/03_unstructured.mlir | 處理剩餘未結構化的存取 |
| lowering/04_linalg.mlir | 每個 program 上的 Linalg 計算 + TTS memory ops |
| lowering/04_linalg_flat_view.mlir | 使用 rank-1 logical metadata 的診斷副本 |
| lowering/04_flat_analyzed.mlir | tile access analysis 通過的 IR |
| lowering/05_flat_tile.mlir | target-neutral tile tensor function |
| raise_pointwise_grid.py | 由 tile function 及 launch metadata 恢復 whole-grid tensor 的 prototype |
| lowering/06_whole_tensor.mlir | 全域 tensor 計算，保留原始 logical shape |
| lowering/07_whole_tensor_opt.mlir | canonicalize / CSE 後的 whole tensor |
| n3_v8_slice_minnum.patch | StableHLO V8 C++ pass 新增 slice 與 minnum/maxnum 支援 |
| lowering/08_stablehlo.mlir | StableHLO tensor computation |
| lowering/08b_stablehlo_litert.mlir | 將 FP32 cast 移到 slice 之前的目標端合法化結果 |
| lowering/08b_stablehlo_litert_verified.mlir | 經 stablehlo-opt verifier 驗證的 converter 輸入 |
| export_n3_swiglu.py | StableHLO → SavedModel → TFLite BUILTINS；host 數值檢查 |
| export_n3/ | 第一次匯出診斷，SavedModel 正確但 TFLite converter 失敗 |
| export_n3_f32_slice/ | 成功產生的 SavedModel、TFLite、raw input 與輸出 |
| export_n3_f32_slice/model.tflite | 真正傳到 Genio 的模型 |
| export_n3_f32_slice/host_output.npy | Host TFLite output |
| export_n3_f32_slice/cpu.bin、npu.bin | 原始 Genio CPU / delegate output |
| export_n3_f32_slice/report.json | host export/correctness 報告 |
| n3_cpu.log / n3_npu.log | 原始裝置 benchmark、op delegation、profiling 與 timing |

自訂 native pass 路徑（相對 ROOT）：
- triton_shared/lib/Conversion/StructuredToTensor/TileAccessAnalysisPass.cpp：檢查 tile、full mask、in-bounds、output independence；可重寫 target-neutral tile function。
- triton_shared/lib/Conversion/StructuredToTensor/TileIntAccumulationPass.cpp：E9 integer GEMM 的 accumulation normalization；N3 不需要。
- triton_shared/include/triton-shared/Conversion/StructuredToTensor/Passes.td：pass registration/options。
- stablehlo-src/stablehlo/tools/V8TensorToStablehlo.cpp：Tensor/Linalg 到 StableHLO 轉換，N3 新增 slice 與 minnum/maxnum。

### NPU 實驗結果（2026-12-21 原始紀錄）

以下 latency 使用裝置 benchmark 的 Inference (avg)，單位 ms；不是 host Triton CPU latency，也不是純 NPU compute latency。

| Case | Genio CPU | Genio NNAPI delegate + CPU | 原圖 delegated | Delegate kernels | CPU / delegate speedup |
|---|---:|---:|---:|---:|---:|
| N1 MobileNet V1 quantized | 54.2016 | 0.909391 | 31/31 | 1 | 59.60x |
| N2 SiLU + Mul | 6.63314 | 14.2493 | 4/8 | 2 | 0.466x |
| N2 RMSNorm | 0.7532 | 3.61448 | 9/18 | 1 | 0.208x |
| N3 vLLM SwiGLU | 0.894299 | 3.39891 | 11/16 | 3 | 0.263x |

N2 SiLU CPU / delegate output 完全相同，vs NumPy reference max error 0.0009765625。RMSNorm CPU vs reference max error 0.0009765625，delegate vs reference 0.001953125，兩者互相比較 max error 0.001953125；原始驗證皆 PASS。

N3 數值驗證（rtol=2e-3, atol=2e-4）：

| 比較 | Max abs error | Mean abs error | 正確 |
|---|---:|---:|---|
| Genio CPU vs PyTorch | 0.0009765625 | 3.167952e-8 | PASS |
| Genio CPU vs Triton CPU | 0.0009765625 | 3.167952e-8 | PASS |
| Genio CPU vs Host TFLite | 0 | 0 | PASS |
| Genio delegate vs PyTorch | 0.0009765625 | 2.9802322e-8 | PASS |
| Genio delegate vs Triton CPU | 0.0009765625 | 2.9802322e-8 | PASS |
| Genio delegate vs Host TFLite | 0.000061035156 | 1.877197e-9 | PASS |

CPU vs delegate max error 0.000061035156；mean 1.877197e-9；非 bitwise identical。

N3 op delegation：
- Delegate：SLICE x2、LOGISTIC、MUL x2、MINIMUM x2、MAXIMUM、NOT_EQUAL x3，共 11 個 original graph operators。
- CPU：CAST x2、SELECT_V2 x3，共 5 個 operators。
- 實際形成 3 個 TfLiteNnapiDelegate nodes，而不是把整張圖一次交給 NPU。
- Node 16 包含原始 graph nodes [1–6,8,9]；node 17 包含 [11,12]；node 18 包含 [14]。
- Profiling 的 3 個 delegate nodes 平均時間約 1.713、0.761、0.695 ms。這包含 delegate invocation 等成本，不是 hardware counter 量得的純 NPU compute time。
- CPU mean 894.299 us（median 891 us）；delegate mean 3398.91 us（median 3303 us）；init 994 us vs 67070 us；first inference 1116 us vs 10290 us。

**研究洞察：** N3 證明可以重用原本沒有原生 Triton backend 的平台之 tensor runtime / accelerator delegate。但 operator support、precision semantics、partitioning 及 runtime overhead 仍影響效能。CPU/NPU partition boundary、資料同步、較小 workload 都是可能原因；目前沒有硬體 counters 證明各成本比例。CAST 是原 kernel 既有 FP16 I/O、FP32 intermediate precision 的一部分，不能為了加速直接刪除。SELECT_V2 部分源自 minnum/maxnum 的 NaN 語意，需有充分的 fast-math / finite-value contract 才能合法簡化。

### 待完成工作與研究範圍

1. 保存本次成功的 N3 scripts、patch、IR、launch JSON、固定測資、benchmark logs；提交 native pass 和 regression tests，記錄 source commit。不要只保存 TFLite。
2. 將 N3 的 flat-view 分析從 metadata workaround 一般化到 native pass，驗證 logical rank 與 access rank 可安全對應。
3. 將 whole-grid pointwise recovery 整合 C++ pass，避免依賴 N3-specific 診斷腳本；加入其他 vLLM kernels 的 positive/negative tests（尤其 tail mask、非 contiguous、overlap 應拒絕的情形）。
4. 將 slice/cast commute 轉為保守、通用的 target legalization，維持 dtype 與 NaN 等語意；建立特殊值測試。不能把所有 FP32 運算改成 FP16 來換取效能。
5. 用相同 pipeline 評估另一個原始 vLLM handwritten kernel（如 SiLU-and-Mul），比較 lowering coverage、數值正確性、delegate coverage、是否修改 source；不用先針對效能強行最佳化。
6. 後續若要比較效能，補上相同 precision、更強 CPU baseline（例如 XNNPACK 支援時啟用）、多種 shape、固定重複次數與 partition/hardware profiling。
7. 目前「NPU」是 MediaTek NNAPI accelerator delegate 路徑的簡稱。已從 execution plan 確認 11/16 operators delegate；尚未用實體硬體 counter 或廠商 profiler 證實所有委派運算均由物理 NPU 執行，也尚未完成 full delegation。

## 2026-12-22 Git Checkpoint

本次 checkpoint 保存已完成的 IREE CPU 與 Genio 720 NPU
實驗所使用的 compiler source。

| Repository | Commit |
|---|---|
| Triton | 142586f90aac9b917af1081e4697b085027e13b2 |
| Triton Shared | 4aea000c5be02181f3c683dab5f80b4199277666 |
| StableHLO | 8833d95342968c55d7539491d54d9b195d52f62d |

### 還原 compiler source

從 GitHub clone 主 repository 後，執行：

    git submodule update --init --recursive

即可取得本次 checkpoint 所指定的 compiler source。

仍需依前面的環境與建置步驟重新編譯。
StableHLO 的 N3 patch 已包含於本次 commit，
因此不需要重複套用。

虛擬環境、cache、compiled binaries 與大型 codegen dumps
不納入版本控制。必要時依實驗步驟重新產生。

目前 N3 whole-grid pointwise recovery 與 slice/cast
legalization 仍包含 Python prototype，後續將整合為
通用的 native MLIR passes。
