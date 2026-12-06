# Triton Tensor Lowering — 每日研究操作手冊

更新日期：2026-12-06（台灣時間）

## 1. 目前研究基準

主專案：`~/workspace/triton-tensor-lowering`

GitHub：<https://github.com/Charlie-Tsai1123/triton-tensor-lowering>

已上傳的基準（本次 Elementwise 修改尚待使用者 Commit/Push）：

- 主專案：`2ff6935`
- Triton：`142586f90aac9b917af1081e4697b085027e13b2`
- Triton-Shared：`dc0e57b`，分支 `research/tensor-lowering`
- StableHLO：`3bc12a7`，分支 `research/tensor-to-stablehlo`

目前 20 份 annotated TTIR 中，6 份已成功轉成 StableHLO 並完成 LiteRT 單 Kernel 數值驗證。原先 4 份為 Transpose / Broadcast，本次新增 2 份 SiLU + Mul。IR audit 由 4/20 提升至 6/20，原本 4 份無 IR regression。Native LLVM CPU 路徑尚未實作。

這 20 份 TTIR 有 14 個不同名稱，包含同名不同編譯版本；與原先 21 個 Kernel 的統計仍須核對。此處並非完整 Qwen 模型執行覆蓋率。

### SiLU 驗證紀錄

| 項目 | Case 01 | Case 17 |
|---|---:|---:|
| Grid × Tile | 608 × 1024 | 1216 × 512 |
| 元素數 | 622592 | 622592 |
| LiteRT model | 1848 bytes | 1848 bytes |
| 測試組數 | 6 | 6 |
| LiteRT vs GPU 最大絕對誤差 | 0.0078125 | 0.0078125 |
| 最大單組平均絕對誤差 | 5.3557176471485946e-08 | 5.3557176471485946e-08 |
| 累計 FP16 bit mismatches | 205 | 205 |
| 累計比較元素 | 3735552 | 3735552 |
| 超出容許誤差 | 0 | 0 |

判準：`abs(got - ref) <= 2e-4 + 2e-3 * abs(ref)`，並檢查 FP16、shape 與 finite output。固定 NumPy seed 2026，輸入尺度 0.1、1.0、3.0，共 6 組。LiteRT 使用 CPU XNNPACK。兩份模型與同一個原始 GPU launcher 的結果比較，尚未強制 GPU 分別使用兩種 tile。SiLU 尚未整合回完整 Qwen wrapper（需要正確處理 in-place buffer mutation）。不宣稱 bitwise 等價、NPU 或 native LLVM CPU 已驗證。

## 2. 每次開新 Terminal：初始化

```bash
cd ~/workspace/triton-tensor-lowering
source scripts/session.sh

export PROJECT="$PWD"
export TS_BUILD="$HOME/workspace/triton-ratio/triton/build/cmake.linux-x86_64-cpython-3.14"
export SH_BUILD="$HOME/workspace/stablehlo-build"
export TRITON_SHARED_OPT="$TS_BUILD/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt"
export STABLEHLO_OPT="$SH_BUILD/bin/stablehlo-opt"
export TSOPT="$TRITON_SHARED_OPT"
export SHOPT="$STABLEHLO_OPT"
export CONVERTER="$PROJECT/.venv-stablehlo/bin/python"
export DIRECT_CONVERTER="$HOME/workspace/.venv-litert-converter/bin/python"
export RUNTIME="$HOME/workspace/.venv-litert-runtime/bin/python"

test -x "$TSOPT" && test -x "$SHOPT" && echo 'Optimizers OK'
test -x "$CONVERTER" && test -x "$DIRECT_CONVERTER" && test -x "$RUNTIME" && echo 'Python environments OK'
```

僅 GPU / TorchInductor 實驗需要再執行 `use_inductor`。其他實驗使用指定的 Python 執行檔，不必反覆 activate/deactivate。現有 CMake Cache 仍使用舊路徑，保留 `~/workspace/triton-ratio` 與 `~/workspace/stablehlo-src` 的相容 symbolic links。暫不清除或重新設定 build directory。

| 任務 | 環境 |
|---|---|
| IR audit / replay | `python3`（標準函式庫） |
| 原始 GPU Triton Kernel / TorchInductor | `use_inductor` 後 `python` |
| StableHLO → SavedModel → TFLite | `$CONVERTER`（MLIR 先 import，再 TensorFlow） |
| StableHLO → LiteRT 直接轉換 | `$DIRECT_CONVERTER`（既有 4 個案例的路徑；SiLU 尚未用此路徑驗證） |
| LiteRT runtime | `$RUNTIME` |
| Native LLVM CPU | 尚未建立 |

## 3. 修改 Custom C++ Pass 後的 Incremental Build

```bash
# Triton-Shared
cmake --build "$TS_BUILD" --target triton-shared-opt -j 4

# StableHLO
cmake --build "$SH_BUILD" --target stablehlo-opt -j 2
```

只修改 Python 不需重新編譯 C++。若 Build 失敗，先保留現有 cache 並檢查錯誤，勿直接刪除 build。

目前建置環境：Python 3.14.4、CMake 4.2.3、Clang 21.1.8；LLVM/MLIR 來自 `~/.triton/llvm/llvm-b010a18d-ubuntu-x64-1/`。Triton build type 為 `TritonRelBuildWithAsserts`，StableHLO 為 `Release`。SavedModel 環境 Python 3.12、TensorFlow 2.20.0。尚未驗證乾淨 clone 後重建。

## 4. 常用測試

### A. 21-Kernel 研究目標的目前 20 份 TTIR audit

```bash
cd "$PROJECT"
# 先保留上次報告，避免覆寫唯一基準
cp results/qwen_coverage_audit/coverage.csv \
   "results/qwen_coverage_audit/coverage-$(date +%Y%m%d-%H%M%S).csv"
python3 scripts/audit_qwen_coverage.py
```

結果：`results/qwen_coverage_audit/coverage.csv`。目前成功的 audit case 為 01、02、05、08、17、19。Case 編號依這次排序而定，不等於早期研究的 Kernel 編號。現有 audit 的 pass exit status 不代表所有 Triton operation 已消除；目前 14 個失敗案例在 09 階段報告殘留 `tt` dialect/pointer。後續應增設 Tensor IR legality gate，並保存來源相對路徑與 variant 資訊。

### B. 原本 Transpose Kernel 01 replay

```bash
python3 scripts/ir-trace/replay_qwen01_pipeline.py

diff -u -B examples/qwen-kernel01/09_stablehlo.mlir \
  results/qwen01-replay/09_stablehlo.mlir
```

此處的 `examples/qwen-kernel01` 是早期 Transpose，並非 coverage audit 的 SiLU case_01。

### C. SiLU：重新產生當前 Compiler IR

在 audit 已執行後，對兩個 SiLU case 重新執行 whole-grid 及 StableHLO lowering：

```bash
cd "$PROJECT"
AUDIT="$PROJECT/results/qwen_coverage_audit"
OUT="$PROJECT/results/silu_elementwise_test"
mkdir -p "$OUT"
for CASE in case_01 case_17; do
    "$TSOPT" "$AUDIT/$CASE/07_final_abi.mlir" \
        --whole-grid-to-tensor --canonicalize --cse \
        -o "$OUT/${CASE}_tensor.mlir" || break
    "$SHOPT" "$OUT/${CASE}_tensor.mlir" \
        --v8-tensor-to-stablehlo --verify-each \
        -o "$OUT/${CASE}_stablehlo.mlir" || break
    echo "PASS: $CASE"
done
```

確認兩個 PASS 後再進行 export。不要將舊輸出誤認為新的成功結果。

### D. SiLU：LiteRT export

```bash
"$CONVERTER" scripts/qwen_silu_litert.py export
```

此腳本使用 StableHLO → SavedModel → TFLite BUILTINS，禁止 custom ops。不要使用 `$DIRECT_CONVERTER` 執行此腳本（環境內沒有頂層 `mlir` 模組）。

### E. SiLU：原始 GPU reference

```bash
use_inductor
python scripts/qwen_silu_litert.py reference
```

本機已修正 CUDA stream 為 `torch.cuda.current_stream(gx.device).cuda_stream`。預期 6 組 PASS。需要本機 TorchInductor wrapper cache 和 GPU；若 cache 位置不同，可透過 `--wrapper` 指定。

### F. SiLU：LiteRT 數值驗證

```bash
"$RUNTIME" scripts/qwen_silu_litert.py verify
```

兩個案例應各顯示 `LiteRT numerical PASS (6/6)`。若沒有重新產生 IR 或模型，且已保存 reference，可直接重跑此步。結果 `results/silu_litert/validation.json`。

## 5. 主要檔案與結果位置

以下路徑相對於主專案：

- `triton_shared/lib/Conversion/StructuredToTensor/WholeGridToTensorPass.cpp`：whole-grid pattern recovery
- 同目錄 `StructuredToTensorPass.cpp`、`UnstructuredToTensorPass.cpp`、`ArgToTensorPass.cpp`：前段 tensorization / ABI
- `stablehlo-src/stablehlo/tools/V8TensorToStablehlo.cpp`：Tensor/Linalg → StableHLO
- `scripts/metadata/annotate_inductor_ttir_with_grid.py`：grid metadata
- `scripts/audit_qwen_coverage.py`：全案例 audit
- `scripts/qwen_silu_litert.py`：export / reference / verify
- `dumps/inductor/qwen05b_annotated_grid/`：輸入 TTIR 與 annotation report
- `results/qwen_coverage_audit/`：各階段 IR、log、coverage CSV
- `results/silu_elementwise_test/`：兩個 SiLU tensor IR / StableHLO IR、舊 coverage CSV
- `results/silu_litert/`：`case_01/model.tflite`、`case_17/model.tflite`、`reference/trial_*.npz`、`validation.json`
- `~/workspace/v8-export/convert_to_litert.py`：舊的 direct LiteRT converter，尚待泛化為多輸入轉換器

## 6. 下一次開工：優先處理 RMSNorm

1. 先確認本次 checkpoint 已保存，必要時執行 A 或 F。
2. 檢查 `annotation_report.json`、RMSNorm TTIR 和原始 Inductor launcher。現有 annotation 對非 pointwise kernel 刻意停用 grid inference；不可直接套用 pointwise grid 公式。
3. 優先選不含 Embedding 的 RMSNorm case_04，確認實際 launch grid、reduction axis、tile shape、mask、accumulation dtype 以及輸出 ABI。
4. 在保留原語意的前提下修正 metadata、whole-grid reduction recovery 與 StableHLO conversion；不靠 `--allow-unregistered-dialect` 規避失敗。
5. 重新編譯、audit、LiteRT export、GPU/CPU 數值比較，再擴至其他 RMSNorm variants。目標 11/20（尚未完成）。
6. 之後處理 Embedding + RMSNorm（masked gather）、Softmax、Attention fusion；另建立獨立 Native LLVM CPU PoC（如 MLIR bufferization → LLVM 或 IREE llvm-cpu）。

研究優先順序：正確性與 kernel coverage > full Qwen wrapper integration > CPU PoC / backend evaluation > clean-clone 建置文件。仍需在投稿前核對 20 vs 21 分母以及 EuroLLVM 官方截止時間。

## 7. Git 保存注意事項

先 Commit/Push 修改的 Triton-Shared 和 StableHLO 研究分支，再於主專案 `git add triton_shared stablehlo-src` 更新 submodule gitlinks。不要向上游官方 repository Push。主專案應保存測試程式、精選 IR、coverage CSV、validation JSON 與本手冊；不要加入 `.venv-*`、build、cache、模型權重、reference NPZ 或整個 results 目錄。研究分支已 Push 成功的既有基準不代表本次新修改已上傳。

## 8. Reduction and Multi-output Checkpoint

### Results

- Formal StableHLO coverage: 10/20.
- Conditional StableHLO coverage: 11/20.
- Kernel-level LiteRT numerical validation: 11/20.
- Grid metadata coverage: 17/20.
- Single-output RMSNorm: 4/4 PASS.
- Multi-output RMSNorm: 6 trials, both outputs PASS.
- Runtime alias validation: 11/11 launches, 231 pairwise checks.
- Same-pointer and partial-overlap negative tests: PASS.

Case 14 requires a disjoint-buffer contract.
Runtime observations do not constitute a static alias proof.
Full wrapper replacement has not yet been validated.

### Reproduce the formal coverage audit

    QWEN_TTIR_ROOT="$PWD/dumps/inductor/qwen05b_annotated_grid_v2" \
    QWEN_AUDIT_OUT="$PWD/results/qwen_coverage_audit_v2" \
    python3 scripts/audit_qwen_coverage.py

### RMSNorm direct conversion and verification

    "$DIRECT_CONVERTER" scripts/qwen_rmsnorm_litert.py export
    python scripts/qwen_rmsnorm_litert.py reference
    "$RUNTIME" scripts/qwen_rmsnorm_litert.py verify

### Multi-output conversion and verification

    "$DIRECT_CONVERTER" scripts/qwen_multi_output_litert.py export
    python scripts/qwen_multi_output_litert.py reference
    "$RUNTIME" scripts/qwen_multi_output_litert.py verify

### Wrapper alias validation

    python scripts/probe_qwen_wrapper_alias.py

### Next milestone

Embedding and masked gather recovery:
cases 03, 09, 10, 12.

Target conditional kernel coverage: 15/20.

## 9. Embedding and Indirect Memory Access Recovery

- Formal StableHLO coverage: 10/20.
- Conditional StableHLO coverage: 15/20.
- Conditional LiteRT numerical coverage: 15/20.
- Embedding cases: 03, 09, 10, 12.
- Numerical validation: 24 trials, 30 output tensors.
- Compared elements: 3,440,640.
- Elements outside tolerance: 0.
- Wrapper contract validation: 4/4 launches.
- Pairwise alias checks: 52.

### Backend legalization

FP16 GatherND is rejected by the tested LiteRT converter.

The backend-specific export adapter uses:

    FP16 -> Bitcast INT16 -> Gather -> Bitcast FP16

The original recovered StableHLO remains unchanged.

### Limitations

- Embedding recovery requires alias and index bounds contracts.
- Wrapper probe used synthetic all-zero token IDs.
- Runtime guards must remain active for future inputs.
- Bitcast zero-copy behavior has not been established.
- Full wrapper replacement and NPU execution remain unverified.

### Next milestone

Recover masked softmax for XBLOCK=1, 8, and 32.
Target conditional numerical coverage: 18/20.

## 10. Tiling-independent Masked Softmax Recovery

- Cases: 16, 18, 20.
- XBLOCK: 1, 8, 32.
- Grid X: 1792, 224, 56.
- Recovered tensor shape: 1792 x 128.
- Formal StableHLO coverage: 10/20.
- Cumulative conditional numerical coverage: 18/20.
- Numerical validation: 24 trials across three models.
- Compared elements: 5,505,024.
- Elements outside tolerance: 0.
- Maximum absolute error against GPU: 0.00006103515625.
- Bit mismatches against GPU: 312.
- Embedding IR regression: 4/4 PASS.

### Backend legalization

Move NaN handling outside the MaxNum reduction:

    NaN preprocessing -> simple maximum reduction

This enables native LiteRT REDUCE_MAX while preserving
the original finite attention mask bias (-65504).

### Limitations

- Recovery assumes complete contiguous row tiles.
- Disjoint-buffer contracts are required.
- Numerical tests use finite scores.
- Three lowered models share one original GPU reference.
- GPU tile specializations were not individually forced.
- Coverage refers to captured TTIR instances, not the full model.
- Native CPU and NPU deployment remain unverified.

### Next milestone

Recover RoPE, masked gathers and permuted scatter
for cases 07 and 15.

## 11. Static Indexed Fusion and RoPE Recovery

- Cases: 07 and 15.
- XBLOCK: 1024 and 512.
- Grid X: 112 and 224.
- Formal StableHLO coverage: 10/20.
- Cumulative conditional StableHLO coverage: 20/20.
- Cumulative conditional numerical coverage: 20/20.
- RoPE validation: 16 trials, 32 output tensors.
- Compared elements: 3,670,016 per reference.
- Elements outside tolerance: 0.
- Maximum absolute error against GPU: 0.00390625.
- Bit mismatches against GPU: 109,624.
- Bit mismatches against NumPy: 106,068.
- Identical LiteRT FlatBuffers across both tilings.
- FlatBuffer size: 3,676,788 bytes.

### Recovery

- Bounded static index evaluation.
- Masked gather bounds verification.
- Scatter write uniqueness and layout permutation.
- Two-output tensor recovery.

### Backend legalization

- FP16 gather via INT16 bitcast.
- FP16 select widened before selection.

### Limitations

- Coverage concerns captured TTIR instances.
- Alias and bounds contracts remain necessary.
- GPU tile configurations were not independently forced.
- Validation uses synthetic finite inputs.
- Full numerical regression remains pending.
- Full-model CPU and NPU execution remain unverified.

### Next milestone

Compress dense static index maps into structured tensor
layout operations before full wrapper integration.
