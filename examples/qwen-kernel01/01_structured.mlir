module {
  tt.func public @triton_poi_fused_clone_transpose_view_4(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 14, 128, 64>, tts.logical_strides = array<i64: 8192, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 14, 64>, tts.logical_strides = array<i64: 114688, 896, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.grid = array<i64: 224, 1, 1>} {
    %cst = arith.constant dense<8192> : tensor<512xi32>
    %cst_0 = arith.constant dense<896> : tensor<512xi32>
    %cst_1 = arith.constant dense<14> : tensor<512xi32>
    %cst_2 = arith.constant dense<64> : tensor<512xi32>
    %c512_i32 = arith.constant 512 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c512_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = arith.index_cast %1 : i32 to index
    %4 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>
    %5 = tt.splat %1 : i32 -> tensor<512xi32>
    %6 = arith.addi %5, %4 : tensor<512xi32>
    %7 = arith.remsi %6, %cst_2 : tensor<512xi32>
    %8 = arith.divsi %6, %cst_2 : tensor<512xi32>
    %9 = arith.remsi %8, %cst_1 : tensor<512xi32>
    %10 = arith.divsi %6, %cst_0 : tensor<512xi32>
    %11 = arith.muli %10, %cst_2 : tensor<512xi32>
    %12 = arith.addi %7, %11 : tensor<512xi32>
    %13 = arith.muli %9, %cst : tensor<512xi32>
    %14 = arith.addi %12, %13 : tensor<512xi32>
    %15 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<512x!tt.ptr<f16>>
    %c64 = arith.constant 64 : index
    %c64_3 = arith.constant 64 : index
    %16 = tt.addptr %15, %14 : tensor<512x!tt.ptr<f16>>, tensor<512xi32>
    %17 = tt.load %16 : tensor<512x!tt.ptr<f16>>
    %18 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<512x!tt.ptr<f16>>
    %19 = tts.make_tptr %arg1 to sizes: [512], strides: [1], offsets: [%2], shape: [0], order: [] : <f16> to tensor<512x!tt.ptr<f16>>
    %20 = tt.addptr %18, %6 : tensor<512x!tt.ptr<f16>>, tensor<512xi32>
    "tts.store"(%19, %17) <{static_mask_dims = array<i64>}> : (tensor<512x!tt.ptr<f16>>, tensor<512xf16>) -> ()
    tt.return
  }
}
