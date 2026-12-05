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
    %3 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>
    %4 = tt.splat %1 : i32 -> tensor<512xi32>
    %5 = arith.addi %4, %3 : tensor<512xi32>
    %6 = arith.remsi %5, %cst_2 : tensor<512xi32>
    %7 = arith.divsi %5, %cst_2 : tensor<512xi32>
    %8 = arith.remsi %7, %cst_1 : tensor<512xi32>
    %9 = arith.divsi %5, %cst_0 : tensor<512xi32>
    %10 = arith.muli %9, %cst_2 : tensor<512xi32>
    %11 = arith.addi %6, %10 : tensor<512xi32>
    %12 = arith.muli %8, %cst : tensor<512xi32>
    %13 = arith.addi %11, %12 : tensor<512xi32>
    %14 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<512x!tt.ptr<f16>>
    %15 = tt.addptr %14, %13 : tensor<512x!tt.ptr<f16>>, tensor<512xi32>
    %16 = tt.load %15 : tensor<512x!tt.ptr<f16>>
    %17 = tts.make_tptr %arg1 to sizes: [512], strides: [1], offsets: [%2], shape: [0], order: [] : <f16> to tensor<512x!tt.ptr<f16>>
    "tts.store"(%17, %16) <{static_mask_dims = array<i64>}> : (tensor<512x!tt.ptr<f16>>, tensor<512xf16>) -> ()
    tt.return
  }
}
