module {
  tt.func public @tile_2d_add_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<1.000000e+00> : tensor<2x4xf32>
    %c4_i32 = arith.constant 4 : i32
    %c2_i32 = arith.constant 2 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %0, %c2_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %1, %c4_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.muli %3, %c8 : index
    %7 = tts.make_tptr %arg0 to sizes: [2, 4], strides: [%c8, 1], offsets: [%6, %5], shape: [0, 0], order: [] : <f32> to tensor<2x4x!tt.ptr<f32>>
    %8 = "tts.load"(%7) <{operandSegmentSizes = array<i32: 1, 0, 0>, static_mask_dims = array<i64>}> : (tensor<2x4x!tt.ptr<f32>>) -> tensor<2x4xf32>
    %9 = arith.addf %8, %cst : tensor<2x4xf32>
    %10 = tts.make_tptr %arg1 to sizes: [2, 4], strides: [%c8, 1], offsets: [%6, %5], shape: [0, 0], order: [] : <f32> to tensor<2x4x!tt.ptr<f32>>
    "tts.store"(%10, %9) <{static_mask_dims = array<i64>}> : (tensor<2x4x!tt.ptr<f32>>, tensor<2x4xf32>) -> ()
    tt.return
  }
}
