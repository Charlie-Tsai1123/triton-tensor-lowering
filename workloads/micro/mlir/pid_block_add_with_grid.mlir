module {
  tt.func public @pid_block_add_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.parent_shape = array<i64: 256>}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.parent_shape = array<i64: 256>}) attributes {noinline = false, tts.grid = array<i64: 2, 1, 1>} {
    %cst = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = tts.make_tptr %arg0 to sizes: [128], strides: [1], offsets: [%2], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
    %4 = "tts.load"(%3) <{operandSegmentSizes = array<i32: 1, 0, 0>, static_mask_dims = array<i64>}> : (tensor<128x!tt.ptr<f32>>) -> tensor<128xf32>
    %5 = arith.addf %4, %cst : tensor<128xf32>
    %6 = tts.make_tptr %arg1 to sizes: [128], strides: [1], offsets: [%2], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
    "tts.store"(%6, %5) <{static_mask_dims = array<i64>}> : (tensor<128x!tt.ptr<f32>>, tensor<128xf32>) -> ()
    tt.return
  }
}
