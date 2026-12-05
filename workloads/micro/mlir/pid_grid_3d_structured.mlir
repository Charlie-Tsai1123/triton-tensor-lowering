module {
  tt.func public @pid_grid_3d_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.parent_shape = array<i64: 192>}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.parent_shape = array<i64: 192>}) attributes {noinline = false, tts.grid = array<i64: 2, 3, 4>} {
    %c8_i32 = arith.constant 8 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = tt.get_program_id z : i32
    %3 = tt.get_num_programs x : i32
    %4 = tt.get_num_programs y : i32
    %5 = tt.get_num_programs z : i32
    %6 = arith.muli %4, %2 : i32
    %7 = arith.addi %1, %6 : i32
    %8 = arith.muli %3, %7 : i32
    %9 = arith.addi %0, %8 : i32
    %10 = arith.muli %3, %4 : i32
    %11 = arith.muli %10, %5 : i32
    %12 = arith.muli %9, %c8_i32 : i32
    %13 = arith.index_cast %12 : i32 to index
    %14 = tts.make_tptr %arg0 to sizes: [8], strides: [1], offsets: [%13], shape: [0], order: [] : <f32> to tensor<8x!tt.ptr<f32>>
    %15 = "tts.load"(%14) <{operandSegmentSizes = array<i32: 1, 0, 0>, static_mask_dims = array<i64>}> : (tensor<8x!tt.ptr<f32>>) -> tensor<8xf32>
    %16 = arith.sitofp %9 : i32 to f32
    %17 = tt.splat %16 : f32 -> tensor<8xf32>
    %18 = arith.addf %15, %17 : tensor<8xf32>
    %19 = arith.sitofp %11 : i32 to f32
    %20 = tt.splat %19 : f32 -> tensor<8xf32>
    %21 = arith.addf %18, %20 : tensor<8xf32>
    %22 = tts.make_tptr %arg1 to sizes: [8], strides: [1], offsets: [%13], shape: [0], order: [] : <f32> to tensor<8x!tt.ptr<f32>>
    "tts.store"(%22, %21) <{static_mask_dims = array<i64>}> : (tensor<8x!tt.ptr<f32>>, tensor<8xf32>) -> ()
    tt.return
  }
}
