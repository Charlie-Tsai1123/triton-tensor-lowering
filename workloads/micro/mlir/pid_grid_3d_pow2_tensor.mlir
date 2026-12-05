module {
  tt.func public @pid_grid_3d_kernel(%arg0: tensor<128xf32> {tt.divisibility = 16 : i32, tts.parent_shape = array<i64: 128>}, %arg1: tensor<128xf32> {tt.divisibility = 16 : i32, tts.parent_shape = array<i64: 128>}) -> tensor<128xf32> attributes {noinline = false, tts.grid = array<i64: 2, 2, 4>} {
    %cst = arith.constant dense<1.600000e+01> : tensor<8xf32>
    %c2_i32 = arith.constant 2 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = scf.forall (%arg2, %arg3, %arg4) in (2, 2, 4) shared_outs(%arg5 = %arg1) -> (tensor<128xf32>) {
      %1 = arith.index_cast %arg2 : index to i32
      %2 = arith.index_cast %arg3 : index to i32
      %3 = arith.index_cast %arg4 : index to i32
      %4 = arith.muli %3, %c2_i32 : i32
      %5 = arith.addi %2, %4 : i32
      %6 = arith.muli %5, %c2_i32 : i32
      %7 = arith.addi %1, %6 : i32
      %8 = arith.muli %7, %c8_i32 : i32
      %9 = arith.index_cast %8 : i32 to index
      %extracted_slice = tensor.extract_slice %arg0[%9] [8] [1] : tensor<128xf32> to tensor<8xf32>
      %10 = arith.sitofp %7 : i32 to f32
      %11 = tt.splat %10 : f32 -> tensor<8xf32>
      %12 = arith.addf %extracted_slice, %11 : tensor<8xf32>
      %13 = arith.addf %12, %cst : tensor<8xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %13 into %arg5[%9] [8] [1] : tensor<8xf32> into tensor<128xf32>
      }
    }
    tt.return %0 : tensor<128xf32>
  }
}
