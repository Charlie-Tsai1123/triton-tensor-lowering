module {
  tt.func public @pid_block_add_kernel(%arg0: tensor<256xf32> {tt.divisibility = 16 : i32, tts.parent_shape = array<i64: 256>}, %arg1: tensor<256xf32> {tt.divisibility = 16 : i32, tts.parent_shape = array<i64: 256>}) -> tensor<256xf32> attributes {noinline = false, tts.grid = array<i64: 2, 1, 1>} {
    %cst = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %c128_i32 = arith.constant 128 : i32
    %0 = scf.forall (%arg2) in (2) shared_outs(%arg3 = %arg1) -> (tensor<256xf32>) {
      %1 = arith.index_cast %arg2 : index to i32
      %2 = arith.muli %1, %c128_i32 : i32
      %3 = arith.index_cast %2 : i32 to index
      %extracted_slice = tensor.extract_slice %arg0[%3] [128] [1] : tensor<256xf32> to tensor<128xf32>
      %4 = arith.addf %extracted_slice, %cst : tensor<128xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %4 into %arg3[%3] [128] [1] : tensor<128xf32> into tensor<256xf32>
      }
    }
    tt.return %0 : tensor<256xf32>
  }
}
