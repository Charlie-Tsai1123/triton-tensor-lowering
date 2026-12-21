module {
  util.func public @matmul_kernel(%arg0: tensor<1024x1024xf32>, %arg1: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1024x1024xf32>
    %1 = scf.forall (%arg2, %arg3) in (32, 8) shared_outs(%arg4 = %0) -> (tensor<1024x1024xf32>) {
      %2 = arith.muli %arg2, %c32 : index
      %3 = arith.muli %arg3, %c128 : index
      %4 = tensor.empty() : tensor<32x128xf32>
      %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<32x128xf32>) -> tensor<32x128xf32>
      %6 = scf.for %arg5 = %c0 to %c32 step %c1 iter_args(%arg6 = %5) -> (tensor<32x128xf32>) {
        %7 = arith.muli %arg5, %c32 : index
        %extracted_slice = tensor.extract_slice %arg0[%2, %7] [32, 32] [1, 1] : tensor<1024x1024xf32> to tensor<32x32xf32>
        %extracted_slice_0 = tensor.extract_slice %arg1[%7, %3] [32, 128] [1, 1] : tensor<1024x1024xf32> to tensor<32x128xf32>
        %8 = linalg.matmul ins(%extracted_slice, %extracted_slice_0 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%5 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%arg6, %8 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%arg6 : tensor<32x128xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %10 = arith.addf %in, %in_1 : f32
          linalg.yield %10 : f32
        } -> tensor<32x128xf32>
        scf.yield %9 : tensor<32x128xf32>
      }
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %6 into %arg4[%2, %3] [32, 128] [1, 1] : tensor<32x128xf32> into tensor<1024x1024xf32>
      }
    }
    util.return %1 : tensor<1024x1024xf32>
  }
}