module {
  util.func public @matmul_kernel(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view) -> !hal.buffer_view attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @matmul_kernel(%input0: tensor<1024x1024xf32>, %input1: tensor<1024x1024xf32>) -> (%output0: tensor<1024x1024xf32>)"}} {
    %cst = arith.constant 0.000000e+00 : f32
    %c128 = arith.constant 128 : index
    %c32 = arith.constant 32 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<1024x1024xf32>
    %1 = hal.tensor.import %arg1 "input1" : !hal.buffer_view -> tensor<1024x1024xf32>
    %2 = tensor.empty() : tensor<1024x1024xf32>
    %3 = scf.forall (%arg2, %arg3) in (32, 8) shared_outs(%arg4 = %2) -> (tensor<1024x1024xf32>) {
      %5 = arith.muli %arg2, %c32 : index
      %6 = arith.muli %arg3, %c128 : index
      %7 = tensor.empty() : tensor<32x128xf32>
      %8 = linalg.fill ins(%cst : f32) outs(%7 : tensor<32x128xf32>) -> tensor<32x128xf32>
      %9 = scf.for %arg5 = %c0 to %c32 step %c1 iter_args(%arg6 = %8) -> (tensor<32x128xf32>) {
        %10 = arith.muli %arg5, %c32 : index
        %extracted_slice = tensor.extract_slice %0[%5, %10] [32, 32] [1, 1] : tensor<1024x1024xf32> to tensor<32x32xf32>
        %extracted_slice_0 = tensor.extract_slice %1[%10, %6] [32, 128] [1, 1] : tensor<1024x1024xf32> to tensor<32x128xf32>
        %11 = linalg.matmul ins(%extracted_slice, %extracted_slice_0 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%8 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%arg6, %11 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%arg6 : tensor<32x128xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %13 = arith.addf %in, %in_1 : f32
          linalg.yield %13 : f32
        } -> tensor<32x128xf32>
        scf.yield %12 : tensor<32x128xf32>
      }
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %9 into %arg4[%5, %6] [32, 128] [1, 1] : tensor<32x128xf32> into tensor<1024x1024xf32>
      }
    }
    %4 = hal.tensor.export %3 "output0" : tensor<1024x1024xf32> -> !hal.buffer_view
    util.return %4 : !hal.buffer_view
  }
}