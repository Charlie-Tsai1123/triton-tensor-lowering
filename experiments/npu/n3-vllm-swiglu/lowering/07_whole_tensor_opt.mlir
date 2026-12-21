#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @run_kernel(%arg0: tensor<16x4096xf16>) -> tensor<16x2048xf16> {
    %cst = arith.constant 7.000000e+00 : f32
    %cst_0 = arith.constant -7.000000e+00 : f32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %0 = tensor.empty() : tensor<16x2048xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<16x2048xf32>) -> tensor<16x2048xf32>
    %2 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<16x2048xf32>) -> tensor<16x2048xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%0 : tensor<16x2048xf32>) -> tensor<16x2048xf32>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [16, 2048] [1, 1] : tensor<16x4096xf16> to tensor<16x2048xf16>
    %4 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice : tensor<16x2048xf16>) outs(%0 : tensor<16x2048xf32>) {
    ^bb0(%in: f16, %out: f32):
      %17 = arith.extf %in : f16 to f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %extracted_slice_2 = tensor.extract_slice %arg0[0, 2048] [16, 2048] [1, 1] : tensor<16x4096xf16> to tensor<16x2048xf16>
    %5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_2 : tensor<16x2048xf16>) outs(%0 : tensor<16x2048xf32>) {
    ^bb0(%in: f16, %out: f32):
      %17 = arith.extf %in : f16 to f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %6 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<16x2048xf32>) outs(%4 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %out: f32):
      %17 = arith.negf %in : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %7 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%6 : tensor<16x2048xf32>) outs(%6 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %out: f32):
      %17 = math.exp %in : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %1 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%7 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %17 = arith.addf %in, %in_3 : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %9 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%1, %8 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%1 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %17 = arith.divf %in, %in_3 : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %10 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%9, %4 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%9 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %17 = arith.mulf %in, %in_3 : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %11 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%10, %3 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%10 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %17 = arith.minnumf %in, %in_3 : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %12 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%5, %2 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%5 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %17 = arith.maxnumf %in, %in_3 : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%12, %3 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%12 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %17 = arith.minnumf %in, %in_3 : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%11, %13 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%11 : tensor<16x2048xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %17 = arith.mulf %in, %in_3 : f32
      linalg.yield %17 : f32
    } -> tensor<16x2048xf32>
    %15 = tensor.empty() : tensor<16x2048xf16>
    %16 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%14 : tensor<16x2048xf32>) outs(%15 : tensor<16x2048xf16>) {
    ^bb0(%in: f32, %out: f16):
      %17 = arith.truncf %in : f32 to f16
      linalg.yield %17 : f16
    } -> tensor<16x2048xf16>
    return %16 : tensor<16x2048xf16>
  }
}

