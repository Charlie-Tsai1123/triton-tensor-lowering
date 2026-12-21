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
    %14 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice : tensor<16x2048xf16>) outs(%0 : tensor<16x2048xf32>) {
      ^bb0(%in: f16, %out: f32):
        %29 = arith.extf %in : f16 to f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %extracted_slice_2 = tensor.extract_slice %arg0[0, 2048] [16, 2048] [1, 1] : tensor<16x4096xf16> to tensor<16x2048xf16>
    %16 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_2 : tensor<16x2048xf16>) outs(%0 : tensor<16x2048xf32>) {
      ^bb0(%in: f16, %out: f32):
        %29 = arith.extf %in : f16 to f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %17 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%14 : tensor<16x2048xf32>) outs(%14 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %out: f32):
        %29 = arith.negf %in : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %18 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%17 : tensor<16x2048xf32>) outs(%17 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %out: f32):
        %29 = math.exp %in : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%18, %1 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%18 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %29 = arith.addf %in, %in_3 : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %20 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%1, %19 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%1 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %29 = arith.divf %in, %in_3 : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %21 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%20, %14 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%20 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %29 = arith.mulf %in, %in_3 : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %22 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%21, %3 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%21 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %29 = arith.minnumf %in, %in_3 : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %23 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%16, %2 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%16 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %29 = arith.maxnumf %in, %in_3 : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %24 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%23, %3 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%23 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %29 = arith.minnumf %in, %in_3 : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %25 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%22, %24 : tensor<16x2048xf32>, tensor<16x2048xf32>) outs(%22 : tensor<16x2048xf32>) {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %29 = arith.mulf %in, %in_3 : f32
        linalg.yield %29 : f32
    } -> tensor<16x2048xf32>
    %26 = tensor.empty() : tensor<16x2048xf16>
    %27 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%25 : tensor<16x2048xf32>) outs(%26 : tensor<16x2048xf16>) {
      ^bb0(%in: f32, %out: f16):
        %29 = arith.truncf %in : f32 to f16
        linalg.yield %29 : f16
    } -> tensor<16x2048xf16>
    return %27 : tensor<16x2048xf16>
  }
}
