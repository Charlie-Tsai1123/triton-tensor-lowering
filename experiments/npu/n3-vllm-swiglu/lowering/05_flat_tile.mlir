#map = affine_map<(d0) -> (d0)>
module {
  func.func @_swiglustep_and_mul_kernel_tile(%arg0: tensor<65536xf16>, %arg1: index, %arg2: index, %arg3: index) -> (tensor<1024xf16>, index) attributes {tts.assume_disjoint_args, tts.grid = array<i64: 16, 2, 1>, tts.nonnull_arg = -1 : i64, tts.tile_input_args = array<i64: 2>, tts.tile_output_arg = 0 : i64, tts.tile_output_shape = array<i64: 32768>} {
    %c1024_i32 = arith.constant 1024 : i32
    %cst = arith.constant 7.000000e+00 : f32
    %cst_0 = arith.constant -7.000000e+00 : f32
    %c2048 = arith.constant 2048 : index
    %c4096_i64 = arith.constant 4096 : i64
    %c2048_i64 = arith.constant 2048 : i64
    %cst_1 = arith.constant 1.000000e+00 : f32
    %0 = tensor.empty() : tensor<1024xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    %2 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    %4 = arith.index_cast %arg1 : index to i32
    %5 = arith.extsi %4 : i32 to i64
    %6 = arith.index_cast %arg2 : index to i32
    %7 = arith.muli %5, %c2048_i64 : i64
    %8 = arith.index_cast %7 : i64 to index
    %9 = arith.muli %5, %c4096_i64 : i64
    %10 = arith.index_cast %9 : i64 to index
    %11 = arith.muli %6, %c1024_i32 : i32
    %12 = arith.index_cast %11 : i32 to index
    %13 = arith.addi %10, %12 : index
    %extracted_slice = tensor.extract_slice %arg0[%13] [1024] [1] : tensor<65536xf16> to tensor<1024xf16>
    %14 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%extracted_slice : tensor<1024xf16>) outs(%0 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %29 = arith.extf %in : f16 to f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %15 = arith.addi %13, %c2048 : index
    %extracted_slice_2 = tensor.extract_slice %arg0[%15] [1024] [1] : tensor<65536xf16> to tensor<1024xf16>
    %16 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%extracted_slice_2 : tensor<1024xf16>) outs(%0 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %29 = arith.extf %in : f16 to f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %17 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%14 : tensor<1024xf32>) outs(%14 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %29 = arith.negf %in : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %18 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%17 : tensor<1024xf32>) outs(%17 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %29 = math.exp %in : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%18, %1 : tensor<1024xf32>, tensor<1024xf32>) outs(%18 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %29 = arith.addf %in, %in_3 : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %20 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%1, %19 : tensor<1024xf32>, tensor<1024xf32>) outs(%1 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %29 = arith.divf %in, %in_3 : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %21 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%20, %14 : tensor<1024xf32>, tensor<1024xf32>) outs(%20 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %29 = arith.mulf %in, %in_3 : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %22 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%21, %3 : tensor<1024xf32>, tensor<1024xf32>) outs(%21 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %29 = arith.minnumf %in, %in_3 : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %23 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %2 : tensor<1024xf32>, tensor<1024xf32>) outs(%16 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %29 = arith.maxnumf %in, %in_3 : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %24 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%23, %3 : tensor<1024xf32>, tensor<1024xf32>) outs(%23 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %29 = arith.minnumf %in, %in_3 : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %25 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%22, %24 : tensor<1024xf32>, tensor<1024xf32>) outs(%22 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %29 = arith.mulf %in, %in_3 : f32
      linalg.yield %29 : f32
    } -> tensor<1024xf32>
    %26 = tensor.empty() : tensor<1024xf16>
    %27 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%25 : tensor<1024xf32>) outs(%26 : tensor<1024xf16>) {
    ^bb0(%in: f32, %out: f16):
      %29 = arith.truncf %in : f32 to f16
      linalg.yield %29 : f16
    } -> tensor<1024xf16>
    %28 = arith.addi %8, %12 : index
    return %27, %28 : tensor<1024xf16>, index
  }
}

