#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0, 0)>
#map2 = affine_map<(d0, d1) -> (0, d1)>
module {
  func.func @scaled_mm_kernel_tile(%arg0: tensor<512x1024xi8>, %arg1: tensor<1024x2048xi8>, %arg2: tensor<512xf32>, %arg3: tensor<2048xf32>, %arg4: tensor<2048xf32>, %arg5: index, %arg6: index, %arg7: index) -> (tensor<32x128xf32>, index, index) attributes {tts.assume_disjoint_args, tts.grid = array<i64: 256, 1, 1>, tts.nonnull_arg = 5 : i64, tts.tile_input_args = array<i64: 0, 1, 2, 3, 5>, tts.tile_output_arg = 4 : i64, tts.tile_output_shape = array<i64: 512, 2048>} {
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c65536 = arith.constant 65536 : index
    %c32 = arith.constant 32 : index
    %c2048 = arith.constant 2048 : index
    %c1024 = arith.constant 1024 : index
    %c16_i32 = arith.constant 16 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = tensor.empty() : tensor<32x128xi32>
    %1 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<32x128xi32>) -> tensor<32x128xi32>
    %2 = arith.index_cast %arg5 : index to i32
    %3 = arith.divsi %2, %c16_i32 : i32
    %4 = arith.remsi %2, %c16_i32 : i32
    %5 = arith.muli %3, %c32_i32 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.muli %4, %c128_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = arith.muli %6, %c1024 : index
    %10:3 = scf.for %arg8 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg9 = %1, %arg10 = %9, %arg11 = %c0) -> (tensor<32x128xi32>, index, index)  : i32 {
      %24 = arith.divsi %arg10, %c1024 : index
      %25 = arith.remsi %arg10, %c1024 : index
      %extracted_slice_4 = tensor.extract_slice %arg0[%24, %25] [32, 32] [1, 1] : tensor<512x1024xi8> to tensor<32x32xi8>
      %26 = arith.addi %arg11, %8 : index
      %27 = arith.divsi %26, %c2048 : index
      %28 = arith.remsi %26, %c2048 : index
      %extracted_slice_5 = tensor.extract_slice %arg1[%27, %28] [32, 128] [1, 1] : tensor<1024x2048xi8> to tensor<32x128xi8>
      %29 = linalg.matmul ins(%extracted_slice_4, %extracted_slice_5 : tensor<32x32xi8>, tensor<32x128xi8>) outs(%arg9 : tensor<32x128xi32>) -> tensor<32x128xi32>
      %30 = arith.addi %arg10, %c32 : index
      %31 = arith.addi %arg11, %c65536 : index
      scf.yield %29, %30, %31 : tensor<32x128xi32>, index, index
    }
    %extracted_slice = tensor.extract_slice %arg2[%6] [32] [1] : tensor<512xf32> to tensor<32xf32>
    %expanded = tensor.expand_shape %extracted_slice [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
    %11 = tensor.empty() : tensor<32x128xf32>
    %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%10#0 : tensor<32x128xi32>) outs(%11 : tensor<32x128xf32>) {
    ^bb0(%in: i32, %out: f32):
      %24 = arith.sitofp %in : i32 to f32
      linalg.yield %24 : f32
    } -> tensor<32x128xf32>
    %13 = linalg.generic {indexing_maps = [#map1, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<32x1xf32>) outs(%11 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%13, %12 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%13 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %24 = arith.mulf %in, %in_4 : f32
      linalg.yield %24 : f32
    } -> tensor<32x128xf32>
    %extracted_slice_0 = tensor.extract_slice %arg3[%8] [128] [1] : tensor<2048xf32> to tensor<128xf32>
    %expanded_1 = tensor.expand_shape %extracted_slice_0 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %15 = tensor.empty() : tensor<1x128xf32>
    %transposed = linalg.transpose ins(%expanded_1 : tensor<128x1xf32>) outs(%15 : tensor<1x128xf32>) permutation = [1, 0] 
    %16 = linalg.generic {indexing_maps = [#map2, #map], iterator_types = ["parallel", "parallel"]} ins(%transposed : tensor<1x128xf32>) outs(%11 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%16, %14 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%16 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %24 = arith.mulf %in, %in_4 : f32
      linalg.yield %24 : f32
    } -> tensor<32x128xf32>
    %extracted_slice_2 = tensor.extract_slice %arg4[%8] [128] [1] : tensor<2048xf32> to tensor<128xf32>
    %expanded_3 = tensor.expand_shape %extracted_slice_2 [[0, 1]] output_shape [1, 128] : tensor<128xf32> into tensor<1x128xf32>
    %18 = linalg.generic {indexing_maps = [#map2, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_3 : tensor<1x128xf32>) outs(%11 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%17, %18 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%17 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %24 = arith.addf %in, %in_4 : f32
      linalg.yield %24 : f32
    } -> tensor<32x128xf32>
    %20 = arith.muli %6, %c2048 : index
    %21 = arith.addi %20, %8 : index
    %22 = arith.divsi %21, %c2048 : index
    %23 = arith.remsi %21, %c2048 : index
    return %19, %22, %23 : tensor<32x128xf32>, index, index
  }
}

