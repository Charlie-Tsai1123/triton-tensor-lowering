#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (d0, 0)>
#map3 = affine_map<(d0, d1) -> (0, d1)>
module {
  func.func @scaled_mm_kernel_tile(%arg0: tensor<1024x1024xi8>, %arg1: tensor<1024x1024xi8>, %arg2: tensor<1024xf32>, %arg3: tensor<1024xf32>, %arg4: tensor<1024xf32>, %arg5: index, %arg6: index, %arg7: index) -> (tensor<32x128xf32>, index, index) attributes {tts.assume_disjoint_args, tts.grid = array<i64: 256, 1, 1>, tts.nonnull_arg = 5 : i64, tts.tile_input_args = array<i64: 0, 1, 2, 3, 5>, tts.tile_output_arg = 4 : i64, tts.tile_output_shape = array<i64: 1024, 1024>} {
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i64 = arith.constant 0 : i64
    %c0_i32 = arith.constant 0 : i32
    %c32768 = arith.constant 32768 : index
    %c128 = arith.constant 128 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index
    %c8_i32 = arith.constant 8 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = tensor.empty() : tensor<32xi32>
    %1 = linalg.fill ins(%c32_i32 : i32) outs(%0 : tensor<32xi32>) -> tensor<32xi32>
    %2 = tensor.empty() : tensor<32x128xi32>
    %3 = linalg.fill ins(%c0_i32 : i32) outs(%2 : tensor<32x128xi32>) -> tensor<32x128xi32>
    %4 = arith.index_cast %arg5 : index to i32
    %5 = arith.divsi %4, %c8_i32 : i32
    %6 = arith.remsi %4, %c8_i32 : i32
    %7 = arith.muli %5, %c32_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = tensor.empty() : tensor<32xi32>
    %10 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%9 : tensor<32xi32>) {
    ^bb0(%out: i32):
      %38 = linalg.index 0 : index
      %39 = arith.index_cast %38 : index to i32
      linalg.yield %39 : i32
    } -> tensor<32xi32>
    %11 = arith.muli %6, %c128_i32 : i32
    %12 = arith.index_cast %11 : i32 to index
    %13 = arith.muli %8, %c1024 : index
    %14:5 = scf.for %arg8 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg9 = %3, %arg10 = %10, %arg11 = %c0, %arg12 = %13, %arg13 = %c0) -> (tensor<32x128xi32>, tensor<32xi32>, index, index, index)  : i32 {
      %38 = arith.addi %8, %c32 : index
      %39 = arith.minsi %38, %c1024 : index
      %40 = arith.maxsi %39, %8 : index
      %41 = arith.subi %40, %8 : index
      %42 = arith.addi %arg11, %c32 : index
      %43 = arith.minsi %42, %c1024 : index
      %44 = arith.maxsi %43, %arg11 : index
      %45 = arith.subi %44, %arg11 : index
      %46 = arith.minsi %41, %c32 : index
      %47 = arith.minsi %45, %c32 : index
      %48 = arith.addi %arg12, %c0 : index
      %c1024_3 = arith.constant 1024 : index
      %49 = arith.divsi %48, %c1024_3 : index
      %50 = arith.remsi %48, %c1024_3 : index
      %extracted_slice_4 = tensor.extract_slice %arg0[%49, %50] [32, 32] [1, 1] : tensor<1024x1024xi8> to tensor<32x32xi8>
      %51 = arith.addi %12, %c128 : index
      %52 = arith.minsi %51, %c1024 : index
      %53 = arith.maxsi %52, %12 : index
      %54 = arith.subi %53, %12 : index
      %55 = arith.minsi %54, %c128 : index
      %56 = arith.addi %arg13, %12 : index
      %c1024_5 = arith.constant 1024 : index
      %57 = arith.divsi %56, %c1024_5 : index
      %58 = arith.remsi %56, %c1024_5 : index
      %extracted_slice_6 = tensor.extract_slice %arg1[%57, %58] [32, 128] [1, 1] : tensor<1024x1024xi8> to tensor<32x128xi8>
      %59 = tensor.empty() : tensor<32x128xi32>
      %60 = linalg.fill ins(%c0_i32 : i32) outs(%59 : tensor<32x128xi32>) -> tensor<32x128xi32>
      %61 = linalg.matmul ins(%extracted_slice_4, %extracted_slice_6 : tensor<32x32xi8>, tensor<32x128xi8>) outs(%60 : tensor<32x128xi32>) -> tensor<32x128xi32>
      %62 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg9, %61 : tensor<32x128xi32>, tensor<32x128xi32>) outs(%arg9 : tensor<32x128xi32>) {
      ^bb0(%in: i32, %in_7: i32, %out: i32):
        %66 = arith.addi %in, %in_7 : i32
        linalg.yield %66 : i32
      } -> tensor<32x128xi32>
      %63 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg10, %1 : tensor<32xi32>, tensor<32xi32>) outs(%arg10 : tensor<32xi32>) {
      ^bb0(%in: i32, %in_7: i32, %out: i32):
        %66 = arith.addi %in, %in_7 : i32
        linalg.yield %66 : i32
      } -> tensor<32xi32>
      %64 = arith.addi %arg12, %c32 : index
      %65 = arith.addi %arg13, %c32768 : index
      scf.yield %62, %63, %42, %64, %65 : tensor<32x128xi32>, tensor<32xi32>, index, index, index
    }
    %15 = arith.addi %8, %c32 : index
    %16 = arith.minsi %15, %c1024 : index
    %17 = arith.maxsi %16, %8 : index
    %18 = arith.subi %17, %8 : index
    %extracted_slice = tensor.extract_slice %arg2[%8] [32] [1] : tensor<1024xf32> to tensor<32xf32>
    %expanded = tensor.expand_shape %extracted_slice [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
    %19 = tensor.empty() : tensor<32x128xf32>
    %20 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%14#0 : tensor<32x128xi32>) outs(%19 : tensor<32x128xf32>) {
    ^bb0(%in: i32, %out: f32):
      %38 = arith.sitofp %in : i32 to f32
      linalg.yield %38 : f32
    } -> tensor<32x128xf32>
    %21 = tensor.empty() : tensor<32x128xf32>
    %22 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<32x1xf32>) outs(%21 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %23 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%22, %20 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%22 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %38 = arith.mulf %in, %in_3 : f32
      linalg.yield %38 : f32
    } -> tensor<32x128xf32>
    %24 = arith.addi %12, %c128 : index
    %25 = arith.minsi %24, %c1024 : index
    %26 = arith.maxsi %25, %12 : index
    %27 = arith.subi %26, %12 : index
    %extracted_slice_0 = tensor.extract_slice %arg3[%12] [128] [1] : tensor<1024xf32> to tensor<128xf32>
    %expanded_1 = tensor.expand_shape %extracted_slice_0 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %28 = tensor.empty() : tensor<1x128xf32>
    %transposed = linalg.transpose ins(%expanded_1 : tensor<128x1xf32>) outs(%28 : tensor<1x128xf32>) permutation = [1, 0] 
    %29 = tensor.empty() : tensor<32x128xf32>
    %30 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%transposed : tensor<1x128xf32>) outs(%29 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %31 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%30, %23 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%30 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %38 = arith.mulf %in, %in_3 : f32
      linalg.yield %38 : f32
    } -> tensor<32x128xf32>
    %true = arith.constant true
    %32 = scf.if %true -> (tensor<32x128xf32>) {
      %extracted_slice_3 = tensor.extract_slice %arg4[%12] [128] [1] : tensor<1024xf32> to tensor<128xf32>
      %expanded_4 = tensor.expand_shape %extracted_slice_3 [[0, 1]] output_shape [1, 128] : tensor<128xf32> into tensor<1x128xf32>
      %38 = tensor.empty() : tensor<32x128xf32>
      %39 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_4 : tensor<1x128xf32>) outs(%38 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %40 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%31, %39 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%31 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_5: f32, %out: f32):
        %41 = arith.addf %in, %in_5 : f32
        linalg.yield %41 : f32
      } -> tensor<32x128xf32>
      scf.yield %40 : tensor<32x128xf32>
    } else {
      scf.yield %31 : tensor<32x128xf32>
    }
    %33 = arith.minsi %18, %c32 : index
    %34 = arith.minsi %27, %c128 : index
    %35 = arith.addi %13, %12 : index
    %c1024_2 = arith.constant 1024 : index
    %36 = arith.divsi %35, %c1024_2 : index
    %37 = arith.remsi %35, %c1024_2 : index
    return %32, %36, %37 : tensor<32x128xf32>, index, index
  }
}

