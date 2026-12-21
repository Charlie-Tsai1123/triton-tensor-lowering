#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (0, d1)>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
#map3 = affine_map<(d0, d1) -> (d0, 0)>
module {
  tt.func public @awq_dequantize_kernel(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 64>, tts.parent_shape = array<i64: 16384>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 8, 512>, tts.parent_shape = array<i64: 4096>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 8, 64>, tts.parent_shape = array<i64: 512>, tts.parent_strides = array<i64: 1>}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 512>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 2, 8, 1>} {
    %cst = arith.constant dense<[32, 256]> : tensor<2xi64>
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant 0.000000e+00 : f16
    %c512 = arith.constant 512 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c8_i32 = arith.constant 8 : i32
    %c512_i32 = arith.constant 512 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %c15_i32 = arith.constant 15 : i32
    %0 = tensor.empty() : tensor<32x256xi32>
    %1 = linalg.fill ins(%c15_i32 : i32) outs(%0 : tensor<32x256xi32>) -> tensor<32x256xi32>
    %2 = tensor.empty() : tensor<8xi32>
    %3 = linalg.fill ins(%c4_i32 : i32) outs(%2 : tensor<8xi32>) -> tensor<8xi32>
    %4 = tensor.empty() : tensor<2xi32>
    %5 = linalg.fill ins(%c4_i32 : i32) outs(%4 : tensor<2xi32>) -> tensor<2xi32>
    %6 = tt.get_program_id x : i32
    %7 = tt.get_program_id y : i32
    %8 = arith.muli %7, %c32_i32 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = arith.muli %6, %c32_i32 : i32
    %11 = arith.index_cast %10 : i32 to index
    %12 = arith.muli %6, %c256_i32 : i32
    %13 = arith.index_cast %12 : i32 to index
    %14 = arith.muli %9, %c64 : index
    %15 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%c64, 1], offsets: [%14, %11], shape: [0, 0], order: [] : <i32> to tensor<32x32x!tt.ptr<i32>>
    %16 = arith.addi %9, %c32 : index
    %17 = arith.minsi %16, %c256 : index
    %18 = arith.maxsi %17, %9 : index
    %19 = arith.subi %18, %9 : index
    %20 = arith.addi %11, %c32 : index
    %21 = arith.minsi %20, %c64 : index
    %22 = arith.maxsi %21, %11 : index
    %23 = arith.subi %22, %11 : index
    %24 = arith.minsi %19, %c32 : index
    %25 = arith.minsi %23, %c32 : index
    %26 = "tts.load"(%15, %24, %25, %c0_i32) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i32>>, index, index, i32) -> tensor<32x32xi32>
    %27 = tensor.empty() : tensor<32x32x2xi32>
    %inserted_slice = tensor.insert_slice %26 into %27[0, 0, 0] [32, 32, 1] [1, 1, 1] : tensor<32x32xi32> into tensor<32x32x2xi32>
    %inserted_slice_1 = tensor.insert_slice %26 into %inserted_slice[0, 0, 1] [32, 32, 1] [1, 1, 1] : tensor<32x32xi32> into tensor<32x32x2xi32>
    %collapsed = tensor.collapse_shape %inserted_slice_1 [[0], [1, 2]] : tensor<32x32x2xi32> into tensor<32x64xi32>
    %28 = tensor.empty() : tensor<32x64x2xi32>
    %inserted_slice_2 = tensor.insert_slice %collapsed into %28[0, 0, 0] [32, 64, 1] [1, 1, 1] : tensor<32x64xi32> into tensor<32x64x2xi32>
    %inserted_slice_3 = tensor.insert_slice %collapsed into %inserted_slice_2[0, 0, 1] [32, 64, 1] [1, 1, 1] : tensor<32x64xi32> into tensor<32x64x2xi32>
    %collapsed_4 = tensor.collapse_shape %inserted_slice_3 [[0], [1, 2]] : tensor<32x64x2xi32> into tensor<32x128xi32>
    %29 = tensor.empty() : tensor<32x128x2xi32>
    %inserted_slice_5 = tensor.insert_slice %collapsed_4 into %29[0, 0, 0] [32, 128, 1] [1, 1, 1] : tensor<32x128xi32> into tensor<32x128x2xi32>
    %inserted_slice_6 = tensor.insert_slice %collapsed_4 into %inserted_slice_5[0, 0, 1] [32, 128, 1] [1, 1, 1] : tensor<32x128xi32> into tensor<32x128x2xi32>
    %collapsed_7 = tensor.collapse_shape %inserted_slice_6 [[0], [1, 2]] : tensor<32x128x2xi32> into tensor<32x256xi32>
    %30 = tensor.empty() : tensor<2xi32>
    %31 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%30 : tensor<2xi32>) {
    ^bb0(%out: i32):
      %78 = linalg.index 0 : index
      %79 = arith.index_cast %78 : index to i32
      linalg.yield %79 : i32
    } -> tensor<2xi32>
    %32 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%31, %5 : tensor<2xi32>, tensor<2xi32>) outs(%31 : tensor<2xi32>) {
    ^bb0(%in: i32, %in_20: i32, %out: i32):
      %78 = arith.muli %in, %in_20 : i32
      linalg.yield %78 : i32
    } -> tensor<2xi32>
    %expanded = tensor.expand_shape %32 [[0, 1]] output_shape [1, 2] : tensor<2xi32> into tensor<1x2xi32>
    %33 = tensor.empty() : tensor<4xi32>
    %34 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%33 : tensor<4xi32>) {
    ^bb0(%out: i32):
      %78 = linalg.index 0 : index
      %79 = arith.index_cast %78 : index to i32
      linalg.yield %79 : i32
    } -> tensor<4xi32>
    %expanded_8 = tensor.expand_shape %34 [[0, 1]] output_shape [4, 1] : tensor<4xi32> into tensor<4x1xi32>
    %35 = tensor.empty() : tensor<4x2xi32>
    %36 = linalg.generic {indexing_maps = [#map1, #map2], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<1x2xi32>) outs(%35 : tensor<4x2xi32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<4x2xi32>
    %37 = tensor.empty() : tensor<4x2xi32>
    %38 = linalg.generic {indexing_maps = [#map3, #map2], iterator_types = ["parallel", "parallel"]} ins(%expanded_8 : tensor<4x1xi32>) outs(%37 : tensor<4x2xi32>) attrs =  {broadcastDims = array<i64: 1>} {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<4x2xi32>
    %39 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%36, %38 : tensor<4x2xi32>, tensor<4x2xi32>) outs(%36 : tensor<4x2xi32>) {
    ^bb0(%in: i32, %in_20: i32, %out: i32):
      %78 = arith.addi %in, %in_20 : i32
      linalg.yield %78 : i32
    } -> tensor<4x2xi32>
    %collapsed_9 = tensor.collapse_shape %39 [[0, 1]] : tensor<4x2xi32> into tensor<8xi32>
    %40 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%collapsed_9, %3 : tensor<8xi32>, tensor<8xi32>) outs(%collapsed_9 : tensor<8xi32>) {
    ^bb0(%in: i32, %in_20: i32, %out: i32):
      %78 = arith.muli %in, %in_20 : i32
      linalg.yield %78 : i32
    } -> tensor<8xi32>
    %expanded_10 = tensor.expand_shape %40 [[0, 1]] output_shape [1, 8] : tensor<8xi32> into tensor<1x8xi32>
    %41 = tensor.empty() : tensor<1024x8xi32>
    %42 = linalg.generic {indexing_maps = [#map1, #map2], iterator_types = ["parallel", "parallel"]} ins(%expanded_10 : tensor<1x8xi32>) outs(%41 : tensor<1024x8xi32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<1024x8xi32>
    %reshape = tensor.reshape %42(%cst) : (tensor<1024x8xi32>, tensor<2xi64>) -> tensor<32x256xi32>
    %43 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%collapsed_7, %reshape : tensor<32x256xi32>, tensor<32x256xi32>) outs(%collapsed_7 : tensor<32x256xi32>) {
    ^bb0(%in: i32, %in_20: i32, %out: i32):
      %78 = arith.shrsi %in, %in_20 : i32
      linalg.yield %78 : i32
    } -> tensor<32x256xi32>
    %44 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%43, %1 : tensor<32x256xi32>, tensor<32x256xi32>) outs(%43 : tensor<32x256xi32>) {
    ^bb0(%in: i32, %in_20: i32, %out: i32):
      %78 = arith.andi %in, %in_20 : i32
      linalg.yield %78 : i32
    } -> tensor<32x256xi32>
    %45 = arith.divsi %8, %c32_i32 : i32
    %46 = arith.muli %45, %c64_i32 : i32
    %47 = arith.index_cast %46 : i32 to index
    %48 = arith.cmpi slt, %45, %c8_i32 : i32
    %49 = tts.make_tptr %arg2 to sizes: [1, 32], strides: [0, 1], offsets: [%47, %11], shape: [0, 0], order: [] : <i32> to tensor<1x32x!tt.ptr<i32>>
    %50 = arith.select %48, %c1, %c0 : index
    %51 = arith.select %48, %23, %c0 : index
    %52 = "tts.load"(%49, %50, %51, %c0_i32) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x32x!tt.ptr<i32>>, index, index, i32) -> tensor<1x32xi32>
    %53 = tensor.empty() : tensor<1x32x2xi32>
    %inserted_slice_11 = tensor.insert_slice %52 into %53[0, 0, 0] [1, 32, 1] [1, 1, 1] : tensor<1x32xi32> into tensor<1x32x2xi32>
    %inserted_slice_12 = tensor.insert_slice %52 into %inserted_slice_11[0, 0, 1] [1, 32, 1] [1, 1, 1] : tensor<1x32xi32> into tensor<1x32x2xi32>
    %collapsed_13 = tensor.collapse_shape %inserted_slice_12 [[0], [1, 2]] : tensor<1x32x2xi32> into tensor<1x64xi32>
    %54 = tensor.empty() : tensor<1x64x2xi32>
    %inserted_slice_14 = tensor.insert_slice %collapsed_13 into %54[0, 0, 0] [1, 64, 1] [1, 1, 1] : tensor<1x64xi32> into tensor<1x64x2xi32>
    %inserted_slice_15 = tensor.insert_slice %collapsed_13 into %inserted_slice_14[0, 0, 1] [1, 64, 1] [1, 1, 1] : tensor<1x64xi32> into tensor<1x64x2xi32>
    %collapsed_16 = tensor.collapse_shape %inserted_slice_15 [[0], [1, 2]] : tensor<1x64x2xi32> into tensor<1x128xi32>
    %55 = tensor.empty() : tensor<1x128x2xi32>
    %inserted_slice_17 = tensor.insert_slice %collapsed_16 into %55[0, 0, 0] [1, 128, 1] [1, 1, 1] : tensor<1x128xi32> into tensor<1x128x2xi32>
    %inserted_slice_18 = tensor.insert_slice %collapsed_16 into %inserted_slice_17[0, 0, 1] [1, 128, 1] [1, 1, 1] : tensor<1x128xi32> into tensor<1x128x2xi32>
    %collapsed_19 = tensor.collapse_shape %inserted_slice_18 [[0], [1, 2]] : tensor<1x128x2xi32> into tensor<1x256xi32>
    %56 = tensor.empty() : tensor<32x256xi32>
    %57 = linalg.generic {indexing_maps = [#map1, #map2], iterator_types = ["parallel", "parallel"]} ins(%collapsed_19 : tensor<1x256xi32>) outs(%56 : tensor<32x256xi32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<32x256xi32>
    %58 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%57, %reshape : tensor<32x256xi32>, tensor<32x256xi32>) outs(%57 : tensor<32x256xi32>) {
    ^bb0(%in: i32, %in_20: i32, %out: i32):
      %78 = arith.shrsi %in, %in_20 : i32
      linalg.yield %78 : i32
    } -> tensor<32x256xi32>
    %59 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%58, %1 : tensor<32x256xi32>, tensor<32x256xi32>) outs(%58 : tensor<32x256xi32>) {
    ^bb0(%in: i32, %in_20: i32, %out: i32):
      %78 = arith.andi %in, %in_20 : i32
      linalg.yield %78 : i32
    } -> tensor<32x256xi32>
    %60 = arith.muli %45, %c512_i32 : i32
    %61 = arith.index_cast %60 : i32 to index
    %62 = tts.make_tptr %arg1 to sizes: [1, 256], strides: [0, 1], offsets: [%61, %13], shape: [0, 0], order: [] : <f16> to tensor<1x256x!tt.ptr<f16>>
    %63 = arith.addi %13, %c256 : index
    %64 = arith.minsi %63, %c512 : index
    %65 = arith.maxsi %64, %13 : index
    %66 = arith.subi %65, %13 : index
    %67 = arith.select %48, %66, %c0 : index
    %68 = "tts.load"(%62, %50, %67, %cst_0) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x256x!tt.ptr<f16>>, index, index, f16) -> tensor<1x256xf16>
    %69 = tensor.empty() : tensor<32x256xf16>
    %70 = linalg.generic {indexing_maps = [#map1, #map2], iterator_types = ["parallel", "parallel"]} ins(%68 : tensor<1x256xf16>) outs(%69 : tensor<32x256xf16>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: f16, %out: f16):
      linalg.yield %in : f16
    } -> tensor<32x256xf16>
    %71 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%44, %59 : tensor<32x256xi32>, tensor<32x256xi32>) outs(%44 : tensor<32x256xi32>) {
    ^bb0(%in: i32, %in_20: i32, %out: i32):
      %78 = arith.subi %in, %in_20 : i32
      linalg.yield %78 : i32
    } -> tensor<32x256xi32>
    %72 = tensor.empty() : tensor<32x256xf16>
    %73 = linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%71 : tensor<32x256xi32>) outs(%72 : tensor<32x256xf16>) {
    ^bb0(%in: i32, %out: f16):
      %78 = arith.sitofp %in : i32 to f16
      linalg.yield %78 : f16
    } -> tensor<32x256xf16>
    %74 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%73, %70 : tensor<32x256xf16>, tensor<32x256xf16>) outs(%73 : tensor<32x256xf16>) {
    ^bb0(%in: f16, %in_20: f16, %out: f16):
      %78 = arith.mulf %in, %in_20 : f16
      linalg.yield %78 : f16
    } -> tensor<32x256xf16>
    %75 = arith.muli %9, %c512 : index
    %76 = tts.make_tptr %arg4 to sizes: [32, 256], strides: [%c512, 1], offsets: [%75, %13], shape: [0, 0], order: [] : <f16> to tensor<32x256x!tt.ptr<f16>>
    %77 = arith.minsi %66, %c256 : index
    "tts.store"(%76, %74, %24, %77) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x256x!tt.ptr<f16>>, tensor<32x256xf16>, index, index) -> ()
    tt.return
  }
}

