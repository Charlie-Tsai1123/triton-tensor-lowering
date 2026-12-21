#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (0, d1)>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
#map3 = affine_map<(d0, d1) -> (d0, 0)>
module {
  func.func @run_kernel(%e9_host0: tensor<256x64xi32>, %e9_host1: tensor<8x512xf16>, %e9_host2: tensor<8x64xi32>) -> tensor<256x512xf16> {
    %e9_result = flow.dispatch.workgroups(%e9_host0, %e9_host1, %e9_host2) : (tensor<256x64xi32>, tensor<8x512xf16>, tensor<8x64xi32>) -> tensor<256x512xf16> = (%e9_in0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64xi32>>, %e9_in1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x512xf16>>, %e9_in2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xi32>>, %e9_out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x512xf16>>) {
      %arg3 = flow.dispatch.workgroup.id[0] : index
      %arg4 = flow.dispatch.workgroup.id[1] : index
      %arg5 = flow.dispatch.workgroup.id[2] : index
      %cst = arith.constant dense<[32, 256]> : tensor<2xi64>
      %c4_i32 = arith.constant 4 : i32
      %c512 = arith.constant 512 : index
      %c64 = arith.constant 64 : index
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
      %6 = arith.index_cast %arg3 : index to i32
      %7 = arith.index_cast %arg4 : index to i32
      %8 = arith.muli %7, %c32_i32 : i32
      %9 = arith.index_cast %8 : i32 to index
      %10 = arith.muli %6, %c32_i32 : i32
      %11 = arith.index_cast %10 : i32 to index
      %12 = arith.muli %6, %c256_i32 : i32
      %13 = arith.index_cast %12 : i32 to index
      %14 = arith.muli %9, %c64 : index
      %15 = arith.addi %14, %11 : index
      %16 = arith.divsi %15, %c64 : index
      %17 = arith.remsi %15, %c64 : index
      %extracted_slice = iree_tensor_ext.dispatch.tensor.load %e9_in0, offsets = [%16, %17], sizes = [32, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64xi32>> -> tensor<32x32xi32>
      %18 = tensor.empty() : tensor<32x32x2xi32>
      %inserted_slice = tensor.insert_slice %extracted_slice into %18[0, 0, 0] [32, 32, 1] [1, 1, 1] : tensor<32x32xi32> into tensor<32x32x2xi32>
      %inserted_slice_0 = tensor.insert_slice %extracted_slice into %inserted_slice[0, 0, 1] [32, 32, 1] [1, 1, 1] : tensor<32x32xi32> into tensor<32x32x2xi32>
      %collapsed = tensor.collapse_shape %inserted_slice_0 [[0], [1, 2]] : tensor<32x32x2xi32> into tensor<32x64xi32>
      %19 = tensor.empty() : tensor<32x64x2xi32>
      %inserted_slice_1 = tensor.insert_slice %collapsed into %19[0, 0, 0] [32, 64, 1] [1, 1, 1] : tensor<32x64xi32> into tensor<32x64x2xi32>
      %inserted_slice_2 = tensor.insert_slice %collapsed into %inserted_slice_1[0, 0, 1] [32, 64, 1] [1, 1, 1] : tensor<32x64xi32> into tensor<32x64x2xi32>
      %collapsed_3 = tensor.collapse_shape %inserted_slice_2 [[0], [1, 2]] : tensor<32x64x2xi32> into tensor<32x128xi32>
      %20 = tensor.empty() : tensor<32x128x2xi32>
      %inserted_slice_4 = tensor.insert_slice %collapsed_3 into %20[0, 0, 0] [32, 128, 1] [1, 1, 1] : tensor<32x128xi32> into tensor<32x128x2xi32>
      %inserted_slice_5 = tensor.insert_slice %collapsed_3 into %inserted_slice_4[0, 0, 1] [32, 128, 1] [1, 1, 1] : tensor<32x128xi32> into tensor<32x128x2xi32>
      %collapsed_6 = tensor.collapse_shape %inserted_slice_5 [[0], [1, 2]] : tensor<32x128x2xi32> into tensor<32x256xi32>
      %21 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%4 : tensor<2xi32>) {
      ^bb0(%out: i32):
        %60 = linalg.index 0 : index
        %61 = arith.index_cast %60 : index to i32
        linalg.yield %61 : i32
      } -> tensor<2xi32>
      %22 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%21, %5 : tensor<2xi32>, tensor<2xi32>) outs(%21 : tensor<2xi32>) {
      ^bb0(%in: i32, %in_21: i32, %out: i32):
        %60 = arith.muli %in, %in_21 : i32
        linalg.yield %60 : i32
      } -> tensor<2xi32>
      %expanded = tensor.expand_shape %22 [[0, 1]] output_shape [1, 2] : tensor<2xi32> into tensor<1x2xi32>
      %23 = tensor.empty() : tensor<4xi32>
      %24 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%23 : tensor<4xi32>) {
      ^bb0(%out: i32):
        %60 = linalg.index 0 : index
        %61 = arith.index_cast %60 : index to i32
        linalg.yield %61 : i32
      } -> tensor<4xi32>
      %expanded_7 = tensor.expand_shape %24 [[0, 1]] output_shape [4, 1] : tensor<4xi32> into tensor<4x1xi32>
      %25 = tensor.empty() : tensor<4x2xi32>
      %26 = linalg.generic {indexing_maps = [#map1, #map2], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<1x2xi32>) outs(%25 : tensor<4x2xi32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: i32, %out: i32):
        linalg.yield %in : i32
      } -> tensor<4x2xi32>
      %27 = linalg.generic {indexing_maps = [#map3, #map2], iterator_types = ["parallel", "parallel"]} ins(%expanded_7 : tensor<4x1xi32>) outs(%25 : tensor<4x2xi32>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: i32, %out: i32):
        linalg.yield %in : i32
      } -> tensor<4x2xi32>
      %28 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%26, %27 : tensor<4x2xi32>, tensor<4x2xi32>) outs(%26 : tensor<4x2xi32>) {
      ^bb0(%in: i32, %in_21: i32, %out: i32):
        %60 = arith.addi %in, %in_21 : i32
        linalg.yield %60 : i32
      } -> tensor<4x2xi32>
      %collapsed_8 = tensor.collapse_shape %28 [[0, 1]] : tensor<4x2xi32> into tensor<8xi32>
      %29 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%collapsed_8, %3 : tensor<8xi32>, tensor<8xi32>) outs(%collapsed_8 : tensor<8xi32>) {
      ^bb0(%in: i32, %in_21: i32, %out: i32):
        %60 = arith.muli %in, %in_21 : i32
        linalg.yield %60 : i32
      } -> tensor<8xi32>
      %expanded_9 = tensor.expand_shape %29 [[0, 1]] output_shape [1, 8] : tensor<8xi32> into tensor<1x8xi32>
      %30 = tensor.empty() : tensor<1024x8xi32>
      %31 = linalg.generic {indexing_maps = [#map1, #map2], iterator_types = ["parallel", "parallel"]} ins(%expanded_9 : tensor<1x8xi32>) outs(%30 : tensor<1024x8xi32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: i32, %out: i32):
        linalg.yield %in : i32
      } -> tensor<1024x8xi32>
      %reshape = tensor.reshape %31(%cst) : (tensor<1024x8xi32>, tensor<2xi64>) -> tensor<32x256xi32>
      %32 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%collapsed_6, %reshape : tensor<32x256xi32>, tensor<32x256xi32>) outs(%collapsed_6 : tensor<32x256xi32>) {
      ^bb0(%in: i32, %in_21: i32, %out: i32):
        %60 = arith.shrsi %in, %in_21 : i32
        linalg.yield %60 : i32
      } -> tensor<32x256xi32>
      %33 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%32, %1 : tensor<32x256xi32>, tensor<32x256xi32>) outs(%32 : tensor<32x256xi32>) {
      ^bb0(%in: i32, %in_21: i32, %out: i32):
        %60 = arith.andi %in, %in_21 : i32
        linalg.yield %60 : i32
      } -> tensor<32x256xi32>
      %34 = arith.divsi %8, %c32_i32 : i32
      %35 = arith.muli %34, %c64_i32 : i32
      %36 = arith.index_cast %35 : i32 to index
      %37 = arith.addi %36, %11 : index
      %38 = arith.divsi %37, %c64 : index
      %39 = arith.remsi %37, %c64 : index
      %extracted_slice_10 = iree_tensor_ext.dispatch.tensor.load %e9_in2, offsets = [%38, %39], sizes = [1, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xi32>> -> tensor<1x32xi32>
      %40 = tensor.empty() : tensor<1x32x2xi32>
      %inserted_slice_11 = tensor.insert_slice %extracted_slice_10 into %40[0, 0, 0] [1, 32, 1] [1, 1, 1] : tensor<1x32xi32> into tensor<1x32x2xi32>
      %inserted_slice_12 = tensor.insert_slice %extracted_slice_10 into %inserted_slice_11[0, 0, 1] [1, 32, 1] [1, 1, 1] : tensor<1x32xi32> into tensor<1x32x2xi32>
      %collapsed_13 = tensor.collapse_shape %inserted_slice_12 [[0], [1, 2]] : tensor<1x32x2xi32> into tensor<1x64xi32>
      %41 = tensor.empty() : tensor<1x64x2xi32>
      %inserted_slice_14 = tensor.insert_slice %collapsed_13 into %41[0, 0, 0] [1, 64, 1] [1, 1, 1] : tensor<1x64xi32> into tensor<1x64x2xi32>
      %inserted_slice_15 = tensor.insert_slice %collapsed_13 into %inserted_slice_14[0, 0, 1] [1, 64, 1] [1, 1, 1] : tensor<1x64xi32> into tensor<1x64x2xi32>
      %collapsed_16 = tensor.collapse_shape %inserted_slice_15 [[0], [1, 2]] : tensor<1x64x2xi32> into tensor<1x128xi32>
      %42 = tensor.empty() : tensor<1x128x2xi32>
      %inserted_slice_17 = tensor.insert_slice %collapsed_16 into %42[0, 0, 0] [1, 128, 1] [1, 1, 1] : tensor<1x128xi32> into tensor<1x128x2xi32>
      %inserted_slice_18 = tensor.insert_slice %collapsed_16 into %inserted_slice_17[0, 0, 1] [1, 128, 1] [1, 1, 1] : tensor<1x128xi32> into tensor<1x128x2xi32>
      %collapsed_19 = tensor.collapse_shape %inserted_slice_18 [[0], [1, 2]] : tensor<1x128x2xi32> into tensor<1x256xi32>
      %43 = linalg.generic {indexing_maps = [#map1, #map2], iterator_types = ["parallel", "parallel"]} ins(%collapsed_19 : tensor<1x256xi32>) outs(%0 : tensor<32x256xi32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: i32, %out: i32):
        linalg.yield %in : i32
      } -> tensor<32x256xi32>
      %44 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%43, %reshape : tensor<32x256xi32>, tensor<32x256xi32>) outs(%43 : tensor<32x256xi32>) {
      ^bb0(%in: i32, %in_21: i32, %out: i32):
        %60 = arith.shrsi %in, %in_21 : i32
        linalg.yield %60 : i32
      } -> tensor<32x256xi32>
      %45 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%44, %1 : tensor<32x256xi32>, tensor<32x256xi32>) outs(%44 : tensor<32x256xi32>) {
      ^bb0(%in: i32, %in_21: i32, %out: i32):
        %60 = arith.andi %in, %in_21 : i32
        linalg.yield %60 : i32
      } -> tensor<32x256xi32>
      %46 = arith.muli %34, %c512_i32 : i32
      %47 = arith.index_cast %46 : i32 to index
      %48 = arith.addi %47, %13 : index
      %49 = arith.divsi %48, %c512 : index
      %50 = arith.remsi %48, %c512 : index
      %extracted_slice_20 = iree_tensor_ext.dispatch.tensor.load %e9_in1, offsets = [%49, %50], sizes = [1, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x512xf16>> -> tensor<1x256xf16>
      %51 = tensor.empty() : tensor<32x256xf16>
      %52 = linalg.generic {indexing_maps = [#map1, #map2], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_20 : tensor<1x256xf16>) outs(%51 : tensor<32x256xf16>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: f16, %out: f16):
        linalg.yield %in : f16
      } -> tensor<32x256xf16>
      %53 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%33, %45 : tensor<32x256xi32>, tensor<32x256xi32>) outs(%33 : tensor<32x256xi32>) {
      ^bb0(%in: i32, %in_21: i32, %out: i32):
        %60 = arith.subi %in, %in_21 : i32
        linalg.yield %60 : i32
      } -> tensor<32x256xi32>
      %54 = linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%53 : tensor<32x256xi32>) outs(%51 : tensor<32x256xf16>) {
      ^bb0(%in: i32, %out: f16):
        %60 = arith.sitofp %in : i32 to f16
        linalg.yield %60 : f16
      } -> tensor<32x256xf16>
      %55 = linalg.generic {indexing_maps = [#map2, #map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%54, %52 : tensor<32x256xf16>, tensor<32x256xf16>) outs(%54 : tensor<32x256xf16>) {
      ^bb0(%in: f16, %in_21: f16, %out: f16):
        %60 = arith.mulf %in, %in_21 : f16
        linalg.yield %60 : f16
      } -> tensor<32x256xf16>
      %56 = arith.muli %9, %c512 : index
      %57 = arith.addi %56, %13 : index
      %58 = arith.divsi %57, %c512 : index
      %59 = arith.remsi %57, %c512 : index
      iree_tensor_ext.dispatch.tensor.store %55, %e9_out, offsets = [%58, %59], sizes = [32, 256], strides = [1, 1] : tensor<32x256xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x512xf16>>
      flow.return
    } count() -> (index, index, index) {
      %e9_count0 = arith.constant 2 : index
      %e9_count1 = arith.constant 8 : index
      %e9_count2 = arith.constant 1 : index
      flow.return %e9_count0, %e9_count1, %e9_count2 : index, index, index
    }
    return %e9_result : tensor<256x512xf16>
  }
}
