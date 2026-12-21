#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (d0, 0)>
#map3 = affine_map<(d0, d1) -> (0, d1)>
module {
  func.func @scaled_mm(%e9_host0: tensor<1024x1024xi8>, %e9_host1: tensor<1024x1024xi8>, %e9_host2: tensor<1024xf32>, %e9_host3: tensor<1024xf32>, %e9_host4: tensor<1024xf32>) -> tensor<1024x1024xf32> {
    %e9_result = flow.dispatch.workgroups(%e9_host0, %e9_host1, %e9_host2, %e9_host3, %e9_host4) : (tensor<1024x1024xi8>, tensor<1024x1024xi8>, tensor<1024xf32>, tensor<1024xf32>, tensor<1024xf32>) -> tensor<1024x1024xf32> = (%e9_in0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x1024xi8>>, %e9_in1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x1024xi8>>, %e9_in2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>, %e9_in3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>, %e9_in4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>, %e9_out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x1024xf32>>) {
      %arg5 = flow.dispatch.workgroup.id[0] : index
      %arg6 = flow.dispatch.workgroup.id[1] : index
      %arg7 = flow.dispatch.workgroup.id[2] : index
      %c0 = arith.constant 0 : index
      %c1_i32 = arith.constant 1 : i32
      %c0_i32 = arith.constant 0 : i32
      %c32768 = arith.constant 32768 : index
      %c32 = arith.constant 32 : index
      %c1024 = arith.constant 1024 : index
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
      %9 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<32xi32>) {
      ^bb0(%out: i32):
        %26 = linalg.index 0 : index
        %27 = arith.index_cast %26 : index to i32
        linalg.yield %27 : i32
      } -> tensor<32xi32>
      %10 = arith.muli %6, %c128_i32 : i32
      %11 = arith.index_cast %10 : i32 to index
      %12 = arith.muli %8, %c1024 : index
      %13:5 = scf.for %arg8 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg9 = %3, %arg10 = %9, %arg11 = %c0, %arg12 = %12, %arg13 = %c0) -> (tensor<32x128xi32>, tensor<32xi32>, index, index, index)  : i32 {
        %26 = arith.addi %arg11, %c32 : index
        %27 = arith.divsi %arg12, %c1024 : index
        %28 = arith.remsi %arg12, %c1024 : index
        %extracted_slice_4 = iree_tensor_ext.dispatch.tensor.load %e9_in0, offsets = [%27, %28], sizes = [32, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x1024xi8>> -> tensor<32x32xi8>
        %29 = arith.addi %arg13, %11 : index
        %30 = arith.divsi %29, %c1024 : index
        %31 = arith.remsi %29, %c1024 : index
        %extracted_slice_5 = iree_tensor_ext.dispatch.tensor.load %e9_in1, offsets = [%30, %31], sizes = [32, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x1024xi8>> -> tensor<32x128xi8>
        %32 = linalg.matmul ins(%extracted_slice_4, %extracted_slice_5 : tensor<32x32xi8>, tensor<32x128xi8>) outs(%3 : tensor<32x128xi32>) -> tensor<32x128xi32>
        %33 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg9, %32 : tensor<32x128xi32>, tensor<32x128xi32>) outs(%arg9 : tensor<32x128xi32>) {
        ^bb0(%in: i32, %in_6: i32, %out: i32):
          %37 = arith.addi %in, %in_6 : i32
          linalg.yield %37 : i32
        } -> tensor<32x128xi32>
        %34 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg10, %1 : tensor<32xi32>, tensor<32xi32>) outs(%arg10 : tensor<32xi32>) {
        ^bb0(%in: i32, %in_6: i32, %out: i32):
          %37 = arith.addi %in, %in_6 : i32
          linalg.yield %37 : i32
        } -> tensor<32xi32>
        %35 = arith.addi %arg12, %c32 : index
        %36 = arith.addi %arg13, %c32768 : index
        scf.yield %33, %34, %26, %35, %36 : tensor<32x128xi32>, tensor<32xi32>, index, index, index
      }
      %extracted_slice = iree_tensor_ext.dispatch.tensor.load %e9_in2, offsets = [%8], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<32xf32>
      %expanded = tensor.expand_shape %extracted_slice [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
      %14 = tensor.empty() : tensor<32x128xf32>
      %15 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%13#0 : tensor<32x128xi32>) outs(%14 : tensor<32x128xf32>) {
      ^bb0(%in: i32, %out: f32):
        %26 = arith.sitofp %in : i32 to f32
        linalg.yield %26 : f32
      } -> tensor<32x128xf32>
      %16 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<32x1xf32>) outs(%14 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %17 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%16, %15 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%16 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_4: f32, %out: f32):
        %26 = arith.mulf %in, %in_4 : f32
        linalg.yield %26 : f32
      } -> tensor<32x128xf32>
      %extracted_slice_0 = iree_tensor_ext.dispatch.tensor.load %e9_in3, offsets = [%11], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<128xf32>
      %expanded_1 = tensor.expand_shape %extracted_slice_0 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
      %18 = tensor.empty() : tensor<1x128xf32>
      %transposed = linalg.transpose ins(%expanded_1 : tensor<128x1xf32>) outs(%18 : tensor<1x128xf32>) permutation = [1, 0] 
      %19 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%transposed : tensor<1x128xf32>) outs(%14 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %20 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%19, %17 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%19 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_4: f32, %out: f32):
        %26 = arith.mulf %in, %in_4 : f32
        linalg.yield %26 : f32
      } -> tensor<32x128xf32>
      %extracted_slice_2 = iree_tensor_ext.dispatch.tensor.load %e9_in4, offsets = [%11], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<128xf32>
      %expanded_3 = tensor.expand_shape %extracted_slice_2 [[0, 1]] output_shape [1, 128] : tensor<128xf32> into tensor<1x128xf32>
      %21 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_3 : tensor<1x128xf32>) outs(%14 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %22 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%20, %21 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%20 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_4: f32, %out: f32):
        %26 = arith.addf %in, %in_4 : f32
        linalg.yield %26 : f32
      } -> tensor<32x128xf32>
      %23 = arith.addi %12, %11 : index
      %24 = arith.divsi %23, %c1024 : index
      %25 = arith.remsi %23, %c1024 : index
      iree_tensor_ext.dispatch.tensor.store %22, %e9_out, offsets = [%24, %25], sizes = [32, 128], strides = [1, 1] : tensor<32x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x1024xf32>>
      flow.return
    } count() -> (index, index, index) {
      %e9_count0 = arith.constant 256 : index
      %e9_count1 = arith.constant 1 : index
      %e9_count2 = arith.constant 1 : index
      flow.return %e9_count0, %e9_count1, %e9_count2 : index, index, index
    }
    return %e9_result : tensor<1024x1024xf32>
  }
}
