#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0, 0)>
#map2 = affine_map<(d0, d1) -> (0, d1)>
module {
  func.func @scaled_mm(%e9_host0: tensor<512x1024xi8>, %e9_host1: tensor<1024x2048xi8>, %e9_host2: tensor<512xf32>, %e9_host3: tensor<2048xf32>, %e9_host4: tensor<2048xf32>) -> tensor<512x2048xf32> {
    %e9_result = flow.dispatch.workgroups(%e9_host0, %e9_host1, %e9_host2, %e9_host3, %e9_host4) : (tensor<512x1024xi8>, tensor<1024x2048xi8>, tensor<512xf32>, tensor<2048xf32>, tensor<2048xf32>) -> tensor<512x2048xf32> = (%e9_in0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x1024xi8>>, %e9_in1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x2048xi8>>, %e9_in2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<512xf32>>, %e9_in3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>, %e9_in4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>, %e9_out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x2048xf32>>) {
      %arg5 = flow.dispatch.workgroup.id[0] : index
      %arg6 = flow.dispatch.workgroup.id[1] : index
      %arg7 = flow.dispatch.workgroup.id[2] : index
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
        %extracted_slice_4 = iree_tensor_ext.dispatch.tensor.load %e9_in0, offsets = [%24, %25], sizes = [32, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x1024xi8>> -> tensor<32x32xi8>
        %26 = arith.addi %arg11, %8 : index
        %27 = arith.divsi %26, %c2048 : index
        %28 = arith.remsi %26, %c2048 : index
        %extracted_slice_5 = iree_tensor_ext.dispatch.tensor.load %e9_in1, offsets = [%27, %28], sizes = [32, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x2048xi8>> -> tensor<32x128xi8>
        %29 = linalg.matmul ins(%extracted_slice_4, %extracted_slice_5 : tensor<32x32xi8>, tensor<32x128xi8>) outs(%arg9 : tensor<32x128xi32>) -> tensor<32x128xi32>
        %30 = arith.addi %arg10, %c32 : index
        %31 = arith.addi %arg11, %c65536 : index
        scf.yield %29, %30, %31 : tensor<32x128xi32>, index, index
      }
      %extracted_slice = iree_tensor_ext.dispatch.tensor.load %e9_in2, offsets = [%6], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512xf32>> -> tensor<32xf32>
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
      %extracted_slice_0 = iree_tensor_ext.dispatch.tensor.load %e9_in3, offsets = [%8], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<128xf32>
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
      %extracted_slice_2 = iree_tensor_ext.dispatch.tensor.load %e9_in4, offsets = [%8], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<128xf32>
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
      iree_tensor_ext.dispatch.tensor.store %19, %e9_out, offsets = [%22, %23], sizes = [32, 128], strides = [1, 1] : tensor<32x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x2048xf32>>
      flow.return
    } count() -> (index, index, index) {
      %e9_count0 = arith.constant 256 : index
      %e9_count1 = arith.constant 1 : index
      %e9_count2 = arith.constant 1 : index
      flow.return %e9_count0, %e9_count1, %e9_count2 : index, index, index
    }
    return %e9_result : tensor<512x2048xf32>
  }
}
