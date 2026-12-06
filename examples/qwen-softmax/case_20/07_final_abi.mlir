#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (d0, 0)>
#map3 = affine_map<(d0, d1) -> (0, d1)>
module {
  func.func public @triton_per_fused__softmax__to_copy_add_arange_bitwise_and_expand_index_le_lift_fresh_mul_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_2(%arg0: tensor<229376xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 14, 128, 128>, tts.logical_strides = array<i64: 229376, 16384, 128, 1>, tts.parent_shape = array<i64: 229376>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<128xi64> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128>, tts.logical_strides = array<i64: 128, 1>, tts.parent_shape = array<i64: 128>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}) -> tensor<229376xf16> attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 56, 1, 1>} {
    %c229376 = arith.constant 229376 : index
    %c4096 = arith.constant 4096 : index
    %c1 = arith.constant 1 : index
    %c56 = arith.constant 56 : index
    %c0 = arith.constant 0 : index
    %c0_i64 = arith.constant 0 : i64
    %c128 = arith.constant 128 : index
    %cst = arith.constant 0xFF800000 : f32
    %cst_0 = arith.constant -6.550400e+04 : f32
    %cst_1 = arith.constant 1.250000e-01 : f32
    %cst_2 = arith.constant 0.000000e+00 : f32
    %c128_i32 = arith.constant 128 : i32
    %c1792_i32 = arith.constant 1792 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = tensor.empty() : tensor<1x128xi64>
    %1 = linalg.fill ins(%c0_i64 : i64) outs(%0 : tensor<1x128xi64>) -> tensor<1x128xi64>
    %2 = tensor.empty() : tensor<32x128xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %4 = linalg.fill ins(%cst_0 : f32) outs(%2 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %5 = linalg.fill ins(%cst_1 : f32) outs(%2 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %6 = linalg.fill ins(%cst_2 : f32) outs(%2 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %7 = tensor.empty() : tensor<32x1xi32>
    %8 = linalg.fill ins(%c128_i32 : i32) outs(%7 : tensor<32x1xi32>) -> tensor<32x1xi32>
    %9 = linalg.fill ins(%c1792_i32 : i32) outs(%7 : tensor<32x1xi32>) -> tensor<32x1xi32>
    %10 = scf.for %arg4 = %c0 to %c56 step %c1 iter_args(%arg5 = %arg0) -> (tensor<229376xf16>) {
      %11 = arith.index_cast %arg4 : index to i32
      %12 = arith.muli %11, %c32_i32 : i32
      %13 = arith.index_cast %12 : i32 to index
      %14 = tensor.empty() : tensor<32xi32>
      %15 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%14 : tensor<32xi32>) {
      ^bb0(%out: i32):
        %59 = linalg.index 0 : index
        %60 = arith.index_cast %59 : index to i32
        linalg.yield %60 : i32
      } -> tensor<32xi32>
      %expanded = tensor.expand_shape %15 [[0, 1]] output_shape [32, 1] : tensor<32xi32> into tensor<32x1xi32>
      %16 = linalg.fill ins(%12 : i32) outs(%7 : tensor<32x1xi32>) -> tensor<32x1xi32>
      %17 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%16, %expanded : tensor<32x1xi32>, tensor<32x1xi32>) outs(%16 : tensor<32x1xi32>) {
      ^bb0(%in: i32, %in_9: i32, %out: i32):
        %59 = arith.addi %in, %in_9 : i32
        linalg.yield %59 : i32
      } -> tensor<32x1xi32>
      %18 = tensor.empty() : tensor<32x1xi1>
      %19 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%17, %9 : tensor<32x1xi32>, tensor<32x1xi32>) outs(%18 : tensor<32x1xi1>) {
      ^bb0(%in: i32, %in_9: i32, %out: i1):
        %59 = arith.cmpi slt, %in, %in_9 : i32
        linalg.yield %59 : i1
      } -> tensor<32x1xi1>
      %20 = tensor.empty() : tensor<128xi32>
      %21 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%20 : tensor<128xi32>) {
      ^bb0(%out: i32):
        %59 = linalg.index 0 : index
        %60 = arith.index_cast %59 : index to i32
        linalg.yield %60 : i32
      } -> tensor<128xi32>
      %expanded_3 = tensor.expand_shape %21 [[0, 1]] output_shape [1, 128] : tensor<128xi32> into tensor<1x128xi32>
      %22 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%17, %8 : tensor<32x1xi32>, tensor<32x1xi32>) outs(%17 : tensor<32x1xi32>) {
      ^bb0(%in: i32, %in_9: i32, %out: i32):
        %59 = arith.remsi %in, %in_9 : i32
        linalg.yield %59 : i32
      } -> tensor<32x1xi32>
      %23 = arith.muli %13, %c128 : index
      %24 = tensor.empty() : tensor<32x128xi1>
      %25 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%19 : tensor<32x1xi1>) outs(%24 : tensor<32x128xi1>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: i1, %out: i1):
        linalg.yield %in : i1
      } -> tensor<32x128xi1>
      %extracted_slice = tensor.extract_slice %arg5[%23] [4096] [1] : tensor<229376xf16> to tensor<4096xf16>
      %expanded_4 = tensor.expand_shape %extracted_slice [[0, 1]] output_shape [32, 128] : tensor<4096xf16> into tensor<32x128xf16>
      %26 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_4 : tensor<32x128xf16>) outs(%2 : tensor<32x128xf32>) {
      ^bb0(%in: f16, %out: f32):
        %59 = arith.extf %in : f16 to f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %generated = tensor.generate  {
      ^bb0(%arg6: index, %arg7: index):
        %extracted = tensor.extract %arg1[%arg7] : tensor<128xi64>
        tensor.yield %extracted : i64
      } : tensor<1x128xi64>
      %27 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%26, %5 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%26 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.mulf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %28 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_3 : tensor<1x128xi32>) outs(%0 : tensor<1x128xi64>) {
      ^bb0(%in: i32, %out: i64):
        %59 = arith.extsi %in : i32 to i64
        linalg.yield %59 : i64
      } -> tensor<1x128xi64>
      %29 = tensor.empty() : tensor<32x1xi64>
      %30 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%22 : tensor<32x1xi32>) outs(%29 : tensor<32x1xi64>) {
      ^bb0(%in: i32, %out: i64):
        %59 = arith.extsi %in : i32 to i64
        linalg.yield %59 : i64
      } -> tensor<32x1xi64>
      %31 = tensor.empty() : tensor<32x128xi64>
      %32 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%28 : tensor<1x128xi64>) outs(%31 : tensor<32x128xi64>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: i64, %out: i64):
        linalg.yield %in : i64
      } -> tensor<32x128xi64>
      %33 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%30 : tensor<32x1xi64>) outs(%31 : tensor<32x128xi64>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: i64, %out: i64):
        linalg.yield %in : i64
      } -> tensor<32x128xi64>
      %34 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%32, %33 : tensor<32x128xi64>, tensor<32x128xi64>) outs(%24 : tensor<32x128xi1>) {
      ^bb0(%in: i64, %in_9: i64, %out: i1):
        %59 = arith.cmpi sle, %in, %in_9 : i64
        linalg.yield %59 : i1
      } -> tensor<32x128xi1>
      %35 = tensor.empty() : tensor<1x128xi1>
      %36 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%generated, %1 : tensor<1x128xi64>, tensor<1x128xi64>) outs(%35 : tensor<1x128xi1>) {
      ^bb0(%in: i64, %in_9: i64, %out: i1):
        %59 = arith.cmpi ne, %in, %in_9 : i64
        linalg.yield %59 : i1
      } -> tensor<1x128xi1>
      %37 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%36 : tensor<1x128xi1>) outs(%24 : tensor<32x128xi1>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: i1, %out: i1):
        linalg.yield %in : i1
      } -> tensor<32x128xi1>
      %38 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%34, %37 : tensor<32x128xi1>, tensor<32x128xi1>) outs(%34 : tensor<32x128xi1>) {
      ^bb0(%in: i1, %in_9: i1, %out: i1):
        %59 = arith.andi %in, %in_9 : i1
        linalg.yield %59 : i1
      } -> tensor<32x128xi1>
      %39 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%38, %6, %4 : tensor<32x128xi1>, tensor<32x128xf32>, tensor<32x128xf32>) outs(%6 : tensor<32x128xf32>) {
      ^bb0(%in: i1, %in_9: f32, %in_10: f32, %out: f32):
        %59 = arith.select %in, %in_9, %in_10 : f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %40 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%27, %39 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%27 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.addf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %41 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%25, %40, %3 : tensor<32x128xi1>, tensor<32x128xf32>, tensor<32x128xf32>) outs(%40 : tensor<32x128xf32>) {
      ^bb0(%in: i1, %in_9: f32, %in_10: f32, %out: f32):
        %59 = arith.select %in, %in_9, %in_10 : f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %42 = tensor.empty() : tensor<128x32xf32>
      %transposed = linalg.transpose ins(%41 : tensor<32x128xf32>) outs(%42 : tensor<128x32xf32>) permutation = [1, 0]
      %43 = tensor.empty() : tensor<32xf32>
      %44 = linalg.fill ins(%cst : f32) outs(%43 : tensor<32xf32>) -> tensor<32xf32>
      %reduced = linalg.reduce ins(%transposed : tensor<128x32xf32>) outs(%44 : tensor<32xf32>) dimensions = [0]
        (%in: f32, %init: f32) {
          %59 = arith.maxnumf %in, %init : f32
          linalg.yield %59 : f32
        }
      %expanded_5 = tensor.expand_shape %reduced [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
      %45 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_5 : tensor<32x1xf32>) outs(%2 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %46 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%40, %45 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%40 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.subf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %47 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%46 : tensor<32x128xf32>) outs(%46 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %out: f32):
        %59 = math.exp %in : f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %48 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%25, %47, %6 : tensor<32x128xi1>, tensor<32x128xf32>, tensor<32x128xf32>) outs(%47 : tensor<32x128xf32>) {
      ^bb0(%in: i1, %in_9: f32, %in_10: f32, %out: f32):
        %59 = arith.select %in, %in_9, %in_10 : f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %transposed_6 = linalg.transpose ins(%48 : tensor<32x128xf32>) outs(%42 : tensor<128x32xf32>) permutation = [1, 0]
      %49 = linalg.fill ins(%cst_2 : f32) outs(%43 : tensor<32xf32>) -> tensor<32xf32>
      %reduced_7 = linalg.reduce ins(%transposed_6 : tensor<128x32xf32>) outs(%49 : tensor<32xf32>) dimensions = [0]
        (%in: f32, %init: f32) {
          %59 = arith.addf %in, %init : f32
          linalg.yield %59 : f32
        }
      %expanded_8 = tensor.expand_shape %reduced_7 [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
      %50 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_8 : tensor<32x1xf32>) outs(%2 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %51 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%47, %50 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%47 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.divf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<32x128xf32>
      %52 = tensor.empty() : tensor<32x128xf16>
      %53 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%51 : tensor<32x128xf32>) outs(%52 : tensor<32x128xf16>) {
      ^bb0(%in: f32, %out: f16):
        %59 = arith.truncf %in : f32 to f16
        linalg.yield %59 : f16
      } -> tensor<32x128xf16>
      %collapsed = tensor.collapse_shape %53 [[0, 1]] : tensor<32x128xf16> into tensor<4096xf16>
      %54 = arith.addi %23, %c4096 : index
      %55 = arith.cmpi sge, %23, %c0 : index
      %56 = arith.cmpi sle, %54, %c229376 : index
      %57 = arith.andi %55, %56 : i1
      %58 = scf.if %57 -> (tensor<229376xf16>) {
        %inserted_slice = tensor.insert_slice %collapsed into %arg5[%23] [4096] [1] : tensor<4096xf16> into tensor<229376xf16>
        scf.yield %inserted_slice : tensor<229376xf16>
      } else {
        scf.yield %arg5 : tensor<229376xf16>
      }
      scf.yield %58 : tensor<229376xf16>
    }
    return %10 : tensor<229376xf16>
  }
}
