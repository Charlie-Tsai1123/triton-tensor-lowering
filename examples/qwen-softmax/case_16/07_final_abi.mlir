#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (0, 0)>
module {
  func.func public @triton_per_fused__softmax__to_copy_add_arange_bitwise_and_expand_index_le_lift_fresh_mul_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_2(%arg0: tensor<229376xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 14, 128, 128>, tts.logical_strides = array<i64: 229376, 16384, 128, 1>, tts.parent_shape = array<i64: 229376>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<128xi64> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128>, tts.logical_strides = array<i64: 128, 1>, tts.parent_shape = array<i64: 128>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}) -> tensor<229376xf16> attributes {noinline = false, tts.grid = array<i64: 1792, 1, 1>, tts.assume_disjoint_args} {
    %c229376 = arith.constant 229376 : index
    %c128 = arith.constant 128 : index
    %c1 = arith.constant 1 : index
    %c1792 = arith.constant 1792 : index
    %c0 = arith.constant 0 : index
    %c0_i64 = arith.constant 0 : i64
    %c1792_i32 = arith.constant 1792 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant 0.000000e+00 : f16
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant -6.550400e+04 : f32
    %cst_2 = arith.constant 1.250000e-01 : f32
    %cst_3 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1x128xi64>
    %1 = linalg.fill ins(%c0_i64 : i64) outs(%0 : tensor<1x128xi64>) -> tensor<1x128xi64>
    %2 = tensor.empty() : tensor<1x128xf32>
    %3 = linalg.fill ins(%cst_0 : f32) outs(%2 : tensor<1x128xf32>) -> tensor<1x128xf32>
    %4 = linalg.fill ins(%cst_1 : f32) outs(%2 : tensor<1x128xf32>) -> tensor<1x128xf32>
    %5 = linalg.fill ins(%cst_2 : f32) outs(%2 : tensor<1x128xf32>) -> tensor<1x128xf32>
    %6 = linalg.fill ins(%cst_3 : f32) outs(%2 : tensor<1x128xf32>) -> tensor<1x128xf32>
    %7 = scf.for %arg4 = %c0 to %c1792 step %c1 iter_args(%arg5 = %arg0) -> (tensor<229376xf16>) {
      %8 = arith.index_cast %arg4 : index to i32
      %9 = arith.cmpi slt, %8, %c1792_i32 : i32
      %10 = tensor.empty() : tensor<128xi32>
      %11 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%10 : tensor<128xi32>) {
      ^bb0(%out: i32):
        %45 = linalg.index 0 : index
        %46 = arith.index_cast %45 : index to i32
        linalg.yield %46 : i32
      } -> tensor<128xi32>
      %expanded = tensor.expand_shape %11 [[0, 1]] output_shape [1, 128] : tensor<128xi32> into tensor<1x128xi32>
      %12 = arith.remsi %8, %c128_i32 : i32
      %13 = arith.muli %8, %c128_i32 : i32
      %14 = arith.index_cast %13 : i32 to index
      %15 = tensor.empty() : tensor<1x128xi1>
      %16 = linalg.fill ins(%9 : i1) outs(%15 : tensor<1x128xi1>) -> tensor<1x128xi1>
      %generated = tensor.generate  {
      ^bb0(%arg6: index, %arg7: index):
        %45 = arith.addi %14, %arg7 : index
        %46 = arith.cmpi ult, %arg6, %c1 : index
        %47 = arith.cmpi ult, %arg7, %c128 : index
        %48 = arith.cmpi sge, %45, %c0 : index
        %49 = arith.cmpi slt, %45, %c229376 : index
        %50 = arith.andi %46, %47 : i1
        %51 = arith.andi %50, %48 : i1
        %52 = arith.andi %51, %49 : i1
        %53 = scf.if %52 -> (f16) {
          %extracted = tensor.extract %arg5[%45] : tensor<229376xf16>
          scf.yield %extracted : f16
        } else {
          scf.yield %cst : f16
        }
        tensor.yield %53 : f16
      } : tensor<1x128xf16>
      %17 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%generated : tensor<1x128xf16>) outs(%2 : tensor<1x128xf32>) {
      ^bb0(%in: f16, %out: f32):
        %45 = arith.extf %in : f16 to f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %generated_4 = tensor.generate  {
      ^bb0(%arg6: index, %arg7: index):
        %extracted = tensor.extract %arg1[%arg7] : tensor<128xi64>
        tensor.yield %extracted : i64
      } : tensor<1x128xi64>
      %18 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%17, %5 : tensor<1x128xf32>, tensor<1x128xf32>) outs(%17 : tensor<1x128xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %45 = arith.mulf %in, %in_9 : f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %19 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<1x128xi32>) outs(%0 : tensor<1x128xi64>) {
      ^bb0(%in: i32, %out: i64):
        %45 = arith.extsi %in : i32 to i64
        linalg.yield %45 : i64
      } -> tensor<1x128xi64>
      %20 = arith.extsi %12 : i32 to i64
      %21 = linalg.fill ins(%20 : i64) outs(%0 : tensor<1x128xi64>) -> tensor<1x128xi64>
      %22 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%19, %21 : tensor<1x128xi64>, tensor<1x128xi64>) outs(%15 : tensor<1x128xi1>) {
      ^bb0(%in: i64, %in_9: i64, %out: i1):
        %45 = arith.cmpi sle, %in, %in_9 : i64
        linalg.yield %45 : i1
      } -> tensor<1x128xi1>
      %23 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%generated_4, %1 : tensor<1x128xi64>, tensor<1x128xi64>) outs(%15 : tensor<1x128xi1>) {
      ^bb0(%in: i64, %in_9: i64, %out: i1):
        %45 = arith.cmpi ne, %in, %in_9 : i64
        linalg.yield %45 : i1
      } -> tensor<1x128xi1>
      %24 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%22, %23 : tensor<1x128xi1>, tensor<1x128xi1>) outs(%22 : tensor<1x128xi1>) {
      ^bb0(%in: i1, %in_9: i1, %out: i1):
        %45 = arith.andi %in, %in_9 : i1
        linalg.yield %45 : i1
      } -> tensor<1x128xi1>
      %25 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%24, %6, %4 : tensor<1x128xi1>, tensor<1x128xf32>, tensor<1x128xf32>) outs(%6 : tensor<1x128xf32>) {
      ^bb0(%in: i1, %in_9: f32, %in_10: f32, %out: f32):
        %45 = arith.select %in, %in_9, %in_10 : f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %26 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%18, %25 : tensor<1x128xf32>, tensor<1x128xf32>) outs(%18 : tensor<1x128xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %45 = arith.addf %in, %in_9 : f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %27 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%16, %26, %3 : tensor<1x128xi1>, tensor<1x128xf32>, tensor<1x128xf32>) outs(%26 : tensor<1x128xf32>) {
      ^bb0(%in: i1, %in_9: f32, %in_10: f32, %out: f32):
        %45 = arith.select %in, %in_9, %in_10 : f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %28 = tensor.empty() : tensor<128x1xf32>
      %transposed = linalg.transpose ins(%27 : tensor<1x128xf32>) outs(%28 : tensor<128x1xf32>) permutation = [1, 0]
      %29 = tensor.empty() : tensor<1xf32>
      %30 = linalg.fill ins(%cst_0 : f32) outs(%29 : tensor<1xf32>) -> tensor<1xf32>
      %reduced = linalg.reduce ins(%transposed : tensor<128x1xf32>) outs(%30 : tensor<1xf32>) dimensions = [0]
        (%in: f32, %init: f32) {
          %45 = arith.maxnumf %in, %init : f32
          linalg.yield %45 : f32
        }
      %expanded_5 = tensor.expand_shape %reduced [[0, 1]] output_shape [1, 1] : tensor<1xf32> into tensor<1x1xf32>
      %31 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_5 : tensor<1x1xf32>) outs(%2 : tensor<1x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<1x128xf32>
      %32 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%26, %31 : tensor<1x128xf32>, tensor<1x128xf32>) outs(%26 : tensor<1x128xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %45 = arith.subf %in, %in_9 : f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %33 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%32 : tensor<1x128xf32>) outs(%32 : tensor<1x128xf32>) {
      ^bb0(%in: f32, %out: f32):
        %45 = math.exp %in : f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %34 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%16, %33, %6 : tensor<1x128xi1>, tensor<1x128xf32>, tensor<1x128xf32>) outs(%33 : tensor<1x128xf32>) {
      ^bb0(%in: i1, %in_9: f32, %in_10: f32, %out: f32):
        %45 = arith.select %in, %in_9, %in_10 : f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %transposed_6 = linalg.transpose ins(%34 : tensor<1x128xf32>) outs(%28 : tensor<128x1xf32>) permutation = [1, 0]
      %35 = linalg.fill ins(%cst_3 : f32) outs(%29 : tensor<1xf32>) -> tensor<1xf32>
      %reduced_7 = linalg.reduce ins(%transposed_6 : tensor<128x1xf32>) outs(%35 : tensor<1xf32>) dimensions = [0]
        (%in: f32, %init: f32) {
          %45 = arith.addf %in, %init : f32
          linalg.yield %45 : f32
        }
      %expanded_8 = tensor.expand_shape %reduced_7 [[0, 1]] output_shape [1, 1] : tensor<1xf32> into tensor<1x1xf32>
      %36 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_8 : tensor<1x1xf32>) outs(%2 : tensor<1x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<1x128xf32>
      %37 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%33, %36 : tensor<1x128xf32>, tensor<1x128xf32>) outs(%33 : tensor<1x128xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %45 = arith.divf %in, %in_9 : f32
        linalg.yield %45 : f32
      } -> tensor<1x128xf32>
      %38 = tensor.empty() : tensor<1x128xf16>
      %39 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%37 : tensor<1x128xf32>) outs(%38 : tensor<1x128xf16>) {
      ^bb0(%in: f32, %out: f16):
        %45 = arith.truncf %in : f32 to f16
        linalg.yield %45 : f16
      } -> tensor<1x128xf16>
      %extracted_slice = tensor.extract_slice %39[0, 0] [1, 128] [1, 1] : tensor<1x128xf16> to tensor<128xf16>
      %40 = arith.addi %14, %c128 : index
      %41 = arith.cmpi sge, %14, %c0 : index
      %42 = arith.cmpi sle, %40, %c229376 : index
      %43 = arith.andi %41, %42 : i1
      %44 = scf.if %43 -> (tensor<229376xf16>) {
        %inserted_slice = tensor.insert_slice %extracted_slice into %arg5[%14] [128] [1] : tensor<128xf16> into tensor<229376xf16>
        scf.yield %inserted_slice : tensor<229376xf16>
      } else {
        scf.yield %arg5 : tensor<229376xf16>
      }
      scf.yield %44 : tensor<229376xf16>
    }
    return %7 : tensor<229376xf16>
  }
}
