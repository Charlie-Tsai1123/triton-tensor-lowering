#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (0, 0)>
module {
  func.func public @triton_per_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0(%arg0: tensor<128xi64> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128>, tts.logical_strides = array<i64: 128, 1>, tts.parent_shape = array<i64: 128>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<136134656xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 151936, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 136134656>, tts.parent_strides = array<i64: 1>}, %arg2: tensor<896xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg3: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.assume_disjoint_args, tts.assume_valid_embedding_indices, tts.grid = array<i64: 128, 1, 1>} {
    %cst = arith.constant dense<0.000000e+00> : tensor<1x1024xf16>
    %cst_0 = arith.constant dense<0> : tensor<1x1024xi64>
    %c114688 = arith.constant 114688 : index
    %c128 = arith.constant 128 : index
    %c151936_i64 = arith.constant 151936 : i64
    %c128_i32 = arith.constant 128 : i32
    %c896_i32 = arith.constant 896 : i32
    %c896 = arith.constant 896 : index
    %cst_1 = arith.constant 0.000000e+00 : f16
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c0_i64 = arith.constant 0 : i64
    %cst_2 = arith.constant 9.99999997E-7 : f32
    %cst_3 = arith.constant 8.960000e+02 : f32
    %c896_i64 = arith.constant 896 : i64
    %cst_4 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1x1xi64>
    %1 = linalg.fill ins(%c151936_i64 : i64) outs(%0 : tensor<1x1xi64>) -> tensor<1x1xi64>
    %2 = linalg.fill ins(%c0_i64 : i64) outs(%0 : tensor<1x1xi64>) -> tensor<1x1xi64>
    %3 = tensor.empty() : tensor<1x1xf32>
    %4 = linalg.fill ins(%cst_2 : f32) outs(%3 : tensor<1x1xf32>) -> tensor<1x1xf32>
    %5 = linalg.fill ins(%cst_3 : f32) outs(%3 : tensor<1x1xf32>) -> tensor<1x1xf32>
    %6 = linalg.fill ins(%c896_i64 : i64) outs(%0 : tensor<1x1xi64>) -> tensor<1x1xi64>
    %7 = tensor.empty() : tensor<1x1024xf32>
    %8 = linalg.fill ins(%cst_4 : f32) outs(%7 : tensor<1x1024xf32>) -> tensor<1x1024xf32>
    %9 = tensor.empty() : tensor<1x1024xi32>
    %10 = linalg.fill ins(%c896_i32 : i32) outs(%9 : tensor<1x1024xi32>) -> tensor<1x1024xi32>
    %11 = scf.for %arg6 = %c0 to %c128 step %c1 iter_args(%arg7 = %arg3) -> (tensor<114688xf16>) {
      %12 = arith.index_cast %arg6 : index to i32
      %13 = arith.cmpi slt, %12, %c128_i32 : i32
      %14 = tensor.empty() : tensor<1x1xi1>
      %15 = tensor.empty() : tensor<1024xi32>
      %16 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%15 : tensor<1024xi32>) {
      ^bb0(%out: i32):
        %59 = linalg.index 0 : index
        %60 = arith.index_cast %59 : index to i32
        linalg.yield %60 : i32
      } -> tensor<1024xi32>
      %expanded = tensor.expand_shape %16 [[0, 1]] output_shape [1, 1024] : tensor<1024xi32> into tensor<1x1024xi32>
      %17 = tensor.empty() : tensor<1x1024xi1>
      %18 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded, %10 : tensor<1x1024xi32>, tensor<1x1024xi32>) outs(%17 : tensor<1x1024xi1>) {
      ^bb0(%in: i32, %in_9: i32, %out: i1):
        %59 = arith.cmpi slt, %in, %in_9 : i32
        linalg.yield %59 : i1
      } -> tensor<1x1024xi1>
      %19 = tensor.empty() : tensor<1x1xi32>
      %expanded_5 = tensor.expand_shape %19 [[0], [1, 2]] output_shape [1, 1, 1] : tensor<1x1xi32> into tensor<1x1x1xi32>
      %20 = linalg.fill ins(%12 : i32) outs(%expanded_5 : tensor<1x1x1xi32>) -> tensor<1x1x1xi32>
      %gather = tensor.gather %arg0[%20] gather_dims([0]) : (tensor<128xi64>, tensor<1x1x1xi32>) -> tensor<1x1xi64>
      %generated = tensor.generate  {
      ^bb0(%arg8: index, %arg9: index):
        %59 = arith.cmpi ult, %arg8, %c1 : index
        %60 = arith.cmpi ult, %arg9, %c896 : index
        %61 = arith.cmpi sge, %arg9, %c0 : index
        %62 = arith.cmpi slt, %arg9, %c896 : index
        %63 = arith.andi %59, %60 : i1
        %64 = arith.andi %63, %61 : i1
        %65 = arith.andi %64, %62 : i1
        %66 = scf.if %65 -> (f16) {
          %extracted = tensor.extract %arg2[%arg9] : tensor<896xf16>
          scf.yield %extracted : f16
        } else {
          scf.yield %cst_1 : f16
        }
        tensor.yield %66 : f16
      } : tensor<1x1024xf16>
      %21 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%generated : tensor<1x1024xf16>) outs(%7 : tensor<1x1024xf32>) {
      ^bb0(%in: f16, %out: f32):
        %59 = arith.extf %in : f16 to f32
        linalg.yield %59 : f32
      } -> tensor<1x1024xf32>
      %22 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%gather, %2 : tensor<1x1xi64>, tensor<1x1xi64>) outs(%14 : tensor<1x1xi1>) {
      ^bb0(%in: i64, %in_9: i64, %out: i1):
        %59 = arith.cmpi sge, %in, %in_9 : i64
        linalg.yield %59 : i1
      } -> tensor<1x1xi1>
      %23 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%gather, %1 : tensor<1x1xi64>, tensor<1x1xi64>) outs(%14 : tensor<1x1xi1>) {
      ^bb0(%in: i64, %in_9: i64, %out: i1):
        %59 = arith.cmpi slt, %in, %in_9 : i64
        linalg.yield %59 : i1
      } -> tensor<1x1xi1>
      %24 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%22, %23 : tensor<1x1xi1>, tensor<1x1xi1>) outs(%22 : tensor<1x1xi1>) {
      ^bb0(%in: i1, %in_9: i1, %out: i1):
        %59 = arith.andi %in, %in_9 : i1
        linalg.yield %59 : i1
      } -> tensor<1x1xi1>
      %25 = arith.cmpi sge, %12, %c128_i32 : i32
      %26 = linalg.fill ins(%25 : i1) outs(%14 : tensor<1x1xi1>) -> tensor<1x1xi1>
      %27 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%24, %26 : tensor<1x1xi1>, tensor<1x1xi1>) outs(%24 : tensor<1x1xi1>) {
      ^bb0(%in: i1, %in_9: i1, %out: i1):
        %59 = arith.ori %in, %in_9 : i1
        linalg.yield %59 : i1
      } -> tensor<1x1xi1>
      linalg.generic {indexing_maps = [#map1], iterator_types = ["parallel", "parallel"]} ins(%27 : tensor<1x1xi1>) {
      ^bb0(%in: i1):
        cf.assert %in, "Assertion `index out of bounds: 0 <= tmp0 < 151936` failed"
        linalg.yield
      }
      %28 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%gather, %6 : tensor<1x1xi64>, tensor<1x1xi64>) outs(%gather : tensor<1x1xi64>) {
      ^bb0(%in: i64, %in_9: i64, %out: i64):
        %59 = arith.muli %in, %in_9 : i64
        linalg.yield %59 : i64
      } -> tensor<1x1xi64>
      %29 = tensor.empty() : tensor<1x1024xi64>
      %30 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<1x1024xi32>) outs(%29 : tensor<1x1024xi64>) {
      ^bb0(%in: i32, %out: i64):
        %59 = arith.extsi %in : i32 to i64
        linalg.yield %59 : i64
      } -> tensor<1x1024xi64>
      %31 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%28 : tensor<1x1xi64>) outs(%29 : tensor<1x1024xi64>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: i64, %out: i64):
        linalg.yield %in : i64
      } -> tensor<1x1024xi64>
      %32 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%30, %31 : tensor<1x1024xi64>, tensor<1x1024xi64>) outs(%30 : tensor<1x1024xi64>) {
      ^bb0(%in: i64, %in_9: i64, %out: i64):
        %59 = arith.addi %in, %in_9 : i64
        linalg.yield %59 : i64
      } -> tensor<1x1024xi64>
      %33 = linalg.fill ins(%13 : i1) outs(%17 : tensor<1x1024xi1>) -> tensor<1x1024xi1>
      %34 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%18, %33 : tensor<1x1024xi1>, tensor<1x1024xi1>) outs(%18 : tensor<1x1024xi1>) {
      ^bb0(%in: i1, %in_9: i1, %out: i1):
        %59 = arith.andi %in, %in_9 : i1
        linalg.yield %59 : i1
      } -> tensor<1x1024xi1>
      %35 = arith.select %34, %32, %cst_0 : tensor<1x1024xi1>, tensor<1x1024xi64>
      %expanded_6 = tensor.expand_shape %35 [[0], [1, 2]] output_shape [1, 1024, 1] : tensor<1x1024xi64> into tensor<1x1024x1xi64>
      %gather_7 = tensor.gather %arg1[%expanded_6] gather_dims([0]) : (tensor<136134656xf16>, tensor<1x1024x1xi64>) -> tensor<1x1024xf16>
      %36 = arith.select %34, %gather_7, %cst : tensor<1x1024xi1>, tensor<1x1024xf16>
      %37 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%36 : tensor<1x1024xf16>) outs(%7 : tensor<1x1024xf32>) {
      ^bb0(%in: f16, %out: f32):
        %59 = arith.extf %in : f16 to f32
        linalg.yield %59 : f32
      } -> tensor<1x1024xf32>
      %38 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%37, %37 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%37 : tensor<1x1024xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.mulf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<1x1024xf32>
      %39 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%34, %38, %8 : tensor<1x1024xi1>, tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%38 : tensor<1x1024xf32>) {
      ^bb0(%in: i1, %in_9: f32, %in_10: f32, %out: f32):
        %59 = arith.select %in, %in_9, %in_10 : f32
        linalg.yield %59 : f32
      } -> tensor<1x1024xf32>
      %40 = tensor.empty() : tensor<1024x1xf32>
      %transposed = linalg.transpose ins(%39 : tensor<1x1024xf32>) outs(%40 : tensor<1024x1xf32>) permutation = [1, 0]
      %41 = tensor.empty() : tensor<1xf32>
      %42 = linalg.fill ins(%cst_4 : f32) outs(%41 : tensor<1xf32>) -> tensor<1xf32>
      %reduced = linalg.reduce ins(%transposed : tensor<1024x1xf32>) outs(%42 : tensor<1xf32>) dimensions = [0]
        (%in: f32, %init: f32) {
          %59 = arith.addf %in, %init : f32
          linalg.yield %59 : f32
        }
      %expanded_8 = tensor.expand_shape %reduced [[0, 1]] output_shape [1, 1] : tensor<1xf32> into tensor<1x1xf32>
      %43 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_8, %5 : tensor<1x1xf32>, tensor<1x1xf32>) outs(%expanded_8 : tensor<1x1xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.divf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<1x1xf32>
      %44 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%43, %4 : tensor<1x1xf32>, tensor<1x1xf32>) outs(%43 : tensor<1x1xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.addf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<1x1xf32>
      %45 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%44 : tensor<1x1xf32>) outs(%44 : tensor<1x1xf32>) {
      ^bb0(%in: f32, %out: f32):
        %59 = math.rsqrt %in : f32
        linalg.yield %59 : f32
      } -> tensor<1x1xf32>
      %46 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%45 : tensor<1x1xf32>) outs(%7 : tensor<1x1024xf32>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<1x1024xf32>
      %47 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%37, %46 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%37 : tensor<1x1024xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.mulf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<1x1024xf32>
      %48 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%21, %47 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%21 : tensor<1x1024xf32>) {
      ^bb0(%in: f32, %in_9: f32, %out: f32):
        %59 = arith.mulf %in, %in_9 : f32
        linalg.yield %59 : f32
      } -> tensor<1x1024xf32>
      %49 = arith.muli %12, %c896_i32 : i32
      %50 = arith.index_cast %49 : i32 to index
      %51 = tensor.empty() : tensor<1x1024xf16>
      %52 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%48 : tensor<1x1024xf32>) outs(%51 : tensor<1x1024xf16>) {
      ^bb0(%in: f32, %out: f16):
        %59 = arith.truncf %in : f32 to f16
        linalg.yield %59 : f16
      } -> tensor<1x1024xf16>
      %extracted_slice = tensor.extract_slice %52[0, 0] [1, 896] [1, 1] : tensor<1x1024xf16> to tensor<896xf16>
      %53 = arith.addi %50, %c896 : index
      %54 = arith.cmpi sge, %50, %c0 : index
      %55 = arith.cmpi sle, %53, %c114688 : index
      %56 = arith.andi %54, %55 : i1
      %57 = arith.andi %56, %13 : i1
      %58 = scf.if %57 -> (tensor<114688xf16>) {
        %inserted_slice = tensor.insert_slice %extracted_slice into %arg7[%50] [896] [1] : tensor<896xf16> into tensor<114688xf16>
        scf.yield %inserted_slice : tensor<114688xf16>
      } else {
        scf.yield %arg7 : tensor<114688xf16>
      }
      scf.yield %58 : tensor<114688xf16>
    }
    return %11 : tensor<114688xf16>
  }
}
