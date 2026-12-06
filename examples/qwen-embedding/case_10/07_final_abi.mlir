#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (0, 0)>
module {
  func.func public @triton_per_fused__to_copy__unsafe_view_add_embedding_mean_mul_pow_rsqrt_7(%arg0: tensor<128xi64> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128>, tts.logical_strides = array<i64: 128, 1>, tts.parent_shape = array<i64: 128>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<136134656xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 151936, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 136134656>, tts.parent_strides = array<i64: 1>}, %arg2: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg3: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: tensor<896xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg5: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.assume_disjoint_args, tts.assume_valid_embedding_indices, tts.grid = array<i64: 128, 1, 1>} {
    %cst = arith.constant dense<0.000000e+00> : tensor<1x1024xf16>
    %cst_0 = arith.constant dense<0> : tensor<1x1024xi64>
    %c114688 = arith.constant 114688 : index
    %c128 = arith.constant 128 : index
    %c151936_i64 = arith.constant 151936 : i64
    %c128_i32 = arith.constant 128 : i32
    %c896_i32 = arith.constant 896 : i32
    %c896 = arith.constant 896 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst_1 = arith.constant 0.000000e+00 : f16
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
    %11 = scf.for %arg8 = %c0 to %c128 step %c1 iter_args(%arg9 = %arg5) -> (tensor<114688xf16>) {
      %12 = arith.index_cast %arg8 : index to i32
      %13 = arith.cmpi slt, %12, %c128_i32 : i32
      %14 = tensor.empty() : tensor<1x1xi1>
      %15 = tensor.empty() : tensor<1024xi32>
      %16 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%15 : tensor<1024xi32>) {
      ^bb0(%out: i32):
        %65 = linalg.index 0 : index
        %66 = arith.index_cast %65 : index to i32
        linalg.yield %66 : i32
      } -> tensor<1024xi32>
      %expanded = tensor.expand_shape %16 [[0, 1]] output_shape [1, 1024] : tensor<1024xi32> into tensor<1x1024xi32>
      %17 = tensor.empty() : tensor<1x1024xi1>
      %18 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded, %10 : tensor<1x1024xi32>, tensor<1x1024xi32>) outs(%17 : tensor<1x1024xi1>) {
      ^bb0(%in: i32, %in_11: i32, %out: i1):
        %65 = arith.cmpi slt, %in, %in_11 : i32
        linalg.yield %65 : i1
      } -> tensor<1x1024xi1>
      %19 = tensor.empty() : tensor<1x1xi32>
      %expanded_5 = tensor.expand_shape %19 [[0], [1, 2]] output_shape [1, 1, 1] : tensor<1x1xi32> into tensor<1x1x1xi32>
      %20 = linalg.fill ins(%12 : i32) outs(%expanded_5 : tensor<1x1x1xi32>) -> tensor<1x1x1xi32>
      %gather = tensor.gather %arg0[%20] gather_dims([0]) : (tensor<128xi64>, tensor<1x1x1xi32>) -> tensor<1x1xi64>
      %21 = arith.muli %12, %c896_i32 : i32
      %22 = arith.index_cast %21 : i32 to index
      %23 = linalg.fill ins(%13 : i1) outs(%17 : tensor<1x1024xi1>) -> tensor<1x1024xi1>
      %24 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%18, %23 : tensor<1x1024xi1>, tensor<1x1024xi1>) outs(%18 : tensor<1x1024xi1>) {
      ^bb0(%in: i1, %in_11: i1, %out: i1):
        %65 = arith.andi %in, %in_11 : i1
        linalg.yield %65 : i1
      } -> tensor<1x1024xi1>
      %25 = arith.select %13, %c1, %c0 : index
      %26 = arith.select %13, %c896, %c0 : index
      %generated = tensor.generate  {
      ^bb0(%arg10: index, %arg11: index):
        %65 = arith.addi %22, %arg11 : index
        %66 = arith.cmpi ult, %arg10, %25 : index
        %67 = arith.cmpi ult, %arg11, %26 : index
        %68 = arith.cmpi sge, %65, %c0 : index
        %69 = arith.cmpi slt, %65, %c114688 : index
        %70 = arith.andi %66, %67 : i1
        %71 = arith.andi %70, %68 : i1
        %72 = arith.andi %71, %69 : i1
        %73 = scf.if %72 -> (f16) {
          %extracted = tensor.extract %arg2[%65] : tensor<114688xf16>
          scf.yield %extracted : f16
        } else {
          scf.yield %cst_1 : f16
        }
        tensor.yield %73 : f16
      } : tensor<1x1024xf16>
      %27 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%generated : tensor<1x1024xf16>) outs(%7 : tensor<1x1024xf32>) {
      ^bb0(%in: f16, %out: f32):
        %65 = arith.extf %in : f16 to f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %generated_6 = tensor.generate  {
      ^bb0(%arg10: index, %arg11: index):
        %65 = arith.addi %22, %arg11 : index
        %66 = arith.cmpi ult, %arg10, %25 : index
        %67 = arith.cmpi ult, %arg11, %26 : index
        %68 = arith.cmpi sge, %65, %c0 : index
        %69 = arith.cmpi slt, %65, %c114688 : index
        %70 = arith.andi %66, %67 : i1
        %71 = arith.andi %70, %68 : i1
        %72 = arith.andi %71, %69 : i1
        %73 = scf.if %72 -> (f16) {
          %extracted = tensor.extract %arg3[%65] : tensor<114688xf16>
          scf.yield %extracted : f16
        } else {
          scf.yield %cst_1 : f16
        }
        tensor.yield %73 : f16
      } : tensor<1x1024xf16>
      %28 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%generated_6 : tensor<1x1024xf16>) outs(%7 : tensor<1x1024xf32>) {
      ^bb0(%in: f16, %out: f32):
        %65 = arith.extf %in : f16 to f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %generated_7 = tensor.generate  {
      ^bb0(%arg10: index, %arg11: index):
        %65 = arith.cmpi ult, %arg10, %c1 : index
        %66 = arith.cmpi ult, %arg11, %c896 : index
        %67 = arith.cmpi sge, %arg11, %c0 : index
        %68 = arith.cmpi slt, %arg11, %c896 : index
        %69 = arith.andi %65, %66 : i1
        %70 = arith.andi %69, %67 : i1
        %71 = arith.andi %70, %68 : i1
        %72 = scf.if %71 -> (f16) {
          %extracted = tensor.extract %arg4[%arg11] : tensor<896xf16>
          scf.yield %extracted : f16
        } else {
          scf.yield %cst_1 : f16
        }
        tensor.yield %72 : f16
      } : tensor<1x1024xf16>
      %29 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%generated_7 : tensor<1x1024xf16>) outs(%7 : tensor<1x1024xf32>) {
      ^bb0(%in: f16, %out: f32):
        %65 = arith.extf %in : f16 to f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %30 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%gather, %2 : tensor<1x1xi64>, tensor<1x1xi64>) outs(%14 : tensor<1x1xi1>) {
      ^bb0(%in: i64, %in_11: i64, %out: i1):
        %65 = arith.cmpi sge, %in, %in_11 : i64
        linalg.yield %65 : i1
      } -> tensor<1x1xi1>
      %31 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%gather, %1 : tensor<1x1xi64>, tensor<1x1xi64>) outs(%14 : tensor<1x1xi1>) {
      ^bb0(%in: i64, %in_11: i64, %out: i1):
        %65 = arith.cmpi slt, %in, %in_11 : i64
        linalg.yield %65 : i1
      } -> tensor<1x1xi1>
      %32 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%30, %31 : tensor<1x1xi1>, tensor<1x1xi1>) outs(%30 : tensor<1x1xi1>) {
      ^bb0(%in: i1, %in_11: i1, %out: i1):
        %65 = arith.andi %in, %in_11 : i1
        linalg.yield %65 : i1
      } -> tensor<1x1xi1>
      %33 = arith.cmpi sge, %12, %c128_i32 : i32
      %34 = linalg.fill ins(%33 : i1) outs(%14 : tensor<1x1xi1>) -> tensor<1x1xi1>
      %35 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%32, %34 : tensor<1x1xi1>, tensor<1x1xi1>) outs(%32 : tensor<1x1xi1>) {
      ^bb0(%in: i1, %in_11: i1, %out: i1):
        %65 = arith.ori %in, %in_11 : i1
        linalg.yield %65 : i1
      } -> tensor<1x1xi1>
      linalg.generic {indexing_maps = [#map1], iterator_types = ["parallel", "parallel"]} ins(%35 : tensor<1x1xi1>) {
      ^bb0(%in: i1):
        cf.assert %in, "Assertion `index out of bounds: 0 <= tmp0 < 151936` failed"
        linalg.yield
      }
      %36 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%gather, %6 : tensor<1x1xi64>, tensor<1x1xi64>) outs(%gather : tensor<1x1xi64>) {
      ^bb0(%in: i64, %in_11: i64, %out: i64):
        %65 = arith.muli %in, %in_11 : i64
        linalg.yield %65 : i64
      } -> tensor<1x1xi64>
      %37 = tensor.empty() : tensor<1x1024xi64>
      %38 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<1x1024xi32>) outs(%37 : tensor<1x1024xi64>) {
      ^bb0(%in: i32, %out: i64):
        %65 = arith.extsi %in : i32 to i64
        linalg.yield %65 : i64
      } -> tensor<1x1024xi64>
      %39 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%36 : tensor<1x1xi64>) outs(%37 : tensor<1x1024xi64>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: i64, %out: i64):
        linalg.yield %in : i64
      } -> tensor<1x1024xi64>
      %40 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%38, %39 : tensor<1x1024xi64>, tensor<1x1024xi64>) outs(%38 : tensor<1x1024xi64>) {
      ^bb0(%in: i64, %in_11: i64, %out: i64):
        %65 = arith.addi %in, %in_11 : i64
        linalg.yield %65 : i64
      } -> tensor<1x1024xi64>
      %41 = arith.select %24, %40, %cst_0 : tensor<1x1024xi1>, tensor<1x1024xi64>
      %expanded_8 = tensor.expand_shape %41 [[0], [1, 2]] output_shape [1, 1024, 1] : tensor<1x1024xi64> into tensor<1x1024x1xi64>
      %gather_9 = tensor.gather %arg1[%expanded_8] gather_dims([0]) : (tensor<136134656xf16>, tensor<1x1024x1xi64>) -> tensor<1x1024xf16>
      %42 = arith.select %24, %gather_9, %cst : tensor<1x1024xi1>, tensor<1x1024xf16>
      %43 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%42 : tensor<1x1024xf16>) outs(%7 : tensor<1x1024xf32>) {
      ^bb0(%in: f16, %out: f32):
        %65 = arith.extf %in : f16 to f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %44 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%43, %27 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%43 : tensor<1x1024xf32>) {
      ^bb0(%in: f32, %in_11: f32, %out: f32):
        %65 = arith.addf %in, %in_11 : f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %45 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%44, %28 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%44 : tensor<1x1024xf32>) {
      ^bb0(%in: f32, %in_11: f32, %out: f32):
        %65 = arith.addf %in, %in_11 : f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %46 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%45, %45 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%45 : tensor<1x1024xf32>) {
      ^bb0(%in: f32, %in_11: f32, %out: f32):
        %65 = arith.mulf %in, %in_11 : f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %47 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%24, %46, %8 : tensor<1x1024xi1>, tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%46 : tensor<1x1024xf32>) {
      ^bb0(%in: i1, %in_11: f32, %in_12: f32, %out: f32):
        %65 = arith.select %in, %in_11, %in_12 : f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %48 = tensor.empty() : tensor<1024x1xf32>
      %transposed = linalg.transpose ins(%47 : tensor<1x1024xf32>) outs(%48 : tensor<1024x1xf32>) permutation = [1, 0]
      %49 = tensor.empty() : tensor<1xf32>
      %50 = linalg.fill ins(%cst_4 : f32) outs(%49 : tensor<1xf32>) -> tensor<1xf32>
      %reduced = linalg.reduce ins(%transposed : tensor<1024x1xf32>) outs(%50 : tensor<1xf32>) dimensions = [0]
        (%in: f32, %init: f32) {
          %65 = arith.addf %in, %init : f32
          linalg.yield %65 : f32
        }
      %expanded_10 = tensor.expand_shape %reduced [[0, 1]] output_shape [1, 1] : tensor<1xf32> into tensor<1x1xf32>
      %51 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_10, %5 : tensor<1x1xf32>, tensor<1x1xf32>) outs(%expanded_10 : tensor<1x1xf32>) {
      ^bb0(%in: f32, %in_11: f32, %out: f32):
        %65 = arith.divf %in, %in_11 : f32
        linalg.yield %65 : f32
      } -> tensor<1x1xf32>
      %52 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%51, %4 : tensor<1x1xf32>, tensor<1x1xf32>) outs(%51 : tensor<1x1xf32>) {
      ^bb0(%in: f32, %in_11: f32, %out: f32):
        %65 = arith.addf %in, %in_11 : f32
        linalg.yield %65 : f32
      } -> tensor<1x1xf32>
      %53 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%52 : tensor<1x1xf32>) outs(%52 : tensor<1x1xf32>) {
      ^bb0(%in: f32, %out: f32):
        %65 = math.rsqrt %in : f32
        linalg.yield %65 : f32
      } -> tensor<1x1xf32>
      %54 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%53 : tensor<1x1xf32>) outs(%7 : tensor<1x1024xf32>) attrs =  {broadcastDims = array<i64: 1>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<1x1024xf32>
      %55 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%45, %54 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%45 : tensor<1x1024xf32>) {
      ^bb0(%in: f32, %in_11: f32, %out: f32):
        %65 = arith.mulf %in, %in_11 : f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %56 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%29, %55 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%29 : tensor<1x1024xf32>) {
      ^bb0(%in: f32, %in_11: f32, %out: f32):
        %65 = arith.mulf %in, %in_11 : f32
        linalg.yield %65 : f32
      } -> tensor<1x1024xf32>
      %57 = tensor.empty() : tensor<1x1024xf16>
      %58 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%56 : tensor<1x1024xf32>) outs(%57 : tensor<1x1024xf16>) {
      ^bb0(%in: f32, %out: f16):
        %65 = arith.truncf %in : f32 to f16
        linalg.yield %65 : f16
      } -> tensor<1x1024xf16>
      %extracted_slice = tensor.extract_slice %58[0, 0] [1, 896] [1, 1] : tensor<1x1024xf16> to tensor<896xf16>
      %59 = arith.addi %22, %c896 : index
      %60 = arith.cmpi sge, %22, %c0 : index
      %61 = arith.cmpi sle, %59, %c114688 : index
      %62 = arith.andi %60, %61 : i1
      %63 = arith.andi %62, %13 : i1
      %64 = scf.if %63 -> (tensor<114688xf16>) {
        %inserted_slice = tensor.insert_slice %extracted_slice into %arg9[%22] [896] [1] : tensor<896xf16> into tensor<114688xf16>
        scf.yield %inserted_slice : tensor<114688xf16>
      } else {
        scf.yield %arg9 : tensor<114688xf16>
      }
      scf.yield %64 : tensor<114688xf16>
    }
    return %11 : tensor<114688xf16>
  }
}
