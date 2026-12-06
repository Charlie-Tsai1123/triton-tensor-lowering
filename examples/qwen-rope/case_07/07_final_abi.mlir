#map = affine_map<(d0) -> (d0)>
module {
  tt.func public @triton_poi_fused__to_copy_add_bmm_cat_clone_expand_mul_neg_slice_transpose_unsqueeze_view_1(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 32>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 32>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 128>, tts.logical_strides = array<i64: 128, 1>, tts.parent_shape = array<i64: 16384>, tts.parent_strides = array<i64: 1>}, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 14, 128, 64>, tts.logical_strides = array<i64: 114688, 8192, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 2, 7, 128, 64>, tts.logical_strides = array<i64: 114688, 57344, 8192, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.grid = array<i64: 112, 1, 1>, tts.assume_disjoint_args} {
    %c1024_i32 = arith.constant 1024 : i32
    %c896_i32 = arith.constant 896 : i32
    %c64_i32 = arith.constant 64 : i32
    %c14_i32 = arith.constant 14 : i32
    %c128_i32 = arith.constant 128 : i32
    %c57344_i32 = arith.constant 57344 : i32
    %c32_i32 = arith.constant 32 : i32
    %c32_i64 = arith.constant 32 : i64
    %c-32_i32 = arith.constant -32 : i32
    %cst = arith.constant 0.000000e+00 : f16
    %c32 = arith.constant 32 : index
    %c8192_i32 = arith.constant 8192 : i32
    %0 = tensor.empty() : tensor<1024xi32>
    %1 = linalg.fill ins(%c8192_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %2 = linalg.fill ins(%c-32_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %3 = tensor.empty() : tensor<1024xi64>
    %4 = linalg.fill ins(%c32_i64 : i64) outs(%3 : tensor<1024xi64>) -> tensor<1024xi64>
    %5 = linalg.fill ins(%c32_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %6 = linalg.fill ins(%c57344_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %7 = linalg.fill ins(%c128_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %8 = linalg.fill ins(%c14_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %9 = linalg.fill ins(%c64_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %10 = linalg.fill ins(%c896_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %11 = tt.get_program_id x : i32
    %12 = arith.muli %11, %c1024_i32 : i32
    %13 = arith.index_cast %12 : i32 to index
    %14 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<1024xi32>) {
    ^bb0(%out: i32):
      %83 = linalg.index 0 : index
      %84 = arith.index_cast %83 : index to i32
      linalg.yield %84 : i32
    } -> tensor<1024xi32>
    %15 = linalg.fill ins(%12 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %16 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%15, %14 : tensor<1024xi32>, tensor<1024xi32>) outs(%15 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %10 : tensor<1024xi32>, tensor<1024xi32>) outs(%16 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.divsi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %9 : tensor<1024xi32>, tensor<1024xi32>) outs(%16 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.remsi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %9 : tensor<1024xi32>, tensor<1024xi32>) outs(%16 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.divsi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %20 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%19, %8 : tensor<1024xi32>, tensor<1024xi32>) outs(%19 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.remsi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %21 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%19, %7 : tensor<1024xi32>, tensor<1024xi32>) outs(%19 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.remsi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %22 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %6 : tensor<1024xi32>, tensor<1024xi32>) outs(%16 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.divsi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %23 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%13], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %24 = "tts.load"(%23) <{operandSegmentSizes = array<i32: 1, 0, 0>, static_mask_dims = array<i64>}> : (tensor<1024x!tt.ptr<f16>>) -> tensor<1024xf16>
    %25 = tensor.empty() : tensor<1024xf32>
    %26 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%24 : tensor<1024xf16>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %83 = arith.extf %in : f16 to f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %27 = tts.make_tptr %arg1 to sizes: [1024], strides: [1], offsets: [%13], shape: [%c32], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
    %28 = "tts.load"(%27) <{operandSegmentSizes = array<i32: 1, 0, 0>, static_mask_dims = array<i64>}> : (tensor<1024x!tt.ptr<f32>>) -> tensor<1024xf32>
    %29 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%22, %9 : tensor<1024xi32>, tensor<1024xi32>) outs(%22 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.muli %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %30 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%18, %29 : tensor<1024xi32>, tensor<1024xi32>) outs(%18 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %31 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%21, %7 : tensor<1024xi32>, tensor<1024xi32>) outs(%21 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.muli %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %32 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%30, %31 : tensor<1024xi32>, tensor<1024xi32>) outs(%30 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %33 = tts.gather %arg2[%32] : (<f16>, tensor<1024xi32>) -> tensor<1024xf16>
    %34 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%33 : tensor<1024xf16>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %83 = arith.extf %in : f16 to f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %35 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%17 : tensor<1024xi32>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: i32, %out: f32):
      %83 = arith.sitofp %in : i32 to f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %36 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%28, %35 : tensor<1024xf32>, tensor<1024xf32>) outs(%28 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %83 = arith.mulf %in, %in_0 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %37 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%36 : tensor<1024xf32>) outs(%36 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %83 = math.cos %in : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %38 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%26, %37 : tensor<1024xf32>, tensor<1024xf32>) outs(%26 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %83 = arith.mulf %in, %in_0 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %39 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%18 : tensor<1024xi32>) outs(%3 : tensor<1024xi64>) {
    ^bb0(%in: i32, %out: i64):
      %83 = arith.extsi %in : i32 to i64
      linalg.yield %83 : i64
    } -> tensor<1024xi64>
    %40 = tensor.empty() : tensor<1024xi1>
    %41 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%39, %4 : tensor<1024xi64>, tensor<1024xi64>) outs(%40 : tensor<1024xi1>) {
    ^bb0(%in: i64, %in_0: i64, %out: i1):
      %83 = arith.cmpi slt, %in, %in_0 : i64
      linalg.yield %83 : i1
    } -> tensor<1024xi1>
    %42 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%19, %9 : tensor<1024xi32>, tensor<1024xi32>) outs(%19 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.muli %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %43 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%42, %5 : tensor<1024xi32>, tensor<1024xi32>) outs(%42 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %44 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%43, %18 : tensor<1024xi32>, tensor<1024xi32>) outs(%43 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %45 = tts.gather %arg0[%44] mask = %41 default = %cst : (<f16>, tensor<1024xi32>) -> tensor<1024xf16>
    %46 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%45 : tensor<1024xf16>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %83 = arith.extf %in : f16 to f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %47 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%46 : tensor<1024xf32>) outs(%46 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %83 = arith.negf %in : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %48 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%39, %4 : tensor<1024xi64>, tensor<1024xi64>) outs(%40 : tensor<1024xi1>) {
    ^bb0(%in: i64, %in_0: i64, %out: i1):
      %83 = arith.cmpi sge, %in, %in_0 : i64
      linalg.yield %83 : i1
    } -> tensor<1024xi1>
    %49 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%18, %2 : tensor<1024xi32>, tensor<1024xi32>) outs(%18 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %50 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%42, %49 : tensor<1024xi32>, tensor<1024xi32>) outs(%42 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %51 = tts.gather %arg0[%50] mask = %48 default = %cst : (<f16>, tensor<1024xi32>) -> tensor<1024xf16>
    %52 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%51 : tensor<1024xf16>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %83 = arith.extf %in : f16 to f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %53 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%41, %47, %52 : tensor<1024xi1>, tensor<1024xf32>, tensor<1024xf32>) outs(%47 : tensor<1024xf32>) {
    ^bb0(%in: i1, %in_0: f32, %in_1: f32, %out: f32):
      %83 = arith.select %in, %in_0, %in_1 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %54 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%36 : tensor<1024xf32>) outs(%36 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %83 = math.sin %in : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %55 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%53, %54 : tensor<1024xf32>, tensor<1024xf32>) outs(%53 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %83 = arith.mulf %in, %in_0 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %56 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%38, %55 : tensor<1024xf32>, tensor<1024xf32>) outs(%38 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %83 = arith.addf %in, %in_0 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %57 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%21 : tensor<1024xi32>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: i32, %out: f32):
      %83 = arith.sitofp %in : i32 to f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %58 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%28, %57 : tensor<1024xf32>, tensor<1024xf32>) outs(%28 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %83 = arith.mulf %in, %in_0 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %59 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%58 : tensor<1024xf32>) outs(%58 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %83 = math.cos %in : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %60 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%34, %59 : tensor<1024xf32>, tensor<1024xf32>) outs(%34 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %83 = arith.mulf %in, %in_0 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %61 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%29, %5 : tensor<1024xi32>, tensor<1024xi32>) outs(%29 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %62 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%61, %31 : tensor<1024xi32>, tensor<1024xi32>) outs(%61 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %63 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%62, %18 : tensor<1024xi32>, tensor<1024xi32>) outs(%62 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %64 = tts.gather %arg2[%63] mask = %41 default = %cst : (<f16>, tensor<1024xi32>) -> tensor<1024xf16>
    %65 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%64 : tensor<1024xf16>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %83 = arith.extf %in : f16 to f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %66 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%65 : tensor<1024xf32>) outs(%65 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %83 = arith.negf %in : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %67 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%29, %31 : tensor<1024xi32>, tensor<1024xi32>) outs(%29 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %68 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%67, %49 : tensor<1024xi32>, tensor<1024xi32>) outs(%67 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %69 = tts.gather %arg2[%68] mask = %48 default = %cst : (<f16>, tensor<1024xi32>) -> tensor<1024xf16>
    %70 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%69 : tensor<1024xf16>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %83 = arith.extf %in : f16 to f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %71 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%41, %66, %70 : tensor<1024xi1>, tensor<1024xf32>, tensor<1024xf32>) outs(%66 : tensor<1024xf32>) {
    ^bb0(%in: i1, %in_0: f32, %in_1: f32, %out: f32):
      %83 = arith.select %in, %in_0, %in_1 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %72 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%58 : tensor<1024xf32>) outs(%58 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %83 = math.sin %in : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %73 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%71, %72 : tensor<1024xf32>, tensor<1024xf32>) outs(%71 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %83 = arith.mulf %in, %in_0 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %74 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%60, %73 : tensor<1024xf32>, tensor<1024xf32>) outs(%60 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %83 = arith.addf %in, %in_0 : f32
      linalg.yield %83 : f32
    } -> tensor<1024xf32>
    %75 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%17, %9 : tensor<1024xi32>, tensor<1024xi32>) outs(%17 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.muli %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %76 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%18, %75 : tensor<1024xi32>, tensor<1024xi32>) outs(%18 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %77 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%20, %1 : tensor<1024xi32>, tensor<1024xi32>) outs(%20 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.muli %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %78 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%76, %77 : tensor<1024xi32>, tensor<1024xi32>) outs(%76 : tensor<1024xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %83 = arith.addi %in, %in_0 : i32
      linalg.yield %83 : i32
    } -> tensor<1024xi32>
    %79 = tensor.empty() : tensor<1024xf16>
    %80 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%56 : tensor<1024xf32>) outs(%79 : tensor<1024xf16>) {
    ^bb0(%in: f32, %out: f16):
      %83 = arith.truncf %in : f32 to f16
      linalg.yield %83 : f16
    } -> tensor<1024xf16>
    tts.scatter %80 into %arg3[%78] : tensor<1024xf16> into (<f16>, tensor<1024xi32>)
    %81 = tts.make_tptr %arg4 to sizes: [1024], strides: [1], offsets: [%13], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %82 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%74 : tensor<1024xf32>) outs(%79 : tensor<1024xf16>) {
    ^bb0(%in: f32, %out: f16):
      %83 = arith.truncf %in : f32 to f16
      linalg.yield %83 : f16
    } -> tensor<1024xf16>
    "tts.store"(%81, %82) <{static_mask_dims = array<i64>}> : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>) -> ()
    tt.return
  }
}
