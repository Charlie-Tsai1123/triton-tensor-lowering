#map = affine_map<(d0) -> (d0)>
module {
  tt.func public @triton_poi_fused_clone_transpose_view_4(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 14, 128, 64>, tts.logical_strides = array<i64: 8192, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 14, 64>, tts.logical_strides = array<i64: 114688, 896, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.grid = array<i64: 224, 1, 1>} {
    %c512_i32 = arith.constant 512 : i32
    %c64_i32 = arith.constant 64 : i32
    %c14_i32 = arith.constant 14 : i32
    %c896_i32 = arith.constant 896 : i32
    %c8192_i32 = arith.constant 8192 : i32
    %0 = tensor.empty() : tensor<512xi32>
    %1 = linalg.fill ins(%c8192_i32 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
    %2 = tensor.empty() : tensor<512xi32>
    %3 = linalg.fill ins(%c896_i32 : i32) outs(%2 : tensor<512xi32>) -> tensor<512xi32>
    %4 = tensor.empty() : tensor<512xi32>
    %5 = linalg.fill ins(%c14_i32 : i32) outs(%4 : tensor<512xi32>) -> tensor<512xi32>
    %6 = tensor.empty() : tensor<512xi32>
    %7 = linalg.fill ins(%c64_i32 : i32) outs(%6 : tensor<512xi32>) -> tensor<512xi32>
    %8 = tt.get_program_id x : i32
    %9 = arith.muli %8, %c512_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = tensor.empty() : tensor<512xi32>
    %12 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%11 : tensor<512xi32>) {
    ^bb0(%out: i32):
      %26 = linalg.index 0 : index
      %27 = arith.index_cast %26 : index to i32
      linalg.yield %27 : i32
    } -> tensor<512xi32>
    %13 = tensor.empty() : tensor<512xi32>
    %14 = linalg.fill ins(%9 : i32) outs(%13 : tensor<512xi32>) -> tensor<512xi32>
    %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%14, %12 : tensor<512xi32>, tensor<512xi32>) outs(%14 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.addi %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %16 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%15, %7 : tensor<512xi32>, tensor<512xi32>) outs(%15 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.remsi %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%15, %7 : tensor<512xi32>, tensor<512xi32>) outs(%15 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.divsi %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%17, %5 : tensor<512xi32>, tensor<512xi32>) outs(%17 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.remsi %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%15, %3 : tensor<512xi32>, tensor<512xi32>) outs(%15 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.divsi %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %20 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%19, %7 : tensor<512xi32>, tensor<512xi32>) outs(%19 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.muli %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %21 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %20 : tensor<512xi32>, tensor<512xi32>) outs(%16 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.addi %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %22 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%18, %1 : tensor<512xi32>, tensor<512xi32>) outs(%18 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.muli %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %23 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%21, %22 : tensor<512xi32>, tensor<512xi32>) outs(%21 : tensor<512xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %26 = arith.addi %in, %in_0 : i32
      linalg.yield %26 : i32
    } -> tensor<512xi32>
    %24 = tts.gather %arg0[%23] : (<f16>, tensor<512xi32>) -> tensor<512xf16>
    %25 = tts.make_tptr %arg1 to sizes: [512], strides: [1], offsets: [%10], shape: [0], order: [] : <f16> to tensor<512x!tt.ptr<f16>>
    "tts.store"(%25, %24) <{static_mask_dims = array<i64>}> : (tensor<512x!tt.ptr<f16>>, tensor<512xf16>) -> ()
    tt.return
  }
}
