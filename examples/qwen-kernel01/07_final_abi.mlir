#map = affine_map<(d0) -> (d0)>
module {
  func.func public @triton_poi_fused_clone_transpose_view_4(%arg0: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 14, 128, 64>, tts.logical_strides = array<i64: 8192, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 14, 64>, tts.logical_strides = array<i64: 114688, 896, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.grid = array<i64: 224, 1, 1>} {
    %c8192_i32 = arith.constant 8192 : i32
    %c896_i32 = arith.constant 896 : i32
    %c14_i32 = arith.constant 14 : i32
    %c64_i32 = arith.constant 64 : i32
    %c512_i32 = arith.constant 512 : i32
    %0 = tensor.empty() : tensor<512xi32>
    %1 = linalg.fill ins(%c8192_i32 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
    %2 = linalg.fill ins(%c896_i32 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
    %3 = linalg.fill ins(%c14_i32 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
    %4 = linalg.fill ins(%c64_i32 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
    %5 = scf.forall (%arg3) in (224) shared_outs(%arg4 = %arg1) -> (tensor<114688xf16>) {
      %6 = arith.index_cast %arg3 : index to i32
      %7 = arith.muli %6, %c512_i32 : i32
      %8 = arith.index_cast %7 : i32 to index
      %9 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<512xi32>) {
      ^bb0(%out: i32):
        %20 = linalg.index 0 : index
        %21 = arith.index_cast %20 : index to i32
        linalg.yield %21 : i32
      } -> tensor<512xi32>
      %10 = linalg.fill ins(%7 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
      %11 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%10, %9 : tensor<512xi32>, tensor<512xi32>) outs(%10 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.addi %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %12 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%11, %4 : tensor<512xi32>, tensor<512xi32>) outs(%11 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.remsi %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%11, %4 : tensor<512xi32>, tensor<512xi32>) outs(%11 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.divsi %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%13, %3 : tensor<512xi32>, tensor<512xi32>) outs(%13 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.remsi %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%11, %2 : tensor<512xi32>, tensor<512xi32>) outs(%11 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.divsi %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %16 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%15, %4 : tensor<512xi32>, tensor<512xi32>) outs(%15 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.muli %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%12, %16 : tensor<512xi32>, tensor<512xi32>) outs(%12 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.addi %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%14, %1 : tensor<512xi32>, tensor<512xi32>) outs(%14 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.muli %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%17, %18 : tensor<512xi32>, tensor<512xi32>) outs(%17 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %20 = arith.addi %in, %in_0 : i32
        linalg.yield %20 : i32
      } -> tensor<512xi32>
      %expanded = tensor.expand_shape %19 [[0, 1]] output_shape [512, 1] : tensor<512xi32> into tensor<512x1xi32>
      %gather = tensor.gather %arg0[%expanded] gather_dims([0]) : (tensor<114688xf16>, tensor<512x1xi32>) -> tensor<512xf16>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %gather into %arg4[%8] [512] [1] : tensor<512xf16> into tensor<114688xf16>
      }
    }
    return %5 : tensor<114688xf16>
  }
}
