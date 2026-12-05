#map = affine_map<(d0) -> (d0)>
module {
  func.func public @triton_poi_fused_clone_transpose_view_4(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 14, 128, 64>, tts.logical_strides = array<i64: 8192, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 14, 64>, tts.logical_strides = array<i64: 114688, 896, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.grid = array<i64: 224, 1, 1>, tts.pending_arg_to_tensor} {
    %c8192_i32 = arith.constant 8192 : i32
    %c896_i32 = arith.constant 896 : i32
    %c14_i32 = arith.constant 14 : i32
    %c64_i32 = arith.constant 64 : i32
    %c512_i32 = arith.constant 512 : i32
    %0 = builtin.unrealized_conversion_cast %arg1 : !tt.ptr<f16> to tensor<114688xf16> {tts.arg_to_tensor_bridge}
    %1 = tensor.empty() : tensor<512xi32>
    %2 = linalg.fill ins(%c8192_i32 : i32) outs(%1 : tensor<512xi32>) -> tensor<512xi32>
    %3 = linalg.fill ins(%c896_i32 : i32) outs(%1 : tensor<512xi32>) -> tensor<512xi32>
    %4 = linalg.fill ins(%c14_i32 : i32) outs(%1 : tensor<512xi32>) -> tensor<512xi32>
    %5 = linalg.fill ins(%c64_i32 : i32) outs(%1 : tensor<512xi32>) -> tensor<512xi32>
    %6 = scf.forall (%arg3) in (224) shared_outs(%arg4 = %0) -> (tensor<114688xf16>) {
      %7 = arith.index_cast %arg3 : index to i32
      %8 = arith.muli %7, %c512_i32 : i32
      %9 = arith.index_cast %8 : i32 to index
      %10 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%1 : tensor<512xi32>) {
      ^bb0(%out: i32):
        %22 = linalg.index 0 : index
        %23 = arith.index_cast %22 : index to i32
        linalg.yield %23 : i32
      } -> tensor<512xi32>
      %11 = linalg.fill ins(%8 : i32) outs(%1 : tensor<512xi32>) -> tensor<512xi32>
      %12 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%11, %10 : tensor<512xi32>, tensor<512xi32>) outs(%11 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.addi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%12, %5 : tensor<512xi32>, tensor<512xi32>) outs(%12 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.remsi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%12, %5 : tensor<512xi32>, tensor<512xi32>) outs(%12 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.divsi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%14, %4 : tensor<512xi32>, tensor<512xi32>) outs(%14 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.remsi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %16 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%12, %3 : tensor<512xi32>, tensor<512xi32>) outs(%12 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.divsi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %5 : tensor<512xi32>, tensor<512xi32>) outs(%16 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.muli %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%13, %17 : tensor<512xi32>, tensor<512xi32>) outs(%13 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.addi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%15, %2 : tensor<512xi32>, tensor<512xi32>) outs(%15 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.muli %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %20 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%18, %19 : tensor<512xi32>, tensor<512xi32>) outs(%18 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.addi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %21 = tts.gather %arg0[%20] : (<f16>, tensor<512xi32>) -> tensor<512xf16>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %21 into %arg4[%9] [512] [1] : tensor<512xf16> into tensor<114688xf16>
      }
    }
    return %6 : tensor<114688xf16>
  }
}
