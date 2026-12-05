#map = affine_map<(d0) -> (d0)>
module {
  func.func public @triton_poi_fused_clone_transpose_view_4(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 14, 128, 64>, tts.logical_strides = array<i64: 8192, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 14, 64>, tts.logical_strides = array<i64: 114688, 896, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.grid = array<i64: 224, 1, 1>, tts.pending_arg_to_tensor} {
    %0 = builtin.unrealized_conversion_cast %arg0 : !tt.ptr<f16> to tensor<114688xf16> {tts.arg_to_tensor_bridge}
    %c8192_i32 = arith.constant 8192 : i32
    %c896_i32 = arith.constant 896 : i32
    %c14_i32 = arith.constant 14 : i32
    %c64_i32 = arith.constant 64 : i32
    %c512_i32 = arith.constant 512 : i32
    %1 = builtin.unrealized_conversion_cast %arg1 : !tt.ptr<f16> to tensor<114688xf16> {tts.arg_to_tensor_bridge}
    %2 = tensor.empty() : tensor<512xi32>
    %3 = linalg.fill ins(%c8192_i32 : i32) outs(%2 : tensor<512xi32>) -> tensor<512xi32>
    %4 = linalg.fill ins(%c896_i32 : i32) outs(%2 : tensor<512xi32>) -> tensor<512xi32>
    %5 = linalg.fill ins(%c14_i32 : i32) outs(%2 : tensor<512xi32>) -> tensor<512xi32>
    %6 = linalg.fill ins(%c64_i32 : i32) outs(%2 : tensor<512xi32>) -> tensor<512xi32>
    %7 = scf.forall (%arg3) in (224) shared_outs(%arg4 = %1) -> (tensor<114688xf16>) {
      %8 = arith.index_cast %arg3 : index to i32
      %9 = arith.muli %8, %c512_i32 : i32
      %10 = arith.index_cast %9 : i32 to index
      %11 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%2 : tensor<512xi32>) {
      ^bb0(%out: i32):
        %22 = linalg.index 0 : index
        %23 = arith.index_cast %22 : index to i32
        linalg.yield %23 : i32
      } -> tensor<512xi32>
      %12 = linalg.fill ins(%9 : i32) outs(%2 : tensor<512xi32>) -> tensor<512xi32>
      %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%12, %11 : tensor<512xi32>, tensor<512xi32>) outs(%12 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.addi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%13, %6 : tensor<512xi32>, tensor<512xi32>) outs(%13 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.remsi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%13, %6 : tensor<512xi32>, tensor<512xi32>) outs(%13 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.divsi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %16 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%15, %5 : tensor<512xi32>, tensor<512xi32>) outs(%15 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.remsi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%13, %4 : tensor<512xi32>, tensor<512xi32>) outs(%13 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.divsi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%17, %6 : tensor<512xi32>, tensor<512xi32>) outs(%17 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.muli %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%14, %18 : tensor<512xi32>, tensor<512xi32>) outs(%14 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.addi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %20 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %3 : tensor<512xi32>, tensor<512xi32>) outs(%16 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.muli %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %21 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%19, %20 : tensor<512xi32>, tensor<512xi32>) outs(%19 : tensor<512xi32>) {
      ^bb0(%in: i32, %in_0: i32, %out: i32):
        %22 = arith.addi %in, %in_0 : i32
        linalg.yield %22 : i32
      } -> tensor<512xi32>
      %expanded = tensor.expand_shape %21 [[0, 1]] output_shape [512, 1] : tensor<512xi32> into tensor<512x1xi32>
      %gather = tensor.gather %0[%expanded] gather_dims([0]) : (tensor<114688xf16>, tensor<512x1xi32>) -> tensor<512xf16>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %gather into %arg4[%10] [512] [1] : tensor<512xf16> into tensor<114688xf16>
      }
    }
    return %7 : tensor<114688xf16>
  }
}
