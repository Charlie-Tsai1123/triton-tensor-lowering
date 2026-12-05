module {
  func.func public @triton_poi_fused_clone_transpose_view_4(%arg0: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 14, 128, 64>, tts.logical_strides = array<i64: 8192, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 14, 64>, tts.logical_strides = array<i64: 114688, 896, 64, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.grid = array<i64: 224, 1, 1>} {
    %expanded = tensor.expand_shape %arg0 [[0, 1, 2]] output_shape [14, 128, 64] : tensor<114688xf16> into tensor<14x128x64xf16>
    %0 = tensor.empty() : tensor<128x14x64xf16>
    %transposed = linalg.transpose ins(%expanded : tensor<14x128x64xf16>) outs(%0 : tensor<128x14x64xf16>) permutation = [1, 0, 2]
    %collapsed = tensor.collapse_shape %transposed [[0, 1, 2]] : tensor<128x14x64xf16> into tensor<114688xf16>
    return %collapsed : tensor<114688xf16>
  }
}
