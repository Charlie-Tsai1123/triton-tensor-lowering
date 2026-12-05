module {
  func.func @qwen_case04_broadcast(%arg0: tensor<16384xf16>, %arg1: tensor<114688xf16>, %arg2: i32) -> tensor<114688xf16> {
    %expanded = tensor.expand_shape %arg0 [[0, 1, 2]] output_shape [128, 2, 64] : tensor<16384xf16> into tensor<128x2x64xf16>
    %0 = tensor.empty() : tensor<2x128x64xf16>
    %transposed = linalg.transpose ins(%expanded : tensor<128x2x64xf16>) outs(%0 : tensor<2x128x64xf16>) permutation = [1, 0, 2]
    %1 = tensor.empty() : tensor<2x7x128x64xf16>
    %broadcasted = linalg.broadcast ins(%transposed : tensor<2x128x64xf16>) outs(%1 : tensor<2x7x128x64xf16>) dimensions = [1]
    %collapsed = tensor.collapse_shape %broadcasted [[0, 1, 2, 3]] : tensor<2x7x128x64xf16> into tensor<114688xf16>
    return %collapsed : tensor<114688xf16>
  }
}
