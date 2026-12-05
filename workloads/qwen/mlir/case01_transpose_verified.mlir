module {
  func.func @qwen_case01_transpose(%arg0: tensor<114688xf16>, %arg1: tensor<114688xf16>, %arg2: i32) -> tensor<114688xf16> {
    %expanded = tensor.expand_shape %arg0 [[0, 1, 2]] output_shape [14, 128, 64] : tensor<114688xf16> into tensor<14x128x64xf16>
    %0 = tensor.empty() : tensor<128x14x64xf16>
    %transposed = linalg.transpose ins(%expanded : tensor<14x128x64xf16>) outs(%0 : tensor<128x14x64xf16>) permutation = [1, 0, 2]
    %collapsed = tensor.collapse_shape %transposed [[0, 1, 2]] : tensor<128x14x64xf16> into tensor<114688xf16>
    return %collapsed : tensor<114688xf16>
  }
}
