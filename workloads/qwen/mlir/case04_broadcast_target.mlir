module {
  func.func @qwen_case04_broadcast(
      %input: tensor<16384xf16>,
      %output: tensor<114688xf16>,
      %xnumel: i32
  ) -> tensor<114688xf16> {

    // [16384] -> [128, 2, 64]
    %expanded = tensor.expand_shape %input [[0, 1, 2]]
        output_shape [128, 2, 64]
        : tensor<16384xf16>
          into tensor<128x2x64xf16>

    // [128, 2, 64] -> [2, 128, 64]
    %empty_transpose = tensor.empty()
        : tensor<2x128x64xf16>

    %transposed = linalg.transpose
        ins(%expanded : tensor<128x2x64xf16>)
        outs(%empty_transpose : tensor<2x128x64xf16>)
        permutation = [1, 0, 2]

    // [2, 128, 64] -> [2, 7, 128, 64]
    %empty_broadcast = tensor.empty()
        : tensor<2x7x128x64xf16>

    %broadcasted = linalg.broadcast
        ins(%transposed : tensor<2x128x64xf16>)
        outs(%empty_broadcast : tensor<2x7x128x64xf16>)
        dimensions = [1]

    // [2, 7, 128, 64] -> [114688]
    %result = tensor.collapse_shape %broadcasted
        [[0, 1, 2, 3]]
        : tensor<2x7x128x64xf16>
          into tensor<114688xf16>

    return %result : tensor<114688xf16>
  }
}
