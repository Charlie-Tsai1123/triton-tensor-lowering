module {
  func.func @qwen_case01_transpose(
      %input: tensor<114688xf16>,
      %output: tensor<114688xf16>,
      %xnumel: i32
  ) -> tensor<114688xf16> {

    // Step 1: Restore the logical input shape.
    %expanded = tensor.expand_shape %input [[0, 1, 2]]
        output_shape [14, 128, 64]
        : tensor<114688xf16>
          into tensor<14x128x64xf16>

    // Step 2: Allocate the destination tensor.
    %empty = tensor.empty()
        : tensor<128x14x64xf16>

    // Step 3: Reorder dimensions [14,128,64] -> [128,14,64].
    %transposed = linalg.transpose
        ins(%expanded : tensor<14x128x64xf16>)
        outs(%empty : tensor<128x14x64xf16>)
        permutation = [1, 0, 2]

    // Step 4: Flatten the result.
    %result = tensor.collapse_shape %transposed [[0, 1, 2]]
        : tensor<128x14x64xf16>
          into tensor<114688xf16>

    return %result : tensor<114688xf16>
  }
}
