module {
  func.func @matmul_kernel(
      %A: tensor<1024x1024xf32>,
      %B: tensor<1024x1024xf32>
  ) -> tensor<1024x1024xf32> {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<1024x1024xf32>

    %8 = linalg.fill
        ins(%zero : f32)
        outs(%empty : tensor<1024x1024xf32>)
        -> tensor<1024x1024xf32>

    %9 = linalg.matmul
        ins(%A, %B : tensor<1024x1024xf32>,
                     tensor<1024x1024xf32>)
        outs(%8 : tensor<1024x1024xf32>)
        -> tensor<1024x1024xf32>

    return %9 : tensor<1024x1024xf32>
  }
}
