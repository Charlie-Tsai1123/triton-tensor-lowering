module {
  func.func @gemm(
      %A: tensor<1024x1024xf32>,
      %B: tensor<1024x1024xf32>
  ) -> tensor<1024x1024xf32> {

    %zero = arith.constant 0.0 : f32

    %empty = tensor.empty()
        : tensor<1024x1024xf32>

    %init = linalg.fill
        ins(%zero : f32)
        outs(%empty : tensor<1024x1024xf32>)
        -> tensor<1024x1024xf32>

    %C = linalg.matmul
        ins(%A, %B :
            tensor<1024x1024xf32>,
            tensor<1024x1024xf32>)
        outs(%init : tensor<1024x1024xf32>)
        -> tensor<1024x1024xf32>

    return %C : tensor<1024x1024xf32>
  }
}
