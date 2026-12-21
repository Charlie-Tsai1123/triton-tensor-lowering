module {
  func.func @softmax(
      %X: tensor<1024x4096xf32>
  ) -> tensor<1024x4096xf32> {

    %empty = tensor.empty()
        : tensor<1024x4096xf32>

    %Y = linalg.softmax
        dimension(1)
        ins(%X : tensor<1024x4096xf32>)
        outs(%empty : tensor<1024x4096xf32>)
        -> tensor<1024x4096xf32>

    return %Y : tensor<1024x4096xf32>
  }
}
