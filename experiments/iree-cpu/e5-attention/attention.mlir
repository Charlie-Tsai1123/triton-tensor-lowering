module {
  func.func @attention(
      %Q: tensor<1x1024x64xf32>,
      %K: tensor<1x1024x64xf32>,
      %V: tensor<1x1024x64xf32>
  ) -> tensor<1x1024x64xf32> {

    %scale = arith.constant 0.125 : f32

    %empty = tensor.empty()
        : tensor<1x1024x64xf32>

    %O = iree_linalg_ext.attention
      <{indexing_maps = [
        affine_map<(b,m,d,n,v) -> (b,m,d)>,
        affine_map<(b,m,d,n,v) -> (b,n,d)>,
        affine_map<(b,m,d,n,v) -> (b,n,v)>,
        affine_map<(b,m,d,n,v) -> ()>,
        affine_map<(b,m,d,n,v) -> (b,m,v)>
      ]}>
      ins(%Q, %K, %V, %scale :
          tensor<1x1024x64xf32>,
          tensor<1x1024x64xf32>,
          tensor<1x1024x64xf32>,
          f32)
      outs(%empty : tensor<1x1024x64xf32>) {
        ^bb0(%score: f32):
          iree_linalg_ext.yield %score : f32
      } -> tensor<1x1024x64xf32>

    return %O : tensor<1x1024x64xf32>
  }
}
