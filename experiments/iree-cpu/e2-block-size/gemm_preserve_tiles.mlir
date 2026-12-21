#id = affine_map<(d0, d1) -> (d0, d1)>

module {
  func.func @matmul_kernel(
      %A: tensor<1024x1024xf32>,
      %B: tensor<1024x1024xf32>
  ) -> tensor<1024x1024xf32> {

    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %zero = arith.constant 0.0 : f32

    %empty = tensor.empty() : tensor<1024x1024xf32>

    %result = scf.forall (%pm, %pn) in (32, 8)
        shared_outs(%out = %empty)
        -> (tensor<1024x1024xf32>) {

      %m = arith.muli %pm, %c32 : index
      %n = arith.muli %pn, %c128 : index

      %tile_empty = tensor.empty() : tensor<32x128xf32>

      %init = linalg.fill
          ins(%zero : f32)
          outs(%tile_empty : tensor<32x128xf32>)
          -> tensor<32x128xf32>

      %acc = scf.for %k = %c0 to %c32 step %c1
          iter_args(%prev = %init)
          -> (tensor<32x128xf32>) {

        %kk = arith.muli %k, %c32 : index

        %a = tensor.extract_slice
            %A[%m, %kk] [32, 32] [1, 1]
            : tensor<1024x1024xf32>
            to tensor<32x32xf32>

        %b = tensor.extract_slice
            %B[%kk, %n] [32, 128] [1, 1]
            : tensor<1024x1024xf32>
            to tensor<32x128xf32>

        %partial = linalg.matmul
            ins(%a, %b : tensor<32x32xf32>,
                         tensor<32x128xf32>)
            outs(%init : tensor<32x128xf32>)
            -> tensor<32x128xf32>

        %next = linalg.generic {
            indexing_maps = [#id, #id, #id],
            iterator_types = ["parallel", "parallel"]
        } ins(%prev, %partial :
            tensor<32x128xf32>, tensor<32x128xf32>)
          outs(%prev : tensor<32x128xf32>) {
          ^bb0(%x: f32, %y: f32, %z: f32):
            %sum = arith.addf %x, %y : f32
            linalg.yield %sum : f32
        } -> tensor<32x128xf32>

        scf.yield %next : tensor<32x128xf32>
      }

      scf.forall.in_parallel {
        tensor.parallel_insert_slice
            %acc into %out[%m, %n] [32, 128] [1, 1]
            : tensor<32x128xf32>
            into tensor<1024x1024xf32>
      }
    }

    return %result : tensor<1024x1024xf32>
  }
}
