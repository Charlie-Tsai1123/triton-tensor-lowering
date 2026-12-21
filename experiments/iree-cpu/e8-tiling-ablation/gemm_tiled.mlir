module {
  func.func @gemm(
      %A: tensor<1024x1024xf32>,
      %B: tensor<1024x1024xf32>
  ) -> tensor<1024x1024xf32> {

    %C = flow.dispatch.workgroups(%A, %B)
        : (tensor<1024x1024xf32>,
           tensor<1024x1024xf32>)
        -> tensor<1024x1024xf32> =
        (
          %a: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x1024xf32>>,
          %b: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x1024xf32>>,
          %c: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x1024xf32>>
        ) {

      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c128 = arith.constant 128 : index
      %zero = arith.constant 0.0 : f32

      %pid_m = flow.dispatch.workgroup.id[0] : index
      %pid_n = flow.dispatch.workgroup.id[1] : index

      %m = arith.muli %pid_m, %c32 : index
      %n = arith.muli %pid_n, %c128 : index

      %empty = tensor.empty() : tensor<32x128xf32>

      %init = linalg.fill
          ins(%zero : f32)
          outs(%empty : tensor<32x128xf32>)
          -> tensor<32x128xf32>

      %acc = scf.for %ki = %c0 to %c32 step %c1
          iter_args(%prev = %init)
          -> (tensor<32x128xf32>) {

        %k = arith.muli %ki, %c32 : index

        %at = iree_tensor_ext.dispatch.tensor.load %a,
            offsets = [%m, %k],
            sizes = [32, 32],
            strides = [1, 1]
            : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x1024xf32>>
            -> tensor<32x32xf32>

        %bt = iree_tensor_ext.dispatch.tensor.load %b,
            offsets = [%k, %n],
            sizes = [32, 128],
            strides = [1, 1]
            : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x1024xf32>>
            -> tensor<32x128xf32>

        %next = linalg.matmul
            ins(%at, %bt :
                tensor<32x32xf32>,
                tensor<32x128xf32>)
            outs(%prev : tensor<32x128xf32>)
            -> tensor<32x128xf32>

        scf.yield %next : tensor<32x128xf32>
      }

      iree_tensor_ext.dispatch.tensor.store %acc, %c,
          offsets = [%m, %n],
          sizes = [32, 128],
          strides = [1, 1]
          : tensor<32x128xf32>
          -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x1024xf32>>

      flow.return

    } count() -> (index, index, index) {

      %x = arith.constant 32 : index
      %y = arith.constant 8 : index
      %z = arith.constant 1 : index

      flow.return %x, %y, %z : index, index, index
    }

    return %C : tensor<1024x1024xf32>
  }
}
