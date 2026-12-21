#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1) -> (d0, d1)>
#map5 = affine_map<(d0, d1) -> (d0, 0)>
#map6 = affine_map<(d0, d1) -> (0, d1)>
"builtin.module"() ({
  "tt.func"() <{arg_attrs = [{tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, {tt.divisibility = 16 : i32}, {tt.divisibility = 16 : i32}, {tt.divisibility = 16 : i32}, {tt.divisibility = 16 : i32}, {tt.divisibility = 16 : i32}, {tt.divisibility = 16 : i32}], function_type = (!tt.ptr<i8>, !tt.ptr<i8>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32, i32, i32) -> (), sym_name = "scaled_mm_kernel", sym_visibility = "public"}> ({
  ^bb0(%arg0: !tt.ptr<i8>, %arg1: !tt.ptr<i8>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<f32>, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32):
    %0 = "arith.constant"() <{value = 0 : index}> : () -> index
    %1 = "arith.constant"() <{value = 1 : i32}> : () -> i32
    %2 = "arith.constant"() <{value = 0 : i64}> : () -> i64
    %3 = "arith.constant"() <{value = 0 : i32}> : () -> i32
    %4 = "arith.constant"() <{value = 32768 : index}> : () -> index
    %5 = "arith.constant"() <{value = 128 : index}> : () -> index
    %6 = "arith.constant"() <{value = 32 : index}> : () -> index
    %7 = "arith.constant"() <{value = 1024 : index}> : () -> index
    %8 = "arith.constant"() <{value = 1 : index}> : () -> index
    %9 = "arith.constant"() <{value = 8 : i32}> : () -> i32
    %10 = "arith.constant"() <{value = 32 : i32}> : () -> i32
    %11 = "arith.constant"() <{value = 128 : i32}> : () -> i32
    %12 = "tensor.empty"() : () -> tensor<32xi32>
    %13 = "linalg.fill"(%10, %12) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg51: i32, %arg52: i32):
      "linalg.yield"(%arg51) : (i32) -> ()
    }) : (i32, tensor<32xi32>) -> tensor<32xi32>
    %14 = "tensor.empty"() : () -> tensor<32x128xi32>
    %15 = "linalg.fill"(%3, %14) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg49: i32, %arg50: i32):
      "linalg.yield"(%arg49) : (i32) -> ()
    }) : (i32, tensor<32x128xi32>) -> tensor<32x128xi32>
    %16 = "tt.get_program_id"() <{axis = 0 : i32}> : () -> i32
    %17 = "arith.divsi"(%16, %9) : (i32, i32) -> i32
    %18 = "arith.remsi"(%16, %9) : (i32, i32) -> i32
    %19 = "arith.muli"(%17, %10) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
    %20 = "arith.index_cast"(%19) : (i32) -> index
    %21 = "tensor.empty"() : () -> tensor<32xi32>
    %22 = "linalg.generic"(%21) <{indexing_maps = [#map], iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 0, 1>}> ({
    ^bb0(%arg48: i32):
      %99 = "linalg.index"() <{dim = 0 : i64}> : () -> index
      %100 = "arith.index_cast"(%99) : (index) -> i32
      "linalg.yield"(%100) : (i32) -> ()
    }) : (tensor<32xi32>) -> tensor<32xi32>
    %23 = "arith.muli"(%18, %11) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
    %24 = "arith.index_cast"(%23) : (i32) -> index
    %25 = "arith.muli"(%20, %7) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
    %26 = "tts.make_tptr"(%arg2, %20) <{operandSegmentSizes = array<i32: 1, 0, 1, 0>, order = array<i32>, sizes = array<i64: 32>, static_offsets = array<i64: -9223372036854775808>, static_shape = array<i64: 0>, static_strides = array<i64: 1>}> : (!tt.ptr<f32>, index) -> tensor<32x!tt.ptr<f32>>
    %27 = "tts.make_tptr"(%arg3, %24) <{operandSegmentSizes = array<i32: 1, 0, 1, 0>, order = array<i32>, sizes = array<i64: 128>, static_offsets = array<i64: -9223372036854775808>, static_shape = array<i64: 0>, static_strides = array<i64: 1>}> : (!tt.ptr<f32>, index) -> tensor<128x!tt.ptr<f32>>
    %28:5 = "scf.for"(%3, %10, %1, %15, %22, %0, %25, %0) ({
    ^bb0(%arg31: i32, %arg32: tensor<32x128xi32>, %arg33: tensor<32xi32>, %arg34: index, %arg35: index, %arg36: index):
      %67 = "tts.make_tptr"(%arg1, %7, %8, %arg36, %24) <{operandSegmentSizes = array<i32: 1, 2, 2, 0>, order = array<i32>, sizes = array<i64: 32, 128>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_shape = array<i64: 0, 0>, static_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (!tt.ptr<i8>, index, index, index, index) -> tensor<32x128x!tt.ptr<i8>>
      %68 = "tts.make_tptr"(%arg0, %7, %8, %arg35, %0) <{operandSegmentSizes = array<i32: 1, 2, 2, 0>, order = array<i32>, sizes = array<i64: 32, 32>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_shape = array<i64: 0, 0>, static_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (!tt.ptr<i8>, index, index, index, index) -> tensor<32x32x!tt.ptr<i8>>
      %69 = "arith.addi"(%20, %6) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      %70 = "arith.minsi"(%69, %7) : (index, index) -> index
      %71 = "arith.maxsi"(%70, %20) : (index, index) -> index
      %72 = "arith.subi"(%71, %20) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      %73 = "arith.addi"(%arg34, %6) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      %74 = "arith.minsi"(%73, %7) : (index, index) -> index
      %75 = "arith.maxsi"(%74, %arg34) : (index, index) -> index
      %76 = "arith.subi"(%75, %arg34) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      %77 = "arith.minsi"(%72, %6) : (index, index) -> index
      %78 = "arith.minsi"(%76, %6) : (index, index) -> index
      %79 = "tts.load"(%68, %77, %78) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i8>>, index, index) -> tensor<32x32xi8>
      %80 = "arith.addi"(%24, %5) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      %81 = "arith.minsi"(%80, %7) : (index, index) -> index
      %82 = "arith.maxsi"(%81, %24) : (index, index) -> index
      %83 = "arith.subi"(%82, %24) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      %84 = "arith.minsi"(%83, %5) : (index, index) -> index
      %85 = "tts.load"(%67, %78, %84) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<i8>>, index, index) -> tensor<32x128xi8>
      %86 = "tensor.empty"() : () -> tensor<32x128xi32>
      %87 = "linalg.fill"(%3, %86) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      ^bb0(%arg46: i32, %arg47: i32):
        "linalg.yield"(%arg46) : (i32) -> ()
      }) : (i32, tensor<32x128xi32>) -> tensor<32x128xi32>
      %88 = "linalg.matmul"(%79, %85, %87) <{indexing_maps = [#map1, #map2, #map3], operandSegmentSizes = array<i32: 2, 1>}> ({
      ^bb0(%arg43: i8, %arg44: i8, %arg45: i32):
        %95 = "arith.extsi"(%arg43) : (i8) -> i32
        %96 = "arith.extsi"(%arg44) : (i8) -> i32
        %97 = "arith.muli"(%95, %96) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
        %98 = "arith.addi"(%arg45, %97) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
        "linalg.yield"(%98) : (i32) -> ()
      }) : (tensor<32x32xi8>, tensor<32x128xi8>, tensor<32x128xi32>) -> tensor<32x128xi32>
      %89 = "linalg.generic"(%arg32, %88, %arg32) <{indexing_maps = [#map4, #map4, #map4], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
      ^bb0(%arg40: i32, %arg41: i32, %arg42: i32):
        %94 = "arith.addi"(%arg40, %arg41) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
        "linalg.yield"(%94) : (i32) -> ()
      }) : (tensor<32x128xi32>, tensor<32x128xi32>, tensor<32x128xi32>) -> tensor<32x128xi32>
      %90 = "linalg.generic"(%arg33, %13, %arg33) <{indexing_maps = [#map, #map, #map], iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
      ^bb0(%arg37: i32, %arg38: i32, %arg39: i32):
        %93 = "arith.addi"(%arg37, %arg38) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
        "linalg.yield"(%93) : (i32) -> ()
      }) : (tensor<32xi32>, tensor<32xi32>, tensor<32xi32>) -> tensor<32xi32>
      %91 = "arith.addi"(%arg35, %6) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      %92 = "arith.addi"(%arg36, %4) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "scf.yield"(%89, %90, %73, %91, %92) : (tensor<32x128xi32>, tensor<32xi32>, index, index, index) -> ()
    }) : (i32, i32, i32, tensor<32x128xi32>, tensor<32xi32>, index, index, index) -> (tensor<32x128xi32>, tensor<32xi32>, index, index, index)
    %29 = "arith.addi"(%20, %6) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
    %30 = "arith.minsi"(%29, %7) : (index, index) -> index
    %31 = "arith.maxsi"(%30, %20) : (index, index) -> index
    %32 = "arith.subi"(%31, %20) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
    %33 = "tts.load"(%26, %32) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<32x!tt.ptr<f32>>, index) -> tensor<32xf32>
    %34 = "tensor.expand_shape"(%33) <{reassociation = [[0, 1]], static_output_shape = array<i64: 32, 1>}> : (tensor<32xf32>) -> tensor<32x1xf32>
    %35 = "tensor.empty"() : () -> tensor<32x128xf32>
    %36 = "linalg.generic"(%28#0, %35) <{indexing_maps = [#map4, #map4], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg29: i32, %arg30: f32):
      %66 = "arith.sitofp"(%arg29) : (i32) -> f32
      "linalg.yield"(%66) : (f32) -> ()
    }) : (tensor<32x128xi32>, tensor<32x128xf32>) -> tensor<32x128xf32>
    %37 = "tensor.empty"() : () -> tensor<32x128xf32>
    %38 = "linalg.generic"(%34, %37) <{indexing_maps = [#map5, #map4], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg27: f32, %arg28: f32):
      "linalg.yield"(%arg27) : (f32) -> ()
    }) {broadcastDims = array<i64: 1>} : (tensor<32x1xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>
    %39 = "linalg.generic"(%38, %36, %38) <{indexing_maps = [#map4, #map4, #map4], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%arg24: f32, %arg25: f32, %arg26: f32):
      %65 = "arith.mulf"(%arg24, %arg25) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%65) : (f32) -> ()
    }) : (tensor<32x128xf32>, tensor<32x128xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>
    %40 = "arith.addi"(%24, %5) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
    %41 = "arith.minsi"(%40, %7) : (index, index) -> index
    %42 = "arith.maxsi"(%41, %24) : (index, index) -> index
    %43 = "arith.subi"(%42, %24) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
    %44 = "tts.load"(%27, %43) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
    %45 = "tensor.expand_shape"(%44) <{reassociation = [[0, 1]], static_output_shape = array<i64: 128, 1>}> : (tensor<128xf32>) -> tensor<128x1xf32>
    %46 = "tensor.empty"() : () -> tensor<1x128xf32>
    %47 = "linalg.transpose"(%45, %46) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%arg22: f32, %arg23: f32):
      "linalg.yield"(%arg22) : (f32) -> ()
    }) : (tensor<128x1xf32>, tensor<1x128xf32>) -> tensor<1x128xf32>
    %48 = "tensor.empty"() : () -> tensor<32x128xf32>
    %49 = "linalg.generic"(%47, %48) <{indexing_maps = [#map6, #map4], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg20: f32, %arg21: f32):
      "linalg.yield"(%arg20) : (f32) -> ()
    }) {broadcastDims = array<i64: 0>} : (tensor<1x128xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>
    %50 = "linalg.generic"(%49, %39, %49) <{indexing_maps = [#map4, #map4, #map4], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%arg17: f32, %arg18: f32, %arg19: f32):
      %64 = "arith.mulf"(%arg17, %arg18) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%64) : (f32) -> ()
    }) : (tensor<32x128xf32>, tensor<32x128xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>
    %51 = "tt.ptr_to_int"(%arg5) : (!tt.ptr<f32>) -> i64
    %52 = "arith.cmpi"(%51, %2) <{predicate = 1 : i64}> : (i64, i64) -> i1
    %53 = "scf.if"(%52) ({
      %57 = "tts.make_tptr"(%arg5, %24) <{operandSegmentSizes = array<i32: 1, 0, 1, 0>, order = array<i32>, sizes = array<i64: 128>, static_offsets = array<i64: -9223372036854775808>, static_shape = array<i64: 0>, static_strides = array<i64: 1>}> : (!tt.ptr<f32>, index) -> tensor<128x!tt.ptr<f32>>
      %58 = "tts.load"(%57, %43) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
      %59 = "tensor.expand_shape"(%58) <{reassociation = [[0, 1]], static_output_shape = array<i64: 1, 128>}> : (tensor<128xf32>) -> tensor<1x128xf32>
      %60 = "tensor.empty"() : () -> tensor<32x128xf32>
      %61 = "linalg.generic"(%59, %60) <{indexing_maps = [#map6, #map4], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
      ^bb0(%arg15: f32, %arg16: f32):
        "linalg.yield"(%arg15) : (f32) -> ()
      }) {broadcastDims = array<i64: 0>} : (tensor<1x128xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>
      %62 = "linalg.generic"(%50, %61, %50) <{indexing_maps = [#map4, #map4, #map4], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
      ^bb0(%arg12: f32, %arg13: f32, %arg14: f32):
        %63 = "arith.addf"(%arg12, %arg13) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
        "linalg.yield"(%63) : (f32) -> ()
      }) : (tensor<32x128xf32>, tensor<32x128xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>
      "scf.yield"(%62) : (tensor<32x128xf32>) -> ()
    }, {
      "scf.yield"(%50) : (tensor<32x128xf32>) -> ()
    }) : (i1) -> tensor<32x128xf32>
    %54 = "tts.make_tptr"(%arg4, %7, %25, %24) <{operandSegmentSizes = array<i32: 1, 1, 2, 0>, order = array<i32>, sizes = array<i64: 32, 128>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_shape = array<i64: 0, 0>, static_strides = array<i64: -9223372036854775808, 1>}> : (!tt.ptr<f32>, index, index, index) -> tensor<32x128x!tt.ptr<f32>>
    %55 = "arith.minsi"(%32, %6) : (index, index) -> index
    %56 = "arith.minsi"(%43, %5) : (index, index) -> index
    "tts.store"(%54, %53, %55, %56) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<f32>>, tensor<32x128xf32>, index, index) -> ()
    "tt.return"() : () -> ()
  }) {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 256, 1, 1>} : () -> ()
}) : () -> ()

