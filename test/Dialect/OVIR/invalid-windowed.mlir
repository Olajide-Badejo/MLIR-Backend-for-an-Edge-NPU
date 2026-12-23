// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of the convolutions and the pools.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @conv_input_rank(%x: tensor<1x3x8xf16>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op has an operand of the wrong rank: expects the input to have rank 4, but it is 'tensor<1x3x8xf16>'}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x6x6xf16>
  return
}

// -----

func.func @conv_mixed_types(%x: tensor<1x3x8x8xf16>, %w: tensor<4x3x3x3xf32>) {
  // expected-error @+1 {{'ovir.Convolution' op expects its operands and result to share one element type, but input is 'f16' and filter is 'f32'}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf16>, tensor<4x3x3x3xf32>) -> tensor<1x4x6x6xf16>
  return
}

// -----

func.func @conv_filter_channels(%x: tensor<1x3x8x8xf16>, %w: tensor<4x2x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op expects the filter's second axis to be the input channels, 3, but the filter is 'tensor<4x2x3x3xf16>'}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf16>, tensor<4x2x3x3xf16>) -> tensor<1x4x6x6xf16>
  return
}

// -----

func.func @conv_auto_pad(%x: tensor<1x3x8x8xf16>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op represents explicit padding only, so expects auto_pad = "explicit", but it is "same_upper"}}
  %0 = ovir.Convolution %x, %w {auto_pad = "same_upper", dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x8x8xf16>
  return
}

// -----

func.func @conv_arity(%x: tensor<1x3x8x8xf16>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op expects two spatial axes, so 2 kernel extents, strides, dilations, pads_begin and pads_end, but got 2, 1, 2, 2 and 2}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1>} : (tensor<1x3x8x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x6x6xf16>
  return
}

// -----

func.func @conv_stride(%x: tensor<1x3x8x8xf16>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op expects strides of at least 1, but the stride on spatial axis 1 is 0}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 0>} : (tensor<1x3x8x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x6x6xf16>
  return
}

// -----

func.func @conv_dilation(%x: tensor<1x3x8x8xf16>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op expects dilations of at least 1, but the dilation on spatial axis 0 is 0}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 0, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x6x6xf16>
  return
}

// -----

func.func @conv_empty_kernel(%x: tensor<1x3x8x8xf16>, %w: tensor<4x3x0x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op expects kernel extents of at least 1, but the kernel on spatial axis 0 is 0}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf16>, tensor<4x3x0x3xf16>) -> tensor<1x4x9x6xf16>
  return
}

// -----

func.func @conv_negative_pad(%x: tensor<1x3x8x8xf16>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op expects pads of at least 0, but on spatial axis 1 pads_begin is 0 and pads_end is -1}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, -1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x6x5xf16>
  return
}

// -----

func.func @conv_window_too_large(%x: tensor<1x3x2x8xf16>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op expects the window to fit the padded input at least once, but on spatial axis 0 input 2 with pads 0 and 0, kernel 3, dilation 1 and stride 1 gives an output extent of 0}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x2x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x1x6xf16>
  return
}

// -----

func.func @conv_wrong_result(%x: tensor<1x3x8x8xf16>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'ovir.Convolution' op expects the result shape OpenVINO's shape inference derives, [1, 4, 6, 6], but the result is 'tensor<1x4x8x8xf16>'}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x8x8xf16>
  return
}

// -----

func.func @group_conv_filter_rank(%x: tensor<1x4x8x8xf16>, %w: tensor<4x1x3x3xf16>) {
  // expected-error @+1 {{'ovir.GroupConvolution' op has an operand of the wrong rank: expects the filter to have rank 5, but it is 'tensor<4x1x3x3xf16>'}}
  %0 = ovir.GroupConvolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x4x8x8xf16>, tensor<4x1x3x3xf16>) -> tensor<1x4x6x6xf16>
  return
}

// -----

func.func @group_conv_channels(%x: tensor<1x4x8x8xf16>, %w: tensor<2x1x1x3x3xf16>) {
  // expected-error @+1 {{'ovir.GroupConvolution' op expects the groups times the filter's third axis to be the input channels, 4, but the filter is 'tensor<2x1x1x3x3xf16>'}}
  %0 = ovir.GroupConvolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x4x8x8xf16>, tensor<2x1x1x3x3xf16>) -> tensor<1x2x6x6xf16>
  return
}

// -----

func.func @max_pool_rounding(%x: tensor<1x4x8x8xf16>) {
  // expected-error @+1 {{'ovir.MaxPool' op represents rounding_type = "floor" only, but it is "ceil"}}
  %0 = ovir.MaxPool %x {kernel = array<i64: 3, 3>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, rounding_type = "ceil", strides = array<i64: 2, 2>} : (tensor<1x4x8x8xf16>) -> tensor<1x4x4x4xf16>
  return
}

// -----

func.func @max_pool_wrong_result(%x: tensor<1x4x8x8xf16>) {
  // expected-error @+1 {{'ovir.MaxPool' op expects the result shape OpenVINO's shape inference derives, [1, 4, 3, 3], but the result is 'tensor<1x4x4x4xf16>'}}
  %0 = ovir.MaxPool %x {kernel = array<i64: 3, 3>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x4x8x8xf16>) -> tensor<1x4x4x4xf16>
  return
}

// -----

func.func @avg_pool_pad_not_below_kernel(%x: tensor<1x4x8x8xf16>) {
  // expected-error @+1 {{'ovir.AvgPool' op with exclude_pad, expects each pad to be smaller than the kernel extent, as OpenVINO checks, so that no window lies wholly in the padding, but on spatial axis 1 the kernel is 2 and the pads are 0 and 2}}
  %0 = ovir.AvgPool %x {exclude_pad = true, kernel = array<i64: 2, 2>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 2>, strides = array<i64: 2, 2>} : (tensor<1x4x8x8xf16>) -> tensor<1x4x4x5xf16>
  return
}

// -----

func.func @avg_pool_auto_pad(%x: tensor<1x4x8x8xf16>) {
  // expected-error @+1 {{'ovir.AvgPool' op represents explicit padding only, so expects auto_pad = "explicit", but it is "valid"}}
  %0 = ovir.AvgPool %x {auto_pad = "valid", exclude_pad = true, kernel = array<i64: 2, 2>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x4x8x8xf16>) -> tensor<1x4x4x4xf16>
  return
}
