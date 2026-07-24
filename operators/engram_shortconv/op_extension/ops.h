/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_H
#define OPS_H

#include <torch/extension.h>

// engram_shortconv 算子 PyTorch 接口声明
// 输入:
//   gated_value : [B, L, HC, D] fp16
//   conv_w      : [HC*D, 1, K] fp16
//   norm_w      : [HC, D] fp16
// 输出:
//   output      : [B, L, HC, D] fp16
namespace ascend_kernel {

at::Tensor engram_shortconv_torch(const at::Tensor& gated_value,
                                  const at::Tensor& conv_w,
                                  const at::Tensor& norm_w);

} // namespace ascend_kernel

#endif // OPS_H