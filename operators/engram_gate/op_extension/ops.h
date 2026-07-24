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

// engram_gate 算子 PyTorch 接口声明
// 输入:
//   embeddings   : [B, L, E] bf16
//   hidden_states: [B, L, HC, D] fp16
//   value_proj_w : [D, E] fp16
//   value_proj_b : [D] fp16
//   key_proj_w   : [HC, D, E] fp16
//   key_proj_b   : [HC, D] fp16
//   norm1_w      : [HC, D] fp16
//   norm2_w      : [HC, D] fp16
// 输出:
//   gated_value  : [B, L, HC, D] fp16
namespace ascend_kernel {

at::Tensor engram_gate_torch(const at::Tensor& embeddings,
                             const at::Tensor& hidden_states,
                             const at::Tensor& value_proj_w,
                             const at::Tensor& value_proj_b,
                             const at::Tensor& key_proj_w,
                             const at::Tensor& key_proj_b,
                             const at::Tensor& norm1_w,
                             const at::Tensor& norm2_w);

} // namespace ascend_kernel

#endif // OPS_H