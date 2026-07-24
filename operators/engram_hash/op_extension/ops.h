/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN AS IS BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_H
#define OPS_H

#include <torch/extension.h>

// engram_hash 算子 PyTorch 接口声明
// 输入:
//   input_ids  : [B, L] int64
//   multipliers: [3]   int64
//   moduli     : [16]  int64
//   pad_id     : int64 (标量)
// 输出:
//   hash_ids   : [B, L, 16] int64
namespace ascend_kernel {

at::Tensor engram_hash_torch(const at::Tensor& input_ids,
                             const at::Tensor& multipliers,
                             const at::Tensor& moduli,
                             int64_t pad_id);

} // namespace ascend_kernel

#endif // OPS_H
