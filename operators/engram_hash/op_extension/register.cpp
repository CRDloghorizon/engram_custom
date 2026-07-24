/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN AS IS BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <torch/library.h>
#include "ops.h"

namespace {

// 注册算子签名: engram_hash(input_ids, multipliers, moduli, pad_id) -> Tensor
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("engram_hash(Tensor input_ids, Tensor multipliers, Tensor moduli, int pad_id) -> Tensor");
}

// 绑定 NPU 实现
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("engram_hash", TORCH_FN(ascend_kernel::engram_hash_torch));
}

// 绑定 Meta 实现（torch.compile / fx 需要）
// Meta 函数只推导输出 shape/dtype，不执行实际计算。
// 输入:
//   input_ids  : [B, L] int64
//   multipliers: [3]   int64
//   moduli     : [16]  int64
// 输出:
//   hash_ids   : [B, L, 16] int64
at::Tensor engram_hash_meta(const at::Tensor& input_ids,
                            const at::Tensor& multipliers,
                            const at::Tensor& moduli,
                            int64_t pad_id)
{
    TORCH_CHECK(input_ids.dim() == 2, "input_ids must be 2D [B, L]");
    int64_t B = input_ids.size(0);
    int64_t L = input_ids.size(1);
    // 输出 dtype 与 input_ids 一致（int64）
    return at::empty({B, L, N_HASH_OUT}, input_ids.options());
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("engram_hash", &engram_hash_meta);
}

} // namespace
