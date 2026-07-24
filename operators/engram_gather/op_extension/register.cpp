/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <torch/library.h>
#include "ops.h"

namespace {

// 注册算子签名: engram_gather(hash_ids, offsets, embedding_table) -> Tensor
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("engram_gather(Tensor hash_ids, Tensor offsets, Tensor embedding_table) -> Tensor");
}

// 绑定 NPU 实现
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("engram_gather", TORCH_FN(ascend_kernel::engram_gather_torch));
}

// 绑定 Meta 实现（torch.compile / fx 需要）
// Meta 函数只推导输出 shape/dtype，不执行实际计算。
// 输入:
//   hash_ids        : [B, L, 16]    int64
//   offsets         : [16]          int64
//   embedding_table : [total_N, 64] bfloat16
// 输出:
//   embeddings      : [B, L, 1024]  bfloat16
at::Tensor engram_gather_meta(const at::Tensor& hash_ids,
                              const at::Tensor& offsets,
                              const at::Tensor& embedding_table)
{
    TORCH_CHECK(hash_ids.dim() == 3, "hash_ids must be 3D [B, L, H]");
    int64_t B = hash_ids.size(0);
    int64_t L = hash_ids.size(1);
    // 输出 dtype 与 embedding_table 一致（bfloat16）
    return at::empty({B, L, E}, embedding_table.options());
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("engram_gather", &engram_gather_meta);
}

} // namespace
