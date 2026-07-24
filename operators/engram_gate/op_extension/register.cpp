/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ops.h"
#include <torch/script.h>
#include "kernel_operator.h"

// TORCH_LIBRARY 注册
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("engram_gate(Tensor embeddings, Tensor hidden_states, "
          "Tensor value_proj_w, Tensor value_proj_b, "
          "Tensor key_proj_w, Tensor key_proj_b, "
          "Tensor norm1_w, Tensor norm2_w) -> Tensor");
}

// NPU 实现
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("engram_gate", TORCH_FN(ascend_kernel::engram_gate_torch));
}

// Meta 实现（形状推导）
at::Tensor engram_gate_meta(const at::Tensor& embeddings,
                            const at::Tensor& hidden_states,
                            const at::Tensor& value_proj_w,
                            const at::Tensor& value_proj_b,
                            const at::Tensor& key_proj_w,
                            const at::Tensor& key_proj_b,
                            const at::Tensor& norm1_w,
                            const at::Tensor& norm2_w)
{
    TORCH_CHECK(embeddings.dim() == 3, "embeddings must be 3D [B, L, E]");
    TORCH_CHECK(hidden_states.dim() == 4, "hidden_states must be 4D [B, L, HC, D]");
    int64_t B = embeddings.size(0);
    int64_t L = embeddings.size(1);
    int64_t HC = hidden_states.size(2);
    int64_t D = hidden_states.size(3);
    return at::empty({B, L, HC, D}, hidden_states.options());
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("engram_gate", &engram_gate_meta);
}