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

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("engram_shortconv(Tensor gated_value, Tensor conv_w, Tensor norm_w) -> Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("engram_shortconv", TORCH_FN(ascend_kernel::engram_shortconv_torch));
}

at::Tensor engram_shortconv_meta(const at::Tensor& gated_value,
                                 const at::Tensor& conv_w,
                                 const at::Tensor& norm_w)
{
    TORCH_CHECK(gated_value.dim() == 4, "gated_value must be 4D [B, L, HC, D]");
    int64_t B = gated_value.size(0);
    int64_t L = gated_value.size(1);
    int64_t HC = gated_value.size(2);
    int64_t D = gated_value.size(3);
    return at::empty({B, L, HC, D}, gated_value.options());
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("engram_shortconv", &engram_shortconv_meta);
}