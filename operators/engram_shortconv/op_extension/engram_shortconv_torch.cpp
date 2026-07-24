/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "ops.h"
#include "../op_kernel/engram_shortconv_tiling.h"

#include "../op_kernel/engram_shortconv_kernel.asc"

namespace ascend_kernel {

at::Tensor engram_shortconv_torch(const at::Tensor& gated_value,
                                  const at::Tensor& conv_w,
                                  const at::Tensor& norm_w)
{
    // ---- Shape 校验 ----
    TORCH_CHECK(gated_value.dim() == 4, "gated_value must be 4D [B, L, HC, D]");
    TORCH_CHECK(conv_w.dim() == 3, "conv_w must be 3D [HC*D, 1, K]");
    TORCH_CHECK(norm_w.dim() == 2, "norm_w must be 2D [HC, D]");

    int64_t B = gated_value.size(0);
    int64_t L = gated_value.size(1);
    int64_t HC_val = gated_value.size(2);
    int64_t D_val = gated_value.size(3);

    TORCH_CHECK(HC_val == HC, "gated_value dim[2] must be ", HC);
    TORCH_CHECK(D_val == D, "gated_value dim[3] must be ", D);
    TORCH_CHECK(conv_w.size(0) == HC_D, "conv_w dim[0] must be ", HC_D);
    TORCH_CHECK(conv_w.size(1) == 1, "conv_w dim[1] must be 1");
    TORCH_CHECK(conv_w.size(2) == KERNEL_SIZE, "conv_w dim[2] must be ", KERNEL_SIZE);
    TORCH_CHECK(norm_w.size(0) == HC && norm_w.size(1) == D,
                "norm_w must be [", HC, ", ", D, "]");

    // ---- Dtype 校验 ----
    TORCH_CHECK(gated_value.scalar_type() == at::kHalf,
                "gated_value must be fp16");
    TORCH_CHECK(conv_w.scalar_type() == at::kHalf,
                "conv_w must be fp16");
    TORCH_CHECK(norm_w.scalar_type() == at::kHalf,
                "norm_w must be fp16");

    // ---- 确保数据连续 ----
    auto gv_cont = gated_value.contiguous();
    auto cw_cont = conv_w.contiguous();
    auto nw_cont = norm_w.contiguous();

    // ---- 分配输出 ----
    auto out = at::empty({B, L, HC, D}, gated_value.options());

    // ---- Tiling 计算 ----
    uint64_t totalTokens = B * L;
    EngramShortconvTilingData tiling;
    tiling.totalTokens = totalTokens;
    tiling.B = B;
    tiling.L = L;

    int32_t deviceId = 0;
    aclrtGetDevice(&deviceId);
    int64_t availableCoreNum = 0;
    aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);

    uint64_t numPerCore = (totalTokens + availableCoreNum - 1) / availableCoreNum;
    uint32_t blockNum = static_cast<uint32_t>((totalTokens + numPerCore - 1) / numPerCore);
    tiling.numPerCore = numPerCore;
    tiling.blockNum = blockNum;
    tiling.tailNumLastCore = totalTokens - numPerCore * (blockNum - 1);

    aclrtStream stream = at_npu::native::getCurrentNPUStream().stream();

    engram_shortconv_kernel<<<blockNum, nullptr, stream>>>(
        gv_cont.data_ptr(),
        cw_cont.data_ptr(),
        nw_cont.data_ptr(),
        out.data_ptr(),
        static_cast<uint8_t*>(nullptr));
    return out;
}

} // namespace ascend_kernel