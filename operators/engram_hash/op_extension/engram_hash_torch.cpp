/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN AS IS BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ⚠️ Stream 同步反模式（详见 torch-ascendc-op-extension SKILL.md「Stream 同步模式」和 references/anti_patterns.md）：
//   ❌ stream(false) + 函数调用 → 乱序：不清 queue，kernel 先于之前操作执行
//   ❌ lambda 内传 NPUStream + OpCommand → 死锁：queue 等 lambda，lambda 等 queue 空
//   ❌ zeros_like 创建输出 → 乱序：zeros_like 入 queue 但 kernel 不入 queue，用 empty_like
//   ✅ stream(true) + 函数调用 → 清 queue，安全（本文件使用此模式）

#include <cstdint>
#include "acl/acl.h"
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "../op_kernel/engram_hash_tiling.h"

// 从 engram_hash_kernel.asc 中的核函数签名复制，去掉 __global__ __vector__，加 extern "C"
extern "C" void engram_hash_kernel(uint32_t blockDim, void *l2Ctrl, aclrtStream stream,
                                   uint8_t *input_ids, uint8_t *multipliers,
                                   uint8_t *moduli, uint8_t *hash_ids,
                                   uint8_t *tiling);

namespace ascend_kernel {

// engram_hash PyTorch 实现
// 输入:
//   input_ids  : [B, L] int64
//   multipliers: [3]   int64
//   moduli     : [16]  int64
//   pad_id     : int64 (标量)
// 输出:
//   hash_ids   : [B, L, 16] int64
at::Tensor engram_hash_torch(const at::Tensor& input_ids,
                             const at::Tensor& multipliers,
                             const at::Tensor& moduli,
                             int64_t pad_id)
{
    // 输入校验
    TORCH_CHECK(input_ids.scalar_type() == at::kLong, "input_ids must be int64");
    TORCH_CHECK(multipliers.scalar_type() == at::kLong, "multipliers must be int64");
    TORCH_CHECK(moduli.scalar_type() == at::kLong, "moduli must be int64");
    TORCH_CHECK(input_ids.is_privateuseone(), "input_ids must be on NPU");
    TORCH_CHECK(multipliers.is_privateuseone(), "multipliers must be on NPU");
    TORCH_CHECK(moduli.is_privateuseone(), "moduli must be on NPU");

    // shape 校验
    TORCH_CHECK(input_ids.dim() == 2, "input_ids must be 2D [B, L]");
    TORCH_CHECK(multipliers.numel() == MAX_NGRAM_SIZE,
                "multipliers must have ", MAX_NGRAM_SIZE, " elements");
    TORCH_CHECK(moduli.numel() == N_HASH_OUT,
                "moduli must have ", N_HASH_OUT, " elements");

    int64_t B = input_ids.size(0);
    int64_t L = input_ids.size(1);
    int64_t totalTokens = B * L;
    TORCH_CHECK(totalTokens > 0, "totalTokens must be > 0");

    // 输出: [B, L, 16] int64，与 input_ids 同 device
    at::Tensor hash_ids = at::empty({B, L, N_HASH_OUT}, input_ids.options());

    // stream(true) 在返回 ACL stream 前会清 queue，确保与之前 NPU 操作的正确同步
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);

    // 查询核数
    int32_t deviceId = -1;
    aclrtGetDevice(&deviceId);
    int64_t availableCoreNum = 0;
    auto ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);
    TORCH_CHECK(ret == ACL_SUCCESS && availableCoreNum > 0, "failed to get NPU core count");

    // ========================================================================
    // Tiling 计算 - 与 main() 中的逻辑一致
    // 关键：numPerCore 对齐到 seqLen（L）的倍数，保证每核起始为 batch 边界，
    // 否则跨核的 shift padding 会与参考实现（按 batch 独立 padding）不一致。
    // ========================================================================
    EngramHashTilingData tiling;
    tiling.totalTokens = static_cast<uint64_t>(totalTokens);
    tiling.seqLen = static_cast<uint64_t>(L);
    tiling.padId = pad_id;

    uint64_t B_u = static_cast<uint64_t>(B);
    uint64_t L_u = static_cast<uint64_t>(L);
    uint64_t batchesPerCore = (B_u + static_cast<uint64_t>(availableCoreNum) - 1) /
                              static_cast<uint64_t>(availableCoreNum);
    if (batchesPerCore == 0) {
        batchesPerCore = 1;
    }
    tiling.numPerCore = batchesPerCore * L_u;
    tiling.blockNum = static_cast<uint32_t>((B_u + batchesPerCore - 1) / batchesPerCore);
    tiling.tailNumLastCore = tiling.totalTokens - tiling.numPerCore * (tiling.blockNum - 1);

    uint32_t blockNum = tiling.blockNum;

    // Tiling 数据搬到 device
    at::Tensor tilingTensor = at::empty(
        {static_cast<int64_t>(sizeof(EngramHashTilingData))},
        input_ids.options().dtype(at::kByte));
    aclrtMemcpy(tilingTensor.mutable_data_ptr(), sizeof(EngramHashTilingData),
        &tiling, sizeof(EngramHashTilingData), ACL_MEMCPY_HOST_TO_DEVICE);

    // 调用 kernel
    engram_hash_kernel(blockNum, nullptr, aclStream,
        reinterpret_cast<uint8_t*>(input_ids.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(multipliers.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(moduli.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(hash_ids.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(tilingTensor.mutable_data_ptr()));

    return hash_ids;
}

} // namespace ascend_kernel
