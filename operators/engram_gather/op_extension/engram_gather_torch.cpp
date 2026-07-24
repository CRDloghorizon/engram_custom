/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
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
#include "../op_kernel/engram_gather_tiling.h"

// 从 engram_gather_kernel.asc 中的核函数签名复制，去掉 __global__ __vector__，加 extern "C"
extern "C" void engram_gather_kernel(uint32_t blockDim, void *l2Ctrl, aclrtStream stream,
                                     uint8_t *hash_ids, uint8_t *offsets,
                                     uint8_t *embedding_table, uint8_t *embeddings,
                                     uint8_t *tiling);

namespace ascend_kernel {

// engram_gather PyTorch 实现
// 输入:
//   hash_ids        : [B, L, 16]      int64
//   offsets         : [16]            int64
//   embedding_table : [total_N, 64]   bfloat16
// 输出:
//   embeddings      : [B, L, 1024]    bfloat16
at::Tensor engram_gather_torch(const at::Tensor& hash_ids,
                               const at::Tensor& offsets,
                               const at::Tensor& embedding_table)
{
    // 输入校验
    TORCH_CHECK(hash_ids.scalar_type() == at::kLong, "hash_ids must be int64");
    TORCH_CHECK(offsets.scalar_type() == at::kLong, "offsets must be int64");
    TORCH_CHECK(embedding_table.scalar_type() == at::kBFloat16,
                "embedding_table must be bfloat16");
    TORCH_CHECK(hash_ids.is_privateuseone(), "hash_ids must be on NPU");
    TORCH_CHECK(offsets.is_privateuseone(), "offsets must be on NPU");
    TORCH_CHECK(embedding_table.is_privateuseone(), "embedding_table must be on NPU");

    // shape 校验
    TORCH_CHECK(hash_ids.dim() == 3, "hash_ids must be 3D [B, L, H]");
    TORCH_CHECK(hash_ids.size(2) == H, "hash_ids last dim must be ", H);
    TORCH_CHECK(offsets.numel() == H, "offsets must have ", H, " elements");
    TORCH_CHECK(embedding_table.dim() == 2, "embedding_table must be 2D [total_N, D_head]");
    TORCH_CHECK(embedding_table.size(1) == D_HEAD, "embedding_table last dim must be ", D_HEAD);

    int64_t B = hash_ids.size(0);
    int64_t L = hash_ids.size(1);
    int64_t totalTokens = B * L;
    int64_t totalN = embedding_table.size(0);
    TORCH_CHECK(totalTokens > 0, "totalTokens must be > 0");
    TORCH_CHECK(totalN > 0, "totalN must be > 0");

    // 输出: [B, L, 1024] bfloat16，与 embedding_table 同 device
    at::Tensor embeddings = at::empty({B, L, E}, embedding_table.options());

    // stream(true) 在返回 ACL stream 前会清 queue，确保与之前 NPU 操作的正确同步
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);

    // 查询核数
    int32_t deviceId = -1;
    aclrtGetDevice(&deviceId);
    int64_t availableCoreNum = 0;
    auto ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);
    TORCH_CHECK(ret == ACL_SUCCESS && availableCoreNum > 0, "failed to get NPU core count");

    // Tiling 计算 - 与 main() 中的逻辑一致
    EngramGatherTilingData tiling;
    tiling.totalTokens = static_cast<uint64_t>(totalTokens);
    tiling.totalN = static_cast<uint64_t>(totalN);

    uint64_t totalTiles = (tiling.totalTokens + TILE_TOKENS - 1) / TILE_TOKENS;
    uint64_t tilesPerCore = (totalTiles + availableCoreNum - 1) / availableCoreNum;
    if (tilesPerCore == 0) {
        tilesPerCore = 1;
    }
    tiling.blockNum = static_cast<uint32_t>((totalTiles + tilesPerCore - 1) / tilesPerCore);
    tiling.numPerCore = tilesPerCore * TILE_TOKENS;
    tiling.tailNumLastCore = tiling.totalTokens - tiling.numPerCore * (tiling.blockNum - 1);

    uint32_t blockNum = tiling.blockNum;

    // Tiling 数据搬到 device
    at::Tensor tilingTensor = at::empty(
        {static_cast<int64_t>(sizeof(EngramGatherTilingData))},
        embedding_table.options().dtype(at::kByte));
    aclrtMemcpy(tilingTensor.mutable_data_ptr(), sizeof(EngramGatherTilingData),
        &tiling, sizeof(EngramGatherTilingData), ACL_MEMCPY_HOST_TO_DEVICE);

    // 调用 kernel
    engram_gather_kernel(blockNum, nullptr, aclStream,
        reinterpret_cast<uint8_t*>(hash_ids.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(offsets.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(embedding_table.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(embeddings.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(tilingTensor.mutable_data_ptr()));

    return embeddings;
}

} // namespace ascend_kernel
