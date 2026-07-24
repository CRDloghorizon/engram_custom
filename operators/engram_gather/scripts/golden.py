# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# Golden 计算 - engram_gather（双通路共用）
# ============================================================================
# 完全复刻 engram_demo_v1.py 的 MultiHeadEmbedding.forward + Engram.forward 中
# 的 flatten 逻辑：
#     shifted_input_ids = input_ids + offsets          # [B, L, H]
#     output = embedding_table[shifted_input_ids]      # [B, L, H, D_head]
#     output = output.flatten(start_dim=-2)            # [B, L, H*D_head=1024]
#
# 输入:
#   hash_ids        : [B, L, H]        int64
#   offsets         : [H]              int64
#   embedding_table : [total_N, D_head] float32 (已量化为 bf16 精度的 float32 视图)
# 输出:
#   golden          : [B, L, H*D_head]  float32 (与 embedding_table 同精度)
#
# 本文件被 gen_data.py 和 test_torch.py 共同引用，
# 修改此处即同时更新两条通路的 golden 基准。
# ============================================================================

import numpy as np

H = 16
D_HEAD = 64
E = H * D_HEAD  # 1024


def compute_golden(hash_ids, offsets, embedding_table):
    """计算 engram_gather 算子的参考输出。

    完全复刻 MultiHeadEmbedding.forward + Engram.forward 中的 flatten 逻辑：
        shifted = hash_ids + offsets                       # 广播: [B,L,H] + [H]
        output = embedding_table[shifted]                  # [B,L,H,D_head]
        output = output.reshape(B, L, H*D_head)            # flatten(-2)

    Args:
        hash_ids: numpy array [B, L, H] int64
        offsets: numpy array [H] int64
        embedding_table: numpy array [total_N, D_head] float32
                         （已是 bf16 精度后的 float32，便于 numpy 索引）

    Returns:
        numpy array [B, L, H*D_head] float32（与 embedding_table 同精度）
    """
    # offset 广播加法: [B, L, H] + [H] -> [B, L, H]
    # 与 MultiHeadEmbedding.forward 中 shifted_input_ids = input_ids + self.offsets 一致
    shifted_ids = hash_ids + offsets  # numpy 自动广播

    # 边界保护（与 kernel 一致：越界钳到第 0 行）
    total_N = embedding_table.shape[0]
    shifted_ids_clamped = np.clip(shifted_ids, 0, total_N - 1)

    # 高级索引 gather: output[b, l, h, :] = embedding_table[shifted[b, l, h], :]
    # 对应 MultiHeadEmbedding.forward 中 output = self.embedding(shifted_input_ids)
    # numpy 直接支持: embedding_table[shifted_ids_clamped] 形状为 [B, L, H, D_head]
    output = embedding_table[shifted_ids_clamped]  # [B, L, H, D_head]

    # flatten 最后两维: [B, L, H*D_head]
    # 对应 Engram.forward 中 .flatten(start_dim=-2)
    B, L = hash_ids.shape[0], hash_ids.shape[1]
    output = output.reshape(B, L, H * D_HEAD)

    return output
