# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS PROGRAM IS PROVIDED ON AN AS IS BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# Golden 计算 - engram_hash（双通路共用）
# ============================================================================
# 完全复刻 engram_demo_v1.py 的 NgramHashMapping._get_ngram_hashes（第 262-296 行）逻辑：
#     x = input_ids.astype(int64)                       # [B, T]
#     def shift_k(k):
#         if k == 0: return x
#         shifted = np.pad(x, ((0,0),(k,0)), constant_values=pad_id)[:, :T]
#         return shifted                                 # [B, T]
#     base_shifts = [shift_k(k) for k in range(max_ngram_size)]
#     all_hashes = []
#     for n in range(2, max_ngram_size + 1):             # n = 2, 3
#         tokens = base_shifts[:n]
#         mix = tokens[0] * multipliers[0]
#         for k in range(1, n):
#             mix = np.bitwise_xor(mix, tokens[k] * multipliers[k])
#         for j in range(n_head_per_ngram):
#             head_hash = mix % moduli[n-2, j]
#             all_hashes.append(head_hash.astype(int64))
#     return np.stack(all_hashes, axis=2)                # [B, T, n_ngram * n_head]
#
# 本文件被 gen_data.py 和 test_torch.py 共同引用，
# 修改此处即同时更新两条通路的 golden 基准。
# ============================================================================

import numpy as np

# 算子固定维度常量（与 engram_hash_tiling.h 保持一致）
MAX_NGRAM_SIZE = 3   # n-gram 最大阶数
N_HEAD = 8           # 每个 n-gram 的 hash 头数
N_NGRAM = 2          # n-gram 阶数个数（n=2 和 n=3）
N_HASH_OUT = N_NGRAM * N_HEAD  # 输出头数 = 16


def compute_golden(input_ids, multipliers, moduli, pad_id):
    """计算 engram_hash 算子的参考输出。

    完全复刻 engram_demo_v1.py 的 NgramHashMapping._get_ngram_hashes。
    依赖 np.pad 按 batch 独立 padding 的行为：第 0 轴（batch）不 pad，
    第 1 轴（时间）左侧 pad k 个 pad_id，右侧 pad 0，再截断到长度 T，
    等价于每个 batch 内独立做 causal shift。

    Args:
        input_ids  : numpy array [B, L] int64
        multipliers: numpy array [3]   int64
        moduli     : numpy array [16]  int64（布局 [n_ngram, n_head] = [2, 8]）
        pad_id     : int64 标量，左侧不足 token 的填充值

    Returns:
        numpy array [B, L, 16] int64
    """
    x = np.asarray(input_ids, dtype=np.int64)
    B, T = x.shape

    multipliers = np.asarray(multipliers, dtype=np.int64)
    moduli = np.asarray(moduli, dtype=np.int64).reshape(N_NGRAM, N_HEAD)

    # shift_k(k) = x 左移 k 位（按 batch 独立 padding）
    def shift_k(k):
        if k == 0:
            return x
        # np.pad 第 0 轴（batch）不 pad，第 1 轴（时间）左侧 pad k 个 pad_id
        shifted = np.pad(x, ((0, 0), (k, 0)),
                         mode='constant', constant_values=pad_id)[:, :T]
        return shifted

    base_shifts = [shift_k(k) for k in range(MAX_NGRAM_SIZE)]

    all_hashes = []
    for n in range(2, MAX_NGRAM_SIZE + 1):        # n = 2, 3
        n_gram_index = n - 2                      # 0, 1
        tokens = base_shifts[:n]
        # mix = tokens[0] * multipliers[0]
        mix = (tokens[0] * multipliers[0])
        # for k in 1..n: mix ^= tokens[k] * multipliers[k]
        for k in range(1, n):
            mix = np.bitwise_xor(mix, tokens[k] * multipliers[k])
        # 对该 n 的 8 个 head 取模
        for j in range(N_HEAD):
            mod = int(moduli[n_gram_index, j])
            head_hash = mix % mod
            all_hashes.append(head_hash.astype(np.int64, copy=False))

    # 堆叠到最后一维: [B, T, n_ngram * n_head]
    return np.stack(all_hashes, axis=2)
