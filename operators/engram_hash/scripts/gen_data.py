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
# 测试数据生成脚本 - engram_hash
# ============================================================================
# 生成测试输入 .bin 文件，并调用 golden.py 计算参考输出。
#
# 测试规格（与 op_host/engram_hash.asc 中保持一致）:
#   B = 2, L = 128, totalTokens = 256
#   MAX_NGRAM_SIZE = 3, N_HEAD = 8, N_HASH_OUT = 16
#
# 产出文件:
#   input/input_ids.bin   : [B*L=256] int64
#   input/multipliers.bin : [3]       int64
#   input/moduli.bin      : [16]      int64 (布局 [n_ngram, n_head] = [2, 8])
#   output/golden.bin     : [B*L*16]  int64
#
# 数据生成逻辑（复刻 engram_demo_v1.py 的 NgramHashMapping.__init__）:
#   - multipliers: 随机奇数，范围 [0, max_long//vocab_size) 内的偶数 + 1
#   - moduli: 大质数，从 vocab_size-1 开始按 find_next_prime 顺序搜索，
#             全局去重（seen_primes 跨 ngram 共享）
# ============================================================================

import numpy as np
import os
import sys

# 优先使用 sympy（与 engram_demo_v1.py 一致），缺失时用内置质数判定回退
try:
    from sympy import isprime as _isprime
except ImportError:
    def _isprime(n):
        if n < 2:
            return False
        if n < 4:
            return True
        if n % 2 == 0:
            return False
        i = 3
        while i * i <= n:
            if n % i == 0:
                return False
            i += 2
        return True

from golden import compute_golden, MAX_NGRAM_SIZE, N_HEAD, N_NGRAM, N_HASH_OUT

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 测试数据规格参数（需与 op_host/engram_hash.asc 中保持一致）
B = 2
L = 128
TOTAL_TOKENS = B * L
PAD_ID = 2  # 与 engram_demo_v1.py 默认 pad_id 一致

# 词表大小（参考 engram_demo_v1.py 的 engram_vocab_size[0] = 129280*5 = 646400）
VOCAB_SIZE = 129280 * 5  # 646400

# ============================================================================
# 生成 multipliers[3]（复刻 engram_demo_v1.py 第 214-231 行）
# ============================================================================
max_long = np.iinfo(np.int64).max
M_max = int(max_long // VOCAB_SIZE)
half_bound = max(1, M_max // 2)
# 使用固定 seed（layer_id=1, seed=0, PRIME_1=10007）
PRIME_1 = 10007
SEED = 0
LAYER_ID = 1
base_seed = int(SEED + PRIME_1 * int(LAYER_ID))
g = np.random.default_rng(base_seed)
r = g.integers(low=0, high=half_bound, size=(MAX_NGRAM_SIZE,), dtype=np.int64)
multipliers = (r * 2 + 1).astype(np.int64)  # 随机奇数
assert multipliers.shape == (MAX_NGRAM_SIZE,)

# ============================================================================
# 生成 moduli[16]（复刻 engram_demo_v1.py 第 235-260 行的
# calculate_vocab_size_across_layers + find_next_prime）
# ============================================================================
def find_next_prime(start, seen_primes):
    candidate = start + 1
    while True:
        if _isprime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1

# 单 layer 的 vocab_size_per_ngram（demo 中两层相同，这里用 layer_id=1 的配置）
vocab_size_per_ngram = [VOCAB_SIZE, VOCAB_SIZE]

seen_primes = set()
all_ngram_moduli = []  # [n_ngram][n_head]
for ngram in range(2, MAX_NGRAM_SIZE + 1):        # ngram = 2, 3
    current_head_sizes = []
    vocab_size = vocab_size_per_ngram[ngram - 2]
    current_prime_search_start = vocab_size - 1
    for _ in range(N_HEAD):
        found_prime = find_next_prime(current_prime_search_start, seen_primes)
        seen_primes.add(found_prime)
        current_head_sizes.append(found_prime)
        current_prime_search_start = found_prime
    all_ngram_moduli.append(current_head_sizes)

# moduli: flatten 为 [16]，布局 [n_ngram, n_head] = [2, 8]
moduli = np.array(all_ngram_moduli, dtype=np.int64).reshape(N_HASH_OUT)
assert moduli.shape == (N_HASH_OUT,)

# ============================================================================
# 生成 input_ids[B, L]（随机 token id，范围 [0, vocab_size)）
# ============================================================================
np.random.seed(0)
input_ids = np.random.randint(0, VOCAB_SIZE, size=(B, L)).astype(np.int64)

# ============================================================================
# 写入输入 .bin
# ============================================================================
input_ids.tofile("input/input_ids.bin")
multipliers.tofile("input/multipliers.bin")
moduli.tofile("input/moduli.bin")

# ============================================================================
# 计算 golden（逻辑定义在 golden.py 中）
# ============================================================================
golden = compute_golden(input_ids, multipliers, moduli, PAD_ID)  # [B, L, 16]
golden.tofile("output/golden.bin")

print(f"Generated test data:")
print(f"  B={B}, L={L}, totalTokens={TOTAL_TOKENS}, pad_id={PAD_ID}")
print(f"  vocab_size={VOCAB_SIZE}")
print(f"  input/input_ids.bin:   shape={input_ids.shape}, dtype={input_ids.dtype}, "
      f"bytes={input_ids.nbytes}")
print(f"  input/multipliers.bin: shape={multipliers.shape}, dtype={multipliers.dtype}, "
      f"bytes={multipliers.nbytes}, values={multipliers.tolist()}")
print(f"  input/moduli.bin:      shape={moduli.shape}, dtype={moduli.dtype}, "
      f"bytes={moduli.nbytes}")
print(f"  output/golden.bin:     shape={golden.shape}, dtype={golden.dtype}, "
      f"bytes={golden.nbytes}")
