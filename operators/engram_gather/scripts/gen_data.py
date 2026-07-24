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
# 测试数据生成脚本 - engram_gather
# ============================================================================
# 生成测试输入 .bin 文件，并调用 golden.py 计算参考输出。
#
# 测试规格（与 op_host/engram_gather.asc 中保持一致）:
#   B = 2, L = 128, H = 16, D_head = 64, E = 1024, total_N = 100000
#
# 产出文件:
#   input/hash_ids.bin        : [B, L, 16]     int64
#   input/offsets.bin         : [16]           int64
#   input/embedding_table.bin : [total_N, 64]  bfloat16 (以 uint16 视图存储)
#   output/golden.bin         : [B, L, 1024]   bfloat16 (以 uint16 视图存储)
# ============================================================================

import numpy as np
import os

from golden import compute_golden
from bf16_utils import f32_to_bf16_bytes

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 测试数据规格参数（需与 op_host/engram_gather.asc 中保持一致）
B = 2
L = 128
H = 16
D_HEAD = 64
E = H * D_HEAD  # 1024
TOTAL_N = 100000

# 每个 head 的虚拟表大小（用于构造累计 offsets）
# offsets[h] = h * PER_HEAD_N，保证 row = hash_ids + offsets 落在
# [h*PER_HEAD_N, (h+1)*PER_HEAD_N) 区间，互不重叠
PER_HEAD_N = 1000

# hash_ids: [B, L, H] int64，范围 [0, PER_HEAD_N)，保证 row 不越界
np.random.seed(0)
hash_ids = np.random.randint(0, PER_HEAD_N, size=(B, L, H)).astype(np.int64)

# offsets: [H] int64，累计偏移 0, 1000, 2000, ..., 15000
# 对应 MultiHeadEmbedding.__init__ 中 offsets 的累计逻辑
offsets = (np.arange(H, dtype=np.int64) * PER_HEAD_N)

# embedding_table: [total_N, D_head] bfloat16
# 先生成 float32 随机数据，再量化为 bf16 精度
# total_N = 100000 > 16000（实际访问范围），多余行不被访问但保证 kernel 边界安全
np.random.seed(42)
table_f32 = np.random.randn(TOTAL_N, D_HEAD).astype(np.float32)

# 量化为 bf16 精度的 float32 视图（供 golden 计算使用，保持与 kernel 同精度）
from bf16_utils import bf16_bytes_to_f32
table_bf16_bytes = f32_to_bf16_bytes(table_f32)             # uint16, shape [total_N, D_head]
table_bf16_f32 = bf16_bytes_to_f32(table_bf16_bytes)        # float32, bf16 精度

# 写入输入 .bin
hash_ids.tofile("input/hash_ids.bin")
offsets.tofile("input/offsets.bin")
table_bf16_bytes.tofile("input/embedding_table.bin")

# 计算 golden（逻辑定义在 golden.py 中，使用 bf16 精度的 float32 表）
golden_f32 = compute_golden(hash_ids, offsets, table_bf16_f32)  # [B, L, E] float32
# golden 也是 bf16 精度，转回 bf16 字节存储
golden_bf16_bytes = f32_to_bf16_bytes(golden_f32)
golden_bf16_bytes.tofile("output/golden.bin")

print(f"Generated test data:")
print(f"  B={B}, L={L}, H={H}, D_head={D_HEAD}, E={E}, total_N={TOTAL_N}")
print(f"  input/hash_ids.bin:        shape={hash_ids.shape}, dtype={hash_ids.dtype}, "
      f"bytes={hash_ids.nbytes}")
print(f"  input/offsets.bin:         shape={offsets.shape}, dtype={offsets.dtype}, "
      f"bytes={offsets.nbytes}")
print(f"  input/embedding_table.bin: shape=({TOTAL_N}, {D_HEAD}), dtype=bfloat16, "
      f"bytes={table_bf16_bytes.nbytes}")
print(f"  output/golden.bin:         shape={golden_f32.shape}, dtype=bfloat16, "
      f"bytes={golden_bf16_bytes.nbytes}")
