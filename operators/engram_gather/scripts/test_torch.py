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
# PyTorch 通路测试脚本 - engram_gather
# ============================================================================
# 加载 libengram_gather_ops.so，调用 torch.ops.npu.engram_gather，
# 与 golden.py 的 numpy 参考实现对比，验证 PyTorch 通路正确性。
#
# 输入:
#   hash_ids        : [B, L, 16]    int64
#   offsets         : [16]          int64
#   embedding_table : [total_N, 64] bfloat16
# 输出:
#   embeddings      : [B, L, 1024]  bfloat16
# ============================================================================

import sys
import os

import numpy as np
import torch
import torch_npu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import compute_golden
from bf16_utils import f32_to_bf16_bytes, bf16_bytes_to_f32

# 算子配置
SO_NAME = "libengram_gather_ops.so"   # .so 文件名，需与 CMakeLists.txt target 一致
OP_NAME = "engram_gather"             # 算子名称，需与 register.cpp 注册名一致

# 容差：gather 是纯搬运，bf16 精度应位精确；保留宽松容差容纳 bf16 表示差异
ATOL = 1e-2
RTOL = 1e-2

# 测试规格常量
H = 16
D_HEAD = 64
E = H * D_HEAD  # 1024


def make_test_case(B, L, total_N, per_head_N, seed=0):
    """生成一个测试用例的输入张量。

    Returns:
        (hash_ids, offsets, embedding_table) 均为 CPU torch.Tensor
            hash_ids:        [B, L, H]    int64
            offsets:         [H]          int64
            embedding_table: [total_N, D_head] bfloat16
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    hash_ids = torch.randint(0, per_head_N, (B, L, H), dtype=torch.int64)
    offsets = (torch.arange(H, dtype=torch.int64) * per_head_N)

    # 生成 float32 表，量化为 bf16
    table_f32 = torch.randn(total_N, D_HEAD, dtype=torch.float32)
    embedding_table = table_f32.to(torch.bfloat16)

    return hash_ids, offsets, embedding_table


def run_test(name, hash_ids, offsets, embedding_table):
    """运行单个测试用例，返回 (name, passed, max_diff)"""
    op_fn = getattr(torch.ops.npu, OP_NAME)

    # NPU 执行
    y = op_fn(hash_ids.npu(), offsets.npu(), embedding_table.npu())
    y_cpu = y.cpu().to(torch.float32)

    # golden（numpy 计算，需 bf16 精度的 float32 表）
    table_f32 = embedding_table.to(torch.float32).numpy()
    hash_ids_np = hash_ids.numpy()
    offsets_np = offsets.numpy()
    golden_f32 = compute_golden(hash_ids_np, offsets_np, table_f32)
    golden_cpu = torch.from_numpy(golden_f32)

    max_diff = torch.max(torch.abs(y_cpu - golden_cpu)).item()
    passed = torch.allclose(y_cpu, golden_cpu, atol=ATOL, rtol=RTOL)
    return name, passed, max_diff


def main():
    # 加载算子库
    so_path = os.path.join("build", SO_NAME)
    if not os.path.exists(so_path):
        print(f"ERROR: {so_path} not found. Run 'cmake .. && make' first.")
        sys.exit(1)
    torch.ops.load_library(so_path)

    results = []

    # P1: 标准规格 B=2, L=128, total_N=100000
    h_ids, off, tbl = make_test_case(
        B=2, L=128, total_N=100000, per_head_N=1000, seed=0)
    results.append(run_test("P1 standard (B=2,L=128)", h_ids, off, tbl))

    # P2: 小 batch B=1, L=64，确保单核/尾核路径覆盖
    h_ids, off, tbl = make_test_case(
        B=1, L=64, total_N=100000, per_head_N=1000, seed=1)
    results.append(run_test("P2 small batch (B=1,L=64)", h_ids, off, tbl))

    # P3: 非 tile 对齐 L=33（TILE_TOKENS=32 的奇数倍），覆盖尾 tile 路径
    h_ids, off, tbl = make_test_case(
        B=1, L=33, total_N=100000, per_head_N=1000, seed=2)
    results.append(run_test("P3 non-aligned (B=1,L=33)", h_ids, off, tbl))

    # P4: 较大 batch B=4, L=256，覆盖多核分发
    h_ids, off, tbl = make_test_case(
        B=4, L=256, total_N=100000, per_head_N=1000, seed=3)
    results.append(run_test("P4 larger (B=4,L=256)", h_ids, off, tbl))

    # 汇总
    total = len(results)
    passed = sum(r[1] for r in results)
    failed = total - passed
    print(f"\n{'='*60}")
    print(f"PyTorch test results ({OP_NAME})")
    print(f"{'='*60}")
    for name, ok, diff in results:
        status = 'PASSED' if ok else 'FAILED'
        print(f"  {name}: {status} (Max diff={diff})")
    print(f"{'='*60}")
    print(f"Total: {total}, Passed: {passed}, Failed: {failed}")
    print(f"Status: {'PASSED' if failed == 0 else 'FAILED'}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
