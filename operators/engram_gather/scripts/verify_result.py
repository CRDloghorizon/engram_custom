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
# 结果验证脚本 - engram_gather
# ============================================================================
# 读取 kernel 输出和 golden，转为 float32 后做容差对比。
#
# [MODIFY] 调整点:
# 1. dtype: 数据类型（需与 gen_data.py 和 engram_gather.asc 保持一致）
# 2. rtol/atol: 容差参数（根据算子精度要求调整）
# ============================================================================

import numpy as np
import sys
import os

# 添加脚本目录到 path 以便导入 bf16_utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bf16_utils import bf16_bytes_to_f32

# 验证参数
# gather 是纯搬运（无计算），理论上应位精确；但 bf16 存储/加载在某些硬件路径
# 上可能有 NaN/Inf 处理差异，故保留宽松容差以容纳 bf16 表示差异
RTOL = 1e-2   # 相对容差
ATOL = 1e-2   # 绝对容差


def verify_result(output_path, golden_path):
    # 读取 bf16 字节（uint16 视图），转为 float32 做比较
    output_u16 = np.fromfile(output_path, dtype=np.uint16)
    golden_u16 = np.fromfile(golden_path, dtype=np.uint16)

    if output_u16.shape != golden_u16.shape:
        print(f"Shape mismatch: output {output_u16.shape} vs golden {golden_u16.shape}")
        return False

    output_f32 = bf16_bytes_to_f32(output_u16)
    golden_f32 = bf16_bytes_to_f32(golden_u16)

    if np.allclose(output_f32, golden_f32, rtol=RTOL, atol=ATOL, equal_nan=True):
        print(f"Verification PASSED! Shape: {output_f32.shape}")
        diff = np.abs(output_f32 - golden_f32)
        print(f"Max diff: {np.max(diff)}")
        return True
    else:
        diff = np.abs(output_f32 - golden_f32)
        print(f"Verification FAILED!")
        print(f"Max diff: {np.max(diff)}, Mean diff: {np.mean(diff)}")
        mismatches = np.where(diff > ATOL + RTOL * np.abs(golden_f32))[0]
        print(f"Mismatch count: {len(mismatches)} / {len(golden_f32)}")
        # 打印前若干个不匹配项便于调试
        if len(mismatches) > 0:
            print("First 10 mismatches (idx, output, golden):")
            for idx in mismatches[:10]:
                print(f"  [{idx}] out={output_f32[idx]} vs golden={golden_f32[idx]}")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python verify_result.py <output.bin> <golden.bin>")
        sys.exit(1)

    success = verify_result(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)
