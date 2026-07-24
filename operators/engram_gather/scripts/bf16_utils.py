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
# bf16 工具 - engram_gather 测试脚本共用
# ============================================================================
# numpy 原生不支持 bfloat16，这里通过 ml_dtypes（优先）或 float32<->uint16
# 截断方式实现 bf16 与 float32 之间的相互转换，供 gen_data.py / golden.py /
# verify_result.py 共用。
# ============================================================================

import numpy as np

# 优先使用 ml_dtypes（Google 开源，提供 numpy 原生 bf16 支持）
try:
    import ml_dtypes
    BF16_DTYPE = ml_dtypes.bfloat16
    _HAS_ML_DTYPES = True
except ImportError:
    BF16_DTYPE = None
    _HAS_ML_DTYPES = False


def f32_to_bf16_bytes(arr_f32):
    """将 float32 数组转为 bf16 字节（uint16 视图），用于写入 .bin。

    若 ml_dtypes 可用，使用其原生转换；否则手动截断 float32 的低 16 位
    （round-to-nearest-even），保留高 16 位作为 bf16。
    """
    if _HAS_ML_DTYPES:
        bf16 = arr_f32.astype(BF16_DTYPE)
        return bf16.view(np.uint16)
    # 手动实现: float32 -> uint32 -> 截断低16位 -> uint16
    u32 = arr_f32.astype(np.float32).view(np.uint32)
    # round-to-nearest-even: 加 0x7FFF + (lsb & 1) 后截断
    lsb = (u32 >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    u32_rounded = u32 + rounding_bias
    bf16_bits = (u32_rounded >> 16).astype(np.uint16)
    return bf16_bits


def bf16_bytes_to_f32(bf16_uint16):
    """将 bf16 字节（uint16 视图）转回 float32 数组，用于读取 .bin 后做比较。"""
    if _HAS_ML_DTYPES:
        bf16 = bf16_uint16.view(BF16_DTYPE)
        return bf16.astype(np.float32)
    # 手动实现: uint16 -> uint32 (高16位填0) -> float32
    u32 = bf16_uint16.astype(np.uint32) << 16
    return u32.view(np.float32)
