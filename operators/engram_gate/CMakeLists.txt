# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
project(engram_gate)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fstack-protector-all -fexceptions")

# 查找 CANN 包
find_package(CANN REQUIRED)

# Kernel 编译
file(GLOB KERNEL_SRCS op_kernel/*.asc)

add_op_compile(engram_gate_kernel
    ${KERNEL_SRCS}
    ASCENDCC_KERNEL_COMPILE
)

# Host 编译
file(GLOB HOST_SRCS op_host/*.asc)

add_op_compile(engram_gate_host
    ${HOST_SRCS}
    ASCENDCC_HOST_COMPILE
)

# 生成可执行文件（用于直调测试）
add_executable(engram_gate ${HOST_SRCS})
target_link_libraries(engram_gate
    ascendcl
    engram_gate_kernel
    engram_gate_host
)

# Op Extension 编译
file(GLOB PYTHON_EXT_SRCS op_extension/*.cpp)

add_op_extension(engram_gate_pyext
    ${PYTHON_EXT_SRCS}
    ENGRAM_GATE
)