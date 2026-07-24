# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
project(engram_shortconv)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fstack-protector-all -fexceptions")

find_package(CANN REQUIRED)

file(GLOB KERNEL_SRCS op_kernel/*.asc)

add_op_compile(engram_shortconv_kernel
    ${KERNEL_SRCS}
    ASCENDCC_KERNEL_COMPILE
)

file(GLOB HOST_SRCS op_host/*.asc)

add_op_compile(engram_shortconv_host
    ${HOST_SRCS}
    ASCENDCC_HOST_COMPILE
)

add_executable(engram_shortconv ${HOST_SRCS})
target_link_libraries(engram_shortconv
    ascendcl
    engram_shortconv_kernel
    engram_shortconv_host
)

file(GLOB PYTHON_EXT_SRCS op_extension/*.cpp)

add_op_extension(engram_shortconv_pyext
    ${PYTHON_EXT_SRCS}
    ENGRAM_SHORTCONV
)