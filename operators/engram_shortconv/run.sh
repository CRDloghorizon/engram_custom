#!/bin/bash
# ============================================================================
# engram_shortconv 算子 - 编译、运行、验证脚本
# ============================================================================
# 用法:
#   bash run.sh build      # 编译
#   bash run.sh data       # 生成测试数据
#   bash run.sh run        # 运行直调测试
#   bash run.sh verify     # 精度验证
#   bash run.sh all        # 完整流程
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

B=2
L=128
HC=4
D=1024
K=4

build() {
    echo "========== 编译 engram_shortconv =========="
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    cmake .. -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc
    make -j
    echo "编译完成"
}

gen_data() {
    echo "========== 生成测试数据 =========="
    mkdir -p "${SCRIPT_DIR}/input" "${SCRIPT_DIR}/output"
    python "${SCRIPT_DIR}/scripts/gen_data.py" \
        --B ${B} --L ${L} --HC ${HC} --D ${D} --K ${K} \
        --input_dir "${SCRIPT_DIR}/input" \
        --golden_dir "${SCRIPT_DIR}/output"
    echo "数据生成完成"
}

run() {
    echo "========== 运行直调测试 =========="
    cd "${BUILD_DIR}"
    ./engram_shortconv
    echo "运行完成"
}

verify() {
    echo "========== 精度验证 =========="
    python "${SCRIPT_DIR}/scripts/verify_result.py" \
        --B ${B} --L ${L} --HC ${HC} --D ${D} \
        --input_dir "${SCRIPT_DIR}/input" \
        --output_dir "${SCRIPT_DIR}/output"
    echo "验证完成"
}

case "${1:-all}" in
    build)
        build
        ;;
    data)
        gen_data
        ;;
    run)
        run
        ;;
    verify)
        verify
        ;;
    all)
        build
        gen_data
        run
        verify
        ;;
    *)
        echo "用法: bash run.sh {build|data|run|verify|all}"
        exit 1
        ;;
esac