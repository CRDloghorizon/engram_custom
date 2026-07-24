/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

// ============================================================================
// PyTorch Extension - engram_gate 算子 (bare_mix 架构)
// ============================================================================
// 架构: AIC (Cube Core) + AIV (Vector Core) 混合
//   AIC: 单次 Matmul (embeddings @ combined_weight + bias → intermediate)
//   AIV: RMSNorm + Gate + multiply → output
//
// combined_weight = stack([value_proj_w.T, key_proj_w[0].T, ..., key_proj_w[3].T])  [E, 5*D]
// combined_bias   = stack([value_proj_b,   key_proj_b[0],   ..., key_proj_b[3]])    [5*D]
// ============================================================================

#define ASCENDC_CUBE_ONLY

#include "kernel_operator.h"
#include "ops.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/engram_gate_tiling.h"

using namespace matmul;

namespace ascend_kernel {

// ============================================================================
// 生成 matmul tiling
// ============================================================================
static void GenerateTiling(platform_ascendc::PlatformAscendC* ascendcPlatform,
                           uint64_t M, uint64_t N, uint64_t K,
                           uint8_t* tilingBuf, uint32_t& tilingSize)
{
    matmul_tiling::TPosition leftPosition = matmul_tiling::TPosition::GM;
    matmul_tiling::CubeFormat leftFormat = matmul_tiling::CubeFormat::ND;
    matmul_tiling::DataType leftDtype = matmul_tiling::DataType::DT_BF16;
    bool isTransA = false;

    matmul_tiling::TPosition rightPosition = matmul_tiling::TPosition::GM;
    matmul_tiling::CubeFormat rightFormat = matmul_tiling::CubeFormat::ND;
    matmul_tiling::DataType rightDtype = matmul_tiling::DataType::DT_FLOAT16;
    bool isTransB = false;

    matmul_tiling::TPosition resultPosition = matmul_tiling::TPosition::VECIN;
    matmul_tiling::CubeFormat resultFormat = matmul_tiling::CubeFormat::ND;
    matmul_tiling::DataType resultDtype = matmul_tiling::DataType::DT_FLOAT;

    matmul_tiling::TPosition biasPosition = matmul_tiling::TPosition::GM;
    matmul_tiling::CubeFormat biasFormat = matmul_tiling::CubeFormat::ND;
    matmul_tiling::DataType biasDtype = matmul_tiling::DataType::DT_FLOAT16;
    bool isBias = true;

    optiling::TCubeTiling tilingData;
    matmul_tiling::MatmulApiTiling tilingApi(*ascendcPlatform);

    tilingApi.SetAType(leftPosition, leftFormat, leftDtype, isTransA);
    tilingApi.SetBType(rightPosition, rightFormat, rightDtype, isTransB);
    tilingApi.SetCType(resultPosition, resultFormat, resultDtype);
    tilingApi.SetBiasType(biasPosition, biasFormat, biasDtype);

    tilingApi.SetOrgShape(M, N, K);
    tilingApi.SetShape(M, N, K);
    tilingApi.SetBias(isBias);
    tilingApi.SetTraverse(matmul_tiling::MatrixTraverse::FIRSTM);

    int64_t res = tilingApi.GetTiling(tilingData);
    if (res == -1) {
        std::cout << "gen tiling failed" << std::endl;
        return;
    }
    tilingSize = tilingData.GetDataSize();
    tilingData.SaveToBuffer(tilingBuf, tilingSize);
}

// ============================================================================
// 构建 combined_weight = stack([value_proj_w.T, key_proj_w[0].T, ..., key_proj_w[3].T])
//   输入: value_proj_w [D, E] fp16, key_proj_w [HC, D, E] fp16
//   输出: combined_weight [E, 5*D] fp16 (先转置再拼接)
//   combined_weight[:, i*D:(i+1)*D] = weight_i.T  (weight_0 = value_proj_w, weight_{1..4} = key_proj_w[0..3])
// ============================================================================
static at::Tensor BuildCombinedWeight(const at::Tensor& value_proj_w,
                                       const at::Tensor& key_proj_w)
{
    // value_proj_w: [D, E] → transpose → [E, D]
    auto vw_t = value_proj_w.t().contiguous();

    // key_proj_w: [HC, D, E] → 每个 head 转置为 [E, D] 再拼接
    std::vector<at::Tensor> weight_parts;
    weight_parts.push_back(vw_t);
    for (int64_t hc = 0; hc < HC; hc++) {
        auto kw_hc = key_proj_w[hc].t().contiguous();  // [D, E] → [E, D]
        weight_parts.push_back(kw_hc);
    }
    return at::cat(weight_parts, 1);  // [E, 5*D]
}

// ============================================================================
// 构建 combined_bias = stack([value_proj_b, key_proj_b[0], ..., key_proj_b[3]])
//   输入: value_proj_b [D] fp16, key_proj_b [HC, D] fp16
//   输出: combined_bias [5*D] fp16
// ============================================================================
static at::Tensor BuildCombinedBias(const at::Tensor& value_proj_b,
                                     const at::Tensor& key_proj_b)
{
    std::vector<at::Tensor> bias_parts;
    bias_parts.push_back(value_proj_b.contiguous());
    for (int64_t hc = 0; hc < HC; hc++) {
        bias_parts.push_back(key_proj_b[hc].contiguous());
    }
    return at::cat(bias_parts, 0);  // [5*D]
}

// ============================================================================
// 算子入口
// ============================================================================
at::Tensor engram_gate_torch(const at::Tensor& embeddings,
                             const at::Tensor& hidden_states,
                             const at::Tensor& value_proj_w,
                             const at::Tensor& value_proj_b,
                             const at::Tensor& key_proj_w,
                             const at::Tensor& key_proj_b,
                             const at::Tensor& norm1_w,
                             const at::Tensor& norm2_w)
{
    // ---- Shape 校验 ----
    TORCH_CHECK(embeddings.dim() == 3, "embeddings must be 3D [B, L, E]");
    TORCH_CHECK(hidden_states.dim() == 4, "hidden_states must be 4D [B, L, HC, D]");
    TORCH_CHECK(value_proj_w.dim() == 2, "value_proj_w must be 2D [D, E]");
    TORCH_CHECK(value_proj_b.dim() == 1, "value_proj_b must be 1D [D]");
    TORCH_CHECK(key_proj_w.dim() == 3, "key_proj_w must be 3D [HC, D, E]");
    TORCH_CHECK(key_proj_b.dim() == 2, "key_proj_b must be 2D [HC, D]");
    TORCH_CHECK(norm1_w.dim() == 2, "norm1_w must be 2D [HC, D]");
    TORCH_CHECK(norm2_w.dim() == 2, "norm2_w must be 2D [HC, D]");

    int64_t B = embeddings.size(0);
    int64_t L = embeddings.size(1);
    int64_t E_val = embeddings.size(2);
    int64_t HC_val = hidden_states.size(2);
    int64_t D_val = hidden_states.size(3);

    TORCH_CHECK(E_val == E, "embeddings dim[2] must be ", E);
    TORCH_CHECK(HC_val == HC, "hidden_states dim[2] must be ", HC);
    TORCH_CHECK(D_val == D, "hidden_states dim[3] must be ", D);

    // ---- Dtype 校验 ----
    TORCH_CHECK(embeddings.scalar_type() == at::kBFloat16, "embeddings must be bf16");
    TORCH_CHECK(hidden_states.scalar_type() == at::kHalf, "hidden_states must be fp16");
    TORCH_CHECK(value_proj_w.scalar_type() == at::kHalf, "value_proj_w must be fp16");
    TORCH_CHECK(value_proj_b.scalar_type() == at::kHalf, "value_proj_b must be fp16");
    TORCH_CHECK(key_proj_w.scalar_type() == at::kHalf, "key_proj_w must be fp16");
    TORCH_CHECK(key_proj_b.scalar_type() == at::kHalf, "key_proj_b must be fp16");
    TORCH_CHECK(norm1_w.scalar_type() == at::kHalf, "norm1_w must be fp16");
    TORCH_CHECK(norm2_w.scalar_type() == at::kHalf, "norm2_w must be fp16");

    // ---- 确保数据连续 ----
    auto emb_cont = embeddings.contiguous();
    auto hs_cont = hidden_states.contiguous();
    auto n1_cont = norm1_w.contiguous();
    auto n2_cont = norm2_w.contiguous();

    // ---- 构建 combined_weight 和 combined_bias ----
    auto combined_weight = BuildCombinedWeight(value_proj_w, key_proj_w);
    auto combined_bias = BuildCombinedBias(value_proj_b, key_proj_b);

    // ---- 分配输出 ----
    auto out = at::empty({B, L, HC, D}, hidden_states.options());

    // ---- Matmul 维度 ----
    uint64_t totalTokens = B * L;
    uint64_t M = totalTokens;
    uint64_t N = COMBINED_N;   // 5 * D = 5120
    uint64_t K = E;            // 1024

    // ---- 生成 matmul tiling ----
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t tilingSize = sizeof(TCubeTiling);
    std::vector<uint8_t> tilingBuf(tilingSize);
    GenerateTiling(ascendcPlatform, M, N, K, tilingBuf.data(), tilingSize);

    // ---- 分配 intermediate buffer ----
    auto intermediate = at::empty({static_cast<int64_t>(M), static_cast<int64_t>(N)},
                                  emb_cont.options().dtype(at::kFloat));

    // ---- 分配 workspace ----
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());
    auto workspace = at::empty({static_cast<int64_t>(systemWorkspaceSize)},
                                emb_cont.options().dtype(at::kByte));

    // ---- 分配 totalTokens buffer (uint64_t) ----
    auto totalTokensTensor = at::empty({1}, emb_cont.options().dtype(at::kLong));
    *reinterpret_cast<uint64_t*>(totalTokensTensor.data_ptr()) = totalTokens;

    // ---- 获取当前 stream ----
    aclrtStream stream = at_npu::native::getCurrentNPUStream().stream();

    // ---- 调用核函数 ----
    engram_gate_kernel<<<1, nullptr, stream>>>(
        emb_cont.data_ptr(),
        combined_weight.data_ptr(),
        combined_bias.data_ptr(),
        hs_cont.data_ptr(),
        n1_cont.data_ptr(),
        n2_cont.data_ptr(),
        intermediate.data_ptr(),
        out.data_ptr(),
        workspace.data_ptr(),
        tilingBuf.data(),
        totalTokensTensor.data_ptr());

    return out;
}

} // namespace ascend_kernel