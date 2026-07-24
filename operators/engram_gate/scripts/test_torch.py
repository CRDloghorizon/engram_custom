#!/usr/bin/env python3
"""PyTorch 通路验证 engram_gate 算子。"""

import torch
import numpy as np
import os
import sys

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RTOL = 1e-2
ATOL = 1e-2


def rms_norm(x, gamma, eps=1e-6):
    """RMSNorm: x / sqrt(mean(x^2) + eps) * gamma"""
    rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + eps)
    return (x.float() / rms) * gamma.float()


def compute_ref(embeddings, hidden_states, value_proj_w, value_proj_b,
                key_proj_w, key_proj_b, norm1_w, norm2_w):
    """Reference implementation (same as golden.py)."""
    B, L, E = embeddings.shape
    HC, D = hidden_states.shape[2], hidden_states.shape[3]

    emb = embeddings.float()
    hs = hidden_states.float()
    vw = value_proj_w.float().T  # [D, E] -> [E, D]
    vb = value_proj_b.float()
    kw = key_proj_w.float()
    kb = key_proj_b.float()
    n1w = norm1_w.float()
    n2w = norm2_w.float()

    out = torch.zeros(B, L, HC, D, dtype=torch.float32)

    for b in range(B):
        for t in range(L):
            val = emb[b, t, :] @ vw + vb
            for hc in range(HC):
                key = emb[b, t, :] @ kw[hc, :, :].T + kb[hc, :]
                normed_key = rms_norm(key, n1w[hc, :])
                normed_query = rms_norm(hs[b, t, hc, :], n2w[hc, :])
                gate_score = torch.sum(normed_key * normed_query) / np.sqrt(D)
                gate = torch.sqrt(torch.clamp(torch.abs(gate_score), min=1e-6))
                if gate_score < 0:
                    gate = -gate
                gate = torch.sigmoid(gate)
                out[b, t, hc, :] = gate * val

    return out.half()


def test_case(B, L, E, HC, D, label=""):
    """Test engram_gate with given shapes."""
    torch.manual_seed(42)

    embeddings = torch.randn(B, L, E, dtype=torch.bfloat16, device="npu")
    hidden_states = torch.randn(B, L, HC, D, dtype=torch.float16, device="npu")
    value_proj_w = torch.randn(D, E, dtype=torch.float16, device="npu") * 0.02
    value_proj_b = torch.randn(D, dtype=torch.float16, device="npu") * 0.02
    key_proj_w = torch.randn(HC, D, E, dtype=torch.float16, device="npu") * 0.02
    key_proj_b = torch.randn(HC, D, dtype=torch.float16, device="npu") * 0.02
    norm1_w = torch.randn(HC, D, dtype=torch.float16, device="npu") * 0.02 + 1.0
    norm2_w = torch.randn(HC, D, dtype=torch.float16, device="npu") * 0.02 + 1.0

    # Call operator
    result = torch.ops.npu.engram_gate(
        embeddings, hidden_states,
        value_proj_w, value_proj_b,
        key_proj_w, key_proj_b,
        norm1_w, norm2_w
    )

    # Compute reference
    ref = compute_ref(
        embeddings.cpu(), hidden_states.cpu(),
        value_proj_w.cpu(), value_proj_b.cpu(),
        key_proj_w.cpu(), key_proj_b.cpu(),
        norm1_w.cpu(), norm2_w.cpu()
    )

    result_cpu = result.cpu().float()
    ref_cpu = ref.float()

    diff = (result_cpu - ref_cpu).abs()
    rel_err = diff / ref_cpu.abs().clamp_min(ATOL)
    max_rel = rel_err.max().item()
    max_abs = diff.max().item()

    total = result.numel()
    mismatch = ((diff > ATOL) & (rel_err > RTOL)).sum().item()
    pass_ratio = 1.0 - mismatch / total

    status = "PASS" if pass_ratio >= 0.99 else "FAIL"
    print(f"\n  {label} [{B},{L},{E},{HC},{D}]: {status}")
    print(f"    max_abs={max_abs:.6e}, max_rel={max_rel:.6e}, mismatch={mismatch}/{total}")

    return status == "PASS"


def main():
    print("=" * 60)
    print("  engram_gate PyTorch 通路验证")
    print("=" * 60)

    # Load the extension (relative to operator root)
    op_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lib_path = os.path.join(op_dir, "build", "engram_gate_pyext.so")
    print(f"  Loading: {lib_path}")
    torch.ops.load_library(lib_path)

    all_pass = True

    # Test default shape
    all_pass &= test_case(B=2, L=128, E=1024, HC=4, D=1024, label="default")

    # Test small shape
    all_pass &= test_case(B=1, L=32, E=1024, HC=4, D=1024, label="small")

    # Test single batch
    all_pass &= test_case(B=4, L=64, E=1024, HC=4, D=1024, label="B4_L64")

    print(f"\n{'='*60}")
    print(f"  Overall: {'PASS' if all_pass else 'FAIL'}")
    print(f"{'='*60}")

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()