#!/usr/bin/env python3
"""PyTorch 通路验证 engram_shortconv 算子。"""

import torch
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RTOL = 1e-2
ATOL = 1e-2
DILATION = 3


def compute_ref(gated_value, conv_w, norm_w):
    """Reference implementation (same as golden.py)."""
    B, L, HC, D = gated_value.shape
    K = conv_w.shape[2]

    gv = gated_value.float()
    cw = conv_w.float()
    nw = norm_w.float()

    out = torch.zeros(B, L, HC, D, dtype=torch.float32)

    for b in range(B):
        for hc in range(HC):
            for d in range(D):
                g = hc * D + d
                gamma = nw[hc, d]

                conv_out = torch.zeros(L)
                for t in range(L):
                    s = 0.0
                    for k in range(K):
                        idx = t - k * DILATION
                        if idx >= 0:
                            s += cw[g, 0, k] * gv[b, idx, hc, d]
                    conv_out[t] = s

                rms = torch.sqrt(torch.mean(conv_out ** 2) + 1e-6)
                normed = conv_out / rms * gamma
                silu = normed * torch.sigmoid(normed)

                out[b, :, hc, d] = silu

    return out.half()


def test_case(B, L, HC, D, K, label=""):
    """Test engram_shortconv with given shapes."""
    torch.manual_seed(42)

    gated_value = torch.randn(B, L, HC, D, dtype=torch.float16, device="npu")
    conv_w = torch.randn(HC * D, 1, K, dtype=torch.float16, device="npu") * 0.02
    norm_w = torch.randn(HC, D, dtype=torch.float16, device="npu") * 0.02 + 1.0

    result = torch.ops.npu.engram_shortconv(gated_value, conv_w, norm_w)

    ref = compute_ref(gated_value.cpu(), conv_w.cpu(), norm_w.cpu())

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
    print(f"\n  {label} [{B},{L},{HC},{D},{K}]: {status}")
    print(f"    max_abs={max_abs:.6e}, max_rel={max_rel:.6e}, mismatch={mismatch}/{total}")

    return status == "PASS"


def main():
    print("=" * 60)
    print("  engram_shortconv PyTorch 通路验证")
    print("=" * 60)

    torch.ops.load_library("build/engram_shortconv_pyext.so")

    all_pass = True

    all_pass &= test_case(B=2, L=128, HC=4, D=1024, K=4, label="default")
    all_pass &= test_case(B=1, L=32, HC=4, D=1024, K=4, label="small")
    all_pass &= test_case(B=4, L=64, HC=4, D=1024, K=4, label="B4_L64")

    print(f"\n{'='*60}")
    print(f"  Overall: {'PASS' if all_pass else 'FAIL'}")
    print(f"{'='*60}")

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()