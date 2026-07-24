#!/usr/bin/env python3
"""Generate golden data for engram_shortconv operator.

Implements ShortConv.forward logic from engram_demo_v1.py:
  Depthwise separable causal 1D convolution (groups=HC*D, kernel_size=4, dilation=3)
  + RMSNorm (per group) + SiLU activation.
"""

import argparse
import numpy as np
import os


DILATION = 3  # max_ngram_size


def compute_golden(gated_value, conv_w, norm_w):
    """Compute engram_shortconv golden output."""
    B, L, HC, D = gated_value.shape
    K = conv_w.shape[2]  # kernel_size

    gv = gated_value.astype(np.float64)
    cw = conv_w.astype(np.float64)  # [HC*D, 1, K]
    nw = norm_w.astype(np.float64)  # [HC, D]

    out = np.zeros((B, L, HC, D), dtype=np.float64)

    for b in range(B):
        for hc in range(HC):
            for d in range(D):
                g = hc * D + d
                gamma = nw[hc, d]

                # Causal 1D convolution for this group
                conv_out = np.zeros(L, dtype=np.float64)
                for t in range(L):
                    s = 0.0
                    for k in range(K):
                        idx = t - k * DILATION
                        if idx >= 0:
                            s += cw[g, 0, k] * gv[b, idx, hc, d]
                    conv_out[t] = s

                # RMSNorm
                rms = np.sqrt(np.mean(conv_out ** 2) + 1e-6)
                normed = conv_out / rms * gamma

                # SiLU: x * sigmoid(x)
                silu = normed / (1.0 + np.exp(-normed))

                out[b, :, hc, d] = silu

    return out.astype(np.float16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=2)
    p.add_argument("--L", type=int, default=128)
    p.add_argument("--HC", type=int, default=4)
    p.add_argument("--D", type=int, default=1024)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--input_dir", type=str, default="input")
    p.add_argument("--golden_dir", type=str, default="output")
    args = p.parse_args()

    B, L, HC, D, K = args.B, args.L, args.HC, args.D, args.K

    gated_value = np.fromfile(os.path.join(args.input_dir, "gated_value.bin"),
                              dtype=np.float16).reshape(B, L, HC, D)
    conv_w = np.fromfile(os.path.join(args.input_dir, "conv_w.bin"),
                         dtype=np.float16).reshape(HC * D, 1, K)
    norm_w = np.fromfile(os.path.join(args.input_dir, "norm_w.bin"),
                         dtype=np.float16).reshape(HC, D)

    golden = compute_golden(gated_value, conv_w, norm_w)

    print(f"Golden output: {golden.shape} {golden.dtype}")
    print(f"  Output range: [{golden.min():.6f}, {golden.max():.6f}]")

    os.makedirs(args.golden_dir, exist_ok=True)
    golden.tofile(os.path.join(args.golden_dir, "output_golden.bin"))

    print("Golden data written to:", args.golden_dir)


if __name__ == "__main__":
    main()