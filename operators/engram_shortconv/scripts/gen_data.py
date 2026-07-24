#!/usr/bin/env python3
"""生成 engram_shortconv 算子测试数据。"""

import argparse
import numpy as np
import os
from pathlib import Path


def write_bin(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data.tofile(path)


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
    HC_D = HC * D

    np.random.seed(42)

    # gated_value: [B, L, HC, D] fp16
    gated_value = np.random.randn(B, L, HC, D).astype(np.float16)

    # conv_w: [HC*D, 1, K] fp16
    conv_w = np.random.randn(HC_D, 1, K).astype(np.float32) * 0.02
    conv_w_fp16 = conv_w.astype(np.float16)

    # norm_w: [HC, D] fp16 (RMSNorm gamma)
    norm_w = np.random.randn(HC, D).astype(np.float32) * 0.02 + 1.0
    norm_w_fp16 = norm_w.astype(np.float16)

    print("Generating test data:")
    print(f"  B={B}, L={L}, HC={HC}, D={D}, K={K}")
    print(f"  gated_value: {gated_value.shape} {gated_value.dtype}")
    print(f"  conv_w: {conv_w_fp16.shape} {conv_w_fp16.dtype}")
    print(f"  norm_w: {norm_w_fp16.shape} {norm_w_fp16.dtype}")

    write_bin(gated_value, os.path.join(args.input_dir, "gated_value.bin"))
    write_bin(conv_w_fp16, os.path.join(args.input_dir, "conv_w.bin"))
    write_bin(norm_w_fp16, os.path.join(args.input_dir, "norm_w.bin"))

    print("Test data written to:", args.input_dir)


if __name__ == "__main__":
    main()