#!/usr/bin/env python3
"""生成 engram_gate 算子测试数据。"""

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
    p.add_argument("--E", type=int, default=1024)
    p.add_argument("--HC", type=int, default=4)
    p.add_argument("--D", type=int, default=1024)
    p.add_argument("--input_dir", type=str, default="input")
    p.add_argument("--golden_dir", type=str, default="output")
    args = p.parse_args()

    B, L, E, HC, D = args.B, args.L, args.E, args.HC, args.D

    np.random.seed(42)

    # embeddings: [B, L, E] bf16
    embeddings = np.random.randn(B, L, E).astype(np.float32)
    embeddings_bf16 = np.frombuffer(
        embeddings.astype(np.float16).tobytes(), dtype=np.uint16
    ).view(np.float16).reshape(B, L, E).astype(np.float16)

    # hidden_states: [B, L, HC, D] fp16
    hidden_states = np.random.randn(B, L, HC, D).astype(np.float16)

    # value_proj_w: [D, E] fp16
    value_proj_w = np.random.randn(D, E).astype(np.float32) * 0.02
    value_proj_w_fp16 = value_proj_w.astype(np.float16)

    # value_proj_b: [D] fp16
    value_proj_b = np.random.randn(D).astype(np.float32) * 0.02
    value_proj_b_fp16 = value_proj_b.astype(np.float16)

    # key_proj_w: [HC, D, E] fp16
    key_proj_w = np.random.randn(HC, D, E).astype(np.float32) * 0.02
    key_proj_w_fp16 = key_proj_w.astype(np.float16)

    # key_proj_b: [HC, D] fp16
    key_proj_b = np.random.randn(HC, D).astype(np.float32) * 0.02
    key_proj_b_fp16 = key_proj_b.astype(np.float16)

    # norm1_w: [HC, D] fp16 (RMSNorm gamma for key)
    norm1_w = np.random.randn(HC, D).astype(np.float32) * 0.02 + 1.0
    norm1_w_fp16 = norm1_w.astype(np.float16)

    # norm2_w: [HC, D] fp16 (RMSNorm gamma for query)
    norm2_w = np.random.randn(HC, D).astype(np.float32) * 0.02 + 1.0
    norm2_w_fp16 = norm2_w.astype(np.float16)

    print("Generating test data:")
    print(f"  B={B}, L={L}, E={E}, HC={HC}, D={D}")
    print(f"  embeddings: {embeddings_bf16.shape} {embeddings_bf16.dtype}")
    print(f"  hidden_states: {hidden_states.shape} {hidden_states.dtype}")
    print(f"  value_proj_w: {value_proj_w_fp16.shape} {value_proj_w_fp16.dtype}")
    print(f"  value_proj_b: {value_proj_b_fp16.shape} {value_proj_b_fp16.dtype}")
    print(f"  key_proj_w: {key_proj_w_fp16.shape} {key_proj_w_fp16.dtype}")
    print(f"  key_proj_b: {key_proj_b_fp16.shape} {key_proj_b_fp16.dtype}")
    print(f"  norm1_w: {norm1_w_fp16.shape} {norm1_w_fp16.dtype}")
    print(f"  norm2_w: {norm2_w_fp16.shape} {norm2_w_fp16.dtype}")

    # Write binary files
    write_bin(embeddings_bf16, os.path.join(args.input_dir, "embeddings.bin"))
    write_bin(hidden_states, os.path.join(args.input_dir, "hidden_states.bin"))
    write_bin(value_proj_w_fp16, os.path.join(args.input_dir, "value_proj_w.bin"))
    write_bin(value_proj_b_fp16, os.path.join(args.input_dir, "value_proj_b.bin"))
    write_bin(key_proj_w_fp16, os.path.join(args.input_dir, "key_proj_w.bin"))
    write_bin(key_proj_b_fp16, os.path.join(args.input_dir, "key_proj_b.bin"))
    write_bin(norm1_w_fp16, os.path.join(args.input_dir, "norm1_w.bin"))
    write_bin(norm2_w_fp16, os.path.join(args.input_dir, "norm2_w.bin"))

    # ---- 构建 combined_weight [E, 5*D] fp16 ----
    # combined_weight = stack([value_proj_w.T, key_proj_w[0].T, ..., key_proj_w[3].T])
    combined_weight_parts = [value_proj_w_fp16.T]
    for hc in range(HC):
        combined_weight_parts.append(key_proj_w_fp16[hc].T)
    combined_weight = np.concatenate(combined_weight_parts, axis=1).astype(np.float16)
    write_bin(combined_weight, os.path.join(args.input_dir, "combined_weight.bin"))

    # ---- 构建 combined_bias [5*D] fp16 ----
    combined_bias = np.concatenate(
        [value_proj_b_fp16] + [key_proj_b_fp16[hc] for hc in range(HC)], axis=0
    ).astype(np.float16)
    write_bin(combined_bias, os.path.join(args.input_dir, "combined_bias.bin"))

    print(f"  combined_weight: {combined_weight.shape} {combined_weight.dtype}")
    print(f"  combined_bias: {combined_bias.shape} {combined_bias.dtype}")
    print("Test data written to:", args.input_dir)


if __name__ == "__main__":
    main()