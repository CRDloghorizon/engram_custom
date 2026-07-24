#!/usr/bin/env python3
"""Generate golden data for engram_gate operator.

This implements the gate logic from engram_demo_v1.py's Engram.forward:
  value = embeddings @ value_proj_w + value_proj_b
  For each hc:
    key = embeddings @ key_proj_w[hc] + key_proj_b[hc]
    normed_key = RMSNorm(key, norm1_w[hc])
    normed_query = RMSNorm(hidden_states[:,:,hc,:], norm2_w[hc])
    gate_score = sum(normed_key * normed_query) / sqrt(D)
    gate_score = abs(gate_score).clamp_min(1e-6).sqrt() * sign(gate_score)
    gate = sigmoid(gate_score)
    gated_value[:,:,hc,:] = gate * value
"""

import argparse
import numpy as np
import os


def rms_norm(x, gamma, eps=1e-6):
    """RMSNorm: x / sqrt(mean(x^2) + eps) * gamma"""
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps)
    return (x.astype(np.float64) / rms) * gamma.astype(np.float64)


def compute_golden(embeddings, hidden_states, value_proj_w, value_proj_b,
                   key_proj_w, key_proj_b, norm1_w, norm2_w):
    """Compute engram_gate golden output."""
    B, L, E = embeddings.shape
    HC, D = hidden_states.shape[2], hidden_states.shape[3]

    # Convert to float64 for precision
    emb = embeddings.astype(np.float64)
    hs = hidden_states.astype(np.float64)
    vw = value_proj_w.astype(np.float64).T  # [D, E] -> [E, D] for matmul
    vb = value_proj_b.astype(np.float64)
    kw = key_proj_w.astype(np.float64)  # [HC, D, E]
    kb = key_proj_b.astype(np.float64)  # [HC, D]
    n1w = norm1_w.astype(np.float64)    # [HC, D]
    n2w = norm2_w.astype(np.float64)    # [HC, D]

    out = np.zeros((B, L, HC, D), dtype=np.float64)

    for b in range(B):
        for t in range(L):
            # value = embeddings[b,t,:] @ vw + vb
            val = emb[b, t, :] @ vw + vb  # [D]

            for hc in range(HC):
                # key = embeddings[b,t,:] @ key_proj_w[hc,:,:].T + key_proj_b[hc,:]
                key = emb[b, t, :] @ kw[hc, :, :].T + kb[hc, :]  # [D]

                # RMSNorm key
                normed_key = rms_norm(key, n1w[hc, :])

                # RMSNorm query
                normed_query = rms_norm(hs[b, t, hc, :], n2w[hc, :])

                # gate_score = sum(normed_key * normed_query) / sqrt(D)
                gate_score = np.sum(normed_key * normed_query) / np.sqrt(D)

                # gate = abs(gate_score).clamp_min(1e-6).sqrt() * sign(gate_score)
                gate = np.sqrt(max(abs(gate_score), 1e-6))
                if gate_score < 0:
                    gate = -gate
                # sigmoid
                gate = 1.0 / (1.0 + np.exp(-gate))

                # gated_value = gate * value
                out[b, t, hc, :] = gate * val

    return out.astype(np.float16)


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

    # Read input data
    embeddings = np.fromfile(os.path.join(args.input_dir, "embeddings.bin"),
                             dtype=np.float16).reshape(B, L, E)
    hidden_states = np.fromfile(os.path.join(args.input_dir, "hidden_states.bin"),
                                dtype=np.float16).reshape(B, L, HC, D)
    value_proj_w = np.fromfile(os.path.join(args.input_dir, "value_proj_w.bin"),
                               dtype=np.float16).reshape(D, E)
    value_proj_b = np.fromfile(os.path.join(args.input_dir, "value_proj_b.bin"),
                               dtype=np.float16)
    key_proj_w = np.fromfile(os.path.join(args.input_dir, "key_proj_w.bin"),
                             dtype=np.float16).reshape(HC, D, E)
    key_proj_b = np.fromfile(os.path.join(args.input_dir, "key_proj_b.bin"),
                             dtype=np.float16).reshape(HC, D)
    norm1_w = np.fromfile(os.path.join(args.input_dir, "norm1_w.bin"),
                          dtype=np.float16).reshape(HC, D)
    norm2_w = np.fromfile(os.path.join(args.input_dir, "norm2_w.bin"),
                          dtype=np.float16).reshape(HC, D)

    # Compute golden
    golden = compute_golden(embeddings, hidden_states, value_proj_w, value_proj_b,
                            key_proj_w, key_proj_b, norm1_w, norm2_w)

    print(f"Golden output: {golden.shape} {golden.dtype}")
    print(f"  Output range: [{golden.min():.6f}, {golden.max():.6f}]")

    # Write golden
    os.makedirs(args.golden_dir, exist_ok=True)
    golden.tofile(os.path.join(args.golden_dir, "gated_value_golden.bin"))

    print("Golden data written to:", args.golden_dir)


if __name__ == "__main__":
    main()