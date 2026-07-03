# Ascend NPU Custom Operator Design for Engram (Ascend950PR/DT)

This document describes the design of the fused `aclnnEngram` custom operator
that maps the Engram lookup-memory module onto the Huawei Ascend NPU
(Ascend950PR / DT).

## 1. Why a Custom Op?

The reference PyTorch implementation issues many small ops per Engram layer:

- `n` shifted-index gathers (one per *N*-gram order, per head)
- per-head prime-modulus hashing (XOR / Mul / Mod)
- multi-head embedding gather (single big gather, but across an up-to ~646M-row table)
- per-`hc_mult` key projection + RMSNorm + dot-product gate + sigmoid
- value projection, gated multiply, depthwise short-conv

Each of these is memory-bandwidth-bound and individually tiny. On an NPU the
host↔device launch overhead and L2 thrash dominate. Fusing them into a single
`aclnn` op:

1. Eliminates ~30+ kernel launches per layer per step.
2. Keeps the retrieved embeddings in L1/L0 across the gate and value-projection
   stages (no round-trip to HBM).
3. Enables the deterministic-addressing host-offload scheme described in the
   Engram paper: only the active bucket rows are paged from Host→HBM.

## 2. Operator Signature

```
aclnnEngram(
    hidden_states : Tensor<float16/bf16> [B, L, HC_MULT, D]   # IN, on NPU
    input_ids     : Tensor<int32>         [B, L]               # IN, on NPU
    layer_id      : attr<int64>                                # compile-time
) -> output       : Tensor<float16/bf16> [B, L, HC_MULT, D]    # OUT
```

Constants baked into the op (uploaded at registration time, treated as device
buffers):

| Name | Shape | Source |
|------|-------|--------|
| `multipliers[layer_id]` | `[max_ngram_size]` int64 | `NgramHashMapping.layer_multipliers` |
| `head_moduli[layer_id]` | `[n_ngram, n_head]` int64 | `vocab_size_across_layers` |
| `head_offsets` | `[n_ngram * n_head]` int64 | `MultiHeadEmbedding.offsets` |
| `embedding_table` | `[total_N, D_head]` bf16 | paged from Host on demand |
| `value_proj.{w,b}` | `[D, E]`, `[D]` | trained weights |
| `key_projs[i].{w,b}` | `[D, E]`, `[D]` × HC_MULT | trained weights |
| `norm{1,2}[i].weight` | `[D]` × HC_MULT | trained weights |
| `conv.weight` | `[hc_mult*D, 1, K]` | trained weights |
| `conv_norms[i].weight` | `[D]` × HC_MULT | trained weights |

`E = (max_ngram_size - 1) * n_embed_per_ngram` is the flattened embedding width.

## 3. Kernel Stages

The kernel is split into 3 stages on the AICore vector pipe, with the cube pipe
reserved for the projections. All stages run on the same tile of `B·L`.

### Stage A — Multi-head N-gram hashing
```
for each (B, L) tile:
    load input_ids[t] for t in [t0, t0+TILE)
    for n in 2..max_ngram_size:
        mix = input_ids[t] * mult[0]
        for k in 1..n:
            mix ^= shifted_ids[t-k] * mult[k]     # XOR mix
        for j in 0..n_head:
            hash[n,j,t] = mix % moduli[n,j]       # vector Mod
    write hash[n,j,t] (+ offsets) to L1
```

### Stage B — Embedding gather + gate
```
for each (n, j) head:
    rows = hash[n,j,t] + offset[n,j]              # row indices into L1
    e[n,j,t] = gather(embedding_table, rows)      # DMA gather, paged from Host
    # flatten across (n, j) -> E-dim embedding per token
e[t] = concat over (n,j)                          # [TILE, E]
key[i]   = RMSNorm1_i(e @ key_proj_w[i] + b[i])   # cube pipe
query[i] = RMSNorm2_i(hidden[i])
gate[i]  = sigmoid( sign * sqrt(|(key*query).sum / sqrt(D)|) )   # vector
value[i] = gate[i] * (e @ value_proj_w + b)       # cube pipe
```

### Stage C — ShortConv fusion
```
y[t] = value[t] + DepthwiseCausalConv(value, K=4, dilation=max_ngram_size)
```
The conv is computed with a sliding-window accumulate on the vector pipe
(groups = hc_mult*D), reading the last `K-1` tokens from the previous tile's
tail buffer.

## 4. Tiling Policy

- **Token axis** is the only parallel axis: `B·L` is split into tiles of
  `TILE_L` tokens (chosen so `TILE_L * E` fits L1).
- `TILING_KEY = (max_ngram_size << 8) | n_head_per_ngram` selects the kernel
  variant at compile time.
- Three tiling modes:
  - `TILING_KEY=0x308` (default: trigram, 8 heads) — fits L1 for D=1024.
  - `TILING_KEY=0x208` (bigram-only fast path).
  - `TILING_KEY=0x3FF` (fallback for arbitrary head counts).

## 5. Memory Hierarchy

| Buffer | Location | Notes |
|--------|----------|-------|
| input_ids | HBM → L1 (streamed) | small, int32 |
| hash ids | L1 | never written back to HBM |
| embedding rows | Host→HBM (paged)→L1 | only active rows paged; ~`B·L·n_head·D_head·2` bytes/step |
| weights | HBM | streamed per tile |
| output | HBM | one write per token |

Because addressing is deterministic (no learned routing), the host can prefetch
the next tile's embedding rows while the current tile computes — hiding the
Host→HBM latency behind the cube pipe.

## 6. Numerical Considerations

- Embeddings are stored in bf16; hash math stays int64 to avoid overflow
  (`max_long // vocab_size` upper-bound on multipliers).
- The gate uses `sign · sqrt(|x|)` then sigmoid — this is monotonic and
  bf16-safe; no softmax stability concerns.
- RMSNorm uses the standard `x / sqrt(mean(x²) + eps) * g` form, eps = 1e-5.

## 7. Build & Deploy

```
op_kernel/
├── engram_kernel.cpp        # AICore kernel (Ascend C)
├── engram_tiling.cpp        # host-side tiling
├── engram_registry.cpp      # op registration (aclnn)
└── CMakeLists.txt           # CANN build
```

Build:
```bash
export ASCEND_CUSTOM_OP_PATH=$PWD/build
cmake -B build -S op_kernel && cmake --build build
```

Then in Python:
```python
import os
os.environ["ASCEND_CUSTOM_OP_PATH"] = "/path/to/build/libEngram.so"
from engram_custom.ascend import EngramAscendOp
```

## 8. Fallback Path

When `torch_npu` is absent (CI, dev laptops), `EngramAscendOp` automatically
delegates to the reference `engram_custom.Engram` module so the codebase stays
importable and unit-testable.
