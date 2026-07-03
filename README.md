# Engram Custom Operator for Ascend NPU (Ascend950PR/DT)

<p align="center">
  <b>Conditional Memory via Scalable Lookup — Custom Operator Adaptation for Huawei Ascend NPU</b>
</p>

## 1. Overview

`engram_custom` is an open-source project that ports the **Engram** module
("Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large
Language Models") to the **Huawei Ascend NPU (Ascend950PR / DT)** platform.

Engram modernizes classic *N*-gram embeddings with $\mathcal{O}(1)$ lookup to
provide a complementary sparsity axis alongside Mixture-of-Experts (MoE). This
repository provides:

- A re-structured, importable Python package of the Engram module.
- A **custom Ascend NPU operator** design (`engram_custom.ascend`) that maps the
  hash-lookup + multi-head embedding + short-conv fusion pipeline onto the
  Ascend AI Core, using the Ascend CANN `OpKernel` mechanism.
- Reference tests and a minimal end-to-end demo.

> ⚠️ The Python reference implementation follows `engram_demo_v1.py` and is
> intended to illustrate data flow. The Ascend operator is the production path.

## 2. Repository Structure

```
engram_custom/
├── README.md                  # Project documentation
├── LICENSE                    # Apache 2.0
├── .gitignore                 # Python gitignore
├── requirements.txt           # Python dependencies
├── docs/
│   └── ascend_op_design.md    # Ascend operator design notes
├── engram_custom/             # Importable Python package
│   ├── __init__.py
│   ├── config.py              # EngramConfig / BackBoneConfig
│   ├── tokenizer.py           # CompressedTokenizer
│   ├── hash_mapping.py        # NgramHashMapping
│   ├── embedding.py           # MultiHeadEmbedding
│   ├── short_conv.py          # ShortConv (depthwise causal conv)
│   ├── engram.py              # Engram module (top-level)
│   └── ascend/                # Ascend NPU custom operator
│       ├── __init__.py
│       └── engram_op.py       # Custom op host-side wrapper (torch_npu)
├── tests/
│   └── test_engram.py         # Correctness / shape tests
└── examples/
    └── run_demo.py            # Minimal forward demo
```

## 3. Quick Start

### 3.1 Reference (CPU / GPU) path
```bash
pip install -r requirements.txt
python examples/run_demo.py
```

### 3.2 Ascend NPU path
Requirements:
- Ascend950PR / DT hardware
- CANN toolkit (>= 8.0)
- `torch` + `torch_npu`

```python
from engram_custom.ascend.engram_op import EngramAscendOp
op = EngramAscendOp(config)            # auto-compiles & registers the op
out = op(hidden_states, input_ids)     # runs on NPU
```

## 4. Algorithm Highlights

Engram performs *O(1)* knowledge lookup along the sequence:

1. **Compressed Tokenizer** — collapses the backbone vocab by NFKC normalization,
   shrinking the hash space with no semantic loss.
2. **Multi-head *N*-gram Hashing** — per-layer prime-modulus hashing of
   *N*-gram token tuples into independent head buckets.
3. **Multi-head Embedding Lookup** — a single flattened `nn.Embedding` with
   per-head offsets yields $\mathcal{O}(1)$ memory access.
4. **Gated Fusion + ShortConv** — query/key gating fuses retrieved memory with
   hidden states; a depthwise short convolution adds local context.

Mathematical detail is in the operator design doc and the technical report
(`engram_analysis_report.md` at the workspace root).

## 5. Ascend NPU Adaptation

Key points for Ascend950PR/DT:

- **Host offload of embedding tables**: deterministic addressing enables
  HBM↔Host paging of the (up to ~646M-row) embedding table; only the active
  bucket subset is streamed to HBM.
- **Fused kernel**: `_GetNgramHash` + `Embedding` + `Gate` + `ValueProj` are
  fused into one `aclnn` op to cut AICore↔Host round trips.
- **Vector core pipeline**: multi-head mod-prime hashing maps to Ascend vector
  `Mul/Xor/Mod` instructions; embedding gather uses the cube-free gather DMA.
- **Tiling**: token-axis tiling (B·L) with `TILING_KEY` chosen by `L` and
  `n_head_per_ngram` to fit L0/L1.

See [`docs/ascend_op_design.md`](docs/ascend_op_design.md) for the kernel
pseudocode and tiling policy.

## 6. License

Apache License 2.0. See [LICENSE](LICENSE).

## 7. Acknowledgements

This project builds on the Engram reference implementation
(`engram_demo_v1.py`) provided by DeepSeek-AI under the Apache 2.0 license.
