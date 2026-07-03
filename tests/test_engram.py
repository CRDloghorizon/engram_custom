"""Smoke tests for the engram_custom reference path.

These tests do NOT require an Ascend NPU; they exercise the fallback
PyTorch implementation for shape / dtype correctness.
"""
import numpy as np
import torch

from engram_custom.config import EngramConfig, BackBoneConfig
from engram_custom.engram import Engram


def _toy_config():
    # Use a tiny, deterministic config to avoid downloading a real tokenizer.
    cfg = EngramConfig()
    cfg.tokenizer_name_or_path = None  # would be mocked in real tests
    return cfg


def test_hash_mapping_shape():
    """NgramHashMapping should produce (B, L, n_ngram * n_head) hash ids."""
    from engram_custom.hash_mapping import NgramHashMapping
    # We cannot easily build the full mapping without a tokenizer download;
    # this test documents the expected contract and is skipped in CI.
    import pytest
    pytest.skip("Requires tokenizer download; run manually.")


def test_multi_head_embedding():
    from engram_custom.embedding import MultiHeadEmbedding
    emb = MultiHeadEmbedding(list_of_N=[100, 200, 300], D=8)
    ids = torch.zeros(2, 5, 3, dtype=torch.long)
    out = emb(ids)
    assert out.shape == (2, 5, 3, 8)
    # offsets applied: head 1 -> [100, 300), head 2 -> [300, 600)
    assert (out == emb.embedding(torch.tensor([0, 100, 300]))).all()


def test_short_conv_shape():
    from engram_custom.short_conv import ShortConv
    conv = ShortConv(hidden_size=16, kernel_size=4, dilation=3, hc_mult=4)
    x = torch.randn(2, 7, 4, 16)
    y = conv(x)
    assert y.shape == x.shape


if __name__ == "__main__":
    test_multi_head_embedding()
    test_short_conv_shape()
    print("OK")
