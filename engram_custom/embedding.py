"""MultiHeadEmbedding: single flattened nn.Embedding with per-head offsets.

All heads share one embedding table of total_N rows; each head's bucket ids are
shifted by a cumulative offset so they index disjoint row ranges. This enables
O(1) lookup and a single gather on device.
"""
from typing import List
import torch
import torch.nn as nn


class MultiHeadEmbedding(nn.Module):
    def __init__(self, list_of_N: List[int], D: int):
        super().__init__()
        self.num_heads = len(list_of_N)
        self.embedding_dim = D

        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)

        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))

        total_N = sum(list_of_N)
        self.embedding = nn.Embedding(num_embeddings=total_N, embedding_dim=D)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        shifted_input_ids = input_ids + self.offsets
        output = self.embedding(shifted_input_ids)
        return output
