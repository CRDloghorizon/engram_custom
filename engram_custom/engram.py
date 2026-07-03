"""Engram module: top-level lookup-memory block.

Reference (CPU/GPU) implementation. The Ascend NPU path is in
``engram_custom.ascend.engram_op``.
"""
import math
import torch
import torch.nn as nn

from .config import EngramConfig, BackBoneConfig
from .hash_mapping import NgramHashMapping
from .embedding import MultiHeadEmbedding
from .short_conv import ShortConv

# Module-level default configs (mirrors engram_demo_v1.py behaviour).
engram_cfg = EngramConfig()
backbone_config = BackBoneConfig()


class Engram(nn.Module):
    def __init__(self, layer_id: int,
                 engram_config: EngramConfig = None,
                 backbone_config: BackBoneConfig = None):
        super().__init__()
        self.layer_id = layer_id
        cfg = engram_config or engram_cfg
        bb = backbone_config or backbone_config

        self.hash_mapping = NgramHashMapping(
            engram_vocab_size=cfg.engram_vocab_size,
            max_ngram_size=cfg.max_ngram_size,
            n_embed_per_ngram=cfg.n_embed_per_ngram,
            n_head_per_ngram=cfg.n_head_per_ngram,
            layer_ids=cfg.layer_ids,
            tokenizer_name_or_path=cfg.tokenizer_name_or_path,
            pad_id=cfg.pad_id,
            seed=cfg.seed,
        )
        self.multi_head_embedding = MultiHeadEmbedding(
            list_of_N=[x for y in self.hash_mapping.vocab_size_across_layers[layer_id]
                       for x in y],
            D=cfg.n_embed_per_ngram // cfg.n_head_per_ngram,
        )
        self.short_conv = ShortConv(
            hidden_size=bb.hidden_size,
            kernel_size=cfg.kernel_size,
            dilation=cfg.max_ngram_size,
            hc_mult=bb.hc_mult,
        )
        engram_hidden_size = (cfg.max_ngram_size - 1) * cfg.n_embed_per_ngram
        self.value_proj = nn.Linear(engram_hidden_size, bb.hidden_size)
        self.key_projs = nn.ModuleList(
            [nn.Linear(engram_hidden_size, bb.hidden_size) for _ in range(bb.hc_mult)]
        )
        self.norm1 = nn.ModuleList(
            [nn.RMSNorm(bb.hidden_size) for _ in range(bb.hc_mult)]
        )
        self.norm2 = nn.ModuleList(
            [nn.RMSNorm(bb.hidden_size) for _ in range(bb.hc_mult)]
        )

    def forward(self, hidden_states, input_ids):
        """
        hidden_states: [B, L, HC_MULT, D]
        input_ids:     [B, L]
        returns:       [B, L, HC_MULT, D]
        """
        hash_input_ids = torch.from_numpy(
            self.hash_mapping.hash(input_ids)[self.layer_id]
        )
        embeddings = self.multi_head_embedding(hash_input_ids).flatten(start_dim=-2)

        gates = []
        for hc_idx in range(backbone_config.hc_mult):
            key = self.key_projs[hc_idx](embeddings)
            normed_key = self.norm1[hc_idx](key)
            query = hidden_states[:, :, hc_idx, :]
            normed_query = self.norm2[hc_idx](query)
            gate = (normed_key * normed_query).sum(dim=-1) / math.sqrt(
                backbone_config.hidden_size
            )
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gate = gate.sigmoid().unsqueeze(-1)
            gates.append(gate)
        gates = torch.stack(gates, dim=2)

        value = gates * self.value_proj(embeddings).unsqueeze(2)
        output = value + self.short_conv(value)
        return output
