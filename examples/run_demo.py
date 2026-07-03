"""Minimal Engram forward demo (reference path).

Mirrors the __main__ of engram_demo_v1.py but uses the engram_custom package.
"""
import torch

from engram_custom.config import EngramConfig, BackBoneConfig
from engram_custom.engram import Engram


def main():
    engram_cfg = EngramConfig()
    bb = BackBoneConfig()

    text = "Only Alexander the Great could tame the horse Bucephalus."
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        engram_cfg.tokenizer_name_or_path, trust_remote_code=True
    )
    input_ids = tokenizer(text, return_tensors='pt').input_ids
    B, L = input_ids.shape

    engram = Engram(layer_id=engram_cfg.layer_ids[0],
                    engram_config=engram_cfg, backbone_config=bb)

    # mock hyper-connection hidden states [B, L, HC_MULT, D]
    hidden_states = torch.randn(B, L, bb.hc_mult, bb.hidden_size)

    out = engram(hidden_states, input_ids)
    print("Forward complete!")
    print(f"input_ids.shape  = {tuple(input_ids.shape)}")
    print(f"hidden.shape     = {tuple(hidden_states.shape)}")
    print(f"output.shape     = {tuple(out.shape)}")


if __name__ == "__main__":
    main()
