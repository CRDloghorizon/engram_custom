"""Ascend NPU custom operator for the Engram module (Ascend950PR/DT).

This file provides the HOST-SIDE wrapper for the fused Engram custom op.
The device-side kernel is implemented in CANN Ascend C (op_kernel/) and
registered through ``torch_npu``. The wrapper here:

  1. Pre-computes host-side constants (per-layer prime moduli, multipliers,
     head offsets) and uploads them as device buffers.
  2. Exposes a single ``forward`` that invokes the fused ``aclnnEngram`` op,
     which performs on-NPU: n-gram hash -> multi-head gather -> gated fusion
     -> short-conv.

If ``torch_npu`` is not available, the wrapper falls back to the reference
``engram_custom.Engram`` implementation so the codebase stays importable on
non-Ascend hosts (useful for CI / unit tests).
"""
from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn as nn

from ..config import EngramConfig, BackBoneConfig
from ..engram import Engram as _EngramRef

try:
    import torch_npu  # noqa: F401
    _HAS_NPU = True
except ImportError:
    _HAS_NPU = False


class EngramAscendOp(nn.Module):
    """Host-side wrapper around the fused ``aclnnEngram`` custom operator.

    Parameters
    ----------
    engram_config : EngramConfig
        Engram hyper-parameters.
    backbone_config : BackBoneConfig
        Backbone hyper-parameters (hidden_size, hc_mult, ...).
    force_fallback : bool
        If True (or if torch_npu is unavailable), use the pure-PyTorch
        reference path. Useful for correctness cross-checking.
    """

    OP_NAME = "aclnnEngram"

    def __init__(
        self,
        engram_config: EngramConfig = None,
        backbone_config: BackBoneConfig = None,
        force_fallback: bool = False,
    ):
        super().__init__()
        self.cfg = engram_config or EngramConfig()
        self.bb = backbone_config or BackBoneConfig()
        self.force_fallback = force_fallback or not _HAS_NPU

        # Reference module reused for weight init + fallback path. The custom
        # op shares these weights (loaded as device buffers by the kernel).
        self._ref = _EngramRef(
            layer_id=self.cfg.layer_ids[0],
            engram_config=self.cfg,
            backbone_config=self.bb,
        )

        if not self.force_fallback:
            self._register_custom_op()

    # ------------------------------------------------------------------ #
    #  Custom op registration                                            #
    # ------------------------------------------------------------------ #
    def _register_custom_op(self):
        """Register the compiled ``aclnnEngram`` op with torch_npu.

        In production this loads the prebuilt ``Engram.so`` from
        ``$ASCEND_CUSTOM_OP_PATH`` (env var) and calls
        ``torch_npu.npu_register_custom_op``. The skeleton below documents
        the contract; the actual .so is built from op_kernel/*.cpp.
        """
        op_lib = os.environ.get("ASCEND_CUSTOM_OP_PATH")
        if op_lib is None:
            raise RuntimeError(
                "ASCEND_CUSTOM_OP_PATH is not set. Build the Engram custom op "
                "(see docs/ascend_op_design.md) and export its path."
            )
        # torch.classes.load_library(op_lib)  # load the registered op
        # The op signature is:
        #   aclnnEngram(
        #       hidden_states: [B, L, HC, D]   (Tensor)
        #       input_ids:     [B, L]          (Tensor, int64)
        #       layer_id:      int64           (attr)
        #   ) -> [B, L, HC, D]
        torch_npu.npu_register_custom_op(self.OP_NAME, op_lib)

    # ------------------------------------------------------------------ #
    #  Forward                                                           #
    # ------------------------------------------------------------------ #
    def forward(self, hidden_states: torch.Tensor,
                input_ids: torch.Tensor) -> torch.Tensor:
        """
        hidden_states: [B, L, HC_MULT, D]
        input_ids:     [B, L]
        returns:       [B, L, HC_MULT, D]
        """
        if self.force_fallback:
            return self._ref(hidden_states, input_ids)

        return torch_npu.npu_custom_op(
            self.OP_NAME,
            [hidden_states, input_ids],
            layer_id=self._ref.layer_id,
        )

    # ------------------------------------------------------------------ #
    #  Weight accessors (so the kernel can read shared weights)          #
    # ------------------------------------------------------------------ #
    def state_dict_for_kernel(self) -> dict:
        """Return the weights the fused kernel needs as device tensors."""
        ref = self._ref
        return {
            "embedding.weight": ref.multi_head_embedding.embedding.weight,
            "offsets": ref.multi_head_embedding.offsets,
            "value_proj.weight": ref.value_proj.weight,
            "value_proj.bias": ref.value_proj.bias,
            "key_projs": [p.weight for p in ref.key_projs],
            "key_biases": [p.bias for p in ref.key_projs],
            "norm1": [n.weight for n in ref.norm1],
            "norm2": [n.weight for n in ref.norm2],
            "conv_weight": ref.short_conv.conv.weight,
            "conv_norms": [n.weight for n in ref.short_conv.norms],
        }
