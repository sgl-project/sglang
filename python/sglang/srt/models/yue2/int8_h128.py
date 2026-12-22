# SPDX-License-Identifier: Apache-2.0
"""Opt-in H128 + block-128 INT8 AR serving path.



This module is intentionally separate from the bf16 exact path.  It replaces
only the AR expert's decode-time linears; prefill and all NAR/VAE work keep
their original bf16/FP32 tensors.  

Enables this module unless ``SGLANG_YUE2_INT8=1``.

Quantization:
  * offline (see our int8 release) or onload : rotate each 128-channel block of 
    the weight by a normalized Hadamard matrix, then quantize each row to int8
  * decode : rotate each 128-channel block of activation similarly, then quantize 
    with its own scale, and run an int8 dp4a GEMV
  * the Hadamard rotation is algebraically neutral in exact arithmetic; the
    remaining difference is the int8 quantization error.
"""
from __future__ import annotations

import math
import os
import weakref
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_MODULE = None
_BLOCK = 128
_HADAMARD = None


def enabled() -> bool:
    return (
        os.environ.get("SGLANG_YUE2_INT8", "0") == "1"
        and torch.version.hip is not None
        and torch.cuda.is_available()
    )


def hadamard(block: int = _BLOCK, device=None) -> torch.Tensor:
    global _HADAMARD
    if _HADAMARD is None or _HADAMARD.shape[0] != block:
        h = torch.ones((1, 1), dtype=torch.float32)
        while h.shape[0] < block:
            h = torch.cat(
                [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0
            )
        if h.shape[0] != block:
            raise ValueError(f"Hadamard size must be a power of two, got {block}")
        _HADAMARD = (h / math.sqrt(block)).to(torch.bfloat16)
    if device is not None:
        _HADAMARD = _HADAMARD.to(device)
    return _HADAMARD


def _rotate(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % h.shape[0]:
        raise ValueError("activation width is not divisible by Hadamard block")
    hh = h.to(x.dtype)
    return (x.view(x.shape[0], -1, h.shape[0]) @ hh).view(x.shape[0], -1)


def _module():
    global _MODULE
    if _MODULE is None:
        from torch.utils.cpp_extension import load

        src = Path(__file__).resolve().parent / "csrc" / "block_int8_gemv.cu"
        cuda_flags = ["-O3"]
        if torch.version.hip is not None:
            cuda_flags += [
                "-D__HIP_PLATFORM_AMD__=1",
                f"--offload-arch={torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]}",
            ]
        _MODULE = load(
            name="yue2_int8_block_gemv",
            sources=[str(src)],
            extra_cflags=["-O2"],
            extra_cuda_cflags=cuda_flags,
            verbose=os.environ.get("SGLANG_YUE2_INT8_VERBOSE", "0") == "1",
        )
    return _MODULE


def build() -> bool:
    if not enabled():
        return False
    _module()
    return True


def _quantize_weight(weight: torch.Tensor, h: torch.Tensor):
    rotated = _rotate(weight.float(), h).to(torch.bfloat16)
    scale = rotated.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.round(rotated.float() / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(1).float()


def _quantize_activation(x: torch.Tensor, h: torch.Tensor):
    rotated = _rotate(x.to(torch.bfloat16), h)
    blocks = rotated.view(1, -1, h.shape[0])
    scale = blocks.float().abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.round(blocks.float() / scale).clamp(-127, 127).to(torch.int8)
    return q.view(1, -1), scale.view(-1).float()


class Int8H128Linear(nn.Linear):
    """nn.Linear with an int8 decode fast path and a bf16 prefill fallback."""

    _qw = None
    _sw = None
    _h = None
    # q/k/v (and gate/up) share one normalized activation per layer.  Reusing
    # its rotation+quantization removes the dominant batch-1 overhead; a weak
    # reference makes the cache safe when the temporary tensor is collected.
    _act_cache = None

    def _quantized_input(self, x: torch.Tensor, flat: torch.Tensor):
        cached = Int8H128Linear._act_cache
        if (
            cached is not None
            and cached[0]() is x
            and cached[1] == x.data_ptr()
        ):
            return cached[2], cached[3]
        h = self._h if self._h is not None else hadamard(_BLOCK, x.device)
        self._h = h
        xq, xscale = _quantize_activation(flat, h)
        Int8H128Linear._act_cache = (weakref.ref(x), x.data_ptr(), xq, xscale)
        return xq, xscale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.bias is None
            and self._qw is not None
            and x.numel() == x.shape[-1]
            and x.shape[-1] == self.in_features
        ):
            flat = x.reshape(1, self.in_features).to(torch.bfloat16)
            xq, xscale = self._quantized_input(x, flat)
            out = torch.empty(
                (1, self.out_features), dtype=torch.bfloat16, device=x.device
            )
            _module().linear(out, xq, self._qw, xscale, self._sw)
            return out.reshape(*x.shape[:-1], self.out_features)
        return F.linear(x, self.weight, self.bias)


def patch_ar_int8_from_delta(model: nn.Module, delta_path, config: dict) -> int:
    """Install already-quantized int8 tensors from an exported delta repo."""
    from safetensors.torch import load_file

    h = hadamard(_BLOCK, next(model.parameters()).device)
    _module()
    state = load_file(str(delta_path))
    patched = 0
    for layer_idx, layer in enumerate(model.model.layers):
        for alias, module in (
            ("q", layer.self_attn.q_proj),
            ("k", layer.self_attn.k_proj),
            ("v", layer.self_attn.v_proj),
            ("o", layer.self_attn.o_proj),
            ("gate", layer.mlp.gate_proj),
            ("up", layer.mlp.up_proj),
            ("down", layer.mlp.down_proj),
        ):
            if alias in {"q", "k", "v", "o"}:
                prefix = f"model.layers.{layer_idx}.self_attn.{alias}_proj"
            else:
                prefix = f"model.layers.{layer_idx}.mlp.{alias}_proj"
            qk = prefix + ".weight_int8"
            sk = prefix + ".weight_scale"
            if qk not in state or sk not in state:
                continue
            module._qw = state[qk].to(module.weight.device)
            module._sw = state[sk].to(module.weight.device)
            module._h = h
            module.__class__ = Int8H128Linear
            patched += 1
    if config.get("lm_head") == "int8" and "lm_head.weight_int8" in state:
        model.lm_head._qw = state["lm_head.weight_int8"].to(model.lm_head.weight.device)
        model.lm_head._sw = state["lm_head.weight_scale"].to(model.lm_head.weight.device)
        model.lm_head._h = h
        model.lm_head.__class__ = Int8H128Linear
        patched += 1
    return patched


def patch_ar_int8(model: nn.Module) -> int:
    """Replace AR decode linears with the opt-in int8/H128 implementation.

    ``SGLANG_YUE2_INT8_SCOPE`` controls the scope for diagnosis/rollout:
      ``all`` (default), ``attention``, ``mlp``.
    ``SGLANG_YUE2_INT8_LM_HEAD=0`` keeps the output head in bf16; this is the
    first countermeasure for long-generation EOS drift.
    """
    if not enabled():
        return 0
    scope = os.environ.get("SGLANG_YUE2_INT8_SCOPE", "all").strip().lower()
    if scope not in {"all", "attention", "mlp"}:
        raise ValueError("SGLANG_YUE2_INT8_SCOPE must be all, attention, or mlp")
    quantize_lm_head = os.environ.get("SGLANG_YUE2_INT8_LM_HEAD", "1") == "1"
    keep = {
        item.strip()
        for item in os.environ.get("SGLANG_YUE2_INT8_KEEP_BF16", "").split(",")
        if item.strip()
    }
    h = hadamard(_BLOCK, next(model.parameters()).device)
    _module()
    patched = 0
    for layer_idx, layer in enumerate(model.model.layers):
        modules = []
        if scope in {"all", "attention"}:
            modules.extend(
                (
                    ("q", layer.self_attn.q_proj),
                    ("k", layer.self_attn.k_proj),
                    ("v", layer.self_attn.v_proj),
                    ("o", layer.self_attn.o_proj),
                )
            )
        if scope in {"all", "mlp"}:
            modules.extend(
                (
                    ("gate", layer.mlp.gate_proj),
                    ("up", layer.mlp.up_proj),
                    ("down", layer.mlp.down_proj),
                )
            )
        for alias, module in modules:
            key = f"{layer_idx}.{alias}"
            if key in keep or f"*.{alias}" in keep or alias in keep:
                continue
            qw, sw = _quantize_weight(module.weight, h)
            module._qw, module._sw, module._h = qw, sw, h
            module.__class__ = Int8H128Linear
            patched += 1
    if quantize_lm_head:
        qw, sw = _quantize_weight(model.lm_head.weight, h)
        model.lm_head._qw, model.lm_head._sw, model.lm_head._h = qw, sw, h
        model.lm_head.__class__ = Int8H128Linear
        patched += 1
    return patched
