# SPDX-License-Identifier: Apache-2.0
"""gfx1250 launch defaults of DeepSeek-V3 style MLA MoE models (Kimi-K2)."""

from __future__ import annotations

import logging
from typing import Any

from sglang.kernels.arch import current_arch
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolving_view,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import derive_attn_tp_size, get_platform

logger = logging.getLogger(__name__)

# Heads per DCP group that aiter's gfx1250 asm MLA decode has kernels for.
_ASM_MLA_HEADS = (8, 16, 32, 64, 128)


def handle_gfx1250_mla_defaults(server_args: Any):
    """Pick the measured gfx1250 paths where the setup supports them.

    A variable the user has set, to either value, is left alone.
    """
    if not get_platform().is_hip or not envs.SGLANG_USE_AITER.get():
        return
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx1250":
        return
    cfg = resolving_view(server_args)
    hf_config = model_config_of(server_args).hf_config
    if "DeepseekV3ForCausalLM" not in (hf_config.architectures or ()):
        return

    chosen = []
    # The shared expert runs beside the router and top-k in decode graphs.
    if cfg.moe_a2a_backend == "none" and cfg.speculative_algorithm is None:
        if envs.SGLANG_ROCM_USE_MULTI_STREAM.set_if_unset(True):
            chosen.append(envs.SGLANG_ROCM_USE_MULTI_STREAM.name)
    # Under DCP "auto" keeps token-major KV pages; only "asm" packs them for the
    # page-64 kernel. Nothing can fall back once the pool has that layout.
    if _asm_mla_decode_fits(cfg, hf_config):
        if envs.SGLANG_AITER_MLA_DECODE_BACKEND.set_if_unset("asm"):
            chosen.append(envs.SGLANG_AITER_MLA_DECODE_BACKEND.name + "=asm")
    if chosen:
        logger.info("gfx1250 MLA defaults: %s", ", ".join(chosen))


def _asm_mla_decode_fits(cfg: Any, hf_config: Any) -> bool:
    """The conditions under which the seg-packed pool and its decode start up
    (want_mla_seg_page_layout, _init_gfx1250_mla_asm_decode)."""
    if cfg.dcp_size <= 1:
        return False
    attn_tp = derive_attn_tp_size(
        tp_size=cfg.tp_size,
        attn_cp_size=cfg.attn_cp_size,
        attn_dp_size=cfg.attn_dp_size,
    )
    heads = hf_config.num_attention_heads // attn_tp * cfg.dcp_size
    return (
        attention_backends_of(cfg) == ("aiter", "aiter")
        and cfg.kv_cache_dtype == "fp8_e4m3"
        and cfg.page_size == 64
        and hf_config.kv_lora_rank == 512
        and hf_config.qk_rope_head_dim == 64
        and heads in _ASM_MLA_HEADS
        and cfg.speculative_algorithm is None
        and cfg.disaggregation_mode == "null"
        and not cfg.enable_hierarchical_cache
        and not cfg.disaggregation_decode_enable_offload_kvcache
        and cfg.disaggregation_decode_retraction_backup != "host_pool"
    )
