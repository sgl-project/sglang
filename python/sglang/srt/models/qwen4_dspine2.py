# SPDX-License-Identifier: Apache-2.0
# Adapted from Tencent/DSpine (commit 63d70e56a381c0e11c648a1a57746f9bbdb273a7).

"""Qwen4-DSpine2 (`CLSM + QSP-Bridge + CausalTailCorrector`) Speculative Draft Model for SGLang.

Self-contained draft model (`EntryClass = [Qwen4DSpine2DraftModel]`) supporting:
  - `TP = 1, 2, 4, 8, 16` head-sharded QSA & GDN with single fused per-layer `all_reduce`,
  - `SM80/SM86` BF16 fallback (zero `float8_e4m3fn` tensor allocation when `use_fp8=False`),
  - `SM89`, `SM90`, and `SM100/SM120` FP8 execution,
  - `NHD` & `HND` Target KV pools across `BF16`, scaled `FP8`, `FP4-E4M3`, `NVFP4`, and `FP4-MX`,
  - Compact flat Split-K (`1..32`) workspace + direct FP8 `lm_head` tail reads (saving ~1.2 GB VRAM).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton

from sglang.srt.configs.dspine2 import Qwen4DSpine2Config
from sglang.kernels.ops.speculative.dspine2 import (
    FP8LinearWeight,
    _aux5_rmsnorm_kernel,
    _clsm_gate_apply_add_kernel,
    _dflash_conv2_finish_add_rmsnorm_kernel,
    _dflash_conv2_prep_steer_quant_fp8_kernel,
    _entry_dual_eh_norm_kernel,
    _gdn_conv4_silu_l2norm_prep_kernel,
    _gdn_state_wy7_gated_norm_kernel,
    _qsa_combine_blk7_sink_gate_kernel,
    _qsa_qkv_exact_prep_kernel,
    _qsa_splitk_indirect_flash_kernel,
    _qsp_spine7_fused_kernel,
    _rmsnorm_bf16_and_fp8_kernel,
    _slot_init_assemble_with_ctx0_kernel,
    _swiglu_bf16_or_fp8_kernel,
    choose_qsa_split_k,
    gdn_state_wy7_gated_norm_npu,
    linear_fp8_or_bf16,
    max_qsa_split_rows,
)
from sglang.kernels.ops.speculative.dspine2_tail import (
    _add_and_rmsnorm_fp8_kernel,
    _cand_topk_topp_sample_kernel,
    _gather_dot_2d_fp8_or_bf16_kernel,
    _pfx7_kv_store_and_attn_kernel,
    _qsp_core_dyn_softmax_kernel,
    _qsp_rms_writeback_ctx_rmsnorm_kernel,
    _reduce_tile_argmax_kernel,
    _tail_innov_finish_cat_fp8_kernel,
    _tail_innov_prep_kernel,
    _tail_noinnov_norm_cat_fp8_kernel,
    _weighted_gather_acc_2d_kernel,
    triton_fast_vocab_topk,
)


@dataclass
class QSAKVPoolDesc:
    """Static CUDA-Graph-safe descriptor for one Target QSA layer's KV cache pool."""

    k_buf: torch.Tensor
    v_buf: torch.Tensor
    k_scale_buf: Optional[torch.Tensor] = None
    v_scale_buf: Optional[torch.Tensor] = None
    stride_ks: int = 0
    stride_kh: int = 0
    stride_kp: int = 0
    stride_vs: int = 0
    stride_vh: int = 0
    stride_vp: int = 0
    stride_kss: int = 0
    stride_ksh: int = 0
    stride_ksp: int = 0
    stride_vss: int = 0
    stride_vsh: int = 0
    stride_vsp: int = 0
    k_global_scale: float = 1.0
    v_global_scale: float = 1.0
    is_hnd: bool = False
    is_hnd_scale: bool = False
    page_size: int = 1
    kv_quant_mode: int = 0  # 0: BF16/FP8, 1: FP4-E4M3/NVFP4, 2: FP4-MX-Block16

    @classmethod
    def from_npu_bf16(cls, k, v, *, heads, page_size, device):
        if (
            k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16
            or k.device != v.device or k.device.type != device.type
            or (device.index is not None and k.device != device)
            or k.shape != v.shape or k.ndim not in (3, 4)
            or k.shape[0] == 0 or k.shape[-1] != 256
            or k.stride(-1) != 1 or v.stride(-1) != 1
        ):
            raise ValueError("DSPINE2 needs local BF16 QSA rows of width 256.")
        if k.ndim == 4:
            if k.shape[1:3] == (1, heads):
                # Ascend FIA BF16 layout: [slots, 1, heads, 256].
                k, v = k.squeeze(1), v.squeeze(1)
            else:
                if page_size <= 1 or heads == page_size:
                    raise ValueError("Ambiguous QSA page layout.")
                if k.shape[1:3] == (page_size, heads):
                    k, v = k.transpose(1, 2), v.transpose(1, 2)
                if k.shape[1:3] != (heads, page_size):
                    raise ValueError("Unexpected QSA page geometry.")
        elif k.shape[1] != heads:
            raise ValueError("Unexpected QSA head count.")
        return cls.from_plain_tensors(k, v, page_size=page_size)

    @classmethod
    def from_plain_tensors(
        cls,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        *,
        k_global_scale: float = 1.0,
        v_global_scale: float = 1.0,
        page_size: int = 1,
    ) -> QSAKVPoolDesc:
        is_hnd = k_buf.ndim == 4
        if is_hnd:
            ps = int(k_buf.shape[2])
            return cls(
                k_buf=k_buf,
                v_buf=v_buf,
                stride_ks=k_buf.stride(0),
                stride_kh=k_buf.stride(1),
                stride_kp=k_buf.stride(2),
                stride_vs=v_buf.stride(0),
                stride_vh=v_buf.stride(1),
                stride_vp=v_buf.stride(2),
                k_global_scale=float(k_global_scale),
                v_global_scale=float(v_global_scale),
                is_hnd=True,
                page_size=ps,
                kv_quant_mode=0,
            )
        return cls(
            k_buf=k_buf,
            v_buf=v_buf,
            stride_ks=k_buf.stride(0),
            stride_kh=k_buf.stride(1),
            stride_kp=0,
            stride_vs=v_buf.stride(0),
            stride_vh=v_buf.stride(1),
            stride_vp=0,
            k_global_scale=float(k_global_scale),
            v_global_scale=float(v_global_scale),
            is_hnd=False,
            page_size=max(1, int(page_size)),
            kv_quant_mode=0,
        )


class DSpine2GraphWorkspace:
    """Static pre-allocated scratch buffers for zero-allocation CUDA-Graph draft execution."""

    def __init__(
        self,
        max_bs: int,
        cfg: Qwen4DSpine2Config,
        device: torch.device,
        *,
        use_fp8: bool = True,
        num_sms: int = 78,
        local_q_heads: int = 16,
        local_kv_heads: int = 2,
        local_v_heads: int = 32,
        tp_size: int = 1,
        clsm_gate_rank: int = 128,
    ):
        B = cfg.num_proposals  # 7
        H = cfg.hidden_size  # 2048
        K_sel = cfg.k_sel
        K_cand_cap = max(2048, int(cfg.pass1_topk_cand))
        max_rows = max_bs * B
        max_snd = max_bs * (B - 1)
        g_per_kv = local_q_heads // local_kv_heads
        m_grp = B * g_per_kv

        self.max_bs = max_bs
        use_fp8 = use_fp8 and device.type != "npu"
        self.use_fp8 = use_fp8
        self.k_cand = int(cfg.pass1_topk_cand)
        self.dummy_u8 = torch.zeros((16,), device=device, dtype=torch.uint8)
        self.dummy_bf16 = torch.zeros((16,), device=device, dtype=torch.bfloat16)
        self.dummy_f32 = torch.zeros((16,), device=device, dtype=torch.float32)

        # Entry scratch
        self.aux_norm_cat = torch.empty(
            (max_bs, 5 * H), device=device, dtype=torch.bfloat16
        )
        self.mtp_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
        self.si_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
        self.anc_rms = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.ctx5_norm = torch.empty(
            (5 * max_bs, H), device=device, dtype=torch.bfloat16
        )
        self.h_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.hn_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.hn_conv = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)

        # Shared FP8 activation + scale scratch (never allocate float8_e4m3fn on SM80/SM86!)
        if use_fp8:
            self.xq_fp8 = torch.empty(
                (max_rows, 6144), device=device, dtype=torch.float8_e4m3fn
            )
            self.xkv_fp8 = torch.empty(
                (max_rows, H), device=device, dtype=torch.float8_e4m3fn
            )
            self.scratch_fp8 = torch.empty(
                (max_rows, 12288), device=device, dtype=torch.float8_e4m3fn
            )
            self.tail_cat_fp8 = torch.empty(
                (max_bs, 3 * H), device=device, dtype=torch.float8_e4m3fn
            )
            self.tail_swiglu_fp8 = torch.empty(
                (max_bs, cfg.tail_intermediate_size),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            self.tail_mn_fp8 = torch.empty(
                (max_bs, H), device=device, dtype=torch.float8_e4m3fn
            )
        else:
            self.xq_fp8 = self.dummy_bf16
            self.xkv_fp8 = self.dummy_bf16
            self.scratch_fp8 = None
            self.tail_cat_fp8 = self.dummy_bf16
            self.tail_swiglu_fp8 = self.dummy_bf16
            self.tail_mn_fp8 = self.dummy_bf16

        self.xq_sc = torch.empty((max_rows, 1), device=device, dtype=torch.float32)
        self.xkv_sc = torch.empty((max_rows, 1), device=device, dtype=torch.float32)
        self.scratch_sc = torch.empty((max_rows, 1), device=device, dtype=torch.float32)

        # QSA scratch (compact flat `o_part` saves ~220 MB while unlocking SPLIT_K up to 32!)
        split_rows = max_qsa_split_rows(max_bs, num_sms, local_kv_heads)
        self.q_grp = torch.empty(
            (max_bs, local_kv_heads, m_grp, 256), device=device, dtype=torch.bfloat16
        )
        self.k_blk = torch.empty(
            (max_bs, local_kv_heads, B, 256), device=device, dtype=torch.bfloat16
        )
        self.v_blk = torch.empty(
            (max_bs, local_kv_heads, B, 256), device=device, dtype=torch.bfloat16
        )
        self.o_part = torch.empty(
            (split_rows, m_grp, 256), device=device, dtype=torch.float32
        )
        self.lse_part = torch.empty(
            (split_rows, m_grp), device=device, dtype=torch.float32
        )
        self.ao_heads = torch.empty(
            (max_bs, B, local_q_heads * 256), device=device, dtype=torch.bfloat16
        )
        self.mlp_act_bf = torch.empty(
            (max_rows, cfg.dense_intermediate_size),
            device=device,
            dtype=torch.bfloat16,
        )
        self.qsa_stats = torch.empty(
            (max_bs, B, 2 * local_q_heads), device=device, dtype=torch.float32
        )

        # GDN scratch
        self.gdn_q = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_k = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_v = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_g = torch.empty(
            (max_bs, local_v_heads, B), device=device, dtype=torch.float32
        )
        self.gdn_beta = torch.empty(
            (max_bs, local_v_heads, B), device=device, dtype=torch.float32
        )
        self.gdn_ogated = torch.empty(
            (max_rows, local_v_heads * 128), device=device, dtype=torch.bfloat16
        )

        # TP all-reduce scratch (`[N_rows, 2048 + 2048 + clsm_gate_rank]` fp32 = 3.8 MB at bs=32)
        self.tp_comm_f32 = (
            torch.empty(
                (max_rows, 2 * H + clsm_gate_rank), device=device, dtype=torch.float32
            )
            if tp_size > 1
            else None
        )

        # QSP scratch
        K_dyn = cfg.qsp_top_clusters * cfg.qsp_cluster_cap
        self.qsp_hq_n = torch.empty((max_snd, H), device=device, dtype=torch.bfloat16)
        self.qsp_vact = torch.empty(
            (max_snd, cfg.qsp_translator_rank), device=device, dtype=torch.bfloat16
        )
        self.qsp_logits_dyn = torch.empty(
            (max_snd, max(K_dyn, 16)), device=device, dtype=torch.float32
        )
        self.qsp_p_core = torch.empty(
            (max_snd, cfg.qsp_core_k), device=device, dtype=torch.bfloat16
        )
        self.qsp_p_dyn = torch.empty(
            (max_snd, max(K_dyn, 16)), device=device, dtype=torch.bfloat16
        )
        self.qsp_en7 = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.qsp_hn7 = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.qsp_u = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim), device=device, dtype=torch.float32
        )
        self.qsp_umod = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim), device=device, dtype=torch.bfloat16
        )
        self.qsp_steer_in = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim * 2), device=device, dtype=torch.bfloat16
        )

        # Pass-1 Fast Top-K & Tail Corrector scratch
        self.stage1_vals = torch.empty(
            (max_rows, 2928), device=device, dtype=torch.float32
        )
        self.stage1_ids = torch.empty(
            (max_rows, 2928), device=device, dtype=torch.int32
        )
        self.tail_cat_bf16 = torch.empty(
            (max_bs, 3 * H), device=device, dtype=torch.bfloat16
        )
        self.tail_cat_sc = torch.empty((max_bs, 1), device=device, dtype=torch.float32)
        self.tail_ew_max = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.tail_innov = torch.empty(
            (max_bs, H + cfg.qsp_spine_dim), device=device, dtype=torch.bfloat16
        )
        self.tail_swiglu_bf16 = torch.empty(
            (max_bs, cfg.tail_intermediate_size), device=device, dtype=torch.bfloat16
        )
        self.tail_swiglu_sc = torch.empty(
            (max_bs, 1), device=device, dtype=torch.float32
        )
        self.tail_m = torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
        self.tail_mn_bf16 = torch.empty(
            (max_bs, H), device=device, dtype=torch.bfloat16
        )
        self.tail_mn_sc = torch.empty((max_bs, 1), device=device, dtype=torch.float32)
        self.tail_ao = torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
        self.tail_k = torch.empty(
            (max_bs, cfg.tail_num_heads, B, H // cfg.tail_num_heads),
            device=device,
            dtype=torch.float32,
        )
        self.tail_v = torch.empty(
            (max_bs, cfg.tail_num_heads, B, H // cfg.tail_num_heads),
            device=device,
            dtype=torch.float32,
        )

        n_tiles = (K_cand_cap + 15) // 16
        self.cand_scores = torch.empty(
            (max_bs, K_cand_cap), device=device, dtype=torch.float32
        )
        self.tmax_val = torch.empty(
            (max_bs, n_tiles), device=device, dtype=torch.float32
        )
        self.tmax_tok = torch.empty((max_bs, n_tiles), device=device, dtype=torch.int64)
        self.cur_tok = torch.empty((max_bs,), device=device, dtype=torch.int64)
        self.out_toks = torch.empty((max_bs, B), device=device, dtype=torch.int64)
        self.cand_ids_out = torch.empty(
            (max_bs, B, K_cand_cap), device=device, dtype=torch.int32
        )
        self.cand_probs_out = torch.empty(
            (max_bs, B, K_cand_cap), device=device, dtype=torch.float32
        )
        self.ones_cnt = torch.full((max_bs,), K_sel, device=device, dtype=torch.int32)
        self.zeros_min_p = torch.zeros((max_bs,), device=device, dtype=torch.float32)


def _checkpoint_weight_schema() -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Tensor geometry of the released DSpine2 b8 checkpoint."""
    schema = {}
    schema.update({
        'bridge.core_ids': ((8192,), torch.int64),
        'bridge.gate_biases': ((4, 512), torch.float32),
        'bridge.raw_inv_temp': ((4,), torch.float32),
        'bridge.read_res_scales': ((4,), torch.float32),
        'bridge.rec_gate_biases': ((3, 512), torch.float32),
        'bridge.steer_scales': ((4,), torch.float32),
        'bridge.write_scales': ((4,), torch.float32),
        'layer_fusion_weights': ((5, 6), torch.float32),
        'bridge.cluster_token_ids': ((1024, 256), torch.int32),
        'aux_fusion.down.weight': ((512, 10240), torch.bfloat16),
        'aux_fusion.up.weight': ((2048, 512), torch.bfloat16),
        'bridge.adj_v.weight': ((512, 2048), torch.bfloat16),
        'bridge.centroids_raw': ((1024, 2048), torch.bfloat16),
        'bridge.centroids_unit': ((1024, 2048), torch.bfloat16),
        'bridge.gate_e.weight': ((512, 2048), torch.bfloat16),
        'bridge.gate_q.weight': ((512, 2048), torch.bfloat16),
        'bridge.innov_down.weight': ((384, 2560), torch.bfloat16),
        'bridge.innov_norm.weight': ((2048,), torch.bfloat16),
        'bridge.innov_up.weight': ((2048, 384), torch.bfloat16),
        'bridge.pfx_k.weight': ((512, 2048), torch.bfloat16),
        'bridge.pfx_q.weight': ((512, 2048), torch.bfloat16),
        'bridge.pfx_v.weight': ((512, 2048), torch.bfloat16),
        'bridge.spine_norm.weight': ((512,), torch.bfloat16),
        'context_norm.weight': ((2048,), torch.bfloat16),
        'context_proj.weight': ((2048, 12288), torch.bfloat16),
        'mtp_slot0.eh_proj.weight': ((2048, 4096), torch.bfloat16),
        'mtp_slot0.enorm.weight': ((2048,), torch.bfloat16),
        'mtp_slot0.gate': ((2048,), torch.bfloat16),
        'mtp_slot0.hnorm.weight': ((2048,), torch.bfloat16),
        'norm.weight': ((2048,), torch.bfloat16),
        'slot_init.down.weight': ((3072, 4096), torch.bfloat16),
        'slot_init.enorm.weight': ((2048,), torch.bfloat16),
        'slot_init.hnorm.weight': ((2048,), torch.bfloat16),
        'slot_init.slot_embed': ((6, 2048), torch.bfloat16),
        'slot_init.up': ((6, 512, 2048), torch.bfloat16),
        'tail_corrector.down_proj.weight': ((2048, 2048), torch.bfloat16),
        'tail_corrector.embed_norm.weight': ((2048,), torch.bfloat16),
        'tail_corrector.gate_proj.weight': ((2048, 6144), torch.bfloat16),
        'tail_corrector.h_norm.weight': ((2048,), torch.bfloat16),
        'tail_corrector.lm_norm.weight': ((2048,), torch.bfloat16),
        'tail_corrector.pfx_k.weight': ((2048, 2048), torch.bfloat16),
        'tail_corrector.pfx_norm.weight': ((2048,), torch.bfloat16),
        'tail_corrector.pfx_o.weight': ((2048, 2048), torch.bfloat16),
        'tail_corrector.pfx_q.weight': ((2048, 2048), torch.bfloat16),
        'tail_corrector.pfx_v.weight': ((2048, 2048), torch.bfloat16),
        'tail_corrector.up_proj.weight': ((2048, 6144), torch.bfloat16),
        'bridge.cluster_is_novel': ((1024, 256), torch.bool),
        'bridge.cluster_valid_mask': ((1024, 256), torch.bool),
    })
    for index in (0, 1, 2, 3, 4):
        schema.update({
            f"layers.{index}.qsa_reader.sink_logits": ((16,), torch.float32),
            f"layers.{index}.attn_conv.base_kernel": ((2, 2, 2048), torch.bfloat16),
            f"layers.{index}.attn_conv.kernel_projection.weight": ((512, 2048), torch.bfloat16),
            f"layers.{index}.ctx_inject_gate": ((2048,), torch.bfloat16),
            f"layers.{index}.ctx_inject_proj.weight": ((2048, 2048), torch.bfloat16),
            f"layers.{index}.input_layernorm.weight": ((2048,), torch.bfloat16),
            f"layers.{index}.mlp.down_proj.weight": ((2048, 6144), torch.bfloat16),
            f"layers.{index}.mlp.gate_proj.weight": ((6144, 2048), torch.bfloat16),
            f"layers.{index}.mlp.up_proj.weight": ((6144, 2048), torch.bfloat16),
            f"layers.{index}.mlp_conv.base_kernel": ((2, 2, 2048), torch.bfloat16),
            f"layers.{index}.mlp_conv.kernel_projection.weight": ((512, 2048), torch.bfloat16),
            f"layers.{index}.post_attention_layernorm.weight": ((2048,), torch.bfloat16),
            f"layers.{index}.qsa_reader.k_norm.weight": ((256,), torch.bfloat16),
            f"layers.{index}.qsa_reader.k_proj.weight": ((512, 2048), torch.bfloat16),
            f"layers.{index}.qsa_reader.o_adapt_down.weight": ((256, 2048), torch.bfloat16),
            f"layers.{index}.qsa_reader.o_adapt_up.weight": ((2048, 256), torch.bfloat16),
            f"layers.{index}.qsa_reader.o_proj.weight": ((2048, 4096), torch.bfloat16),
            f"layers.{index}.qsa_reader.q_norm.weight": ((256,), torch.bfloat16),
            f"layers.{index}.qsa_reader.q_proj.weight": ((8192, 2048), torch.bfloat16),
            f"layers.{index}.qsa_reader.q_scale": ((16, 256), torch.bfloat16),
            f"layers.{index}.qsa_reader.v_proj.weight": ((512, 2048), torch.bfloat16),
        })
    for index in (2, 3, 4):
        schema.update({
            f"layers.{index}.clsm_gate.base_scale": ((2048,), torch.float32),
            f"layers.{index}.clsm_gate.s_down.bias": ((128,), torch.float32),
            f"layers.{index}.clsm_gate.s_down.weight": ((128, 32), torch.float32),
            f"layers.{index}.clsm_gate.gate_up.weight": ((2048, 128), torch.bfloat16),
            f"layers.{index}.clsm_gate.h_down.weight": ((128, 2048), torch.bfloat16),
            f"layers.{index}.gdn_reader.conv_q_weight": ((2048, 4), torch.bfloat16),
            f"layers.{index}.gdn_reader.in_proj_z.weight": ((4096, 2048), torch.bfloat16),
            f"layers.{index}.gdn_reader.norm.weight": ((128,), torch.bfloat16),
            f"layers.{index}.gdn_reader.out_proj.weight": ((2048, 4096), torch.bfloat16),
            f"layers.{index}.gdn_reader.q_proj.weight": ((2048, 2048), torch.bfloat16),
        })
    for index in (3, 4):
        schema.update({
            f"layers.{index}.gdn_reader.A_log": ((32,), torch.float32),
            f"layers.{index}.gdn_reader.dt_bias": ((32,), torch.float32),
            f"layers.{index}.gdn_reader.conv_kv_weight": ((6144, 4), torch.bfloat16),
            f"layers.{index}.gdn_reader.in_proj_a.weight": ((32, 2048), torch.bfloat16),
            f"layers.{index}.gdn_reader.in_proj_b.weight": ((32, 2048), torch.bfloat16),
            f"layers.{index}.gdn_reader.kv_proj.weight": ((6144, 2048), torch.bfloat16),
        })
    for index in (0, 1, 2, 3, 4):
        schema.update({
            f"aux_fusion.norms.{index}.weight": ((2048,), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.cluster_routers.{index}.weight": ((1024, 2048), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.ctx_mods.{index}.weight": ((512, 2048), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.emb_norms.{index}.weight": ((2048,), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.read_down.{index}.weight": ((384, 2048), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.read_gate.{index}.weight": ((384, 2048), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.read_norms.{index}.weight": ((2048,), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.read_up.{index}.weight": ((2048, 384), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.state_norms.{index}.weight": ((2048,), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.steer_e_projs.{index}.weight": ((512, 2048), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.steer_out_projs.{index}.weight": ((2048, 1024), torch.bfloat16),
        })
    for index in (0, 1, 2, 3):
        schema.update({
            f"bridge.write_projs.{index}.weight": ((2048, 512), torch.bfloat16),
        })
    return schema


class Qwen4DSpine2DraftModel(nn.Module):
    """SGLang Draft Model for `Qwen4-35B-A3B-DSpine2`."""

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.hf_config = config
        self.cfg = Qwen4DSpine2Config.from_hf_config(config)
        self.block_size = self.cfg.block_size
        self.num_proposals = self.cfg.num_proposals
        self._raw_state: Dict[str, torch.Tensor] = {}
        self._packed: bool = False
        self._ws: Optional[DSpine2GraphWorkspace] = None
        self._tp_rank: int = 0
        self._tp_size: int = 1
        self._tp_group: Any = None
        self._all_reduce_fn: Any = None
        self._clsm_gate_rank: int = 128

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        if self._packed:
            raise ValueError("DSPINE2 weights are packed into graph storage; restart to change them.")
        schema = _checkpoint_weight_schema()
        loaded = set()
        for name, tensor in weights:
            clean = name.removeprefix("model.")
            if clean in self._raw_state:
                raise ValueError(f"Duplicate DSPINE2 checkpoint weight: {clean}")
            if clean not in schema:
                raise ValueError(f"Unexpected DSPINE2 checkpoint weight: {clean}")
            shape, dtype = schema[clean]
            if tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError(
                    f"DSPINE2 checkpoint {clean} expected {shape}/{dtype}, "
                    f"got {tuple(tensor.shape)}/{tensor.dtype}."
                )
            self._raw_state[clean] = tensor.detach()
            loaded.add(name)
        return loaded

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: torch.device | str = "cuda:0",
    ) -> Qwen4DSpine2DraftModel:
        import json
        from types import SimpleNamespace

        from safetensors.torch import load_file

        mdir = Path(model_dir)
        cfg_dict = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        hf_cfg = SimpleNamespace(**cfg_dict)
        model = cls(hf_cfg)
        sd = load_file(str(mdir / "model.safetensors"), device=str(device))
        model.load_weights(sd.items())
        return model.to(device)

    def _validate_weights(self) -> None:
        raw = self._raw_state
        missing = _checkpoint_weight_schema().keys() - raw.keys()
        if missing:
            raise ValueError(f"Missing DSPINE2 checkpoint weights: {sorted(missing)}")
        core_ids = raw["bridge.core_ids"]
        cluster_ids = raw["bridge.cluster_token_ids"]
        cluster_valid = raw["bridge.cluster_valid_mask"]
        cluster_novel = raw["bridge.cluster_is_novel"]
        if (
            bool(((core_ids < 0) | (core_ids >= self.cfg.vocab_size)).any())
            or torch.unique(core_ids).numel() != core_ids.numel()
            or bool((cluster_ids >= self.cfg.vocab_size).any())
        ):
            raise ValueError("DSPINE2 codebook IDs must be in the target vocabulary.")
        if not torch.equal(cluster_valid, cluster_ids >= 0):
            raise ValueError("DSPINE2 cluster validity mask disagrees with its token IDs.")
        if not torch.equal(cluster_novel, cluster_valid & ~torch.isin(cluster_ids, core_ids)):
            raise ValueError("DSPINE2 cluster novelty mask disagrees with its core codebook.")
        finite = [torch.isfinite(tensor).all() for tensor in raw.values() if tensor.is_floating_point()]
        if not bool(torch.stack(finite).all()):
            raise ValueError("DSPINE2 checkpoint contains non-finite weights.")

    def _tp_all_reduce_inplace(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._tp_size <= 1:
            return tensor
        if self._all_reduce_fn is not None:
            return self._all_reduce_fn(tensor)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self._tp_group)
        return tensor

    @torch.no_grad()
    def bind_target_vocab_and_pack(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        device: Optional[torch.device] = None,
        use_fp8: Optional[bool] = None,
        max_bs: int = 32,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
    ) -> None:
        """Pack projections, shard QSA/GDN across TP, pre-fold norms/scales, and quantize to FP8."""
        if self._packed:
            raise ValueError("DSPINE2 weights are already packed.")
        self._validate_weights()
        dev = device or embed_weight.device
        cfg = self.cfg
        if tp_size <= 0 or not 0 <= tp_rank < tp_size:
            raise ValueError(f"Invalid DSPINE2 TP geometry: {tp_rank}/{tp_size}")
        expected = (cfg.vocab_size, cfg.hidden_size)
        if embed_weight.shape != expected or lm_head_weight.shape != expected:
            raise ValueError(f"DSPINE2 requires target embeddings and lm_head of shape {expected}.")
        if cfg.qsa_num_heads % tp_size != 0 or 32 % tp_size != 0 or 16 % tp_size != 0:
            raise ValueError(
                f"Qwen4-DSpine2 requires tp_size dividing 16 QSA heads and 16/32 GDN heads, got tp_size={tp_size}."
            )

        self._tp_rank = int(tp_rank)
        self._tp_size = int(tp_size)
        self._tp_group = tp_group
        self._all_reduce_fn = all_reduce_fn

        self._local_q_heads = cfg.qsa_num_heads // tp_size
        self._local_kv_heads = max(1, cfg.qsa_num_kv_heads // tp_size)
        self._g_per_kv = self._local_q_heads // self._local_kv_heads
        self._m_grp = cfg.num_proposals * self._g_per_kv
        self._m_pad = max(16, triton.next_power_of_2(self._m_grp))
        self._local_v_heads = 32 // tp_size
        self._local_k_heads = 16 // tp_size

        q_h0 = tp_rank * self._local_q_heads
        q_h1 = q_h0 + self._local_q_heads
        if cfg.qsa_num_kv_heads >= tp_size:
            kv_h0 = tp_rank * self._local_kv_heads
        else:
            kv_rep = tp_size // cfg.qsa_num_kv_heads
            kv_h0 = tp_rank // kv_rep
        kv_h1 = kv_h0 + self._local_kv_heads
        hv0 = tp_rank * self._local_v_heads
        hv1 = hv0 + self._local_v_heads
        hk0 = tp_rank * self._local_k_heads
        hk1 = hk0 + self._local_k_heads

        do_fp8 = cfg.use_fp8_weights if use_fp8 is None else bool(use_fp8)
        do_fp8 = do_fp8 and dev.type != "npu"
        sd = {k: v.to(dev) for k, v in self._raw_state.items()}

        self.device = dev
        if dev.type == "cuda":
            props = torch.cuda.get_device_properties(dev)
            self._num_sms = int(props.multi_processor_count)
            self._qsa_num_stages = (
                2 if int(props.shared_memory_per_multiprocessor) >= 163840 else 1
            )
        else:
            self._num_sms = 78
            self._qsa_num_stages = 1

        self.embed_w = embed_weight.detach().to(device=dev, dtype=torch.bfloat16)
        head_bf16_tmp = lm_head_weight.detach().to(device=dev, dtype=torch.bfloat16)

        self.core_ids = sd["bridge.core_ids"].long().contiguous()
        lm_core_bf = head_bf16_tmp.index_select(0, self.core_ids).contiguous()

        # Single 485 MB FP8 tensor serves Pass-1 GEMM, QSP gather, AND Tail anchor/rescore!
        self.lm_head_pack = FP8LinearWeight.from_bf16(head_bf16_tmp, use_fp8=do_fp8)
        self.use_fp8 = bool(self.lm_head_pack.use_fp8)
        do_fp8 = self.use_fp8
        # Drop duplicate ~970 MB BF16 `lm_head` tensor whenever FP8 packing is active!
        self.lm_head_bf16: Optional[torch.Tensor] = (
            None if self.use_fp8 else head_bf16_tmp
        )
        del head_bf16_tmp

        self.lm_core_pack = FP8LinearWeight.from_bf16(lm_core_bf, use_fp8=do_fp8)
        del lm_core_bf
        self.emb_core_bf = self.embed_w.index_select(0, self.core_ids).contiguous()

        # 1. Pre-folded Entry & 5-Layer Target Context Conditioning
        self.aux_norm_w5 = torch.stack(
            [sd[f"aux_fusion.norms.{i}.weight"] for i in range(5)], dim=0
        ).contiguous()
        self.aux_down = FP8LinearWeight.from_bf16(
            sd["aux_fusion.down.weight"], use_fp8=do_fp8
        )
        self.aux_up_w = sd["aux_fusion.up.weight"].to(torch.bfloat16).contiguous()

        self.mtp_ew = sd["mtp_slot0.enorm.weight"].to(torch.bfloat16).contiguous()
        self.mtp_hw = sd["mtp_slot0.hnorm.weight"].to(torch.bfloat16).contiguous()
        mtp_eh_gated = (
            sd["mtp_slot0.eh_proj.weight"].float()
            * sd["mtp_slot0.gate"].float()[:, None]
        )
        self.mtp_eh = FP8LinearWeight.from_bf16(
            mtp_eh_gated.to(torch.bfloat16), use_fp8=do_fp8
        )

        self.si_ew = sd["slot_init.enorm.weight"].to(torch.bfloat16).contiguous()
        self.si_hw = sd["slot_init.hnorm.weight"].to(torch.bfloat16).contiguous()
        self.si_down = FP8LinearWeight.from_bf16(
            sd["slot_init.down.weight"], use_fp8=do_fp8
        )
        self.si_up = sd["slot_init.up"].to(torch.bfloat16).contiguous()
        self.si_embed = sd["slot_init.slot_embed"].to(torch.bfloat16).contiguous()

        self.ctx_proj = FP8LinearWeight.from_bf16(
            sd["context_proj.weight"], use_fp8=do_fp8
        )
        self.ctx_norm_w = sd["context_norm.weight"].to(torch.bfloat16).contiguous()
        probs_5x6 = (
            F.softmax(sd["layer_fusion_weights"].float(), dim=-1)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.probs_5x6_t = probs_5x6.t().contiguous()
        w_ci_list = []
        for li in range(cfg.num_hidden_layers):
            w_ci = (
                sd[f"layers.{li}.ctx_inject_proj.weight"].float()
                * sd[f"layers.{li}.ctx_inject_gate"].float()[:, None]
            )
            w_ci_list.append(w_ci.to(torch.bfloat16).t().contiguous())
        self.w_ctx_inject_5_t = torch.stack(w_ci_list, dim=0).contiguous()

        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (
                torch.arange(0, cfg.qsa_rotary_dim, 2, device=dev, dtype=torch.float32)
                / float(cfg.qsa_rotary_dim)
            )
        )
        self.rope_inv_freq = inv_freq.contiguous()

        # 2. Pack 5 Decoder Layers (`QSA` + `CLSM GDN` + `DenseSwiGLU`) with exact TP head slicing
        self.layers_pack: List[dict] = []
        for li in range(cfg.num_hidden_layers):
            p = f"layers.{li}"
            wq_full = sd[f"{p}.qsa_reader.q_proj.weight"]
            wk_full = sd[f"{p}.qsa_reader.k_proj.weight"]
            wv_full = sd[f"{p}.qsa_reader.v_proj.weight"]

            wq = wq_full[q_h0 * 512 : q_h1 * 512, :].contiguous()
            wk = wk_full[kv_h0 * 256 : kv_h1 * 256, :].contiguous()
            wv = wv_full[kv_h0 * 256 : kv_h1 * 256, :].contiguous()
            w_qkv = torch.cat((wq, wk, wv), dim=0).contiguous()
            w_kv = torch.cat((wk, wv), dim=0).contiguous()
            o_proj_tp = sd[f"{p}.qsa_reader.o_proj.weight"][
                :, q_h0 * 256 : q_h1 * 256
            ].contiguous()
            w_gu = torch.cat(
                (sd[f"{p}.mlp.gate_proj.weight"], sd[f"{p}.mlp.up_proj.weight"]), dim=0
            ).contiguous()

            q_norm_1p = (1.0 + sd[f"{p}.qsa_reader.q_norm.weight"].float()).contiguous()
            k_norm_1p = (1.0 + sd[f"{p}.qsa_reader.k_norm.weight"].float()).contiguous()
            q_scale_1p = (
                (1.0 + sd[f"{p}.qsa_reader.q_scale"].float())
                .view(cfg.qsa_num_heads, 256)[q_h0:q_h1]
                .contiguous()
            )
            qsa_sink_tp = (
                sd[f"{p}.qsa_reader.sink_logits"].float()[q_h0:q_h1].contiguous()
            )

            g_mode = cfg.gdn_modes[li] if cfg.enable_clsm_gdn else "none"
            g_lid = cfg.gdn_layer_map[li] if cfg.enable_clsm_gdn else None
            gdn_d = None
            if (
                cfg.enable_clsm_gdn
                and g_lid is not None
                and g_mode in ("readonly", "inblock_wy")
            ):
                gp = f"{p}.gdn_reader"
                cp = f"{p}.clsm_gate"
                gq_tp = sd[f"{gp}.q_proj.weight"][hk0 * 128 : hk1 * 128, :].contiguous()
                gz_tp = sd[f"{gp}.in_proj_z.weight"][
                    hv0 * 128 : hv1 * 128, :
                ].contiguous()
                gout_tp = sd[f"{gp}.out_proj.weight"][
                    :, hv0 * 128 : hv1 * 128
                ].contiguous()
                conv_q_tp = (
                    sd[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128, :]
                    .to(torch.bfloat16)
                    .contiguous()
                )
                if g_mode == "readonly":
                    w_qz = torch.cat((gq_tp, gz_tp), dim=0).contiguous()
                    gdn_d = {
                        "mode": "readonly",
                        "target_lid": int(g_lid),
                        "w_qz": FP8LinearWeight.from_bf16(w_qz, use_fp8=do_fp8),
                        "w_q": FP8LinearWeight.from_bf16(gq_tp, use_fp8=do_fp8),
                        "w_z": FP8LinearWeight.from_bf16(gz_tp, use_fp8=do_fp8),
                        "conv_w": conv_q_tp,
                        "norm_w": sd[f"{gp}.norm.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "out_proj": FP8LinearWeight.from_bf16(gout_tp, use_fp8=do_fp8),
                        "dummy_f32": torch.zeros(
                            (self._local_v_heads,), device=dev, dtype=torch.float32
                        ),
                    }
                else:
                    kv_full = sd[f"{gp}.kv_proj.weight"]
                    gk_tp = kv_full[hk0 * 128 : hk1 * 128, :]
                    gv_tp = kv_full[2048 + hv0 * 128 : 2048 + hv1 * 128, :]
                    gkv_tp = torch.cat((gk_tp, gv_tp), dim=0).contiguous()
                    ga_tp = sd[f"{gp}.in_proj_a.weight"][hv0:hv1, :].contiguous()
                    gb_tp = sd[f"{gp}.in_proj_b.weight"][hv0:hv1, :].contiguous()
                    w_kvzab = torch.cat(
                        (gkv_tp, gz_tp, ga_tp, gb_tp), dim=0
                    ).contiguous()
                    w_qkv_bnd = torch.cat((gq_tp, gkv_tp), dim=0).contiguous()

                    ckv_full = sd[f"{gp}.conv_kv_weight"]
                    conv_qkv = torch.cat(
                        (
                            sd[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128, :],
                            ckv_full[hk0 * 128 : hk1 * 128, :],
                            ckv_full[2048 + hv0 * 128 : 2048 + hv1 * 128, :],
                        ),
                        dim=0,
                    )
                    gdn_d = {
                        "mode": "inblock_wy",
                        "target_lid": int(g_lid),
                        "w_q": FP8LinearWeight.from_bf16(gq_tp, use_fp8=do_fp8),
                        "w_kvzab": FP8LinearWeight.from_bf16(w_kvzab, use_fp8=do_fp8),
                        "w_qkv_bnd": FP8LinearWeight.from_bf16(
                            w_qkv_bnd, use_fp8=do_fp8
                        ),
                        "conv_w": conv_qkv.to(torch.bfloat16).contiguous(),
                        "dt_bias": sd[f"{gp}.dt_bias"].float()[hv0:hv1].contiguous(),
                        "A_log": sd[f"{gp}.A_log"].float()[hv0:hv1].contiguous(),
                        "norm_w": sd[f"{gp}.norm.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "out_proj": FP8LinearWeight.from_bf16(gout_tp, use_fp8=do_fp8),
                    }
                s_down_full = sd[f"{cp}.s_down.weight"].float()
                s_down_tp = torch.cat(
                    (
                        s_down_full[:, q_h0:q_h1],
                        s_down_full[
                            :, cfg.qsa_num_heads + q_h0 : cfg.qsa_num_heads + q_h1
                        ],
                    ),
                    dim=1,
                ).contiguous()
                gdn_d["gate_base_scale"] = sd[f"{cp}.base_scale"].float().contiguous()
                gdn_d["gate_h_down_w"] = (
                    sd[f"{cp}.h_down.weight"].to(torch.bfloat16).contiguous()
                )
                gdn_d["gate_s_down_w"] = s_down_tp
                gdn_d["gate_s_down_b"] = sd[f"{cp}.s_down.bias"].float().contiguous()
                gdn_d["gate_up_w"] = (
                    sd[f"{cp}.gate_up.weight"].to(torch.bfloat16).contiguous()
                )

            self.layers_pack.append(
                {
                    "qsa_lid": int(cfg.qsa_target_layers[li]),
                    "in_norm_w": sd[f"{p}.input_layernorm.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "post_norm_w": sd[f"{p}.post_attention_layernorm.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "attn_conv_base": sd[f"{p}.attn_conv.base_kernel"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "attn_conv_proj": sd[f"{p}.attn_conv.kernel_projection.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "mlp_conv_base": sd[f"{p}.mlp_conv.base_kernel"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "mlp_conv_proj": sd[f"{p}.mlp_conv.kernel_projection.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "qsa_w_qkv": FP8LinearWeight.from_bf16(w_qkv, use_fp8=do_fp8),
                    "qsa_w_q": FP8LinearWeight.from_bf16(wq, use_fp8=do_fp8),
                    "qsa_w_kv": FP8LinearWeight.from_bf16(w_kv, use_fp8=do_fp8),
                    "qsa_o_proj": FP8LinearWeight.from_bf16(o_proj_tp, use_fp8=do_fp8),
                    "qsa_q_norm_1p": q_norm_1p,
                    "qsa_k_norm_1p": k_norm_1p,
                    "qsa_q_scale_1p": q_scale_1p,
                    "qsa_sink": qsa_sink_tp,
                    "qsa_oadapt_down": sd[f"{p}.qsa_reader.o_adapt_down.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "qsa_oadapt_up": sd[f"{p}.qsa_reader.o_adapt_up.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "gdn": gdn_d,
                    "mlp_w_gu": FP8LinearWeight.from_bf16(w_gu, use_fp8=do_fp8),
                    "mlp_down": FP8LinearWeight.from_bf16(
                        sd[f"{p}.mlp.down_proj.weight"], use_fp8=do_fp8
                    ),
                }
            )

        self.final_norm_w = sd["norm.weight"].to(torch.bfloat16).contiguous()

        # 3. Pack QSP-Bridge
        self.cluster_token_ids = (
            sd["bridge.cluster_token_ids"].to(torch.int32).contiguous()
        )
        self.cluster_is_novel = (
            sd["bridge.cluster_is_novel"].to(torch.bool).contiguous()
        )

        B = cfg.num_proposals
        nh_q = cfg.qsp_num_heads
        slopes_q = torch.tensor(
            [-0.25 * (2.0 ** (i / max(1, nh_q - 1))) for i in range(nh_q)],
            device=dev,
            dtype=torch.float32,
        )
        dist_q = (
            (
                torch.arange(B, device=dev).unsqueeze(1)
                - torch.arange(B, device=dev).unsqueeze(0)
            )
            .clamp_min(0)
            .float()
        )
        self.qsp_alibi = (slopes_q.view(nh_q, 1, 1) * dist_q.unsqueeze(0)).contiguous()

        self.qsp_hops: List[dict] = []
        num_hops = cfg.num_hidden_layers - 1
        for hop in range(num_hops):
            w_rgd = torch.cat(
                (
                    sd[f"bridge.read_gate.{hop}.weight"],
                    sd[f"bridge.read_down.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            w_hna = torch.cat(
                (
                    sd["bridge.pfx_q.weight"],
                    sd["bridge.gate_q.weight"],
                    sd[f"bridge.ctx_mods.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            w_ena = torch.cat(
                (
                    sd["bridge.pfx_k.weight"],
                    sd["bridge.pfx_v.weight"],
                    sd["bridge.adj_v.weight"],
                    sd["bridge.gate_e.weight"],
                    sd[f"bridge.steer_e_projs.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            beta_v = float(
                (
                    0.5 + 11.5 * torch.sigmoid(sd["bridge.raw_inv_temp"][hop].float())
                ).item()
            )
            w_sc_v = float(sd["bridge.write_scales"][hop].float().item())
            st_sc_v = float(sd["bridge.steer_scales"][hop].float().item())
            res_sc_v = float(sd["bridge.read_res_scales"][hop].float().item())
            read_up_scaled = (
                (sd[f"bridge.read_up.{hop}.weight"].float() * res_sc_v)
                .to(torch.bfloat16)
                .contiguous()
            )
            steer_out_scaled = (
                (sd[f"bridge.steer_out_projs.{hop}.weight"].float() * st_sc_v)
                .to(torch.bfloat16)
                .contiguous()
            )
            self.qsp_hops.append(
                {
                    "read_norm_w": sd[f"bridge.read_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "w_read_gd": FP8LinearWeight.from_bf16(w_rgd, use_fp8=do_fp8),
                    "read_up_w": read_up_scaled,
                    "router_w": FP8LinearWeight.from_bf16(
                        sd[f"bridge.cluster_routers.{hop}.weight"], use_fp8=do_fp8
                    ),
                    "beta": beta_v,
                    "emb_norm_w": sd[f"bridge.emb_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "state_norm_w": sd[f"bridge.state_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "w_hn_all": FP8LinearWeight.from_bf16(w_hna, use_fp8=do_fp8),
                    "w_en_all": FP8LinearWeight.from_bf16(w_ena, use_fp8=do_fp8),
                    "gate_bias": sd["bridge.gate_biases"][hop].float().contiguous(),
                    "rec_bias": sd["bridge.rec_gate_biases"][max(0, hop - 1)]
                    .float()
                    .contiguous(),
                    "write_proj": FP8LinearWeight.from_bf16(
                        sd[f"bridge.write_projs.{hop}.weight"], use_fp8=do_fp8
                    ),
                    "write_scale": w_sc_v,
                    "steer_out": FP8LinearWeight.from_bf16(
                        steer_out_scaled, use_fp8=do_fp8
                    ),
                }
            )

        self.innov_norm_w = (
            sd["bridge.innov_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.spine_norm_w = (
            sd["bridge.spine_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.innov_down = FP8LinearWeight.from_bf16(
            sd["bridge.innov_down.weight"], use_fp8=do_fp8
        )
        self.innov_up = FP8LinearWeight.from_bf16(
            sd["bridge.innov_up.weight"], use_fp8=do_fp8
        )

        # 4. Pack L2-Resident `CausalTailCorrector`
        self.tail_hn_w = (
            sd["tail_corrector.h_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_en_w = (
            sd["tail_corrector.embed_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_ln_w = (
            sd["tail_corrector.lm_norm.weight"].to(torch.bfloat16).contiguous()
        )
        t_gu = torch.cat(
            (
                sd["tail_corrector.gate_proj.weight"],
                sd["tail_corrector.up_proj.weight"],
            ),
            dim=0,
        ).contiguous()
        t_qkv = torch.cat(
            (
                sd["tail_corrector.pfx_q.weight"],
                sd["tail_corrector.pfx_k.weight"],
                sd["tail_corrector.pfx_v.weight"],
            ),
            dim=0,
        ).contiguous()
        self.tail_w_gu = FP8LinearWeight.from_bf16(t_gu, use_fp8=do_fp8)
        self.tail_down = FP8LinearWeight.from_bf16(
            sd["tail_corrector.down_proj.weight"], use_fp8=do_fp8
        )
        self.tail_pfx_norm_w = (
            sd["tail_corrector.pfx_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_w_qkv = FP8LinearWeight.from_bf16(t_qkv, use_fp8=do_fp8)
        self.tail_pfx_o = FP8LinearWeight.from_bf16(
            sd["tail_corrector.pfx_o.weight"], use_fp8=do_fp8
        )

        nh_t = cfg.tail_num_heads
        slopes_t = torch.tensor(
            [-0.25 * (2.0 ** (i / max(1, nh_t - 1))) for i in range(nh_t)],
            device=dev,
            dtype=torch.float32,
        )
        self.tail_alibi = (slopes_t.view(nh_t, 1, 1) * dist_q.unsqueeze(0)).contiguous()

        self._clsm_gate_rank = max(
            (
                int(lp["gdn"]["gate_s_down_b"].numel())
                for lp in self.layers_pack
                if lp["gdn"] is not None
            ),
            default=128,
        )
        self._ws = DSpine2GraphWorkspace(
            max_bs=max_bs,
            cfg=cfg,
            device=dev,
            use_fp8=self.use_fp8,
            num_sms=self._num_sms,
            local_q_heads=self._local_q_heads,
            local_kv_heads=self._local_kv_heads,
            local_v_heads=self._local_v_heads,
            tp_size=self._tp_size,
            clsm_gate_rank=self._clsm_gate_rank,
        )
        self._raw_state.clear()
        self._packed = True

    def ensure_workspace(self, max_bs: int) -> DSpine2GraphWorkspace:
        if self._ws is None or self._ws.max_bs < max_bs:
            self._ws = DSpine2GraphWorkspace(
                max_bs=max_bs,
                cfg=self.cfg,
                device=self.device,
                use_fp8=self.use_fp8,
                num_sms=self._num_sms,
                local_q_heads=self._local_q_heads,
                local_kv_heads=self._local_kv_heads,
                local_v_heads=self._local_v_heads,
                tp_size=self._tp_size,
                clsm_gate_rank=self._clsm_gate_rank,
            )
        return self._ws

    @torch.no_grad()
    def forward_draft_step(
        self,
        *,
        anc_tok: torch.Tensor,  # [c] int64
        anc_pos: torch.Tensor,  # [c] int64 (RoPE base pos `a`)
        valid_prev: torch.Tensor,  # [c] bool
        h_prev: torch.Tensor,  # [c, 2048] bf16
        aux_prev: torch.Tensor,  # [c, 5, 2048] bf16
        qsa_k_pools: Dict[
            int, torch.Tensor
        ],  # lid -> KV tensor (ignored if qsa_kv_descs given)
        qsa_v_pools: Dict[
            int, torch.Tensor
        ],  # lid -> KV tensor (ignored if qsa_kv_descs given)
        qsa_sel_slots: Dict[int, torch.Tensor],  # lid -> [c, k_sel] int32
        qsa_sel_cnts: Optional[Dict[int, torch.Tensor]],  # lid -> [c] int32
        gdn_ssm_pools: Dict[int, torch.Tensor],  # lid -> [slots, N_HV, 128, 128]
        gdn_mamba_slots: Optional[
            torch.Tensor
        ],  # [c] int32 (None if direct batch state)
        gdn_bnd_x: Dict[int, torch.Tensor],  # lid -> [c, 3, 2048] bf16
        gdn_bnd_valid: torch.Tensor,  # [c, 3] bool
        qsa_kv_descs: Optional[Dict[int, QSAKVPoolDesc]] = None,
        gdn_k_last: bool = True,
        sampling_mode: str = "greedy",  # "greedy" | "stochastic"
        temps: Optional[torch.Tensor] = None,  # [c] fp32
        top_ks: Optional[torch.Tensor] = None,  # [c] int32
        top_ps: Optional[torch.Tensor] = None,  # [c] fp32
        min_ps: Optional[torch.Tensor] = None,  # [c] fp32
        is_greedy_mask: Optional[torch.Tensor] = None,  # [c] bool
        u_rand: Optional[torch.Tensor] = None,  # [c, 7] fp32
        pass1_topk_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Execute full 5-Layer CLSM+QSP Backbone + Pass-1 Fast Top-K + 7-Step Tail Walk.

        Returns `(out_toks [c, 7], cand_ids [c, 7, K], cand_probs [c, 7, K] or None)`.
        100% CUDA-Graph safe (0 host-device syncs, 0 dynamic tensor allocations).
        """
        cfg = self.cfg
        c = anc_tok.shape[0]
        B = cfg.num_proposals  # 7
        H = cfg.hidden_size  # 2048
        eps = cfg.rms_norm_eps
        do_fp8 = self.use_fp8
        ws = self.ensure_workspace(c)
        N_rows = c * B

        n_qh = self._local_q_heads
        n_kvh = self._local_kv_heads
        g_per_kv = self._g_per_kv
        m_grp = self._m_grp
        m_pad = self._m_pad
        n_hv = self._local_v_heads
        n_hk = self._local_k_heads
        q_cols = n_qh * 512
        kv_cols = n_kvh * 512
        k_dim_gdn = n_hk * 128
        v_dim_gdn = n_hv * 128
        wy_kvzab_cols = k_dim_gdn + 2 * v_dim_gdn + 2 * n_hv

        # --- 1. Fused Entry & Pre-Folded 5-Layer Target Context ---
        raw_e_a = F.embedding(anc_tok, self.embed_w)
        aux_cat = ws.aux_norm_cat[:c]
        _aux5_rmsnorm_kernel[(c, 5)](
            aux_prev, valid_prev, self.aux_norm_w5, aux_cat, eps, D=H, num_warps=8
        )
        aux_lat = F.silu(
            linear_fp8_or_bf16(
                aux_cat,
                self.aux_down,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            ).float()
        ).to(torch.bfloat16)
        h_fused = h_prev + F.linear(aux_lat, self.aux_up_w)

        mtp_cat = ws.mtp_cat[:c]
        si_cat = ws.si_cat[:c]
        anc_rms = ws.anc_rms[:c]
        _entry_dual_eh_norm_kernel[(c,)](
            raw_e_a,
            h_fused,
            valid_prev,
            self.mtp_ew,
            self.mtp_hw,
            self.si_ew,
            self.si_hw,
            mtp_cat,
            si_cat,
            anc_rms,
            eps,
            D=H,
            num_warps=8,
        )
        mtp_delta = linear_fp8_or_bf16(
            mtp_cat,
            self.mtp_eh,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        )
        si_lat_raw = linear_fp8_or_bf16(
            si_cat,
            self.si_down,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        )
        si_lat = F.silu(si_lat_raw.float()).to(torch.bfloat16)
        tail_delta = (
            torch.bmm(si_lat.view(c, 6, 512).transpose(0, 1), self.si_up)
            .transpose(0, 1)
            .contiguous()
        )

        vp_m = valid_prev.view(c, 1).to(torch.bfloat16)
        taps6 = torch.cat(
            (aux_prev * vp_m.unsqueeze(-1), (h_prev * vp_m).unsqueeze(1)), dim=1
        )
        base_ctx = linear_fp8_or_bf16(
            taps6.reshape(c, 6 * H),
            self.ctx_proj,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        )
        res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), self.probs_5x6_t).permute(
            2, 0, 1
        )
        raw_ctx_5 = (base_ctx.unsqueeze(0) + res_ctx_5).contiguous().view(5 * c, H)
        ctx5_n = ws.ctx5_norm[: 5 * c]
        _rmsnorm_bf16_and_fp8_kernel[(5 * c,)](
            raw_ctx_5,
            self.ctx_norm_w,
            ctx5_n,
            ws.dummy_bf16,
            ws.xq_sc,
            H,
            eps,
            WRITE_BF16=True,
            WRITE_FP8=False,
            D=H,
            num_warps=8,
        )
        all_ctx_deltas = torch.bmm(ctx5_n.view(5, c, H), self.w_ctx_inject_5_t)

        h = ws.h_buf[:c]
        hn = ws.hn_buf[:c]
        _slot_init_assemble_with_ctx0_kernel[(c, B)](
            raw_e_a,
            mtp_delta,
            tail_delta,
            self.si_embed,
            anc_rms,
            valid_prev,
            all_ctx_deltas[0],
            self.layers_pack[0]["in_norm_w"],
            h,
            hn,
            eps,
            D=H,
            num_warps=8,
        )

        # --- 2. Five-Layer Backbone (`QSA` + `CLSM GDN` + `DenseSwiGLU` + `QSP-Bridge`) ---
        split_k = choose_qsa_split_k(c, self._num_sms, n_kvh)
        q_steer: Optional[torch.Tensor] = None
        u_spine: Optional[torch.Tensor] = None
        e_in_last: Optional[torch.Tensor] = None
        hn_conv = ws.hn_conv[:c]
        xq_2048 = (
            ws.xq_fp8.view(-1)[: N_rows * H].view(N_rows, H)
            if do_fp8
            else ws.dummy_bf16
        )
        xq_sc = ws.xq_sc[:N_rows]
        xkv_2048 = (
            ws.xkv_fp8.view(-1)[: N_rows * H].view(N_rows, H)
            if do_fp8
            else ws.dummy_bf16
        )
        xkv_sc = ws.xkv_sc[:N_rows]

        gdn_bnd_proj_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        for lp in self.layers_pack:
            gd = lp["gdn"]
            if gd is not None:
                key_b = (gd["target_lid"], gd["mode"])
                if key_b not in gdn_bnd_proj_cache:
                    bx = gdn_bnd_x[gd["target_lid"]]
                    w_b = gd["w_q"] if gd["mode"] == "readonly" else gd["w_qkv_bnd"]
                    gdn_bnd_proj_cache[key_b] = linear_fp8_or_bf16(
                        bx,
                        w_b,
                        scratch_fp8=ws.scratch_fp8,
                        scratch_scale=ws.scratch_sc,
                    ).contiguous()

        for li, lp in enumerate(self.layers_pack):
            res_attn = h
            has_steer = q_steer is not None
            ak = F.linear(hn, lp["attn_conv_proj"])
            _dflash_conv2_prep_steer_quant_fp8_kernel[(c, B)](
                hn,
                ak,
                lp["attn_conv_base"],
                q_steer if has_steer else hn,
                hn_conv,
                xq_2048,
                xq_sc,
                xkv_2048,
                xkv_sc,
                B=B,
                HAS_STEER=has_steer,
                WRITE_FP8=do_fp8,
                D=H,
                num_warps=8,
            )

            # 2A. Zero-Copy Split-K Indirect Paged QSA Flash-GQA
            if not has_steer:
                use_qkv_fp8 = do_fp8 and lp["qsa_w_qkv"].use_fp8
                qkv_all = linear_fp8_or_bf16(
                    hn_conv,
                    lp["qsa_w_qkv"],
                    x_fp8=(xq_2048 if use_qkv_fp8 else None),
                    x_scale=(xq_sc if use_qkv_fp8 else None),
                )
                q_src = qkv_all.view(N_rows, q_cols + kv_cols)
                kv_src = q_src
                kv_col_off = q_cols
            else:
                use_q_fp8 = do_fp8 and lp["qsa_w_q"].use_fp8
                use_kv_fp8 = do_fp8 and lp["qsa_w_kv"].use_fp8
                hq_bf = (hn_conv + q_steer) if not use_q_fp8 else hn_conv
                hkv_bf = (hn_conv + 0.5 * q_steer) if not use_kv_fp8 else hn_conv
                qg_out = linear_fp8_or_bf16(
                    hq_bf,
                    lp["qsa_w_q"],
                    x_fp8=(xq_2048 if use_q_fp8 else None),
                    x_scale=(xq_sc if use_q_fp8 else None),
                )
                kv_out = linear_fp8_or_bf16(
                    hkv_bf,
                    lp["qsa_w_kv"],
                    x_fp8=(xkv_2048 if use_kv_fp8 else None),
                    x_scale=(xkv_sc if use_kv_fp8 else None),
                )
                q_src = qg_out.view(N_rows, q_cols)
                kv_src = kv_out.view(N_rows, kv_cols)
                kv_col_off = 0

            q_grp = ws.q_grp[:c]
            k_blk = ws.k_blk[:c]
            v_blk = ws.v_blk[:c]
            _qsa_qkv_exact_prep_kernel[(N_rows, n_qh + n_kvh)](
                q_src,
                kv_src,
                anc_pos,
                self.rope_inv_freq,
                lp["qsa_q_norm_1p"],
                lp["qsa_q_scale_1p"],
                lp["qsa_k_norm_1p"],
                q_grp,
                k_blk,
                v_blk,
                q_src.stride(0),
                kv_src.stride(0),
                kv_col_off,
                eps,
                N_QH=n_qh,
                N_KVH=n_kvh,
                G_PER_KV=g_per_kv,
                M_GRP=m_grp,
                num_warps=4,
            )

            tl_id = lp["qsa_lid"]
            if qsa_kv_descs is not None and tl_id in qsa_kv_descs:
                kvd = qsa_kv_descs[tl_id]
            else:
                kvd = QSAKVPoolDesc.from_plain_tensors(
                    qsa_k_pools[tl_id], qsa_v_pools[tl_id]
                )
            s_slots = qsa_sel_slots[tl_id]
            s_cnts = (
                qsa_sel_cnts[tl_id]
                if (qsa_sel_cnts is not None and tl_id in qsa_sel_cnts)
                else ws.ones_cnt[:c]
            )

            o_part = ws.o_part.view(-1)
            lse_part = ws.lse_part.view(-1)
            has_kv_gscale = (kvd.k_global_scale != 1.0) or (kvd.v_global_scale != 1.0)
            _qsa_splitk_indirect_flash_kernel[(c * n_kvh, split_k)](
                q_grp,
                kvd.k_buf,
                kvd.v_buf,
                kvd.k_scale_buf if kvd.k_scale_buf is not None else ws.dummy_u8,
                kvd.v_scale_buf if kvd.v_scale_buf is not None else ws.dummy_u8,
                s_slots,
                s_cnts,
                o_part,
                lse_part,
                kvd.stride_ks,
                kvd.stride_kh,
                kvd.stride_kp,
                kvd.stride_vs,
                kvd.stride_vh,
                kvd.stride_vp,
                kvd.stride_kss,
                kvd.stride_ksh,
                kvd.stride_ksp,
                kvd.stride_vss,
                kvd.stride_vsh,
                kvd.stride_vsp,
                s_slots.stride(0),
                kvd.k_global_scale,
                kvd.v_global_scale,
                K_SEL=s_slots.shape[1],
                SPLIT_K=split_k,
                BLOCK_N=64,
                N_KVH=n_kvh,
                M_GRP=m_grp,
                M_PAD=m_pad,
                IS_HND=kvd.is_hnd,
                IS_HND_SCALE=kvd.is_hnd_scale,
                PAGE_SIZE=max(1, kvd.page_size),
                KV_QUANT_MODE=kvd.kv_quant_mode,
                HAS_KV_GLOBAL_SCALE=has_kv_gscale,
                SLOT_LIMIT=(
                    kvd.k_buf.shape[0] * (kvd.page_size if kvd.is_hnd else 1)
                    if self.device.type == "npu" else 0
                ),
                num_warps=4,
                num_stages=self._qsa_num_stages,
            )

            ao_heads = ws.ao_heads[:c]
            qsa_stats = ws.qsa_stats[:c]
            _qsa_combine_blk7_sink_gate_kernel[(N_rows, n_qh)](
                q_grp,
                k_blk,
                v_blk,
                q_src,
                o_part,
                lse_part,
                lp["qsa_sink"],
                ao_heads,
                qsa_stats,
                q_src.stride(0),
                SPLIT_K=split_k,
                N_QH=n_qh,
                N_KVH=n_kvh,
                G_PER_KV=g_per_kv,
                M_GRP=m_grp,
                num_warps=4,
            )

            ao = linear_fp8_or_bf16(
                ao_heads,
                lp["qsa_o_proj"],
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            )

            # 2B. Register-Resident CLSM GDN Reader (`L2: readonly`, `L3, L4: inblock_wy`)
            gd = lp["gdn"]
            if gd is None:
                if self._tp_size > 1:
                    ao = self._tp_all_reduce_inplace(ao)
                ao = ao + F.linear(
                    F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"]
                )
            else:
                gl = gd["target_lid"]
                qkv_bnd = gdn_bnd_proj_cache[(gl, gd["mode"])]
                ssm_pool = gdn_ssm_pools[gl]
                direct_st = gdn_mamba_slots is None
                mslots = anc_tok if direct_st else gdn_mamba_slots

                if gd["mode"] == "readonly":
                    if not has_steer:
                        use_qz_fp8 = do_fp8 and gd["w_qz"].use_fp8
                        qz = linear_fp8_or_bf16(
                            hn_conv,
                            gd["w_qz"],
                            x_fp8=(xq_2048 if use_qz_fp8 else None),
                            x_scale=(xq_sc if use_qz_fp8 else None),
                        ).view(c, B, k_dim_gdn + v_dim_gdn)
                        q_d = qz
                        z_src = qz.view(N_rows, k_dim_gdn + v_dim_gdn)
                        z_off = k_dim_gdn
                    else:
                        use_gq_fp8 = do_fp8 and gd["w_q"].use_fp8
                        q_d = linear_fp8_or_bf16(
                            (hn_conv + q_steer) if not use_gq_fp8 else hn_conv,
                            gd["w_q"],
                            x_fp8=(xq_2048 if use_gq_fp8 else None),
                            x_scale=(xq_sc if use_gq_fp8 else None),
                        ).view(c, B, k_dim_gdn)
                        z_only = linear_fp8_or_bf16(
                            hn_conv,
                            gd["w_z"],
                            scratch_fp8=ws.scratch_fp8,
                            scratch_scale=ws.scratch_sc,
                        )
                        z_src = z_only.view(N_rows, v_dim_gdn)
                        z_off = 0

                    _gdn_conv4_silu_l2norm_prep_kernel[(c, n_hv)](
                        q_d,
                        q_d,
                        qkv_bnd,
                        gdn_bnd_valid,
                        gd["conv_w"],
                        gd["dummy_f32"],
                        gd["dummy_f32"],
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        q_d.stride(1),
                        q_d.stride(1),
                        qkv_bnd.stride(1),
                        0,
                        IS_WY=False,
                        N_HV=n_hv,
                        N_HK=n_hk,
                        num_warps=4,
                    )
                    _run_gdn_wy7 = (
                        gdn_state_wy7_gated_norm_npu
                        if ws.gdn_q.device.type == "npu"
                        else None
                    )
                    if _run_gdn_wy7 is not None:
                        _run_gdn_wy7(
                            ws.gdn_q[:c], ws.gdn_k[:c], ws.gdn_v[:c], ws.gdn_g[:c],
                            ws.gdn_beta[:c], z_src, ssm_pool, mslots, valid_prev,
                            gd["norm_w"], ws.gdn_ogated[:N_rows], z_off, eps,
                            is_wy=False, k_last=gdn_k_last, direct_batch_state=direct_st,
                        )
                    else:
                        _gdn_state_wy7_gated_norm_kernel[(c, n_hv)](
                            ws.gdn_q[:c],
                            ws.gdn_k[:c],
                            ws.gdn_v[:c],
                            ws.gdn_g[:c],
                            ws.gdn_beta[:c],
                            z_src,
                            ssm_pool,
                            mslots,
                            valid_prev,
                            gd["norm_w"],
                            ws.gdn_ogated[:N_rows],
                            ssm_pool.stride(0),
                            ssm_pool.stride(1),
                            z_src.stride(0),
                            z_off,
                            eps,
                            IS_WY=False,
                            K_LAST=gdn_k_last,
                            DIRECT_BATCH_STATE=direct_st,
                            N_HV=n_hv,
                            num_warps=4,
                        )
                else:
                    use_gq_fp8 = do_fp8 and gd["w_q"].use_fp8
                    q_in_bf = (
                        ((hn_conv + q_steer) if has_steer else hn_conv)
                        if not use_gq_fp8
                        else hn_conv
                    )
                    q_d = linear_fp8_or_bf16(
                        q_in_bf,
                        gd["w_q"],
                        x_fp8=(xq_2048 if use_gq_fp8 else None),
                        x_scale=(xq_sc if use_gq_fp8 else None),
                    ).view(c, B, k_dim_gdn)
                    kvzab = linear_fp8_or_bf16(
                        hn_conv,
                        gd["w_kvzab"],
                        scratch_fp8=ws.scratch_fp8,
                        scratch_scale=ws.scratch_sc,
                    ).view(c, B, wy_kvzab_cols)
                    _gdn_conv4_silu_l2norm_prep_kernel[(c, n_hv)](
                        q_d,
                        kvzab,
                        qkv_bnd,
                        gdn_bnd_valid,
                        gd["conv_w"],
                        gd["dt_bias"],
                        gd["A_log"],
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        q_d.stride(1),
                        kvzab.stride(1),
                        qkv_bnd.stride(1),
                        0,
                        IS_WY=True,
                        N_HV=n_hv,
                        N_HK=n_hk,
                        num_warps=4,
                    )
                    kvzab_2d = kvzab.view(N_rows, wy_kvzab_cols)
                    if ws.gdn_q.device.type == "npu":
                        gdn_state_wy7_gated_norm_npu(
                            ws.gdn_q[:c], ws.gdn_k[:c], ws.gdn_v[:c], ws.gdn_g[:c],
                            ws.gdn_beta[:c], kvzab_2d, ssm_pool, mslots, valid_prev,
                            gd["norm_w"], ws.gdn_ogated[:N_rows], k_dim_gdn + v_dim_gdn, eps,
                            is_wy=True, k_last=gdn_k_last, direct_batch_state=direct_st,
                        )
                    else:
                        _gdn_state_wy7_gated_norm_kernel[(c, n_hv)](
                            ws.gdn_q[:c],
                            ws.gdn_k[:c],
                            ws.gdn_v[:c],
                            ws.gdn_g[:c],
                            ws.gdn_beta[:c],
                            kvzab_2d,
                            ssm_pool,
                            mslots,
                            valid_prev,
                            gd["norm_w"],
                            ws.gdn_ogated[:N_rows],
                            ssm_pool.stride(0),
                            ssm_pool.stride(1),
                            kvzab_2d.stride(0),
                            k_dim_gdn + v_dim_gdn,
                            eps,
                            IS_WY=True,
                            K_LAST=gdn_k_last,
                            DIRECT_BATCH_STATE=direct_st,
                            N_HV=n_hv,
                            num_warps=4,
                        )

                go = linear_fp8_or_bf16(
                    ws.gdn_ogated[:N_rows],
                    gd["out_proj"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                s_lat_part = F.linear(
                    qsa_stats.view(N_rows, 2 * n_qh), gd["gate_s_down_w"]
                )
                if self._tp_size > 1:
                    s_dim = s_lat_part.shape[1]
                    comm_cols = 2 * H + s_dim
                    comm = ws.tp_comm_f32.view(-1)[: N_rows * comm_cols].view(
                        N_rows, comm_cols
                    )
                    comm[:, :H].copy_(ao.view(N_rows, H))
                    comm[:, H : 2 * H].copy_(go)
                    comm[:, 2 * H : comm_cols].copy_(s_lat_part)
                    comm = self._tp_all_reduce_inplace(comm)
                    ao = comm[:, :H].to(torch.bfloat16).view(c, B, H)
                    go = comm[:, H : 2 * H].to(torch.bfloat16)
                    s_lat_full = comm[:, 2 * H : comm_cols] + gd["gate_s_down_b"]
                else:
                    s_lat_full = s_lat_part + gd["gate_s_down_b"]

                ao = ao + F.linear(
                    F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"]
                )
                lat_g = F.silu(
                    F.linear(hn_conv.view(N_rows, H), gd["gate_h_down_w"]).float()
                    + s_lat_full
                ).to(torch.bfloat16)
                dyn_g = F.linear(lat_g, gd["gate_up_w"])
                _clsm_gate_apply_add_kernel[(N_rows,)](
                    ao.view(N_rows, H),
                    go,
                    dyn_g,
                    gd["gate_base_scale"],
                    D=H,
                    num_warps=8,
                )

            # 2C. Fused Attn-Conv Finish + Residual + Post-Attn RMSNorm -> MLP Conv + DenseSwiGLU
            _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                ao,
                ak,
                lp["attn_conv_base"],
                res_attn,
                res_attn,
                lp["post_norm_w"],
                h,
                hn,
                eps,
                B=B,
                HAS_EXTRA=False,
                DO_NORM=True,
                D=H,
                num_warps=8,
            )
            res_mlp = h
            mk = F.linear(hn, lp["mlp_conv_proj"])
            _dflash_conv2_prep_steer_quant_fp8_kernel[(c, B)](
                hn,
                mk,
                lp["mlp_conv_base"],
                hn,
                hn_conv,
                xq_2048,
                xq_sc,
                xkv_2048,
                xkv_sc,
                B=B,
                HAS_STEER=False,
                WRITE_FP8=do_fp8,
                D=H,
                num_warps=8,
            )
            gu_mlp = linear_fp8_or_bf16(
                hn_conv,
                lp["mlp_w_gu"],
                x_fp8=(xq_2048 if do_fp8 else None),
                x_scale=(xq_sc if do_fp8 else None),
            )
            D_FF = cfg.dense_intermediate_size
            mlp_act_fp8 = (
                ws.xq_fp8.view(-1)[: N_rows * D_FF].view(N_rows, D_FF)
                if do_fp8
                else ws.dummy_bf16
            )
            mlp_act_bf = ws.mlp_act_bf[:N_rows] if not do_fp8 else hn_conv
            _swiglu_bf16_or_fp8_kernel[(N_rows,)](
                gu_mlp,
                mlp_act_bf,
                mlp_act_fp8,
                xq_sc,
                WRITE_FP8=do_fp8,
                D_FF=D_FF,
                BLOCK_FF=2048,
                num_warps=8,
            )
            mo = linear_fp8_or_bf16(
                mlp_act_bf if not do_fp8 else None,
                lp["mlp_down"],
                x_fp8=(mlp_act_fp8 if do_fp8 else None),
                x_scale=(xq_sc if do_fp8 else None),
            ).view(c, B, H)

            is_last_layer = li == (cfg.num_hidden_layers - 1)
            has_bridge_hop = cfg.enable_qsp_bridge and (not is_last_layer)
            if has_bridge_hop:
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    res_mlp,
                    self.final_norm_w,
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=False,
                    DO_NORM=False,
                    D=H,
                    num_warps=8,
                )
            elif not is_last_layer:
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    all_ctx_deltas[li + 1],
                    self.layers_pack[li + 1]["in_norm_w"],
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=True,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )
            else:
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    res_mlp,
                    self.final_norm_w,
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=False,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )

            # 2D. Inter-Layer QSP-Bridge Hop (`L0->L1 .. L3->L4`)
            if has_bridge_hop:
                hv = self.qsp_hops[li]
                S_snd = B - 1
                N_snd = c * S_snd
                hq_n = ws.qsp_hq_n[:N_snd]
                snd_fp8 = (
                    ws.xq_fp8.view(-1)[: N_snd * H].view(N_snd, H)
                    if do_fp8
                    else ws.dummy_bf16
                )
                snd_sc = ws.xq_sc[:N_snd]
                _rmsnorm_bf16_and_fp8_kernel[(N_snd,)](
                    h,
                    hv["read_norm_w"],
                    hq_n,
                    snd_fp8,
                    snd_sc,
                    H,
                    eps,
                    WRITE_BF16=True,
                    WRITE_FP8=do_fp8,
                    D=H,
                    B_SRC=B,
                    B_DST=S_snd,
                    num_warps=8,
                )
                gd_qsp = linear_fp8_or_bf16(
                    hq_n,
                    hv["w_read_gd"],
                    x_fp8=(snd_fp8 if do_fp8 else None),
                    x_scale=(snd_sc if do_fp8 else None),
                )
                v_act = ws.qsp_vact[:N_snd]
                _swiglu_bf16_or_fp8_kernel[(N_snd,)](
                    gd_qsp,
                    v_act,
                    ws.dummy_bf16,
                    snd_sc,
                    WRITE_FP8=False,
                    D_FF=cfg.qsp_translator_rank,
                    BLOCK_FF=512,
                    num_warps=4,
                )
                h_q = hq_n + F.linear(v_act, hv["read_up_w"])

                logits_core = linear_fp8_or_bf16(
                    h_q,
                    self.lm_core_pack,
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                K_dyn = cfg.qsp_top_clusters * cfg.qsp_cluster_cap
                c_logits = linear_fp8_or_bf16(
                    h_q,
                    hv["router_w"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                top_c = c_logits.topk(cfg.qsp_top_clusters, dim=-1).indices
                dyn_ids = self.cluster_token_ids[top_c].contiguous().view(N_snd, K_dyn)
                dyn_nov = self.cluster_is_novel[top_c].contiguous().view(N_snd, K_dyn)

                logits_dyn = ws.qsp_logits_dyn[:N_snd, :K_dyn]
                use_fp8_lm = self.lm_head_pack.use_fp8
                lm_bf_arg = ws.dummy_bf16 if use_fp8_lm else self.lm_head_bf16
                lm_fp8_arg = (
                    self.lm_head_pack.w_fp8_row if use_fp8_lm else ws.dummy_bf16
                )
                lm_sc_arg = self.lm_head_pack.scale_1d if use_fp8_lm else ws.dummy_f32
                _gather_dot_2d_fp8_or_bf16_kernel[(N_snd, triton.cdiv(K_dyn, 16))](
                    h_q,
                    h_q,
                    lm_bf_arg,
                    lm_fp8_arg,
                    lm_sc_arg,
                    dyn_ids,
                    dyn_nov,
                    logits_dyn,
                    ws.tmax_val,
                    ws.tmax_tok,
                    cfg.vocab_size,
                    K_dyn,
                    1,
                    h_q.stride(0),
                    dyn_ids.stride(0),
                    dyn_nov.stride(0),
                    -1.0e9,
                    USE_FP8_W=use_fp8_lm,
                    HAS_MASK=True,
                    WRITE_TILEMAX=False,
                    HAS_X2=False,
                    D=H,
                    BLOCK_K=16,
                    BLOCK_D=128,
                    num_warps=4,
                )

                p_core = ws.qsp_p_core[:N_snd]
                p_dyn = ws.qsp_p_dyn[:N_snd, :K_dyn]
                _qsp_core_dyn_softmax_kernel[(N_snd,)](
                    logits_core,
                    logits_dyn,
                    p_core,
                    p_dyn,
                    hv["beta"],
                    K_CORE=cfg.qsp_core_k,
                    K_DYN=K_dyn,
                    HAS_DYN=True,
                    BLOCK=1024,
                    num_warps=8,
                )
                e_pred = torch.matmul(p_core, self.emb_core_bf)
                _weighted_gather_acc_2d_kernel[(N_snd, H // 256)](
                    p_dyn,
                    self.embed_w,
                    dyn_ids,
                    e_pred,
                    cfg.vocab_size,
                    K_dyn,
                    D=H,
                    BLOCK_K=64,
                    BLOCK_D=256,
                    num_warps=8,
                )

                e_in_7 = torch.cat(
                    (raw_e_a.unsqueeze(1), e_pred.view(c, S_snd, H)), dim=1
                )
                e_in_last = e_in_7

                en_7 = ws.qsp_en7[:c]
                hn_7 = ws.qsp_hn7[:c]
                _rmsnorm_bf16_and_fp8_kernel[(N_rows,)](
                    e_in_7,
                    hv["emb_norm_w"],
                    en_7,
                    xq_2048,
                    xq_sc,
                    H,
                    eps,
                    WRITE_BF16=(not do_fp8),
                    WRITE_FP8=do_fp8,
                    D=H,
                    num_warps=8,
                )
                en_all = linear_fp8_or_bf16(
                    en_7 if not do_fp8 else None,
                    hv["w_en_all"],
                    x_fp8=(xq_2048 if do_fp8 else None),
                    x_scale=(xq_sc if do_fp8 else None),
                ).view(c, B, -1)

                _rmsnorm_bf16_and_fp8_kernel[(N_rows,)](
                    h,
                    hv["state_norm_w"],
                    hn_7,
                    xq_2048,
                    xq_sc,
                    H,
                    eps,
                    WRITE_BF16=(not do_fp8),
                    WRITE_FP8=do_fp8,
                    D=H,
                    num_warps=8,
                )
                hn_all = linear_fp8_or_bf16(
                    hn_7 if not do_fp8 else None,
                    hv["w_hn_all"],
                    x_fp8=(xq_2048 if do_fp8 else None),
                    x_scale=(xq_sc if do_fp8 else None),
                ).view(c, B, 1536)

                u_buf = ws.qsp_u[:c]
                u_mod = ws.qsp_umod[:c]
                steer_in = ws.qsp_steer_in[:c]
                _qsp_spine7_fused_kernel[(c,)](
                    hn_all,
                    en_all,
                    u_buf,
                    u_buf,
                    self.qsp_alibi,
                    hv["gate_bias"],
                    hv["rec_bias"],
                    u_mod,
                    steer_in,
                    en_all.stride(1),
                    HAS_UPREV=(li > 0),
                    HAS_STEER=True,
                    num_warps=4,
                )
                u_spine = u_buf

                wproj_out = linear_fp8_or_bf16(
                    u_mod,
                    hv["write_proj"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                _qsp_rms_writeback_ctx_rmsnorm_kernel[(c, B)](
                    h,
                    wproj_out,
                    all_ctx_deltas[li + 1],
                    valid_prev,
                    self.layers_pack[li + 1]["in_norm_w"],
                    h,
                    hn,
                    hv["write_scale"],
                    eps,
                    B=B,
                    HAS_CTX_NEXT=True,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )

                q_steer = linear_fp8_or_bf16(
                    steer_in,
                    hv["steer_out"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                ).view(c, B, H)

        h_raw = hn

        # --- 3. Pass-1 Fast LM-Head + 2-Stage Triton Top-K Candidate Shortlist ---
        K_cand = (
            int(pass1_topk_override) if pass1_topk_override is not None else ws.k_cand
        )
        p1_logits = linear_fp8_or_bf16(
            h_raw,
            self.lm_head_pack,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        ).view(N_rows, cfg.vocab_size)
        p1_cand_ids = triton_fast_vocab_topk(
            p1_logits, K_cand, ws.stage1_vals, ws.stage1_ids, num_proposals=B
        )

        is_stoch = sampling_mode == "stochastic"
        cand_ids_view = ws.cand_ids_out.view(-1)[: c * B * K_cand].view(c, B, K_cand)
        cand_probs_view = ws.cand_probs_out.view(-1)[: c * B * K_cand].view(
            c, B, K_cand
        )
        if is_stoch:
            cand_ids_view.copy_(p1_cand_ids.transpose(0, 1))

        # --- 4. L2-Resident `CausalTailCorrector` 7-Step Walk ---
        cur_tok = ws.cur_tok[:c]
        cur_tok.copy_(anc_tok)
        out_toks = ws.out_toks[:c]
        cat_bf = ws.tail_cat_bf16[:c]
        cat_fp8 = ws.tail_cat_fp8[:c] if do_fp8 else ws.dummy_bf16
        cat_sc = ws.tail_cat_sc[:c]
        ew_max = ws.tail_ew_max[:c]
        innov_b = ws.tail_innov[:c]
        sw_bf = ws.tail_swiglu_bf16[:c]
        sw_fp8 = ws.tail_swiglu_fp8[:c] if do_fp8 else ws.dummy_bf16
        sw_sc = ws.tail_swiglu_sc[:c]
        m_buf = ws.tail_m[:c]
        mn_bf = ws.tail_mn_bf16[:c]
        mn_fp8 = ws.tail_mn_fp8[:c] if do_fp8 else ws.dummy_bf16
        mn_sc = ws.tail_mn_sc[:c]
        ao_t = ws.tail_ao[:c]
        k_t = ws.tail_k[:c]
        v_t = ws.tail_v[:c]
        n_tiles = (K_cand + 15) // 16
        pad_tiles = triton.next_power_of_2(max(n_tiles, 16))
        cand_sc = ws.cand_scores.view(-1)[: c * K_cand].view(c, K_cand)
        tmax_v = ws.tmax_val.view(-1)[: c * n_tiles].view(c, n_tiles)
        tmax_i = ws.tmax_tok.view(-1)[: c * n_tiles].view(c, n_tiles)

        use_fp8_lm = self.lm_head_pack.use_fp8
        lm_bf_arg = ws.dummy_bf16 if use_fp8_lm else self.lm_head_bf16
        lm_fp8_arg = self.lm_head_pack.w_fp8_row if use_fp8_lm else ws.dummy_bf16
        lm_sc_arg = self.lm_head_pack.scale_1d if use_fp8_lm else ws.dummy_f32
        use_innov = (u_spine is not None) and (e_in_last is not None)
        min_ps_eff = min_ps if min_ps is not None else ws.zeros_min_p[:c]

        for s in range(B):
            hs_slice = h_raw[:, s, :]
            if not use_innov:
                _tail_noinnov_norm_cat_fp8_kernel[(c,)](
                    cur_tok,
                    hs_slice,
                    self.embed_w,
                    lm_bf_arg,
                    lm_fp8_arg,
                    lm_sc_arg,
                    self.tail_hn_w,
                    self.tail_en_w,
                    self.tail_ln_w,
                    cat_bf,
                    cat_fp8,
                    cat_sc,
                    cfg.vocab_size,
                    hs_slice.stride(0),
                    eps,
                    USE_FP8_LM=use_fp8_lm,
                    WRITE_FP8=do_fp8,
                    D=H,
                    num_warps=8,
                )
                h_base_s = hs_slice
            else:
                eh_slice = e_in_last[:, s, :]
                u_slice = u_spine[:, s, :]
                _tail_innov_prep_kernel[(c,)](
                    cur_tok,
                    eh_slice,
                    u_slice,
                    self.embed_w,
                    lm_bf_arg,
                    lm_fp8_arg,
                    lm_sc_arg,
                    self.tail_en_w,
                    self.tail_ln_w,
                    self.innov_norm_w,
                    self.spine_norm_w,
                    cat_bf,
                    ew_max,
                    innov_b,
                    cfg.vocab_size,
                    eh_slice.stride(0),
                    u_slice.stride(0),
                    eps,
                    USE_FP8_LM=use_fp8_lm,
                    D=H,
                    DS=cfg.qsp_spine_dim,
                    num_warps=8,
                )
                in_lat = F.silu(
                    linear_fp8_or_bf16(
                        innov_b,
                        self.innov_down,
                        scratch_fp8=ws.scratch_fp8,
                        scratch_scale=ws.scratch_sc,
                    ).float()
                ).to(torch.bfloat16)
                in_delta = linear_fp8_or_bf16(
                    in_lat,
                    self.innov_up,
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                _tail_innov_finish_cat_fp8_kernel[(c,)](
                    hs_slice,
                    in_delta,
                    self.tail_hn_w,
                    cat_bf,
                    ew_max,
                    m_buf,
                    cat_fp8,
                    cat_sc,
                    hs_slice.stride(0),
                    eps,
                    WRITE_FP8=do_fp8,
                    D=H,
                    num_warps=8,
                )
                h_base_s = m_buf

            gu_t = linear_fp8_or_bf16(
                cat_bf if not do_fp8 else None,
                self.tail_w_gu,
                x_fp8=(cat_fp8 if do_fp8 else None),
                x_scale=(cat_sc if do_fp8 else None),
            )
            _swiglu_bf16_or_fp8_kernel[(c,)](
                gu_t,
                sw_bf,
                sw_fp8,
                sw_sc,
                WRITE_FP8=do_fp8,
                D_FF=cfg.tail_intermediate_size,
                BLOCK_FF=2048,
                num_warps=8,
            )
            sw_delta = linear_fp8_or_bf16(
                sw_bf if not do_fp8 else None,
                self.tail_down,
                x_fp8=(sw_fp8 if do_fp8 else None),
                x_scale=(sw_sc if do_fp8 else None),
            )

            _add_and_rmsnorm_fp8_kernel[(c,)](
                h_base_s,
                sw_delta,
                self.tail_pfx_norm_w,
                m_buf,
                mn_bf,
                mn_fp8,
                mn_sc,
                h_base_s.stride(0),
                sw_delta.stride(0),
                eps,
                WRITE_FP8=do_fp8,
                D=H,
                num_warps=8,
            )
            qkv_t = linear_fp8_or_bf16(
                mn_bf if not do_fp8 else None,
                self.tail_w_qkv,
                x_fp8=(mn_fp8 if do_fp8 else None),
                x_scale=(mn_sc if do_fp8 else None),
            )
            _pfx7_kv_store_and_attn_kernel[(c, cfg.tail_num_heads)](
                qkv_t,
                k_t,
                v_t,
                self.tail_alibi,
                ao_t,
                STEP_S=s,
                NH=cfg.tail_num_heads,
                B_MAX=B,
                HD=H // cfg.tail_num_heads,
                num_warps=4,
            )
            pfx_delta = linear_fp8_or_bf16(
                ao_t,
                self.tail_pfx_o,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            )

            c_ids_s = p1_cand_ids[s]
            _gather_dot_2d_fp8_or_bf16_kernel[(c, n_tiles)](
                m_buf,
                pfx_delta,
                lm_bf_arg,
                lm_fp8_arg,
                lm_sc_arg,
                c_ids_s,
                c_ids_s,
                cand_sc,
                tmax_v,
                tmax_i,
                cfg.vocab_size,
                K_cand,
                n_tiles,
                m_buf.stride(0),
                c_ids_s.stride(0),
                c_ids_s.stride(0),
                -1.0e30,
                USE_FP8_W=use_fp8_lm,
                HAS_MASK=False,
                WRITE_TILEMAX=(not is_stoch),
                HAS_X2=True,
                D=H,
                BLOCK_K=16,
                BLOCK_D=128,
                num_warps=4,
            )

            if not is_stoch:
                _reduce_tile_argmax_kernel[(c,)](
                    tmax_v,
                    tmax_i,
                    cur_tok,
                    out_toks,
                    s,
                    B_MAX=B,
                    N_TILES=n_tiles,
                    PAD_TILES=pad_tiles,
                    num_warps=1,
                )
            else:
                _cand_topk_topp_sample_kernel[(c,)](
                    cand_sc,
                    c_ids_s,
                    temps,
                    top_ks,
                    top_ps,
                    min_ps_eff,
                    is_greedy_mask,
                    u_rand,
                    cand_probs_view,
                    cur_tok,
                    out_toks,
                    s,
                    B_MAX=B,
                    K_CAND=K_cand,
                    num_warps=8,
                )

        if is_stoch:
            return out_toks, cand_ids_view, cand_probs_view
        return out_toks, p1_cand_ids, None

    def forward(
        self, input_ids, positions, forward_batch, input_embeds=None
    ) -> None:
        raise RuntimeError("DSPINE2 is executed by Qwen4DSpine2Worker via forward_draft_step.")


EntryClass = [Qwen4DSpine2DraftModel]
