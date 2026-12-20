# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Mistral 5 Gated Delta Product (GDP) linear-attention backend.

Inherits FlashInfer's Cake decode/verify, causal conv1d, and radix-cache state
tracking from ``GDPAttnBackend``, and adds:
1. Direct cached cuDNN GDP prefill (``cudnn.linear_attention.ops.gdp``) with
   bucket-padded ``(T, num_seqs)`` plans, single-pass ``state_checkpoints`` for
   ``MambaRadixCache`` (eliminating 2x ``_prefill_split`` passes on unaligned
   prompts), and fused Triton ``fused_gdp_prefill_pack`` Q/K/V + FP32 gates.
2. Exact Triton FLA n*T-expansion fallback (``chunk_gated_delta_rule``) when
   cuDNN GDP prefill is incompatible with the installed frontend.
3. Fused PDL decode / MTP-verify prep (``fused_gdp_decode_prep``) reading
   ``Mistral5GDPMixer.in_proj`` output directly without ``.contiguous()`` copies.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, Optional

import torch
import triton

from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
from sglang.kernels.ops.attention.linear import gdp_verify_replay_sm90 as gdp_replay
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    CAUSAL_CONV1D_FWD_BLOCK_M,
    PAD_SLOT_ID,
    _causal_conv1d_fwd_kernel,
    causal_conv1d_fn,
)
from sglang.srt.layers.attention.linear.gdp_backend import (
    GDPAttnBackend,
    gdp_decode_flashinfer,
    gdp_verify_flashinfer,
)
from sglang.srt.layers.attention.linear.utils import (
    pp_spec_stable_rows_enabled,
    select_verify_intermediate_state_indices,
)
from sglang.srt.layers.mistral5_kernels import (
    fused_gdp_decode_prep,
    fused_gdp_prefill_pack,
)
from sglang.srt.model_executor.forward_batch_info import mamba_track_aligned_len
from sglang.srt.runtime_context import get_spec, mamba_cache_chunk_size
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

# H800 and H20: SM90 with FP64 (tensor cores included) cut to about 1 TFLOPS.
_FP64_REDUCED_SM90 = re.compile(r"\bH(?:20|800)\b")

# Discrete (T, num_seqs) buckets for cuDNN's graph cache key (exact tensor
# shapes & strides). Keeping bucket count small eliminates 700-2500ms graph
# builds on varied prompt lengths / concurrencies during serving.
_CUDNN_T_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
_CUDNN_S_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)
_CUDNN_T_LARGE_STEP = 8192
_CUDNN_WARMUP_BUCKETS = (
    (256, 1),
    (512, 1),
    (1024, 1),
    (2048, 1),
    (4096, 1),
    (8192, 1),
    (16384, 1),
    (8192, 2),
    (16384, 2),
    (8192, 4),
    (16384, 4),
    (1024, 8),
    (2048, 8),
    (4096, 8),
    (8192, 8),
    (16384, 8),
    (4096, 16),
    (8192, 16),
    (16384, 16),
    (8192, 32),
    (16384, 32),
)


# Large-chunk buckets (t_pad >= 8192) warmed in zero-copy strided layout where
# causal_conv1d writes directly into self._pad_mixed[:num_tokens] (fixed
# (t_pad, conv_dim) layout), skipping fused_gdp_prefill_pack for any
# num_tokens <= t_pad (including chunked-prefill batches like 16278, 12165, 5677).
_CUDNN_STRIDED_MIN_TOKENS = 8192
_CUDNN_STRIDED_WARMUP_BUCKETS = (
    (8192, 1),
    (8192, 2),
    (8192, 4),
    (8192, 8),
    (8192, 16),
    (8192, 32),
    (16384, 1),
    (16384, 2),
    (16384, 4),
    (16384, 8),
    (16384, 16),
    (16384, 32),
)


def _import_cudnn_gdp_ops() -> Optional[tuple[Any, Any]]:
    """Return ``(cudnn_gdp, cudnn_common)`` when direct cuDNN GDP ops exist."""
    try:
        from cudnn.linear_attention.ops import common as cudnn_common
        from cudnn.linear_attention.ops import gdp as cudnn_gdp

        if not (
            hasattr(cudnn_gdp, "run_gdp_fwd")
            and hasattr(cudnn_gdp, "fprop_cache")
            and hasattr(cudnn_common, "execute_graph")
            and hasattr(cudnn_common, "get_handle")
        ):
            return None
        return cudnn_gdp, cudnn_common
    except Exception:
        return None


def _next_t_bucket(t: int, min_t: int) -> int:
    target = max(t, min_t)
    for b in _CUDNN_T_BUCKETS:
        if b >= target:
            return b
    return -(-target // _CUDNN_T_LARGE_STEP) * _CUDNN_T_LARGE_STEP


def _next_s_bucket(s: int) -> int:
    for b in _CUDNN_S_BUCKETS:
        if b >= s:
            return b
    out = _CUDNN_S_BUCKETS[-1]
    while out < s:
        out *= 2
    return out


def gdp_prefill_fla_3t(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Exact n-Householder GDP prefill via n*T reduction to Triton FLA
    ``chunk_gated_delta_rule`` (updates ``ssm_states[cache_indices]`` in place)."""
    num_tokens, n, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    if num_tokens == 0:
        return value.new_empty((0, num_heads, head_v_dim))

    log_alpha = alpha.float().clamp_min(1e-38).log()
    q_exp = query.new_zeros((1, num_tokens, n, num_heads, head_k_dim))
    q_exp[0, :, n - 1] = query
    q_exp = q_exp.view(1, num_tokens * n, num_heads, head_k_dim)

    k_exp = key.reshape(1, num_tokens * n, num_heads, head_k_dim).contiguous()
    v_exp = value.reshape(1, num_tokens * n, num_heads, head_v_dim).contiguous()

    g_exp = torch.zeros(
        (1, num_tokens, n, num_heads), dtype=torch.float32, device=query.device
    )
    g_exp[0, :, 0] = log_alpha
    g_exp = g_exp.view(1, num_tokens * n, num_heads)

    b_exp = beta.float().reshape(1, num_tokens * n, num_heads).contiguous()
    cu_exp = cu_seqlens.to(torch.int64) * n

    o_exp, *_ = chunk_gated_delta_rule(
        q=q_exp,
        k=k_exp,
        v=v_exp,
        g=g_exp,
        beta=b_exp,
        initial_state=ssm_states,
        initial_state_indices=cache_indices.to(torch.int32).contiguous(),
        cu_seqlens=cu_exp,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        inplace_update=True,
    )
    return o_exp[0, n - 1 :: n].contiguous()


class Mistral5GDPAttnBackend(GDPAttnBackend):
    """GDP backend with direct cached cuDNN prefill, single-pass checkpoint
    snapshotting, FLA 3T fallback, and fused PDL decode/verify prep."""

    supports_mistral5_fused_gdp: bool = True

    def __init__(self, model_runner):
        super().__init__(model_runner)
        self._use_fla_prefill_fallback = False
        self._cudnn_warmed = False
        self._cudnn_ops = (
            _import_cudnn_gdp_ops() if self.prefill_backend == "cudnn" else None
        )
        self._cudnn_direct_graphs: dict[tuple, tuple[Any, dict, torch.Tensor]] = {}
        self._a_upper_cache: dict[int, torch.Tensor] = {}

        chunk_size = mamba_cache_chunk_size()
        if (
            self._cudnn_ops is not None
            and chunk_size > 0
            and (chunk_size * self.num_householder) % 64 == 0
        ):
            self._cudnn_ckpt_chunk_tokens = chunk_size
            self._cudnn_ckpt_step = chunk_size * self.num_householder
        else:
            self._cudnn_ckpt_chunk_tokens = 0
            self._cudnn_ckpt_step = 0

        self._pad_t_cap = 0
        self._pad_s_cap = 0
        self._pad_ckpt_cap = 0
        self._pad_dtype: Optional[torch.dtype] = None
        self._pad_state_dtype: Optional[torch.dtype] = None
        self._pad_q: Optional[torch.Tensor] = None
        self._pad_k: Optional[torch.Tensor] = None
        self._pad_v: Optional[torch.Tensor] = None
        self._pad_g: Optional[torch.Tensor] = None
        self._pad_b: Optional[torch.Tensor] = None
        self._pad_o: Optional[torch.Tensor] = None
        self._pad_cu: Optional[torch.Tensor] = None
        self._pad_slots: Optional[torch.Tensor] = None
        self._pad_ckpt: Optional[torch.Tensor] = None
        self._pad_mixed: Optional[torch.Tensor] = None
        self._pad_a_bf16: Optional[torch.Tensor] = None

        # Per-forward-batch hoisted metadata (reset in init_forward_metadata*).
        self._cudnn_split_ckpt: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._cu_slot_fb: Optional[ForwardBatch] = None
        self._cu_slot_cached: Optional[tuple[int, torch.Tensor, torch.Tensor]] = None

        if self.prefill_backend == "cudnn":
            self._warmup_cudnn_buckets(model_runner.model_config.dtype)

        # Snapshot-free MTP verify + one-launch replay commit (SM90 kernels at
        # Flash's per-rank shape), or None for the Cake snapshot verify.
        self._verify_replay_ws: Optional[dict] = self._init_verify_replay(model_runner)

    def _verify_replay_off_reason(self, model_runner) -> Optional[str]:
        """Why the snapshot-free verify does not serve this backend, or None. It
        serves the target worker of a chain-draft (topk 1) MTP with 4 draft tokens
        on full-FP64 SM90 parts, BF16 activations, FP32 state at 10 heads x V 64 x
        K 128 per rank with 3 Householder sub-steps (Mistral 5 Flash at TP4), and
        verify scratch rows that are batch positions."""
        spec = get_spec()
        if self.is_draft_worker:
            return "draft worker"
        if not is_cuda() or torch.device(self.device).type != "cuda":
            return "not CUDA"
        if torch.cuda.get_device_capability(self.device) != (9, 0):
            return "not SM90"
        name = torch.cuda.get_device_name(self.device)
        if _FP64_REDUCED_SM90.search(name):
            # The commit runs on FP64 tensor cores; these parts have about 1 TFLOPS
            # of FP64, where it would cost more than the snapshot path saves.
            return f"reduced FP64 throughput on {name}"
        if (
            self.num_householder != gdp_replay.NUM_HOUSEHOLDER
            or spec.speculative_num_draft_tokens != gdp_replay.NUM_DRAFT_TOKENS
            or (spec.speculative_eagle_topk or 1) != 1
        ):
            return "not 3 Householder sub-steps, 4 chained draft tokens"
        if model_runner.model_config.dtype != torch.bfloat16:
            return "not BF16"
        if (
            pp_spec_stable_rows_enabled()
            or self.state_pool.verify_scratch_by_request_unit
        ):
            return "verify scratch rows are not batch positions"
        cache = self.state_pool.mamba_cache
        temporal = cache.temporal
        scratch = cache.intermediate_ssm
        if (
            scratch is None
            or cache.intermediate_ssm_u is not None
            or not scratch.is_contiguous()
            or temporal.dtype != torch.float32
            or temporal.dim() != 5
            or tuple(temporal.shape[2:])
            != (gdp_replay.NUM_HEADS, gdp_replay.HEAD_V_DIM, gdp_replay.HEAD_K_DIM)
            or temporal.stride()[1:]
            != (temporal[0, 0].numel(), temporal[0, 0, 0].numel(), temporal.shape[4], 1)
        ):
            return "state pool layout"
        need = gdp_replay.gdp_verify_replay_workspace_bytes(
            temporal.shape[0], self.verify_intermediate_state_indices.shape[0]
        )
        if scratch.numel() * scratch.element_size() < need:
            return "verify scratch too small for the replay records"
        return None

    def _init_verify_replay(self, model_runner) -> Optional[dict]:
        """The verify -> commit workspace when the snapshot-free verify serves this
        worker's MTP verify, else None.

        Static for this backend's lifetime (one per target attention backend, so
        per tier under adaptive spec), so the verify and the commit of a step,
        captured or eager, always take the same path. The per-token snapshot
        scratch (intermediate_ssm) is then not written: the verify keeps its
        replay records (~3.7 MB per row for 40 layers) in that allocation instead."""
        reason = self._verify_replay_off_reason(model_runner)
        if reason is not None:
            if not self.is_draft_worker and get_spec().speculative_num_draft_tokens:
                logger.info("GDP MTP verify: snapshot verify (%s).", reason)
            return None
        cache = self.state_pool.mamba_cache
        temporal = cache.temporal
        scratch = cache.intermediate_ssm
        num_layers = temporal.shape[0]
        max_batch = self.verify_intermediate_state_indices.shape[0]
        gdp_replay.prewarm_gdp_verify_replay()
        logger.info(
            "GDP MTP verify: snapshot-free verify + one-launch replay commit "
            "(%d layers, up to %d rows).",
            num_layers,
            max_batch,
        )
        ws = gdp_replay.gdp_verify_replay_workspace(scratch, num_layers, max_batch)
        # One output buffer for every layer: out_proj reads a layer's output on the
        # same stream before the next layer's verify. The kernel skips padding rows,
        # which still feed out_proj and the MoE router, so they hold zeros or past outputs.
        ws["out"] = torch.zeros(
            (
                max_batch * gdp_replay.NUM_DRAFT_TOKENS,
                gdp_replay.NUM_HEADS * gdp_replay.HEAD_V_DIM,
            ),
            dtype=torch.bfloat16,
            device=temporal.device,
        )
        ws["no_track"] = torch.full(
            (max_batch,), -1, dtype=torch.int32, device=temporal.device
        )
        return ws

    @property
    def handles_extend_decay_clamp(self) -> bool:
        """True when forward_extend fuses lower_bound clamping inside Triton."""
        return self._cudnn_ops is not None and not self._use_fla_prefill_fallback

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self._cudnn_split_ckpt = None
        self._cu_slot_fb = None
        self._cu_slot_cached = None

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        self._cudnn_split_ckpt = None
        self._cu_slot_fb = None
        self._cu_slot_cached = None
        if (
            self._cudnn_ops is None
            or self._use_fla_prefill_fallback
            or self._cudnn_ckpt_step <= 0
            or self.track_plan is None
            or self.track_plan.first_tokens is None
        ):
            return

        # Compute exact row indices into cuDNN's single-pass state_checkpoints
        # buffer so we never split unaligned prompts into 2x cuDNN calls.
        chunk_tokens = self._cudnn_ckpt_chunk_tokens
        if forward_batch.mamba_prefill_track_mask_cpu is not None:
            mask = forward_batch.mamba_prefill_track_mask_cpu
        else:
            mask = forward_batch.mamba_track_mask.tolist()
        track_seqlens = (
            forward_batch.mamba_track_seqlens_cpu
            if forward_batch.mamba_track_seqlens_cpu is not None
            else forward_batch.mamba_track_seqlens.tolist()
        )
        extend_lens = forward_batch.extend_seq_lens_cpu
        prefix_lens = forward_batch.extend_prefix_lens_cpu

        split_cuts: dict[int, int] = {}
        for row, tracked in enumerate(mask):
            if not tracked:
                continue
            cut = mamba_track_aligned_len(
                track_seqlens[row], prefix_lens[row], chunk_tokens
            )
            if 0 < cut < extend_lens[row]:
                if cut % chunk_tokens != 0:
                    return
                split_cuts[row] = cut

        if not split_cuts:
            return

        ckpt_rows: list[int] = []
        start = 0
        for row, length in enumerate(extend_lens):
            if row in split_cuts:
                ckpt_rows.append(start + split_cuts[row] // chunk_tokens)
            start += -(-length // chunk_tokens) if length > 0 else 0

        device = self.forward_metadata.mamba_cache_indices.device
        self._cudnn_split_ckpt = (
            torch.tensor(ckpt_rows, dtype=torch.int64, device=device),
            self.track_plan.split_dst,
        )

    def _ensure_pad_buffers(
        self,
        t_cap: int,
        s_cap: int,
        num_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        state_dtype: Optional[torch.dtype] = None,
        ckpt_cap: int = 0,
    ) -> None:
        n = self.num_householder
        if t_cap > self._pad_t_cap or self._pad_dtype != dtype or self._pad_q is None:
            new_t = max(t_cap, self._pad_t_cap)
            self._pad_q = torch.zeros(
                (new_t, num_heads, head_k_dim), dtype=dtype, device=device
            )
            self._pad_k = torch.zeros(
                (new_t, n, num_heads, head_k_dim), dtype=dtype, device=device
            )
            self._pad_v = torch.zeros(
                (new_t, n, num_heads, head_v_dim), dtype=dtype, device=device
            )
            self._pad_g = torch.zeros(
                (new_t, num_heads), dtype=torch.float32, device=device
            )
            self._pad_b = torch.zeros(
                (new_t * n, num_heads), dtype=torch.float32, device=device
            )
            self._pad_o = torch.empty(
                (new_t, num_heads, head_v_dim), dtype=dtype, device=device
            )
            conv_dim = (
                n * num_heads * head_v_dim
                + n * num_heads * head_k_dim
                + num_heads * head_k_dim
            )
            self._pad_mixed = torch.zeros((new_t, conv_dim), dtype=dtype, device=device)
            self._pad_a_bf16 = torch.zeros(
                (new_t, num_heads), dtype=dtype, device=device
            )
            self._pad_t_cap = new_t
            self._pad_dtype = dtype
        if s_cap > self._pad_s_cap or self._pad_cu is None:
            new_s = max(s_cap, self._pad_s_cap)
            self._pad_cu = torch.zeros((new_s + 1,), dtype=torch.int32, device=device)
            self._pad_slots = torch.zeros((new_s,), dtype=torch.int32, device=device)
            self._pad_s_cap = new_s
        if ckpt_cap > 0 and state_dtype is not None:
            if (
                ckpt_cap > self._pad_ckpt_cap
                or self._pad_state_dtype != state_dtype
                or self._pad_ckpt is None
            ):
                new_ckpt = max(ckpt_cap, self._pad_ckpt_cap)
                self._pad_ckpt = torch.empty(
                    (new_ckpt, num_heads, head_v_dim, head_k_dim),
                    dtype=state_dtype,
                    device=device,
                )
                self._pad_ckpt_cap = new_ckpt
                self._pad_state_dtype = state_dtype

    def _total_checkpoints(self, t_pad: int, s_pad: int) -> int:
        if self._cudnn_ckpt_step <= 0:
            return 0
        return max(t_pad * self.num_householder // self._cudnn_ckpt_step + s_pad, 1)

    def _run_cudnn_gdp_direct(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
        b_in: torch.Tensor,
        ssm_states: torch.Tensor,
        slots_in: torch.Tensor,
        cu_in: torch.Tensor,
        o_out: torch.Tensor,
        ckpt_out: Optional[torch.Tensor],
        *,
        use_beta_sigmoid_in_kernel: bool = False,
        safe_gate: bool = False,
        a_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Execute a cached cuDNN GDP graph directly, bypassing FlashInfer /
        torch.library / run_gdp_fwd host dispatch on warm calls."""
        if self._cudnn_ops is None:
            raise RuntimeError(
                "Direct cuDNN GDP execution requested without cudnn ops."
            )
        cudnn_gdp, cudnn_common = self._cudnn_ops
        t_pad, num_heads, head_k_dim = q_in.shape
        s_pad = cu_in.shape[0] - 1
        ckpt_step = self._cudnn_ckpt_step if ckpt_out is not None else 0
        key = (
            t_pad,
            s_pad,
            ckpt_step,
            q_in.dtype,
            q_in.stride(),
            k_in.stride(),
            v_in.stride(),
            g_in.dtype,
            g_in.stride(),
            b_in.stride(),
            use_beta_sigmoid_in_kernel,
            safe_gate,
            a_log.dtype if a_log is not None else None,
            dt_bias.dtype if dt_bias is not None else None,
            ssm_states.shape[0],
            ssm_states.dtype,
            q_in.device,
        )
        cached = self._cudnn_direct_graphs.get(key)
        if cached is None:
            known = set(cudnn_gdp.fprop_cache)
            fwd = cudnn_gdp.run_gdp_fwd(
                q_in,
                k_in,
                v_in,
                g_in,
                b_in,
                cu_in,
                self.num_householder,
                scale=head_k_dim**-0.5,
                initial_state=ssm_states,
                output_final_state=True,
                a_log=a_log if safe_gate else None,
                dt_bias=dt_bias if safe_gate else None,
                use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                safe_gate=safe_gate,
                gate_domain="log",
                checkpoint_every_n_tokens=ckpt_step,
                checkpoint_dtype=ssm_states.dtype if ckpt_step > 0 else None,
                final_state_out=ssm_states,
                state_indices=slots_in,
            )
            built = set(cudnn_gdp.fprop_cache) - known
            if len(built) == 1:
                graph, tensors = cudnn_gdp.fprop_cache[built.pop()]
                ws_size = max(int(graph.get_workspace_size()), 1)
                workspace = torch.empty(ws_size, dtype=torch.uint8, device=q_in.device)
                self._cudnn_direct_graphs[key] = (graph, tensors, workspace)
            o_out.copy_(fwd[0])
            if ckpt_out is not None and fwd[2].numel() > 0:
                ckpt_out.copy_(fwd[2])
            return o_out, ckpt_out

        graph, tensors, workspace = cached
        variant_pack = {
            tensors["q"]: q_in,
            tensors["k"]: k_in,
            tensors["v"]: v_in,
            tensors["g"]: g_in,
            tensors["beta"]: b_in,
            tensors["cu"]: cu_in,
            tensors["O"]: o_out,
            tensors["state0"]: ssm_states,
            tensors["state_indices"]: slots_in,
            tensors["fs"]: ssm_states,
        }
        if safe_gate:
            variant_pack[tensors["a_log"]] = a_log
            variant_pack[tensors["dt_bias"]] = dt_bias
        if ckpt_out is not None:
            variant_pack[tensors["state_checkpoints"]] = ckpt_out
        handle = cudnn_common.get_handle(
            q_in.device, torch.cuda.current_stream(q_in.device)
        )
        cudnn_common.execute_graph(graph, variant_pack, workspace, handle)
        return o_out, ckpt_out

    def _warmup_cudnn_buckets(self, dtype: torch.dtype) -> None:
        """Pre-build common cuDNN GDP prefill plans using 0-length sequences so
        no pool state is modified and serving requests hit warm graph cache."""
        temporal = self.state_pool.mamba_cache.temporal
        if self._cudnn_warmed or temporal is None or len(temporal) == 0:
            return
        ssm_states = temporal[0]
        _, num_heads, head_v_dim, head_k_dim = ssm_states.shape
        device = ssm_states.device
        n = self.num_householder
        max_t = max(t for t, _ in _CUDNN_WARMUP_BUCKETS)
        max_s = max(s for _, s in _CUDNN_WARMUP_BUCKETS)
        max_ckpt = self._total_checkpoints(max_t, max_s)
        self._ensure_pad_buffers(
            max_t,
            max_s,
            num_heads,
            head_k_dim,
            head_v_dim,
            dtype,
            device,
            state_dtype=ssm_states.dtype,
            ckpt_cap=max_ckpt,
        )
        for t_pad, s_pad in _CUDNN_WARMUP_BUCKETS:
            try:
                if self._cudnn_ops is not None:
                    # Warm ckpt_step=0 (fast path when no split checkpoint is
                    # needed) and, when radix chunk tracking is active, the
                    # checkpointed variant for unaligned split requests.
                    self._run_cudnn_gdp_direct(
                        self._pad_q[:t_pad],
                        self._pad_k[:t_pad],
                        self._pad_v[:t_pad],
                        self._pad_g[:t_pad],
                        self._pad_b[: t_pad * n],
                        ssm_states,
                        self._pad_slots[:s_pad],
                        self._pad_cu[: s_pad + 1],
                        self._pad_o[:t_pad],
                        None,
                    )
                    n_ckpt = self._total_checkpoints(t_pad, s_pad)
                    if n_ckpt > 0:
                        self._run_cudnn_gdp_direct(
                            self._pad_q[:t_pad],
                            self._pad_k[:t_pad],
                            self._pad_v[:t_pad],
                            self._pad_g[:t_pad],
                            self._pad_b[: t_pad * n],
                            ssm_states,
                            self._pad_slots[:s_pad],
                            self._pad_cu[: s_pad + 1],
                            self._pad_o[:t_pad],
                            self._pad_ckpt[:n_ckpt],
                        )
                else:
                    # Fallback to FlashInfer wrapper warmup if cudnn.ops.gdp unavailable.
                    self._pad_g[:t_pad].fill_(1.0)
                    super()._prefill(
                        self._pad_q[:t_pad],
                        self._pad_k[:t_pad],
                        self._pad_v[:t_pad],
                        self._pad_g[:t_pad],
                        self._pad_b[: t_pad * n],
                        ssm_states,
                        self._pad_slots[:s_pad],
                        self._pad_cu[: s_pad + 1],
                    )
            except ValueError as exc:
                if "too many values to unpack" not in str(exc):
                    raise
                logger.warning(
                    "FlashInfer cuDNN GDP prefill incompatible with installed cudnn "
                    "frontend (%s); switching to exact Triton FLA %dT prefill.",
                    exc,
                    self.num_householder,
                )
                self._use_fla_prefill_fallback = True
                self._cudnn_ops = None
                break
            except Exception as exc:
                logger.warning(
                    "Skipping cuDNN GDP warmup bucket (T=%d, S=%d): %s",
                    t_pad,
                    s_pad,
                    exc,
                )
                self._cudnn_ops = None
                break
        if self._cudnn_ops is not None and not self._use_fla_prefill_fallback:
            # Pre-warm zero-copy strided cuDNN graphs reading Q/K/V views
            # directly out of self._pad_mixed[:t_pad].
            v_dim = n * num_heads * head_v_dim
            k_dim = n * num_heads * head_k_dim
            tmp_a_log = torch.zeros((num_heads,), dtype=torch.float32, device=device)
            tmp_dt_bias = torch.zeros((num_heads,), dtype=torch.float32, device=device)
            for t_pad, s_pad in _CUDNN_STRIDED_WARMUP_BUCKETS:
                try:
                    m_slice = self._pad_mixed[:t_pad]
                    v_v = m_slice[:, :v_dim].view(t_pad, n, num_heads, head_v_dim)
                    k_v = m_slice[:, v_dim : v_dim + k_dim].view(
                        t_pad, n, num_heads, head_k_dim
                    )
                    q_v = m_slice[:, v_dim + k_dim :].view(t_pad, num_heads, head_k_dim)
                    # Both Nano (lower_bound=None) and Flash (pre-clamped a)
                    # execute the single in-kernel safe_gate=True graph.
                    self._run_cudnn_gdp_direct(
                        q_v,
                        k_v,
                        v_v,
                        self._pad_a_bf16[:t_pad],
                        self._pad_b[: t_pad * n],
                        ssm_states,
                        self._pad_slots[:s_pad],
                        self._pad_cu[: s_pad + 1],
                        self._pad_o[:t_pad],
                        None,
                        use_beta_sigmoid_in_kernel=True,
                        safe_gate=True,
                        a_log=tmp_a_log,
                        dt_bias=tmp_dt_bias,
                    )
                    n_ckpt = self._total_checkpoints(t_pad, s_pad)
                    if n_ckpt > 0:
                        self._run_cudnn_gdp_direct(
                            q_v,
                            k_v,
                            v_v,
                            self._pad_a_bf16[:t_pad],
                            self._pad_b[: t_pad * n],
                            ssm_states,
                            self._pad_slots[:s_pad],
                            self._pad_cu[: s_pad + 1],
                            self._pad_o[:t_pad],
                            self._pad_ckpt[:n_ckpt],
                            use_beta_sigmoid_in_kernel=True,
                            safe_gate=True,
                            a_log=tmp_a_log,
                            dt_bias=tmp_dt_bias,
                        )
                except Exception as exc:
                    logger.warning(
                        "Skipping strided cuDNN GDP warmup bucket (T=%d, S=%d): %s",
                        t_pad,
                        s_pad,
                        exc,
                    )
                    break
            # Pre-compile fused_gdp_prefill_pack Triton JIT for both unbounded
            # (Nano) and lower-bounded (Flash) decay gates.
            t_warm = min(830, max_t)
            t_pack_pad = min(1024, max_t)
            tmp_b_bf16 = torch.zeros(
                (t_warm, n * num_heads), dtype=dtype, device=device
            )
            for lb in (None, -10.0):
                try:
                    fused_gdp_prefill_pack(
                        self._pad_mixed[:t_warm],
                        self._pad_a_bf16[:t_warm],
                        tmp_b_bf16,
                        tmp_a_log,
                        tmp_dt_bias,
                        self._pad_q[:t_pack_pad],
                        self._pad_k[:t_pack_pad],
                        self._pad_v[:t_pack_pad],
                        self._pad_g[:t_pack_pad],
                        self._pad_b[: t_pack_pad * n],
                        num_heads=num_heads,
                        head_k_dim=head_k_dim,
                        head_v_dim=head_v_dim,
                        num_householder=n,
                        lower_bound=lb,
                    )
                except Exception as exc:
                    logger.debug(
                        "Skipping fused_gdp_prefill_pack warmup (lb=%s): %s", lb, exc
                    )
            self._pad_g[:t_pack_pad].zero_()
            self._pad_b[: t_pack_pad * n].zero_()
            del tmp_a_log, tmp_dt_bias, tmp_b_bf16
        self._cudnn_warmed = True

    def _get_padded_cu_and_slots(
        self,
        forward_batch: ForwardBatch,
        num_tokens: int,
        cu_seqlens: torch.Tensor,
        cache_indices: torch.Tensor,
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Hoist padded cu_seqlens / state_indices once across all GDP layers."""
        if self._cu_slot_fb is forward_batch and self._cu_slot_cached is not None:
            return self._cu_slot_cached
        num_seqs = cu_seqlens.shape[0] - 1
        s_pad = _next_s_bucket(num_seqs)
        if s_pad == num_seqs:
            cu_in = cu_seqlens.to(torch.int32).contiguous()
            slots_in = cache_indices.to(torch.int32).contiguous()
        else:
            cu_in = self._pad_cu[: s_pad + 1]
            cu_in[: num_seqs + 1].copy_(cu_seqlens)
            cu_in[num_seqs + 1 :].fill_(num_tokens)
            slots_in = self._pad_slots[:s_pad]
            slots_in[:num_seqs].copy_(cache_indices)
            slots_in[num_seqs:].zero_()
        self._cu_slot_fb = forward_batch
        self._cu_slot_cached = (s_pad, cu_in, slots_in)
        return self._cu_slot_cached

    def forward_decode_fused(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        projected: torch.Tensor,
        a_upper: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused PDL decode prep + Cake GDP decode + Mamba state tracking."""
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        cache_indices = self.forward_metadata.mamba_cache_indices
        prep = fused_gdp_decode_prep(
            projected,
            conv_states,
            layer.conv_weights,
            cache_indices,
            num_heads=layer.num_v_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
            num_householder=self.num_householder,
            a_upper=a_upper,
            seqlen=1,
        )
        out = gdp_decode_flashinfer(
            layer=layer,
            query=prep.q,
            key=prep.k,
            value=prep.v,
            a=prep.a,
            b=prep.b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
        )
        self.track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )
        return out, prep.z

    def forward_verify_fused(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        projected: torch.Tensor,
        a_upper: Optional[torch.Tensor] = None,
        norm_weight: Optional[torch.Tensor] = None,
        norm_eps: Optional[float] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Fused PDL target-verify prep + GDP MTP verify. Returns (core, z) for the
        caller's gated norm, or (normed core, None) when the snapshot-free verify
        fused the norm (it needs ``norm_weight`` and ``norm_eps``)."""
        metadata = self.forward_metadata
        if metadata.retrieve_parent_token is not None:
            raise NotImplementedError("GDP verify supports chain drafts (topk=1) only.")
        if self._verify_replay_ws is not None:
            if norm_weight is None:
                raise RuntimeError(
                    "the snapshot-free GDP verify fuses the gated norm and needs "
                    "its weight"
                )
            return self._forward_verify_replay(
                layer, forward_batch, projected, a_upper, norm_weight, norm_eps
            )
        layer_cache = self.state_layer_cache(layer.layer_id)
        cache_indices = metadata.mamba_cache_indices
        num_draft_tokens = forward_batch.spec_info.draft_token_num
        batch = projected.shape[0] // num_draft_tokens
        scratch_rows = select_verify_intermediate_state_indices(
            self.verify_intermediate_state_indices,
            forward_batch.req_pool_indices,
            cache_indices[:batch] >= 0,
            self.req_to_token_pool.size,
        )
        prep = fused_gdp_decode_prep(
            projected,
            layer_cache.conv[0],
            layer.conv_weights,
            cache_indices[:batch],
            num_heads=layer.num_v_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
            num_householder=self.num_householder,
            a_upper=a_upper,
            seqlen=num_draft_tokens,
            intermediate_conv_window=layer_cache.intermediate_conv_window[0],
            intermediate_state_indices=scratch_rows[:batch],
        )
        out = gdp_verify_flashinfer(
            layer=layer,
            query=prep.q,
            key=prep.k,
            value=prep.v,
            a=prep.a,
            b=prep.b,
            ssm_states=layer_cache.temporal,
            cache_indices=cache_indices,
            scratch=layer_cache.intermediate_ssm,
            scratch_rows=scratch_rows,
            num_draft_tokens=num_draft_tokens,
        )
        return out, prep.z

    def _forward_verify_replay(
        self, layer, forward_batch, projected, a_upper, norm_weight, norm_eps
    ) -> tuple[torch.Tensor, None]:
        """Snapshot-free verify: the live slot is read, never written (the commit
        replays the accepted tokens), and the verify scratch rows are batch
        positions, which the commit reads back in the same order."""
        state = self.state_layer(layer.layer_id)
        layer_idx = state.view_layer_id
        layer_cache = state.view.mamba2_layer_cache(layer_idx)
        cache_indices = self.forward_metadata.mamba_cache_indices
        num_draft_tokens = forward_batch.spec_info.draft_token_num
        batch = projected.shape[0] // num_draft_tokens
        assert num_draft_tokens == gdp_replay.NUM_DRAFT_TOKENS
        assert (
            layer_cache.temporal.data_ptr()
            == self.state_pool.mamba_cache.temporal[layer_idx].data_ptr()
        ), "the commit replays into the pool the verify read"
        slots = cache_indices[:batch]
        prep = fused_gdp_decode_prep(
            projected,
            layer_cache.conv[0],
            layer.conv_weights,
            slots,
            num_heads=layer.num_v_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
            num_householder=self.num_householder,
            a_upper=a_upper,
            seqlen=num_draft_tokens,
            intermediate_conv_window=layer_cache.intermediate_conv_window[0],
            intermediate_state_indices=self.verify_intermediate_state_indices[:batch],
        )
        if batch == 0:
            return prep.q.new_empty((0, layer.num_v_heads * layer.head_v_dim)), None
        if slots.dtype != torch.int32:
            slots = slots.to(torch.int32)
        ws = self._verify_replay_ws
        out = gdp_replay.gdp_verify_replay(
            ws,
            layer_idx,
            q=prep.q,
            k=prep.k,
            v=prep.v,
            a=prep.a,
            b=prep.b,
            z=prep.z,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            norm_weight=norm_weight,
            eps=norm_eps,
            live_pool=layer_cache.temporal,
            slots=slots,
            out=ws["out"][: batch * num_draft_tokens],
        )
        return out, None

    def commit_verify_ssm(
        self,
        state_indices: torch.Tensor,
        last_correct_step_indices: torch.Tensor,
        track_indices: Optional[torch.Tensor],
        steps_to_track: Optional[torch.Tensor],
        src_indices_raw: Optional[torch.Tensor],
    ) -> bool:
        """Commit the SSM state after the snapshot-free verify: one launch replays
        each row's accepted tokens (and the tracked prefix) into the live pool of
        every layer; rows with a negative accepted step keep their live slot. Not
        idempotent: it replays from the live slot, which it overwrites, so it runs
        exactly once per verify. False when the snapshot verify ran (the caller
        scatters)."""
        ws = self._verify_replay_ws
        if ws is None:
            return False
        assert src_indices_raw is None, "verify scratch rows are batch positions"
        num_rows = last_correct_step_indices.shape[0]
        if num_rows == 0:
            return True

        def i32(t: torch.Tensor) -> torch.Tensor:
            return t if t.dtype == torch.int32 else t.to(torch.int32)

        if track_indices is None:
            track_slots = track_steps = ws["no_track"][:num_rows]
        else:
            track_slots, track_steps = i32(track_indices), i32(steps_to_track)
        gdp_replay.gdp_commit_replay(
            ws,
            live_pool_all=self.state_pool.mamba_cache.temporal,
            slots=i32(state_indices[:num_rows]),
            accept=i32(last_correct_step_indices),
            track_slots=track_slots,
            track_steps=track_steps,
        )
        return True

    def _forward_target_verify(self, layer, forward_batch, mixed_qkv, a, b):
        if self._verify_replay_ws is not None:
            raise RuntimeError(
                "the snapshot-free GDP verify runs through forward_verify_fused; "
                "the snapshot verify would leave the commit nothing to replay"
            )
        return super()._forward_target_verify(layer, forward_batch, mixed_qkv, a, b)

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        linear_attn_output: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_target_verify():
            return self._forward_target_verify(
                layer, forward_batch, mixed_qkv, a, b
            ).unsqueeze(0)
        if self._cudnn_ops is None or self._use_fla_prefill_fallback:
            if layer.lower_bound is not None:
                clamp_c = -layer.lower_bound
                bound = torch.expm1(clamp_c * torch.exp(-layer.A_log.float()))
                upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
                a = torch.minimum(a.float(), upper - layer.dt_bias.float()).to(a.dtype)
            return super().forward_extend(
                layer, forward_batch, mixed_qkv, a, b, **kwargs
            )

        num_tokens = mixed_qkv.shape[0]
        if num_tokens == 0:
            return mixed_qkv.new_empty((1, 0, layer.num_v_heads, layer.head_v_dim))

        metadata = self.forward_metadata
        plan = self.track_plan
        # If radix tracking needs a split at a non-checkpoint-aligned offset,
        # delegate to the general split path.
        if (
            plan is not None
            and plan.first_tokens is not None
            and self._cudnn_split_ckpt is None
        ):
            if layer.lower_bound is not None:
                clamp_c = -layer.lower_bound
                bound = torch.expm1(clamp_c * torch.exp(-layer.A_log.float()))
                upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
                a = torch.minimum(a.float(), upper - layer.dt_bias.float()).to(a.dtype)
            return super().forward_extend(
                layer, forward_batch, mixed_qkv, a, b, **kwargs
            )

        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        cache_indices = metadata.mamba_cache_indices
        query_start_loc = metadata.query_start_loc

        if plan is not None:
            conv_states[plan.conv_dst] = mixed_qkv[
                metadata.track_conv_indices
            ].transpose(1, 2)
            if plan.pre_src is not None:
                conv_states[plan.pre_dst] = conv_states[plan.pre_src]

        num_seqs = query_start_loc.shape[0] - 1
        s_pad = _next_s_bucket(num_seqs)
        t_pad = _next_t_bucket(num_tokens, min_t=s_pad + 1)
        n_ckpt = self._total_checkpoints(t_pad, s_pad)
        self._ensure_pad_buffers(
            t_pad,
            s_pad,
            layer.num_v_heads,
            layer.head_k_dim,
            layer.head_v_dim,
            mixed_qkv.dtype,
            mixed_qkv.device,
            state_dtype=ssm_states.dtype,
            ckpt_cap=n_ckpt,
        )

        v_dim = self.num_householder * layer.num_v_heads * layer.head_v_dim
        k_dim = self.num_householder * layer.num_v_heads * layer.head_k_dim
        conv_dim = v_dim + k_dim + layer.num_v_heads * layer.head_k_dim
        seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        has_initial_state = forward_batch.extend_prefix_lens > 0
        use_zero_copy_strided = (
            t_pad >= _CUDNN_STRIDED_MIN_TOKENS
            and not torch.compiler.is_compiling()
            and self._pad_mixed is not None
            and self._pad_mixed.shape[1] == conv_dim
            and mixed_qkv.stride(1) == 1
            and layer.conv_weights.stride(1) == 1
            and bool(seq_lens_cpu)
            and max(seq_lens_cpu) > 0
            and ((v_dim * mixed_qkv.element_size()) % 16 == 0)
            and (((v_dim + k_dim) * mixed_qkv.element_size()) % 16 == 0)
            and ((conv_dim * mixed_qkv.element_size()) % 16 == 0)
        )
        if use_zero_copy_strided:
            # Write causal_conv1d output directly into persistent
            # self._pad_mixed[:num_tokens] so cuDNN reads fixed-stride Q/K/V
            # views of shape t_pad for ANY num_tokens <= t_pad (0 extra alloc,
            # 0 fused_gdp_prefill_pack HBM copy).
            x_t = mixed_qkv.transpose(0, 1)
            o_t = self._pad_mixed[:num_tokens].transpose(0, 1)
            weight = layer.conv_weights
            width = weight.shape[1]
            activation = (
                "silu"
                if (isinstance(layer.activation, bool) and layer.activation)
                else layer.activation
            )
            max_seq_len = max(seq_lens_cpu)
            grid = lambda META: (
                len(seq_lens_cpu),
                (max_seq_len + META["BLOCK_M"] - 1) // META["BLOCK_M"],
                triton.cdiv(conv_dim, META["BLOCK_N"]),
            )
            _causal_conv1d_fwd_kernel[grid](
                x_t,
                weight,
                layer.bias,
                conv_states,
                cache_indices,
                has_initial_state,
                query_start_loc,
                o_t,
                None,
                conv_dim,
                num_tokens,
                conv_states.size(0),
                0,
                x_t.stride(0),
                x_t.stride(1),
                weight.stride(0),
                weight.stride(1),
                conv_states.stride(0),
                conv_states.stride(1),
                conv_states.stride(2),
                0,
                o_t.stride(0),
                o_t.stride(1),
                PAD_SLOT_ID,
                HAS_BIAS=layer.bias is not None,
                KERNEL_WIDTH=width,
                SILU_ACTIVATION=activation in ("silu", "swish"),
                HAS_INITIAL_STATES=has_initial_state is not None,
                HAS_CACHE=conv_states is not None,
                IS_CONTINUOUS_BATCHING=cache_indices is not None,
                USE_PAD_SLOT=True,
                NP2_STATELEN=triton.next_power_of_2(width - 1),
                BLOCK_M=CAUSAL_CONV1D_FWD_BLOCK_M,
                BLOCK_N=256,
                USE_BLOCK_TABLE=False,
                OUTPUT_SPLIT_SIZE=0,
                num_stages=2,
                num_warps=2,
            )
            m_slice = self._pad_mixed[:t_pad]
            v_in = m_slice[:, :v_dim].view(
                t_pad, self.num_householder, layer.num_v_heads, layer.head_v_dim
            )
            k_in = m_slice[:, v_dim : v_dim + k_dim].view(
                t_pad, self.num_householder, layer.num_v_heads, layer.head_k_dim
            )
            q_in = m_slice[:, v_dim + k_dim :].view(
                t_pad, layer.num_v_heads, layer.head_k_dim
            )
            b_in = self._pad_b[: t_pad * self.num_householder]
            b_in[: num_tokens * self.num_householder].copy_(
                b.reshape(num_tokens * self.num_householder, layer.num_v_heads)
            )
            use_beta_in_kernel = True
            g_in = self._pad_a_bf16[:t_pad]
            if layer.lower_bound is None:
                g_in[:num_tokens].copy_(a)
            else:
                a_upper = self._a_upper_cache.get(layer.layer_id)
                if a_upper is None or a_upper.device != a.device:
                    clamp_c = -float(layer.lower_bound)
                    bound = torch.expm1(clamp_c * torch.exp(-layer.A_log.float()))
                    upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
                    a_upper = (upper - layer.dt_bias.float()).to(torch.float32)
                    self._a_upper_cache[layer.layer_id] = a_upper
                torch.minimum(a.float(), a_upper, out=self._pad_g[:num_tokens])
                g_in[:num_tokens].copy_(self._pad_g[:num_tokens])
            safe_gate = True
            a_log_in = layer.A_log
            dt_bias_in = layer.dt_bias
        else:
            mixed = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1),
                layer.conv_weights,
                layer.bias,
                activation=layer.activation,
                conv_states=conv_states,
                has_initial_state=has_initial_state,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                seq_lens_cpu=seq_lens_cpu,
            ).transpose(0, 1)[:num_tokens]
            q_in = self._pad_q[:t_pad]
            k_in = self._pad_k[:t_pad]
            v_in = self._pad_v[:t_pad]
            g_in = self._pad_g[:t_pad]
            b_in = self._pad_b[: t_pad * self.num_householder]

            fused_gdp_prefill_pack(
                mixed,
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                q_in,
                k_in,
                v_in,
                g_in,
                b_in,
                num_heads=layer.num_v_heads,
                head_k_dim=layer.head_k_dim,
                head_v_dim=layer.head_v_dim,
                num_householder=self.num_householder,
                lower_bound=layer.lower_bound,
                log_decay=True,
            )
            use_beta_in_kernel = False
            safe_gate = False
            a_log_in = None
            dt_bias_in = None

        if plan is not None and plan.pre_src is not None:
            ssm_states[plan.pre_dst] = ssm_states[plan.pre_src]

        _, cu_in, slots_in = self._get_padded_cu_and_slots(
            forward_batch, num_tokens, query_start_loc, cache_indices
        )
        direct_out = (
            linear_attn_output.squeeze(0)
            if (
                linear_attn_output is not None
                and t_pad == num_tokens
                and linear_attn_output.is_contiguous()
            )
            else self._pad_o[:t_pad]
        )
        ckpt_out = (
            self._pad_ckpt[:n_ckpt]
            if (n_ckpt > 0 and self._cudnn_split_ckpt is not None)
            else None
        )
        out, ckpt_out = self._run_cudnn_gdp_direct(
            q_in,
            k_in,
            v_in,
            g_in,
            b_in,
            ssm_states,
            slots_in,
            cu_in,
            direct_out,
            ckpt_out,
            use_beta_sigmoid_in_kernel=use_beta_in_kernel,
            safe_gate=safe_gate,
            a_log=a_log_in,
            dt_bias=dt_bias_in,
        )

        if self._cudnn_split_ckpt is not None:
            if ckpt_out is None:
                raise RuntimeError(
                    "Missing cuDNN state_checkpoints output for split tracking."
                )
            ckpt_rows, split_dst = self._cudnn_split_ckpt
            ssm_states[split_dst] = ckpt_out[ckpt_rows]
        if plan is not None and plan.post_src is not None:
            ssm_states[plan.post_dst] = ssm_states[plan.post_src]

        if (
            linear_attn_output is not None
            and out.data_ptr() == linear_attn_output.data_ptr()
        ):
            return linear_attn_output
        return out[:num_tokens].unsqueeze(0)

    def _prefill_cudnn_bucketed(
        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens
    ) -> torch.Tensor:
        num_tokens, n, num_heads, head_k_dim = key.shape
        head_v_dim = value.shape[-1]
        if num_tokens == 0:
            return value.new_empty((0, num_heads, head_v_dim))

        num_seqs = cu_seqlens.shape[0] - 1
        s_pad = _next_s_bucket(num_seqs)
        t_pad = _next_t_bucket(num_tokens, min_t=s_pad + 1)
        device = query.device

        if t_pad != num_tokens or s_pad != num_seqs:
            self._ensure_pad_buffers(
                t_pad, s_pad, num_heads, head_k_dim, head_v_dim, query.dtype, device
            )
        if t_pad == num_tokens:
            q_in = query.contiguous()
            k_in = key.contiguous()
            v_in = value.contiguous()
            g_in = alpha.to(torch.float32).contiguous()
            b_in = beta.to(torch.float32).contiguous()
        else:
            q_in = self._pad_q[:t_pad]
            k_in = self._pad_k[:t_pad]
            v_in = self._pad_v[:t_pad]
            g_in = self._pad_g[:t_pad]
            b_in = self._pad_b[: t_pad * n]
            q_in[:num_tokens].copy_(query)
            k_in[:num_tokens].copy_(key)
            v_in[:num_tokens].copy_(value)
            g_in[:num_tokens].copy_(alpha)
            b_in[: num_tokens * n].copy_(beta)

        if s_pad == num_seqs:
            cu_in = cu_seqlens.to(torch.int32).contiguous()
            slots_in = cache_indices.to(torch.int32).contiguous()
        else:
            cu_in = self._pad_cu[: s_pad + 1]
            cu_in[: num_seqs + 1].copy_(cu_seqlens)
            cu_in[num_seqs + 1 :].fill_(num_tokens)
            slots_in = self._pad_slots[:s_pad]
            slots_in[:num_seqs].copy_(cache_indices)
            slots_in[num_seqs:].zero_()

        out = super()._prefill(
            q_in, k_in, v_in, g_in, b_in, ssm_states, slots_in, cu_in
        )
        return out[:num_tokens] if t_pad != num_tokens else out

    def _prefill_split(
        self, query, key, value, alpha, beta, ssm_states, cache_indices, plan
    ) -> torch.Tensor:
        if cache_indices.shape[0] != 1:
            return super()._prefill_split(
                query, key, value, alpha, beta, ssm_states, cache_indices, plan
            )
        cut = plan.first_tokens.shape[0]
        n = self.num_householder
        out = query.new_empty(query.shape[0], value.shape[2], value.shape[3])
        out[:cut] = self._prefill(
            query[:cut],
            key[:cut],
            value[:cut],
            alpha[:cut],
            beta[: cut * n],
            ssm_states,
            cache_indices,
            plan.first_cu_seqlens,
        )
        ssm_states[plan.split_dst] = ssm_states[plan.split_src]
        out[cut:] = self._prefill(
            query[cut:],
            key[cut:],
            value[cut:],
            alpha[cut:],
            beta[cut * n :],
            ssm_states,
            plan.split_src,
            plan.second_cu_seqlens,
        )
        return out

    def _prefill(
        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens
    ) -> torch.Tensor:
        if not self._use_fla_prefill_fallback:
            try:
                if self.prefill_backend == "cudnn":
                    return self._prefill_cudnn_bucketed(
                        query,
                        key,
                        value,
                        alpha,
                        beta,
                        ssm_states,
                        cache_indices,
                        cu_seqlens,
                    )
                return super()._prefill(
                    query,
                    key,
                    value,
                    alpha,
                    beta,
                    ssm_states,
                    cache_indices,
                    cu_seqlens,
                )
            except ValueError as exc:
                if "too many values to unpack" not in str(exc):
                    raise
                logger.warning(
                    "FlashInfer cuDNN GDP prefill incompatible with installed cudnn "
                    "frontend (%s); switching to exact Triton FLA %dT prefill.",
                    exc,
                    self.num_householder,
                )
                self._use_fla_prefill_fallback = True
        return gdp_prefill_fla_3t(
            query=query,
            key=key,
            value=value,
            alpha=alpha,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            cu_seqlens=cu_seqlens,
        )
