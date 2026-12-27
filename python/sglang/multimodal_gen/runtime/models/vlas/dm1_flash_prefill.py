# SPDX-License-Identifier: Apache-2.0
"""Length-bucketed DM1-Flash VLM prompt prefill over static buffers.

The prompt is right padded with zero rows to a bucket length. Every operator is
causal or row-wise, and the delta rule, the conv tail, and the last hidden row
read the true length from the device, so padding never reaches a valid row.
The eager path and the CUDA graph path run the same padded forward.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import (
    _MAX_CONTEXT,
    DM1VlmBackbone,
    _DM1FullAttention,
    _DM1GatedDeltaNet,
    _interleaved_mrope_cos_sin,
    _tp_all_reduce,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_graph import (
    tp_graph_capture_ctx,
    tp_sync_any_failed,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# One delta-rule chunk, so only the last chunk of a bucket can be partial.
_BUCKET_ROWS = 64
_HEAD_DIM = 128


def prefill_bucket(length: int) -> int:
    """Rows in the smallest whole number of delta-rule chunks that holds the prompt."""
    return -(-length // _BUCKET_ROWS) * _BUCKET_ROWS


class DM1VlmPrefillRunner:
    """Prefill one BF16 prompt through fused kernels, replaying a graph when captured."""

    def __init__(
        self,
        language_model: DM1VlmBackbone,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        device: torch.device,
    ) -> None:
        cfg = language_model.cfg
        self.language_model = language_model
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.device = device
        self.tp_size = language_model.tp_size
        self.tp_group = language_model.tp_group
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._attn_seqlens: dict[int, torch.Tensor] = {}
        self._pool: Any = None
        # The allocator keeps free blocks per stream, so graphs share memory only on one stream.
        self._stream = torch.cuda.Stream(device=device)

        self.embeds = torch.zeros(
            (_MAX_CONTEXT, cfg.vlm_hidden_size), dtype=torch.bfloat16, device=device
        )
        self.positions = torch.zeros((3, _MAX_CONTEXT), dtype=torch.long, device=device)
        self.seqlens = torch.zeros((2,), dtype=torch.int32, device=device)
        self.last_row = torch.zeros((1,), dtype=torch.long, device=device)
        self.last_hidden = torch.zeros((1, cfg.vlm_hidden_size), device=device)

        # A prompt position never exceeds its row, so one row per context slot is enough.
        angles = torch.arange(_MAX_CONTEXT, device=device).float().unsqueeze(
            1
        ) * language_model.inv_freq.unsqueeze(0)
        self.cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
        lanes = language_model.inv_freq.shape[0]
        axis = torch.zeros((lanes,), dtype=torch.int32)
        axis[1 : min(lanes, 1 + 3 * cfg.vlm_mrope_section[1]) : 3] = 1
        axis[2 : min(lanes, 2 + 3 * cfg.vlm_mrope_section[2]) : 3] = 2
        self.mrope_axis = axis.to(device)

        linear_layers = [
            i for i, t in enumerate(cfg.vlm_layer_types) if t == "linear_attention"
        ]
        first = language_model.layers[linear_layers[0]].linear_attn
        conv_dim = 2 * first.key_dim + first.value_dim
        # Zero-filled once: the delta rule leaves padding rows alone, and stale rows are finite.
        self.delta_out = torch.zeros(
            (_MAX_CONTEXT, first.num_v_heads, _HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        state_buf = torch.zeros(
            (len(linear_layers), 1, first.num_v_heads, _HEAD_DIM, _HEAD_DIM),
            device=device,
        )
        tail_buf = torch.zeros(
            (len(linear_layers), 1, conv_dim, first.conv_kernel - 1),
            dtype=torch.bfloat16,
            device=device,
        )
        self._attend = _select_attention(language_model.layers[-1].self_attn, device)
        self.recurrent_states: list[torch.Tensor | None] = [None] * cfg.vlm_num_layers
        self.conv_tails: list[torch.Tensor | None] = [None] * cfg.vlm_num_layers
        for slot, idx in enumerate(linear_layers):
            self.recurrent_states[idx] = state_buf[slot]
            self.conv_tails[idx] = tail_buf[slot]

    @staticmethod
    def supports(language_model: DM1VlmBackbone, device: torch.device) -> bool:
        cfg = language_model.cfg
        return (
            device.type == "cuda"
            and language_model.embed_tokens.weight.dtype == torch.bfloat16
            and language_model.layers[0].mlp._packed_gate_up is not None
            and cfg.vlm_hidden_size % 256 == 0
            and cfg.vlm_linear_key_head_dim == _HEAD_DIM
            and cfg.vlm_linear_value_head_dim == _HEAD_DIM
            and cfg.vlm_linear_conv_kernel_dim == 4
            and "linear_attention" in cfg.vlm_layer_types
            and cfg.vlm_layer_types[-1] == "full_attention"
        )

    @classmethod
    def create(
        cls,
        language_model: DM1VlmBackbone,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        device: torch.device,
    ) -> DM1VlmPrefillRunner | None:
        """Build the runner, or return None on every rank when one rank cannot."""
        if not cls.supports(language_model, device):
            return None
        runner: DM1VlmPrefillRunner | None = None
        try:
            _build_jit_kernels(language_model.cfg.vlm_hidden_size)
            candidate = cls(language_model, k_caches, v_caches, device)
            candidate._build_delta_rule()
            runner = candidate
        except Exception as exc:  # the other ranks wait for this rank's vote below
            logger.warning(
                "DM1-Flash fused prefill unavailable, using the unfused path: %s", exc
            )
        failed = tp_sync_any_failed(
            runner is None, device, language_model.tp_size, language_model.tp_group
        )
        return None if failed else runner

    # The first call compiles the delta rule, which must happen outside graph capture.
    def _build_delta_rule(self) -> None:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        cfg = self.language_model.cfg
        v = self.delta_out[:_BUCKET_ROWS]
        q = v.new_zeros(
            (_BUCKET_ROWS, cfg.vlm_linear_num_key_heads // self.tp_size, _HEAD_DIM)
        )
        gates = torch.zeros(v.shape[:2], device=self.device)
        chunk_gated_delta_rule(
            q=q,
            k=q,
            v=torch.zeros_like(v),
            g=gates,
            beta=gates,
            output_final_state=True,
            cu_seqlens=self._bucket_seqlens(_BUCKET_ROWS),
            output=v,
        )

    def _bucket_seqlens(self, bucket: int) -> torch.Tensor:
        seqlens = self._attn_seqlens.get(bucket)
        if seqlens is None:
            seqlens = torch.tensor([0, bucket], dtype=torch.int32, device=self.device)
            self._attn_seqlens[bucket] = seqlens
        return seqlens

    def _gated_delta_net(
        self,
        attn: _DM1GatedDeltaNet,
        normed: torch.Tensor,
        state: torch.Tensor,
        conv_tail: torch.Tensor,
    ) -> torch.Tensor:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_gated
        from sglang.kernels.ops.attention.gdn_prefill_inputs import gdn_prefill_inputs

        rows = normed.shape[0]
        proj = F.linear(normed, attn._packed_in_proj)
        inputs = gdn_prefill_inputs(
            proj,
            attn.conv1d.weight[:, 0],
            attn.A_log,
            attn.dt_bias,
            self.seqlens[1:],
            conv_tail[0],
            num_k_heads=attn.num_k_heads,
            num_v_heads=attn.num_v_heads,
        )
        core, _ = chunk_gated_delta_rule(
            q=inputs.q,
            k=inputs.k,
            v=inputs.v,
            g=inputs.alpha,
            beta=inputs.beta,
            output_final_state=True,
            cu_seqlens=self.seqlens,
            output=self.delta_out[:rows],
            output_state=state,
        )
        z_start = 2 * attn.key_dim + attn.value_dim
        gated = rms_norm_gated(
            core,
            proj[:, z_start : z_start + attn.value_dim].view(
                rows, attn.num_v_heads, _HEAD_DIM
            ),
            attn.norm.weight,
            None,
            activation="silu",
            eps=attn.rms_norm_eps,
        )
        return _tp_all_reduce(
            attn.out_proj(gated.view(rows, attn.value_dim)),
            self.tp_size,
            self.tp_group,
        )

    def _store_kv(
        self, k: torch.Tensor, v: torch.Tensor, slot: int, attn: _DM1FullAttention
    ) -> None:
        rows = k.shape[0]
        shape = (rows, attn.num_kv_heads, attn.head_dim)
        self.k_caches[slot][0, :, :rows].copy_(k.view(shape).transpose(0, 1))
        self.v_caches[slot][0, :, :rows].copy_(v.view(shape).transpose(0, 1))

    def _full_attention(
        self,
        attn: _DM1FullAttention,
        normed: torch.Tensor,
        slot: int,
        seqlens: torch.Tensor,
        *,
        kv_only: bool,
    ) -> torch.Tensor | None:
        from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
            fused_qk_gemma_rmsnorm_rope_gate,
        )
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

        rows = normed.shape[0]
        q_dim = 2 * attn.num_heads * attn.head_dim
        kv_dim = attn.num_kv_heads * attn.head_dim
        rope = dict(
            cos_sin_cache=self.cos_sin,
            positions=self.positions[:, :rows],
            eps=attn.rms_norm_eps,
            head_dim=attn.head_dim,
            rotary_dim=attn.rotary_dim,
            mrope_axis_map=self.mrope_axis,
        )
        if kv_only:
            kv = F.linear(normed, attn._packed_qkv[q_dim:])
            k, _, _ = fused_qk_gemma_rmsnorm_rope_gate(
                kv[:, :kv_dim],
                kv[:, :0],
                attn.k_norm.weight,
                attn.k_norm.weight,
                num_q_heads=attn.num_kv_heads,
                num_kv_heads=0,
                has_gate=False,
                **rope,
            )
            self._store_kv(k, kv[:, kv_dim:], slot, attn)
            return None
        qkv = F.linear(normed, attn._packed_qkv)
        q, k, gate = fused_qk_gemma_rmsnorm_rope_gate(
            qkv[:, :q_dim],
            qkv[:, q_dim : q_dim + kv_dim],
            attn.q_norm.weight,
            attn.k_norm.weight,
            num_q_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            **rope,
        )
        v = qkv[:, q_dim + kv_dim :]
        self._store_kv(k, v, slot, attn)
        out = self._attend(
            q.view(rows, attn.num_heads, attn.head_dim),
            k.view(rows, attn.num_kv_heads, attn.head_dim),
            v.view(rows, attn.num_kv_heads, attn.head_dim),
            seqlens,
        )
        out = fused_sigmoid_mul(out.view(rows, -1), gate.view(rows, -1), inplace=True)
        return _tp_all_reduce(attn.o_proj(out), self.tp_size, self.tp_group)

    # Fill KV caches, recurrent states, conv tails, and the input of the last layer.
    def _forward(self, bucket: int) -> None:
        from sglang.kernels.ops.elementwise.residual_offset_rmsnorm import (
            residual_offset_rmsnorm,
        )

        cfg = self.language_model.cfg
        eps = cfg.vlm_rms_norm_eps
        kv_slots = {idx: slot for slot, idx in enumerate(cfg.prefix_layer_indices)}
        seqlens = self._bucket_seqlens(bucket)
        hidden = self.embeds[:bucket].float()
        update: torch.Tensor | None = None
        for idx, layer in enumerate(self.language_model.layers):
            normed = residual_offset_rmsnorm(
                hidden, update, layer.input_layernorm.weight, eps
            )
            if idx == cfg.vlm_num_layers - 1:
                torch.index_select(hidden, 0, self.last_row, out=self.last_hidden)
                self._full_attention(
                    layer.self_attn, normed, kv_slots[idx], seqlens, kv_only=True
                )
                return
            if layer.layer_type == "full_attention":
                mixed = self._full_attention(
                    layer.self_attn, normed, kv_slots[idx], seqlens, kv_only=False
                )
            else:
                mixed = self._gated_delta_net(
                    layer.linear_attn,
                    normed,
                    self.recurrent_states[idx],
                    self.conv_tails[idx],
                )
            mlp_in = residual_offset_rmsnorm(
                hidden, mixed, layer.post_attention_layernorm.weight, eps
            )
            update = layer.mlp(mlp_in)

    # Finish the last layer for the last prompt row, whose KV row is rewritten.
    def _first_token(self) -> torch.Tensor:
        from sglang.kernels.ops.elementwise.residual_offset_rmsnorm import (
            residual_offset_rmsnorm,
        )

        lm = self.language_model
        cfg = lm.cfg
        layer = lm.layers[-1]
        slot = cfg.prefix_layer_indices.index(cfg.vlm_num_layers - 1)
        hidden = self.last_hidden.clone()
        cos, sin = _interleaved_mrope_cos_sin(
            self.positions.index_select(1, self.last_row),
            lm.inv_freq,
            cfg.vlm_mrope_section,
        )
        normed = residual_offset_rmsnorm(
            hidden, None, layer.input_layernorm.weight, cfg.vlm_rms_norm_eps
        )
        mixed = layer.self_attn.decode_step_static(
            normed, cos, sin, self.k_caches[slot], self.v_caches[slot], self.last_row
        )
        mlp_in = residual_offset_rmsnorm(
            hidden, mixed, layer.post_attention_layernorm.weight, cfg.vlm_rms_norm_eps
        )
        return lm._predict_next_token_tensor(hidden + layer.mlp(mlp_in).float())

    def _capture(self, bucket: int) -> None:
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            self._forward(bucket)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        if self.tp_size > 1:
            torch.cuda.synchronize(self.device)
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with (
            tp_graph_capture_ctx(stream, self.tp_size, self.tp_group),
            torch.cuda.graph(graph, pool=self._pool, stream=stream),
        ):
            self._forward(bucket)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._graphs[bucket] = graph

    def capture_graphs(self) -> None:
        """Capture every bucket, largest first, so all graphs share one memory pool."""
        for bucket in range(_MAX_CONTEXT, 0, -_BUCKET_ROWS):
            failed = False
            try:
                self._capture(bucket)
            except Exception as exc:  # the other ranks wait for this rank's vote below
                logger.warning(
                    "DM1-Flash prefill CUDA graph capture failed for %d rows, "
                    "prompts of this size run eagerly: %s",
                    bucket,
                    exc,
                )
                failed = True
            if tp_sync_any_failed(failed, self.device, self.tp_size, self.tp_group):
                self._graphs.pop(bucket, None)

    def run(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        img_idx: torch.Tensor,
        vid_idx: torch.Tensor,
        image_embeds: torch.Tensor,
        video_embeds: torch.Tensor,
        *,
        cot: bool,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        use_graph: bool,
    ) -> tuple[
        torch.Tensor | None, list[torch.Tensor | None], list[torch.Tensor | None]
    ]:
        """Same contract as `DM1VlmBackbone.prefill_only`. The returned states and
        tails are the runner's buffers and stay valid until the next call."""
        assert k_caches is self.k_caches and v_caches is self.v_caches
        length = int(input_ids.shape[0])
        if length == 0 or length > _MAX_CONTEXT:
            raise ValueError(f"DM1 prompt length {length} outside [1, {_MAX_CONTEXT}]")
        bucket = prefill_bucket(length)
        embeds = self.embeds[:length]
        torch.index_select(
            self.language_model.embed_tokens.weight, 0, input_ids, out=embeds
        )
        if img_idx.numel() > 0:
            embeds.index_copy_(0, img_idx, image_embeds.to(embeds.dtype))
        if vid_idx.numel() > 0:
            embeds.index_copy_(0, vid_idx, video_embeds.to(embeds.dtype))
        # Finite padding: a zero attention weight times a stale NaN is still NaN.
        self.embeds[length:bucket].zero_()
        self.positions[:, :length].copy_(positions)
        self.seqlens[1].fill_(length)
        self.last_row.fill_(length - 1)

        graph = self._graphs.get(bucket) if use_graph else None
        if graph is not None:
            graph.replay()
        else:
            self._forward(bucket)
        if not cot:
            empty: list[torch.Tensor | None] = [None] * len(self.recurrent_states)
            return None, empty, empty
        return self._first_token(), self.recurrent_states, self.conv_tails


def _build_jit_kernels(hidden_size: int) -> None:
    from sglang.kernels.ops.attention.gdn_prefill_inputs import (
        _jit_gdn_prefill_inputs_module,
    )
    from sglang.kernels.ops.elementwise.residual_offset_rmsnorm import (
        _jit_residual_offset_rmsnorm_module,
    )

    _jit_gdn_prefill_inputs_module()
    for has_delta in (False, True):
        _jit_residual_offset_rmsnorm_module(hidden_size, has_delta)


# Inputs are [rows, heads, head_dim].
def _causal_fa3(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seqlens: torch.Tensor
) -> torch.Tensor:
    from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_varlen_func

    rows = q.shape[0]
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=seqlens,
        cu_seqlens_k=seqlens,
        max_seqlen_q=rows,
        max_seqlen_k=rows,
        causal=True,
    )


def _causal_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seqlens: torch.Tensor
) -> torch.Tensor:
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        is_causal=True,
        enable_gqa=True,
    )
    return out[0].transpose(0, 1).contiguous()


def _select_attention(
    attn: _DM1FullAttention, device: torch.device
) -> Callable[..., torch.Tensor]:
    from sglang.kernels.ops.attention.flash_attention_v3 import _is_fa3_supported

    if not _is_fa3_supported():
        return _causal_sdpa
    q = torch.zeros(
        (_BUCKET_ROWS, attn.num_heads, attn.head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    k = q[:, : attn.num_kv_heads].contiguous()
    seqlens = torch.tensor([0, _BUCKET_ROWS], dtype=torch.int32, device=device)
    try:
        # The support check reads only the GPU, and the sgl-fa3 wheel is x86_64 only.
        _causal_fa3(q, k, k, seqlens)
    except Exception as exc:  # a missing wheel and a kernel error differ in type
        logger.warning("DM1-Flash prefill uses SDPA: %s", exc)
        return _causal_sdpa
    return _causal_fa3
