import logging
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING, Optional

import msgspec
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.srt.environ import envs
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
from sglang.srt.speculative.domino_utils import (
    corrector_pool_size,
    corrector_unary_scores,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    ForceGreedy,
    resolve_greedy_rows_by_slot,
)
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsTable

logger = logging.getLogger(__name__)


def _rope_tables(positions: torch.Tensor, head_dim: int, dtype: torch.dtype):
    compute_dtype = torch.promote_types(dtype, torch.float32)
    dims = torch.arange(0, head_dim, 2, device=positions.device, dtype=compute_dtype)
    angles = positions[:, None] * (10000.0 ** (-dims / head_dim))
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _on_kernels(x: torch.Tensor) -> bool:
    """Whether the rollout's CUDA kernels take these activations: a CPU or a
    wider tensor runs the reference path, on any machine."""
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float32)


def _rms_norm(x: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
    """``weight * (x * rsqrt(mean(x^2) + eps))`` with FP32 statistics, rounded once."""
    if _on_kernels(x):
        from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32

        return rmsnorm_fp32(x, norm.weight, norm.eps)
    wide = x.to(torch.promote_types(x.dtype, torch.float32))
    wide = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + norm.eps)
    return (wide * norm.weight).to(x.dtype)


def _fused_attention(x: torch.Tensor, head_dim: int) -> bool:
    """Whether the one-launch attention kernels serve these activations."""
    return _on_kernels(x) and head_dim >= 2 and head_dim & (head_dim - 1) == 0


def _history_attention(
    qkv: torch.Tensor, history: torch.Tensor, slot: int, heads: int
) -> torch.Tensor:
    """Attend a slot's two streams to the slots up to it, and record the slot.

    The contract is ``corrector_history_attention``'s; this is its reference.
    """
    bs, width = qkv.shape[0], qkv.shape[-1] // 3
    head_dim = width // heads
    if _fused_attention(qkv, head_dim):
        from sglang.kernels.ops.speculative.domino_corrector import (
            corrector_history_attention,
        )

        return corrector_history_attention(qkv, history, slot, heads=heads)
    # Both streams query the same history. Only the token stream contributes keys
    # and values, so a slot's draft hidden state never reaches later slots.
    history[:, :, slot] = qkv[:, 0, width:].view(bs, heads, 2 * head_dim)
    seen = history[:, :, : slot + 1]
    query = qkv[..., :width].unflatten(-1, (heads, head_dim))
    probs = torch.einsum("bshd,bhjd->bshj", query, seen[..., :head_dim]).softmax(-1)
    return torch.einsum("bshj,bhjd->bshd", probs, seen[..., head_dim:]).flatten(2)


def _context_attention(
    query: torch.Tensor,
    context_kv: torch.Tensor,
    valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    layer: int,
    heads: int,
) -> torch.Tensor:
    """Attend a slot's two streams to the window of projected target context.

    The contract is ``corrector_context_attention``'s; this is its reference.
    """
    head_dim = query.shape[-1] // heads
    if _fused_attention(query, head_dim):
        from sglang.kernels.ops.speculative.domino_corrector import (
            corrector_context_attention,
        )

        return corrector_context_attention(
            query, context_kv, valid, cos, sin, layer=layer, heads=heads
        )
    key, value = (
        context_kv[:, :, layer]
        .to(cos.dtype)
        .unflatten(-1, (2 * heads, head_dim))
        .chunk(2, dim=2)
    )
    key = _rotate(key, cos.repeat(1, 2)[:, None, :], sin.repeat(1, 2)[:, None, :])
    mask = valid.bool()[:, None, None, :]
    scores = torch.einsum(
        "bshd,bwhd->bshw", query.to(cos.dtype).unflatten(-1, (heads, head_dim)), key
    )
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    # A request without a window row attends to nothing.
    probs = scores.softmax(dim=-1) * mask.any(dim=-1, keepdim=True)
    return torch.einsum("bshw,bwhd->bshd", probs, value).flatten(2).to(query.dtype)


def _fused_rollout(
    hidden_query: torch.Tensor, token_inputs: torch.Tensor, head_dim: int
) -> bool:
    """Fuse the dense steps for small BF16 rollouts on gfx950."""
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx950":
        return False

    from sglang.kernels.ops.speculative.domino_rollout_fused import (
        MAX_ROWS,
        MAX_TILED_ROWS,
        MIN_WIDTH,
        max_width,
    )

    bs, _, width = hidden_query.shape
    # Wider tiled rollouts remain opt-in for the AgentX recipe.
    max_rows = MAX_TILED_ROWS if envs.SGLANG_DOMINO_FUSED_ROLLOUT.get() else MAX_ROWS
    return (
        0 < 2 * bs <= max_rows
        and _fused_attention(hidden_query, head_dim)
        and hidden_query.dtype == token_inputs.dtype == torch.bfloat16
        and token_inputs.device == hidden_query.device
        and token_inputs.is_contiguous()
        and MIN_WIDTH <= width <= max_width(hidden_query.device.index)
        and width & (width - 1) == 0
    )


def _fused_head(embed_proj: nn.Sequential, state_t: torch.Tensor) -> bool:
    """Whether corrector_head_correction serves a fused rollout's output head."""
    emb = state_t.shape[1]
    return (
        isinstance(embed_proj[1], nn.SiLU)
        and state_t.dtype == torch.float32
        and (emb % 64 == 0 or emb & (emb - 1) == 0)
    )


class CorrectorSampling(msgspec.Struct, frozen=True, kw_only=True):
    """How each request of a block draws its proposals."""

    # [batch], clamped above 0: a greedy row's temperature may be 0 and still divides.
    temperatures: torch.Tensor
    # [batch]; these rows take the argmax.
    greedy_mask: torch.Tensor
    # [corrected slots, batch, K] FP32: Exp(1) draws for each corrected slot,
    # drawn by the caller before every block (``CorrectorDraftSampler.propose``).
    noise: torch.Tensor


# ``corrector_draw`` holds a request's whole pool in one program.
_FUSED_DRAW_MAX_POOL = 8192


def _draw(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    sampling: CorrectorSampling,
    slot: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw [batch] tokens from q = softmax(scores / T) over the candidates, and
    return them with q, [batch, K].

    A greedy row takes its argmax and carries the point mass there, so one
    captured graph serves greedy and sampled rows. The contract is
    ``corrector_draw``'s; this is its reference. ``slot`` counts corrected slots.
    """
    noise = sampling.noise[slot]
    if (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.shape[-1] <= _FUSED_DRAW_MAX_POOL
    ):
        from sglang.kernels.ops.speculative.domino_corrector import corrector_draw

        return corrector_draw(
            scores,
            noise,
            sampling.temperatures,
            sampling.greedy_mask.view(torch.uint8),
            candidate_ids,
        )
    q = (scores.float() / sampling.temperatures[:, None]).softmax(dim=-1)
    # Exponential race: argmax(q / E), E ~ Exp(1), is an exact draw from q.
    noise = noise.clamp_min(torch.finfo(torch.float32).tiny)
    greedy = sampling.greedy_mask[:, None]
    greedy_choice = scores.argmax(dim=-1, keepdim=True)
    choice = torch.where(
        greedy, greedy_choice, (q / noise).argmax(dim=-1, keepdim=True)
    )
    point_mass = torch.zeros_like(q).scatter_(1, greedy_choice, 1.0)
    return candidate_ids.gather(1, choice).squeeze(1), torch.where(
        greedy, point_mass, q
    )


class _CorrectorBlock(nn.Module):
    """One block's parameters; ``_RolloutPlan`` lays them out for the rollout."""

    def __init__(self, hidden_size: int, width: int, heads: int, eps: float):
        super().__init__()
        self.heads = heads
        self.self_norm = nn.RMSNorm(width, eps)
        self.self_qkv = nn.Linear(width, 3 * width, bias=False)
        self.self_out = nn.Linear(width, width, bias=False)
        self.cross_norm = nn.RMSNorm(width, eps)
        self.cross_q = nn.Linear(width, width, bias=False)
        self.cross_kv = nn.Linear(hidden_size, 2 * width, bias=False)
        self.cross_out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.RMSNorm(width, eps)
        self.mlp_gate_up = nn.Linear(width, 8 * width, bias=False)
        self.mlp_down = nn.Linear(4 * width, width, bias=False)


class TransformerCorrector(nn.Module):
    """Two-stream Domino head conditioned on prior picks and committed context."""

    def __init__(self, hidden_size: int, config: dict, eps: float):
        super().__init__()
        width, heads = config["d_model"], config["heads"]
        self.head_dim = width // heads
        self.context_window = config["context_window"]
        self.input_hidden = nn.Linear(hidden_size, width, bias=False)
        self.input_token = nn.Linear(hidden_size, width, bias=False)
        self.blocks = nn.ModuleList(
            _CorrectorBlock(hidden_size, width, heads, eps)
            for _ in range(config["layers"])
        )
        self.output_norm = nn.RMSNorm(width, eps)
        self.mlp_act = SiluAndMul()
        self._rollout_plans: dict = {}
        self._head_weight_cache: dict = {}
        self._cross_kv_cache: dict = {}
        # corrector_rollout's stacked weights, and whether it serves a rollout shape
        self._kernel_weight_cache: dict = {}
        self._kernel_serves_cache: dict = {}
        self._wide_head_cache: Optional[_WideHead] = None
        self._direct_weight_update_error: Optional[str] = None

    def project_context(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project committed target context to [..., layers, 2 * d_model]."""
        num_layers = len(self.blocks)
        if num_layers == 1:
            return self.blocks[0].cross_kv(hidden).unsqueeze(-2)
        if all(b.cross_kv.bias is None for b in self.blocks):
            weights = tuple(b.cross_kv.weight for b in self.blocks)
            key = tuple((id(w), w.data_ptr(), w._version) for w in weights)
            w_cat = self._cross_kv_cache.get(key)
            if w_cat is None:
                self._cross_kv_cache.clear()
                w_cat = torch.cat(weights, dim=0).contiguous()
                self._cross_kv_cache[key] = w_cat
            hidden_2d = hidden.reshape(-1, hidden.shape[-1])
            if (
                hidden_2d.shape[0] <= 1024
                and hidden_2d.is_cuda
                and hidden_2d.dtype == w_cat.dtype == torch.bfloat16
            ):
                from sglang.srt.layers.quantization.unquant_hip import a16w16_linear

                out = a16w16_linear(hidden_2d, w_cat)
            else:
                out = F.linear(hidden_2d, w_cat)
            return out.view(*hidden.shape[:-1], num_layers, -1)
        return torch.stack([block.cross_kv(hidden) for block in self.blocks], dim=-2)

    def _head_weights(
        self, embed_proj: nn.Sequential, wide: torch.dtype, hidden_size: int
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Cached ``(w_hid_bf16, w_hid_wide, state_t_contig)`` for ``embed_proj[0]``."""
        w = embed_proj[0].weight
        key = (id(w), w.data_ptr(), w._version, wide, hidden_size)
        cached = self._head_weight_cache.get(key)
        if cached is None:
            self._head_weight_cache.clear()
            w_hid_bf16 = (
                w[:, :hidden_size].contiguous() if w.dtype == torch.bfloat16 else None
            )
            state_t = w[:, hidden_size:].to(wide).T.contiguous()
            cached = [w_hid_bf16, None, state_t]
            self._head_weight_cache[key] = cached
        return cached[0], cached[1], cached[2]

    def _head_weight_hid_wide(
        self, embed_proj: nn.Sequential, wide: torch.dtype, hidden_size: int
    ) -> torch.Tensor:
        w = embed_proj[0].weight
        key = (id(w), w.data_ptr(), w._version, wide, hidden_size)
        cached = self._head_weight_cache[key]
        if cached[1] is None:
            cached[1] = w[:, :hidden_size].to(wide).contiguous()
        return cached[1]

    @torch.no_grad()
    def token_table(self, embedding: Callable, vocab_size: int) -> torch.Tensor:
        """[vocab, width]: what each token id adds to a slot's streams."""
        from sglang.srt.distributed import tensor_model_parallel_all_gather
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if (
            isinstance(embedding, VocabParallelEmbedding)
            and not getattr(embedding, "enable_lora", False)
            and getattr(embedding, "num_added_embeddings", 0) == 0
            and embedding.weight.is_cuda
            and embedding.weight.shape[0] == embedding.num_embeddings_per_partition
            and vocab_size <= embedding.org_vocab_size_padded
            and getattr(embedding, "quant_method", None).__class__.__name__
            == "UnquantizedEmbeddingMethod"
        ):
            w = embedding.weight
            if w.dtype != self.input_token.weight.dtype:
                w = w.to(self.input_token.weight.dtype)
            local_tbl = self.input_token(w)
            if embedding.tp_size > 1:
                full_tbl = tensor_model_parallel_all_gather(local_tbl, dim=0)
            else:
                full_tbl = local_tbl
            return full_tbl[:vocab_size].contiguous()
        ids = torch.arange(vocab_size, device=self.input_token.weight.device)
        # Chunked: the embeddings of the whole vocabulary are tens of times the table.
        return torch.cat(
            [self.input_token(embedding(chunk)) for chunk in ids.split(8192)]
        )

    def _rollout_plan(self, num_slots: int) -> "_RolloutPlan":
        weight = self.input_token.weight
        key = (num_slots, weight.device, weight.dtype)
        if key not in self._rollout_plans:
            self._rollout_plans[key] = _RolloutPlan.build(self, num_slots)
            if (
                weight.is_cuda
                and weight.dtype == torch.bfloat16
                and self.head_dim == 64
                and torch.version.hip is not None
            ):
                from sglang.kernels.ops.speculative.domino_corrector import (
                    _context_ring_hip_mod,
                )

                _context_ring_hip_mod()
        return self._rollout_plans[key]

    def _fused_slot_blocks(
        self,
        plan: "_RolloutPlan",
        token_inputs: torch.Tensor,
        previous: torch.Tensor,
        slot_inputs: torch.Tensor,
        history: list[torch.Tensor],
        slot: int,
        context_kv: Optional[torch.Tensor],
        context_valid: Optional[torch.Tensor],
        *,
        need_output: bool = True,
        defer_last_residual: bool = False,
        context_ring: Optional["CorrectorContext"] = None,
        req_pool_indices: Optional[torch.Tensor] = None,
        anchor_positions: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        """A slot's streams after every block: [batch, width] (stream 1 only)
        when ``need_output`` is True, or [2 * batch, width] when False, plus an
        optional deferred final MLP residual ``(hidden_mlp, down_t)`` when
        ``defer_last_residual`` is True (fused into ``corrector_head_correction``).

        The streams and each step's rounding points are ``propose``'s unfused
        loop's; the launches are ``domino_rollout_fused``'s. When
        ``need_output`` is False (a unary slot whose final streams are never
        read), the last block stops right after recording its history KV. On
        the last block when ``need_output`` is True, stream 0 is dead after
        history attention (only stream 1 feeds the output head), so cross
        attention and the MLP run on stream 1 alone.
        """
        from sglang.kernels.ops.speculative.domino_corrector import (
            corrector_context_attention,
            corrector_context_attention_ring,
            corrector_history_attention,
        )
        from sglang.kernels.ops.speculative.domino_rollout_fused import (
            corrector_norm_gemm,
            corrector_residual,
        )

        bs, _, width = slot_inputs.shape
        heads = width // self.head_dim
        flat = slot_inputs.new_empty((bs * 2, width))
        # The first launch also forms the streams and stores them to flat.
        gather = {
            "token_table": token_inputs,
            "previous": previous,
            "slot_inputs": slot_inputs,
        }
        last_block = len(plan.blocks) - 1
        pending_res: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        for j, (block, norms) in enumerate(zip(plan.blocks, self.blocks)):
            is_last = j == last_block
            if pending_res is not None:
                # Fuse the previous block's MLP down-projection residual into this
                # block's self-attention RMSNorm + QKV GEMM (eliminates _residual_kernel).
                next_flat = torch.empty_like(flat)
                qkv = corrector_norm_gemm(
                    flat,
                    norms.self_norm.weight,
                    norms.self_norm.eps,
                    block.query_key_value_t[slot],
                    res_in=pending_res[0],
                    w_res=pending_res[1],
                    x_out=next_flat,
                )
                flat = next_flat
                pending_res = None
            else:
                qkv = corrector_norm_gemm(
                    flat,
                    norms.self_norm.weight,
                    norms.self_norm.eps,
                    block.query_key_value_t[slot],
                    **(gather if j == 0 else {}),
                )
            stream1_only = is_last and need_output
            attended = corrector_history_attention(
                qkv.view(bs, 2, 3 * width),
                history[j],
                slot,
                heads=heads,
                out_stream1_only=stream1_only,
            )
            if not need_output and is_last:
                break
            num_s = 1 if stream1_only else 2
            rows_out = bs * num_s
            after_self = flat.new_empty((rows_out, width))
            query = corrector_norm_gemm(
                flat,
                norms.cross_norm.weight,
                norms.cross_norm.eps,
                block.cross_query_t[slot],
                res_in=attended.view(rows_out, width),
                w_res=block.self_out_t,
                x_out=after_self,
                **(
                    {"x_row_stride": 2 * width, "x_row_offset": width}
                    if stream1_only
                    else {}
                ),
            )
            if context_ring is not None:
                attended = corrector_context_attention_ring(
                    query.view(bs, num_s, width),
                    context_ring.kv,
                    req_pool_indices,
                    anchor_positions,
                    context_ring.ring.min_pos,
                    plan.context_cos,
                    plan.context_sin,
                    window=self.context_window,
                    layer=j,
                    heads=heads,
                )
            else:
                attended = corrector_context_attention(
                    query.view(bs, num_s, width),
                    context_kv,
                    context_valid,
                    plan.context_cos,
                    plan.context_sin,
                    layer=j,
                    heads=heads,
                )
            flat = torch.empty_like(after_self)
            hidden_mlp = corrector_norm_gemm(
                after_self,
                norms.mlp_norm.weight,
                norms.mlp_norm.eps,
                block.gate_up_t,
                res_in=attended.view(rows_out, width),
                w_res=block.cross_out_t,
                x_out=flat,
                act=True,
            )
            if not is_last:
                pending_res = (hidden_mlp, block.down_t)
            else:
                corrector_residual(flat, hidden_mlp, block.down_t)
        return flat, pending_res

    @torch.no_grad()
    def propose(
        self,
        *,
        hidden: torch.Tensor,
        anchors: torch.Tensor,
        context_kv: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        token_inputs: torch.Tensor,
        embed_proj: nn.Sequential,
        unary_picks: torch.Tensor,
        unary_scores: torch.Tensor,
        candidate_ids: Optional[torch.Tensor] = None,
        sampling: Optional[CorrectorSampling] = None,
        context_ring: Optional["CorrectorContext"] = None,
        req_pool_indices: Optional[torch.Tensor] = None,
        anchor_positions: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        q_out: Optional[torch.Tensor] = None,
        prepared: Optional["_OneLaunchInputs"] = None,
        overlap_previous: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Propose [batch, slots] tokens. Slot 1 follows the anchor.

        The first ``unary_picks.shape[1]`` slots keep those picks. The others add
        the correction to ``unary_scores``, which span ``candidate_ids`` or the
        vocabulary (see ``corrector_unary_scores``), and take the argmax. With
        ``sampling``, which needs ``candidate_ids``, they draw from the corrected
        scores instead and their q, [batch, corrected slots, K], is returned too.

        ``token_inputs`` is ``token_table``'s [vocab, width] table.

        A block is a few hundred small kernels, so the rollout is laid out for few
        launches (see ``_RolloutPlan``). In the blocks, as in training, products
        round in the activation dtype and norms accumulate in FP32. The output head
        runs in FP32: its sums are the scores the picks are compared on.

        ``prepared``: ``one_launch_inputs``' result for this block, computed before the
        pool; ``overlap_previous``: the last kernel before this call wrote only the pool
        (``corrector_rollout``'s condition for overlapping it).
        """
        if (
            candidate_ids is not None
            and prepared is not None
            and prepared.pool == candidate_ids.shape[1]
        ):
            return self._launch_one(
                prepared,
                unary_picks=unary_picks,
                unary_scores=unary_scores,
                candidate_ids=candidate_ids,
                sampling=sampling,
                overlap_previous=overlap_previous,
            )
        if candidate_ids is not None and _rollout_kernel_serves(
            hidden,
            self,
            num_unary_slots=unary_picks.shape[1],
            pool=candidate_ids.shape[1],
            emb_dim=embed_proj[2].weight.shape[1],
        ):
            return self._propose_in_one_launch(
                hidden=hidden,
                anchors=anchors,
                context_kv=context_kv,
                context_mask=context_mask,
                token_inputs=token_inputs,
                embed_proj=embed_proj,
                unary_picks=unary_picks,
                unary_scores=unary_scores,
                candidate_ids=candidate_ids,
                sampling=sampling,
            )
        bs, num_slots, hidden_size = hidden.shape
        num_unary_slots = unary_picks.shape[1]
        plan = self._rollout_plan(num_slots)
        wide, width, head_dim = plan.wide, plan.width, self.head_dim
        heads = width // head_dim

        # The correction's first layer, split into its draft hidden and state inputs.
        # Flatten hidden once and reuse across hidden_part and input_hidden.
        hidden_2d = hidden.reshape(bs * num_slots, hidden_size)
        w_hid_bf16, _, state_t = self._head_weights(embed_proj, wide, hidden_size)
        emb = state_t.shape[1]
        hidden_part = None
        if (
            w_hid_bf16 is not None
            and hidden_2d.is_cuda
            and hidden_2d.dtype == torch.bfloat16
            and wide == torch.float32
        ):
            from sglang.srt.layers.quantization.unquant_hip import a16w16_into

            out_2d = torch.empty(
                (bs * num_slots, emb), dtype=wide, device=hidden_2d.device
            )
            if not a16w16_into(hidden_2d, w_hid_bf16, out_2d):
                # Avoid casting the BF16 weight to FP32 and running an FP32
                # F.linear fallback when a16w16_into has no FlyDSL entry for M:
                # run a BF16xBF16 GEMM accumulating directly into FP32 out_2d.
                if hidden_2d.shape[0] > 0:
                    torch.mm(hidden_2d, w_hid_bf16.T, out_dtype=wide, out=out_2d)
            hidden_part = out_2d.view(bs, num_slots, emb)
        if hidden_part is None:
            w_hid_wide = self._head_weight_hid_wide(embed_proj, wide, hidden_size)
            hidden_part = F.linear(hidden_2d.to(wide), w_hid_wide).view(
                bs, num_slots, emb
            )

        use_bf16_cand_scores = (
            candidate_ids is not None
            and hidden.is_cuda
            and wide == torch.float32
            and embed_proj[2].weight.dtype == torch.bfloat16
        )
        if candidate_ids is not None:
            if use_bf16_cand_scores:
                # Keep [batch, K, emb_dim] in BF16 (avoids 50 MB FP32 cast and
                # halves per-slot candidate GEMV reads).
                candidate_weight = F.embedding(candidate_ids, embed_proj[2].weight)
            else:
                candidate_weight = F.embedding(candidate_ids, embed_proj[2].weight).to(
                    wide
                )
                unary_scores = unary_scores.to(wide)

        # [batch, slots, 2 streams, width]: what each stream adds to the token.
        if (
            hidden_2d.is_cuda
            and self.input_hidden.bias is None
            and hidden_2d.dtype == self.input_hidden.weight.dtype == torch.bfloat16
        ):
            from sglang.srt.layers.quantization.unquant_hip import a16w16_linear

            hidden_query = a16w16_linear(hidden_2d, self.input_hidden.weight).view(
                bs, num_slots, width
            )
        else:
            hidden_query = self.input_hidden(hidden)
        slot_inputs = torch.stack((torch.zeros_like(hidden_query), hidden_query), dim=2)
        # [batch, heads, slots, 2 * head_dim]: a slot's key, then its value.
        history = [
            hidden_query.new_empty((bs, heads, num_slots, 2 * head_dim))
            for _ in plan.blocks
        ]
        previous = anchors
        picks, q_rows = [], []
        direct_tokens = out is not None and num_unary_slots == 0
        direct_q = q_out is not None and num_unary_slots == 0
        all_direct_tokens = direct_tokens and num_slots > 0
        all_direct_q = direct_q and sampling is not None and num_slots > 0
        fused = _fused_rollout(hidden_query, token_inputs, head_dim)
        fused_head = fused and _fused_head(embed_proj, state_t)
        use_ring_direct = fused and context_ring is not None
        if not use_ring_direct and context_kv is None:
            assert context_ring is not None
            context_kv, context_mask = context_ring.gather(
                req_pool_indices, anchor_positions
            )
        context_valid = (
            None
            if use_ring_direct
            else (
                context_mask.view(torch.uint8)
                if context_mask.dtype == torch.bool
                else context_mask.to(torch.uint8)
            )
        )
        for i in range(num_slots):
            need_output = i >= num_unary_slots
            pending_res = None
            if fused:
                flat, pending_res = self._fused_slot_blocks(
                    plan,
                    token_inputs,
                    previous,
                    slot_inputs[:, i],
                    history,
                    i,
                    context_kv,
                    context_valid,
                    need_output=need_output,
                    defer_last_residual=False,
                    context_ring=context_ring if use_ring_direct else None,
                    req_pool_indices=req_pool_indices if use_ring_direct else None,
                    anchor_positions=anchor_positions if use_ring_direct else None,
                )
                streams = flat.view(bs, -1, width)
            else:
                streams = token_inputs[previous][:, None, :] + slot_inputs[:, i]
                flat = streams.view(bs * 2, width)
                last_block = len(plan.blocks) - 1
                for j, (block, norms) in enumerate(zip(plan.blocks, self.blocks)):
                    inputs = _rms_norm(streams, norms.self_norm)
                    attended = _history_attention(
                        torch.matmul(inputs, block.query_key_value_t[i]),
                        history[j],
                        i,
                        heads,
                    )
                    if not need_output and j == last_block:
                        break
                    flat.addmm_(attended.reshape(bs * 2, width), block.self_out_t)

                    inputs = _rms_norm(streams, norms.cross_norm)
                    attended = _context_attention(
                        torch.matmul(inputs, block.cross_query_t[i]),
                        context_kv,
                        context_valid,
                        plan.context_cos,
                        plan.context_sin,
                        layer=j,
                        heads=heads,
                    )
                    flat.addmm_(attended.reshape(bs * 2, width), block.cross_out_t)

                    inputs = _rms_norm(streams, norms.mlp_norm)
                    gate_up = torch.matmul(inputs, block.gate_up_t)
                    # The fused op picks its backend by machine, not by tensor.
                    hidden_mlp = (
                        self.mlp_act(gate_up)
                        if _on_kernels(gate_up)
                        else self.mlp_act.forward_native(gate_up)
                    )
                    flat.addmm_(hidden_mlp.view(bs * 2, -1), block.down_t)
            if i < num_unary_slots:
                previous = unary_picks[:, i]
            else:
                if fused_head:
                    from sglang.kernels.ops.speculative.domino_rollout_fused import (
                        corrector_head_correction,
                    )

                    correction = corrector_head_correction(
                        streams,
                        self.output_norm.weight,
                        self.output_norm.eps,
                        hidden_part[:, i],
                        state_t,
                    )
                else:
                    state = _rms_norm(streams[:, -1].to(wide), self.output_norm)
                    correction = embed_proj[1](
                        torch.addmm(hidden_part[:, i], state, state_t)
                    )
                scores = unary_scores[:, i - num_unary_slots]
                if candidate_ids is None:
                    previous = (
                        scores + embed_proj[2](correction.to(scores.dtype))
                    ).argmax(dim=-1)
                    if all_direct_tokens:
                        picks = [out[:, k] for k in range(i)]
                        all_direct_tokens = False
                    if all_direct_q:
                        q_rows = [q_out[:, k] for k in range(i - num_unary_slots)]
                        all_direct_q = False
                else:
                    slot_corr_idx = i - num_unary_slots
                    if all_direct_tokens:
                        picks = [out[:, k] for k in range(i)]
                        all_direct_tokens = False
                    if all_direct_q:
                        q_rows = [q_out[:, k] for k in range(slot_corr_idx)]
                        all_direct_q = False
                    if use_bf16_cand_scores:
                        from sglang.kernels.ops.speculative.domino_rollout_fused import (
                            corrector_cand_scores_bf16,
                        )

                        scores = corrector_cand_scores_bf16(
                            scores, candidate_weight, correction
                        )
                    else:
                        scores = torch.baddbmm(
                            scores[:, :, None],
                            candidate_weight,
                            correction[:, :, None],
                        )[:, :, 0]
                    if sampling is None:
                        choice = scores.argmax(dim=-1, keepdim=True)
                        previous = candidate_ids.gather(1, choice).squeeze(1)
                    else:
                        previous, q = _draw(
                            scores, candidate_ids, sampling, i - num_unary_slots
                        )
                        q_rows.append(q)
            if not all_direct_tokens:
                picks.append(previous)
        return (
            out if all_direct_tokens else torch.stack(picks, dim=1, out=out),
            q_out
            if all_direct_q
            else (torch.stack(q_rows, dim=1, out=q_out) if q_rows else None),
        )

    def one_launch_inputs(
        self,
        *,
        hidden: torch.Tensor,
        anchors: torch.Tensor,
        context_kv: torch.Tensor,
        context_mask: torch.Tensor,
        token_inputs: torch.Tensor,
        embed_proj: nn.Sequential,
        num_unary_slots: int,
        pool: int,
        sampling: Optional[CorrectorSampling],
        context_valid: Optional[torch.Tensor] = None,
        hidden_products: Optional[Callable] = None,
        hidden_rows: Optional[torch.Tensor] = None,
    ) -> Optional["_OneLaunchInputs"]:
        """The inputs of ``corrector_rollout`` that do not depend on the candidate pool
        (the two products over the draft hidden, the contiguous context, the sampling
        state), or None when the kernel does not serve this rollout. A caller that
        computes them before the pool can launch the rollout right after the pool's last
        kernel, overlapping it (``overlap_previous``)."""
        if not _rollout_kernel_serves(
            hidden,
            self,
            num_unary_slots=num_unary_slots,
            pool=pool,
            emb_dim=embed_proj[2].weight.shape[1],
        ):
            return None
        bs, num_slots, hidden_size = hidden.shape
        plan = self._rollout_plan(num_slots)
        self._kernel_weights(
            num_slots
        )  # built here on a first call, not between the pool and the launch
        corrected = num_slots - num_unary_slots
        # hidden_products(hidden_rows) -> (hidden_part, hidden_query), or None to compute here.
        if hidden_products is not None:
            assert plan.wide == torch.float32, f"hidden_products: plan.wide {plan.wide}"
        products = None if hidden_products is None else hidden_products(hidden_rows)
        if products is None:
            hidden_part = F.linear(
                hidden.to(plan.wide),
                self._wide_head(embed_proj[0].weight, hidden_size, plan.wide),
            )
            hidden_query = self.input_hidden(hidden)
        else:
            hidden_part, hidden_query = products
        if sampling is None:
            temperatures = hidden_part.new_ones((bs,))
            greedy = torch.ones((bs,), dtype=torch.uint8, device=hidden.device)
            # Read by sampled rows only.
            noise = hidden_part.new_ones(()).expand(bs, corrected, pool)
        else:
            temperatures, greedy = sampling.temperatures, sampling.greedy_mask
            greedy = greedy.view(torch.uint8)
            noise = sampling.noise.transpose(0, 1)
        return _OneLaunchInputs(
            pool=pool,
            num_slots=num_slots,
            token_table=token_inputs,
            embed_proj=embed_proj,
            hidden_size=hidden_size,
            anchors=anchors.contiguous(),
            hidden_query=hidden_query.contiguous(),
            hidden_part=hidden_part,
            context_kv=context_kv.contiguous(),
            context_valid=(
                context_mask.to(torch.uint8).contiguous()
                if context_valid is None
                else context_valid
            ),
            noise=noise,
            temperatures=temperatures.contiguous(),
            greedy=greedy.contiguous(),
        )

    def _wide_head(self, weight: torch.Tensor, hidden_size: int, dtype: torch.dtype):
        """``weight[:, :hidden_size]`` in ``dtype``. Captured graphs read the cached copy,
        so a weight update rewrites it in place (``refresh_derived_weights``)."""
        capturing = weight.is_cuda and torch.cuda.is_current_stream_capturing()
        cached = self._wide_head_cache
        if (
            cached is not None
            and cached.weight is weight
            and cached.hidden_size == hidden_size
            and cached.wide.dtype == dtype
        ):
            return cached.wide
        wide = weight[:, :hidden_size].to(dtype)
        # A copy made during capture holds data only after replay: cache eager copies only.
        if not capturing:
            self._wide_head_cache = _WideHead(
                weight=weight, hidden_size=hidden_size, wide=wide
            )
            self._direct_weight_update_error = (
                "Direct weight updates skip post_load_weights, which refreshes the "
                "Domino corrector's wide head copy that captured draft graphs read."
            )
        return wide

    def refresh_derived_weights(self) -> None:
        """Rewrite the cached wide head in place from its weight; the draft's
        ``post_load_weights`` calls it after every load. Unconditional: loaders write
        through ``param.data``, which does not move the weight's version counter."""
        cached = self._wide_head_cache
        if cached is not None:
            cached.wide.copy_(cached.weight[:, : cached.hidden_size])

    def _propose_in_one_launch(
        self,
        *,
        hidden: torch.Tensor,
        anchors: torch.Tensor,
        context_kv: torch.Tensor,
        context_mask: torch.Tensor,
        token_inputs: torch.Tensor,
        embed_proj: nn.Sequential,
        unary_picks: torch.Tensor,
        unary_scores: torch.Tensor,
        candidate_ids: torch.Tensor,
        sampling: Optional[CorrectorSampling],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``propose`` over a candidate pool as one kernel (``corrector_rollout``)."""
        prepared = self.one_launch_inputs(
            hidden=hidden,
            anchors=anchors,
            context_kv=context_kv,
            context_mask=context_mask,
            token_inputs=token_inputs,
            embed_proj=embed_proj,
            num_unary_slots=unary_picks.shape[1],
            pool=candidate_ids.shape[1],
            sampling=sampling,
        )
        return self._launch_one(
            prepared,
            unary_picks=unary_picks,
            unary_scores=unary_scores,
            candidate_ids=candidate_ids,
            sampling=sampling,
            overlap_previous=False,
        )

    def _launch_one(
        self,
        prepared: "_OneLaunchInputs",
        *,
        unary_picks: torch.Tensor,
        unary_scores: torch.Tensor,
        candidate_ids: torch.Tensor,
        sampling: Optional[CorrectorSampling],
        overlap_previous: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The ``corrector_rollout`` launch over ``prepared`` and the pool. Launches no
        other kernel: the pool's tensors are contiguous FP32 / int64 as the pool returns
        them, so with ``overlap_previous`` the rollout follows the pool's last kernel."""
        from sglang.kernels.ops.speculative.corrector_rollout import (
            corrector_rollout,
        )

        num_slots, embed_proj = prepared.num_slots, prepared.embed_proj
        plan = self._rollout_plan(num_slots)
        weights = self._kernel_weights(num_slots)
        hidden_part = prepared.hidden_part
        bs, pool = candidate_ids.shape
        corrected = num_slots - unary_picks.shape[1]
        tokens = torch.empty(
            (bs, num_slots), dtype=torch.int64, device=hidden_part.device
        )
        q = hidden_part.new_empty((bs, corrected, pool))
        corrector_rollout(
            anchors=prepared.anchors,
            hidden_query=prepared.hidden_query,
            hidden_part=hidden_part,
            context_kv=prepared.context_kv,
            context_valid=prepared.context_valid,
            unary_picks=unary_picks.contiguous(),
            unary_scores=unary_scores.to(plan.wide).contiguous(),
            candidate_ids=candidate_ids.contiguous(),
            noise=prepared.noise,
            temperatures=prepared.temperatures,
            greedy=prepared.greedy,
            token_table=prepared.token_table,
            state_proj=embed_proj[0].weight[:, prepared.hidden_size :],
            candidate_table=embed_proj[2].weight,
            context_cos=plan.context_cos,
            context_sin=plan.context_sin,
            tokens=tokens,
            q=q,
            eps=weights.eps,
            overlap_previous=overlap_previous,
            **weights.tensors,
        )
        return tokens, q if sampling is not None else None

    def _kernel_weights(self, num_slots: int) -> "_KernelWeights":
        weight = self.input_token.weight
        key = (num_slots, weight.device, weight.dtype)
        if key not in self._kernel_weight_cache:
            self._kernel_weight_cache[key] = _KernelWeights.build(
                self, self._rollout_plan(num_slots)
            )
        return self._kernel_weight_cache[key]


_rollout_paths_logged: set = set()


def _rollout_kernel_serves(
    hidden: torch.Tensor,
    corrector: "TransformerCorrector",
    *,
    num_unary_slots: int,
    pool: int,
    emb_dim: int,
) -> bool:
    """Whether ``corrector_rollout`` takes this pooled rollout: BF16 activations on a
    GPU with thread-block clusters (SM90 and newer), head rows the kernel reads as
    16-byte vectors (a head dimension that is a multiple of 8), and what
    ``corrector_rollout_fits`` checks: width, emb_dim and hidden_size + width multiples
    of 8, a CTA per head, and the per-CTA layout (the window chunk) in shared memory.
    Decided once per corrector and shape, and logged (which rollout serves, and why not
    the kernel)."""
    shape = (
        hidden.device,
        hidden.dtype,
        hidden.shape[1],
        num_unary_slots,
        pool,
        emb_dim,
    )
    served = corrector._kernel_serves_cache.get(shape)
    if served is None:
        served = _rollout_kernel_decides(
            hidden,
            corrector,
            num_unary_slots=num_unary_slots,
            pool=pool,
            emb_dim=emb_dim,
        )
        corrector._kernel_serves_cache[shape] = served
    return served


def _rollout_kernel_decides(
    hidden: torch.Tensor,
    corrector: "TransformerCorrector",
    *,
    num_unary_slots: int,
    pool: int,
    emb_dim: int,
) -> bool:
    """``_rollout_kernel_serves``' decision for one shape, logged once."""
    reason = None
    if not hidden.is_cuda or hidden.dtype != torch.bfloat16:
        reason = f"activations {hidden.dtype} on {hidden.device.type}"
    elif not is_cuda():
        # ROCm tensors also report is_cuda, but this kernel uses CUDA clusters.
        reason = "thread-block clusters require CUDA"
    elif torch.cuda.get_device_capability(hidden.device)[0] < 9:
        reason = "no thread-block clusters (SM < 90)"
    elif corrector.head_dim % 8:
        reason = f"head dimension {corrector.head_dim} not a multiple of 8"
    else:
        from sglang.kernels.ops.speculative.corrector_rollout import (
            corrector_rollout_fits,
        )

        width = corrector.input_token.weight.shape[0]
        with torch.cuda.device(hidden.device):
            if not corrector_rollout_fits(
                head_dim=corrector.head_dim,
                hidden_size=corrector.input_token.weight.shape[1],
                width=width,
                slots=hidden.shape[1],
                unary_slots=num_unary_slots,
                layers=len(corrector.blocks),
                window=corrector.context_window,
                pool=pool,
                emb_dim=emb_dim,
            ):
                reason = (
                    "corrector_rollout_fits: rows not 16-byte aligned (width, emb_dim, "
                    "hidden_size + width) or the per-CTA layout does not fit one cluster"
                )
    key = (hidden.shape[1], num_unary_slots, pool, reason)
    if key not in _rollout_paths_logged:
        _rollout_paths_logged.add(key)
        if reason is None:
            logger.info(
                "DFLASH corrector rollout: one launch (corrector_rollout), pool %d",
                pool,
            )
        else:
            logger.warning("DFLASH corrector rollout: per-op reference, %s", reason)
    return reason is None


class _WideHead(msgspec.Struct, frozen=True, kw_only=True):
    """``TransformerCorrector._wide_head``'s cached copy and the weight it mirrors."""

    weight: torch.Tensor
    hidden_size: int
    wide: torch.Tensor


class _OneLaunchInputs(msgspec.Struct, frozen=True, kw_only=True):
    """``corrector_rollout``'s inputs that do not depend on the candidate pool
    (``TransformerCorrector.one_launch_inputs``)."""

    pool: int
    num_slots: int
    hidden_size: int
    token_table: torch.Tensor  # [vocab, width]
    embed_proj: nn.Sequential
    anchors: torch.Tensor  # [batch] int64
    hidden_query: torch.Tensor  # [batch, slots, width] BF16
    hidden_part: torch.Tensor  # [batch, slots, emb_dim] FP32
    context_kv: torch.Tensor  # [batch, window, layers, 2 * width] BF16
    context_valid: torch.Tensor  # [batch, window] uint8
    noise: torch.Tensor  # [batch, corrected slots, pool] FP32, any strides
    temperatures: torch.Tensor  # [batch] FP32
    greedy: torch.Tensor  # [batch] uint8


class _KernelWeights(msgspec.Struct, frozen=True, kw_only=True):
    """The rollout plan's weights output-major and stacked over blocks, as
    ``corrector_rollout`` reads them (the same values as ``_RolloutPlan``)."""

    eps: float
    tensors: dict

    @classmethod
    def build(cls, corrector: "TransformerCorrector", plan: "_RolloutPlan"):
        def stack(weights):
            return torch.stack([w.mT for w in weights]).contiguous()

        blocks = plan.blocks

        norms = torch.stack(
            [
                torch.stack(
                    (b.self_norm.weight, b.cross_norm.weight, b.mlp_norm.weight)
                )
                for b in corrector.blocks
            ]
        ).contiguous()
        return cls(
            # TransformerCorrector builds every norm with one eps.
            eps=float(corrector.output_norm.eps),
            tensors=dict(
                qkv=stack([b.query_key_value_t for b in blocks]),
                self_out=stack([b.self_out_t for b in blocks]),
                cross_q=stack([b.cross_query_t for b in blocks]),
                cross_out=stack([b.cross_out_t for b in blocks]),
                gate_up=stack([b.gate_up_t for b in blocks]),
                down=stack([b.down_t for b in blocks]),
                norms=norms,
                output_norm=corrector.output_norm.weight.contiguous(),
            ),
        )


class _BlockPlan(msgspec.Struct, frozen=True, kw_only=True):
    """One block's weights as the rollout multiplies them, input-major.

    A leading [slots] axis holds a slot's rotation.
    """

    # [slots, width, 3 * width]: the query columns, then each head's key columns
    # and its value columns.
    query_key_value_t: torch.Tensor
    self_out_t: torch.Tensor  # [width, width]
    cross_query_t: torch.Tensor  # [slots, width, width]
    cross_out_t: torch.Tensor  # [width, width]
    gate_up_t: torch.Tensor  # [width, 8 * width]
    down_t: torch.Tensor  # [4 * width, width]


class _RolloutPlan(msgspec.Struct, frozen=True, kw_only=True):
    """A corrector's weights rearranged so a rollout step is few kernel launches.

    A slot's rotation and the attention scale move into the query and key rows,
    and every weight is stored input-major.
    """

    wide: torch.dtype  # what the output head runs in, and the plan is derived in
    width: int
    # [window, head_dim / 2], wide: the rotation of each window row, oldest first,
    # pairing dimension d with d + head_dim / 2.
    context_cos: torch.Tensor
    context_sin: torch.Tensor
    blocks: tuple[_BlockPlan, ...]

    @classmethod
    def build(cls, corrector: "TransformerCorrector", num_slots: int) -> "_RolloutPlan":
        token_weight = corrector.input_token.weight
        dtype = token_weight.dtype
        wide = torch.promote_types(dtype, torch.float32)
        width, head_dim = token_weight.shape[0], corrector.head_dim
        heads = width // head_dim
        positions = torch.arange(1, num_slots + 1, device=token_weight.device)
        cos, sin = _rope_tables(positions, head_dim, wide)
        offsets = torch.arange(-corrector.context_window, 0, device=token_weight.device)
        context_cos, context_sin = _rope_tables(offsets, head_dim, wide)

        def rotated(weight):
            # [slots, width, in]: each head's block of output rows, rotated per slot.
            rows = weight.unflatten(0, (heads, head_dim)).transpose(1, 2)
            rows = _rotate(rows[None], cos[:, None, None, :], sin[:, None, None, :])
            return rows.transpose(2, 3).flatten(1, 2)

        def input_major(weight):
            return weight.mT.to(dtype).contiguous()

        blocks = []
        for block in corrector.blocks:
            query, key, value = block.self_qkv.weight.to(wide).chunk(3, dim=0)
            scale = head_dim**-0.5
            blocks.append(
                _BlockPlan(
                    query_key_value_t=input_major(
                        torch.cat(
                            (
                                rotated(query) * scale,
                                torch.stack(
                                    (
                                        rotated(key).unflatten(1, (heads, head_dim)),
                                        value.unflatten(0, (heads, head_dim)).expand(
                                            num_slots, -1, -1, -1
                                        ),
                                    ),
                                    dim=2,
                                ).flatten(1, 3),
                            ),
                            dim=1,
                        )
                    ),
                    self_out_t=input_major(block.self_out.weight),
                    cross_query_t=input_major(
                        rotated(block.cross_q.weight.to(wide)) * scale
                    ),
                    cross_out_t=input_major(block.cross_out.weight),
                    gate_up_t=input_major(block.mlp_gate_up.weight),
                    down_t=input_major(block.mlp_down.weight),
                )
            )
        return cls(
            wide=wide,
            width=width,
            context_cos=context_cos[:, : head_dim // 2].contiguous(),
            context_sin=context_sin[:, : head_dim // 2].contiguous(),
            blocks=tuple(blocks),
        )


def check_corrector_pd_transfer(
    *, disaggregation_mode: str, transfer_backend: str
) -> None:
    if disaggregation_mode != "null" and transfer_backend not in (
        "mooncake",
        "nixl",
        "fake",
    ):
        raise ValueError(
            "A DFLASH transformer corrector under PD disaggregation needs the "
            f"mooncake or nixl transfer backend, got {transfer_backend!r}."
        )


class CorrectorContext:
    """The last window of projected target keys and values for each request."""

    def __init__(self, corrector: TransformerCorrector, *, pool, req_pool_rows: int):
        window = corrector.context_window
        kv_weight = corrector.blocks[0].cross_kv.weight
        self.ring = DFlashDraftKVRing(
            rows_per_req=window,
            req_to_token_rows=req_pool_rows,
            window_left=window - 1,
            dcp_size=1,
            dcp_rank=0,
            pool=pool,
            device=kv_weight.device,
        )
        self.offsets = torch.arange(-window, 0, device=kv_weight.device)
        mem_pool = pool.maybe_get_custom_mem_pool()
        with torch.cuda.use_mem_pool(mem_pool) if mem_pool else nullcontext():
            self.kv = kv_weight.new_zeros(
                (1 + req_pool_rows * window, len(corrector.blocks), kv_weight.shape[0])
            )

    def extend_locs(
        self,
        batch: "ScheduleBatch",
        positions: torch.Tensor,
        extend_lens: torch.Tensor,
        req_generation: torch.Tensor,
    ) -> torch.Tensor:
        self.ring.record_floors(batch.reqs, batch.prefix_lens, req_generation)
        return self.ring.extend_locs(
            req_pool_indices=batch.req_pool_indices,
            positions=positions,
            extend_lens=extend_lens,
            seq_ends=batch.seq_lens,
        )

    def transfer_rows(self, req_pool_idx: int, seq_len: int) -> np.ndarray:
        return self.ring.transfer_rows(req_pool_idx, seq_len)

    def reset_floor(self, req_pool_idx: int, seq_len: int) -> None:
        self.ring.reset_floor(req_pool_idx, seq_len)

    def buf_infos(self) -> tuple[list[int], list[int], list[int]]:
        return (
            [self.kv.data_ptr()],
            [self.kv.nbytes],
            [self.kv[0].nbytes],
        )

    def floor_buf_infos(self) -> tuple[list[int], list[int], list[int]]:
        return self.ring.floor_buf_infos()

    def verify_locs(
        self,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> torch.Tensor:
        if self._fused_verify_locs(req_pool_indices, positions, commit_lens):
            from sglang.kernels.ops.speculative.dflash_ring_locs import (
                dflash_ring_block_locs,
            )

            # One launch, bitwise equal to the ops below (fourteen launches).
            return dflash_ring_block_locs(
                req_pool_indices,
                positions.view(-1),
                block_size=positions.shape[1],
                rows_per_req=self.ring.rows_per_req,
                dcp_size=self.ring.dcp_size,
                commit_lens=commit_lens,
                span=self.ring.span,
            )
        steps = torch.arange(positions.shape[1], device=positions.device)
        # A block may be longer than the window. Only its last committed window
        # has unique ring addresses and will be visible to the next proposal.
        end = commit_lens[:, None]
        keep = (steps < end) & (steps >= end - self.ring.span)
        locs = self.ring.locs(req_pool_indices[:, None], positions)
        return torch.where(keep, locs, 0).flatten()

    def _fused_verify_locs(
        self,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> bool:
        # The kernel's ring is unpaged with a one-row sink (DFlashDraftKVRing.locs).
        return (
            positions.is_cuda
            and not self.ring.paged
            and self.ring.sink_rows == 1
            and positions.dim() == 2
            and positions.is_contiguous()
            and req_pool_indices.dim() == 1
            and commit_lens.dim() == 1
            and commit_lens.is_contiguous()
            and req_pool_indices.shape[0] == positions.shape[0] == commit_lens.shape[0]
        )

    def warm_verify_locs(self, max_bs: int, block_size: int) -> None:
        """Compile verify_locs' launch for every batch size before serving."""
        device = self.ring.min_pos.device
        req = torch.zeros(max_bs, dtype=torch.int64, device=device)
        positions = torch.zeros(max_bs, block_size, dtype=torch.int64, device=device)
        for len_dtype in (torch.int32, torch.int64):
            lens = torch.ones(max_bs, dtype=len_dtype, device=device)
            for bs in range(1, max_bs + 1):
                self.verify_locs(req[:bs], positions[:bs], lens[:bs])

    def write(self, locs: torch.Tensor, context_kv: torch.Tensor) -> None:
        self.kv[locs] = context_kv

    def gather(
        self,
        req_pool_indices: torch.Tensor,
        anchor_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = anchor_positions[:, None] + self.offsets
        valid = positions >= self.ring.min_pos[req_pool_indices, None]
        locs = self.ring.locs(req_pool_indices[:, None], positions)
        context = self.kv[locs].masked_fill_(~valid[:, :, None, None], 0)
        return context, valid


class CorrectorDraftSampler:
    """Corrector rollout over a draft block: eager, or captured in the draft graph."""

    def __init__(
        self,
        *,
        corrector: TransformerCorrector,
        context: CorrectorContext,
        embedding: Callable,
        lm_head: nn.Module,
        embed_proj: nn.Sequential,
        tp_group,
        vocab_size: int,
        block_size: int,
        num_unary_slots: int,
        candidate_pool_size: int,
        sampling_enabled: bool,
        sampling_params_table: "SamplingParamsTable",
        max_bs: int,
    ):
        self.corrector = corrector
        self.context = context
        self.token_inputs = corrector.token_table(embedding, vocab_size)
        if self.token_inputs.is_cuda:
            from sglang.kernels.ops.speculative.domino_pool_hip import (
                warm_domino_pool_coop_1row,
            )

            warm_domino_pool_coop_1row(self.token_inputs.device)
        self.lm_head = lm_head
        self.embed_proj = embed_proj
        self.tp_group = tp_group
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.num_unary_slots = num_unary_slots
        self.candidate_pool_size = candidate_pool_size
        self.sampling_enabled = sampling_enabled
        self.sampling_params_table = sampling_params_table
        self.max_bs = max_bs
        # Another implementation of the block's scores (corrector_unary_scores' contract, from
        # the draft hidden [batch * block_size, hidden]), set by a runtime before the draft
        # graph captures; it returns None for a batch it does not serve.
        self.pool_head: Optional[Callable] = None
        # Runtime override: draft hidden -> (hidden_part FP32, hidden_query BF16), or None.
        self.hidden_products: Optional[Callable] = None
        # capture_head_hook's stream and outputs; kept alive because captured graphs read them.
        self._side: Optional[torch.cuda.Stream] = None
        self._early: Optional[tuple] = None
        self._early_kept: dict = {}  # per captured batch size; a recapture replaces it
        device, slots = lm_head.weight.device, block_size - 1
        self._force_greedy = ForceGreedy(device)
        # Read by the worker after a replay; the address is baked into the graph.
        self.out = torch.empty((max_bs * slots,), dtype=torch.int64, device=device)
        # The sampled draw's inputs, staged before a replay, and its outputs.
        pool = candidate_pool_size if sampling_enabled else 0
        corrected = slots - num_unary_slots
        self.temperatures = torch.ones((max_bs,), dtype=torch.float32, device=device)
        self.greedy_mask = torch.ones((max_bs,), dtype=torch.bool, device=device)
        self.noise = torch.empty(
            (corrected, max_bs, pool), dtype=torch.float32, device=device
        )
        self.candidate_out = torch.empty(
            (max_bs, slots, pool), dtype=torch.int64, device=device
        )
        self.q_out = torch.empty(
            (max_bs, slots, pool), dtype=torch.float32, device=device
        )

    def prepare_step(self, *, bs: int, sampling_info) -> None:
        self._force_greedy.set(sampling_info.facts.all_greedy)

    def _resolve_rows(self, req_pool_indices, force_greedy, temperatures, greedy_mask):
        resolve_greedy_rows_by_slot(
            self.sampling_params_table,
            req_pool_indices,
            force_greedy=force_greedy,
            temperatures=temperatures,
            greedy_mask=greedy_mask,
        )

    def eager_sampling(
        self, *, bs: int, sampling_info, req_pool_indices: torch.Tensor
    ) -> Optional[CorrectorSampling]:
        """The sampling state of a block that runs outside the draft graph."""
        if not self.sampling_enabled:
            return None
        device = self.out.device
        temperatures = torch.empty((bs,), dtype=torch.float32, device=device)
        greedy_mask = torch.empty((bs,), dtype=torch.bool, device=device)
        self._force_greedy.set(sampling_info.facts.all_greedy)
        self._resolve_rows(
            req_pool_indices[:bs], self._force_greedy.flag, temperatures, greedy_mask
        )
        return CorrectorSampling(
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            noise=torch.empty(
                (
                    self.block_size - 1 - self.num_unary_slots,
                    bs,
                    self.candidate_pool_size,
                ),
                dtype=torch.float32,
                device=device,
            ),
        )

    def propose(
        self,
        *,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        in_cuda_graph: bool,
        sampling: Optional[CorrectorSampling] = None,
        out: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        early: Optional[tuple] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """[batch, block_size - 1] proposals for a draft block given token-major.

        With ``sampling``, also each slot's candidates and their q, both
        [batch, block_size - 1, K], for the accept. ``out`` holds the three
        outputs' destinations, written in place of new tensors.
        """
        tokens_out, candidates_out, q_out = out if out is not None else (None,) * 3
        bs = hidden_states.shape[0] // self.block_size
        hidden = hidden_states.view(bs, self.block_size, -1)[:, 1:]
        # A block's first position is its anchor's; ``early`` comes from capture_head_hook.
        ring = self.context.ring
        req_indices = req_pool_indices[:bs]
        anchor_positions = positions.view(bs, self.block_size)[:, 0]
        use_ring_direct = (
            early is None
            and hidden_states.is_cuda
            and current_arch().hip is not None
            and not ring.paged
            and ring.sink_rows == 1
            and ring.dcp_size == 1
            and ring.rows_per_req == self.corrector.context_window
        )
        if use_ring_direct:
            context_kv = context_mask = context_valid = None
        elif early is None:
            context_kv, context_mask = self.context.gather(
                req_pool_indices, positions.view(bs, self.block_size)[:, 0]
            )
            context_valid = None
        else:
            context_kv, context_mask, context_valid = early
        prepared, drawn = None, False
        pool = corrector_pool_size(
            num_corrected_slots=self.block_size - 1 - self.num_unary_slots,
            candidate_pool_size=self.candidate_pool_size,
            vocab_size=self.vocab_size,
        )
        # Over the whole vocabulary (no pool) the reference rollout runs: nothing to prepare.
        if not use_ring_direct and self.pool_head is not None and pool > 0:
            # The rollout kernel's inputs that do not depend on the pool, and the block's
            # draws, before the pool head: the rollout then follows the pool head's last
            # kernel directly and overlaps it (corrector_rollout's overlap_previous).
            if sampling is not None:
                sampling.noise.exponential_()
                drawn = True
            prepared = self.corrector.one_launch_inputs(
                hidden=hidden,
                anchors=input_ids.view(bs, self.block_size)[:, 0],
                context_kv=context_kv,
                context_mask=context_mask,
                token_inputs=self.token_inputs,
                embed_proj=self.embed_proj,
                num_unary_slots=self.num_unary_slots,
                pool=pool,
                sampling=sampling,
                context_valid=context_valid,
                hidden_products=self.hidden_products,
                hidden_rows=hidden_states,
            )
        scored = self.pool_head(hidden_states) if self.pool_head is not None else None
        overlap_previous = scored is not None
        if scored is None:
            scored = corrector_unary_scores(
                hidden,
                self.lm_head,
                tp_group=self.tp_group,
                vocab_size=self.vocab_size,
                num_unary_slots=self.num_unary_slots,
                candidate_pool_size=self.candidate_pool_size,
                in_cuda_graph=in_cuda_graph,
            )
        unary_picks, unary_scores, candidate_ids = scored
        if candidate_ids is None:
            sampling = None
        elif sampling is not None and not drawn:
            # Fresh draws for the block; inside the draft graph, fresh per replay.
            sampling.noise.exponential_()
        tokens, q_rows = self.corrector.propose(
            hidden=hidden,
            anchors=input_ids.view(bs, self.block_size)[:, 0],
            context_kv=context_kv,
            context_mask=context_mask,
            token_inputs=self.token_inputs,
            embed_proj=self.embed_proj,
            unary_picks=unary_picks,
            unary_scores=unary_scores,
            candidate_ids=candidate_ids,
            sampling=sampling,
            prepared=prepared,
            overlap_previous=overlap_previous,
            context_ring=self.context if use_ring_direct else None,
            req_pool_indices=req_indices if use_ring_direct else None,
            anchor_positions=anchor_positions if use_ring_direct else None,
            out=tokens_out,
            q_out=q_out if unary_picks.shape[1] == 0 else None,
        )
        if q_rows is None:
            return tokens, None, None
        num_unary_slots, pool = unary_picks.shape[1], q_rows.shape[-1]
        if num_unary_slots == 0:
            if candidates_out is not None:
                candidates_out.copy_(
                    candidate_ids[:, None, :].expand(-1, q_rows.shape[1], -1)
                )
                candidates = candidates_out
            else:
                candidates = candidate_ids[:, None, :].expand(-1, q_rows.shape[1], -1)
                if not in_cuda_graph:
                    candidates = candidates.contiguous()
            return tokens, candidates, q_rows
        # An uncorrected slot is a point mass on a pick that may sit outside the
        # pool: its row repeats the pick, with q = 1 on every copy.
        candidates = torch.cat(
            (
                unary_picks[:, :, None].expand(-1, -1, pool),
                candidate_ids[:, None, :].expand(-1, q_rows.shape[1], -1),
            ),
            dim=1,
            out=candidates_out,
        )
        q_rows = torch.cat(
            (q_rows.new_ones((bs, num_unary_slots, pool)), q_rows), dim=1, out=q_out
        )
        return tokens, candidates, q_rows

    def capture_head_hook(self, runner, forward_batch) -> None:
        """Draft graph head hook: gathers the corrector context on a side stream while the
        draft layers run; capture_hook joins it."""
        del runner
        if self._side is None:
            self._side = torch.cuda.Stream(device=self.out.device)
            logger.info(
                "DFLASH corrector: context gather on a side stream beside the draft layers"
            )
        self._side.wait_stream(torch.cuda.current_stream())
        bs = forward_batch.input_ids.shape[0] // self.block_size
        with torch.cuda.stream(self._side):
            anchor_positions = forward_batch.positions.view(bs, self.block_size)[:, 0]
            context_kv, valid = self.context.gather(
                forward_batch.req_pool_indices, anchor_positions
            )
            self._early = (context_kv, valid, valid.to(torch.uint8))
        self._early_kept[bs] = self._early

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        """Draft graph tail hook. The request slots and positions it reads are the
        graph's own input buffers, so a replay stages only the sampling parameters."""
        del runner, num_tokens
        early, self._early = self._early, None
        if early is not None:
            torch.cuda.current_stream().wait_stream(self._side)
        bs = out.hidden_states.shape[0] // self.block_size
        slots = self.block_size - 1
        sampling = None
        if self.sampling_enabled:
            self._resolve_rows(
                forward_batch.req_pool_indices[:bs],
                self._force_greedy.flag,
                self.temperatures[:bs],
                self.greedy_mask[:bs],
            )
            sampling = CorrectorSampling(
                temperatures=self.temperatures[:bs],
                greedy_mask=self.greedy_mask[:bs],
                noise=self.noise[:, :bs],
            )
        dests = (
            self.out[: bs * slots].view(bs, slots),
            self.candidate_out[:bs],
            self.q_out[:bs],
        )
        tokens, candidates, q_rows = self.propose(
            hidden_states=out.hidden_states,
            input_ids=forward_batch.input_ids,
            req_pool_indices=forward_batch.req_pool_indices,
            positions=forward_batch.positions,
            in_cuda_graph=True,
            sampling=sampling,
            early=early,
            out=dests,
        )
        # The single-launch backend can return storage of its own.
        if tokens is not dests[0]:
            dests[0].copy_(tokens)
        if q_rows is not None:
            if candidates is not dests[1]:
                dests[1].copy_(candidates)
            if q_rows is not dests[2]:
                dests[2].copy_(q_rows)
