# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.managers.forward_context import request_allows

# gate * sigmoid(alpha * gate) * (up + 1), gate clamped above and up both ways;
# swiglu_no_interleaved_with_alpha_and_limit in the Triton runner.
SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0

# The reference router L1-normalizes with this epsilon. sglang's single-head
# router uses 1e-20, which is a visible difference at bf16 score magnitudes.
ROUTE_NORM_EPS = 1e-12

# moe_align_block_size runs 1024 threads and writes prefix[num_experts], so more
# than this takes an illegal memory access. Experts run in head chunks that fit.
MAX_KERNEL_EXPERTS = 1023


def _tensor_key(t):
    # Inference tensors carry no version counter (and cannot be mutated in place).
    try:
        version = t._version
    except RuntimeError:
        version = 0
    return (t.data_ptr(), version, tuple(t.shape))


class DerivedWeight:
    """A weight derived from parameters, owned by the module that uses it.

    Rebuilt whenever a source parameter's storage or version changes (reload,
    offload round trip, in-place update), so it can never outlive its source.
    """

    def __init__(self) -> None:
        self._key = None
        self._value = None

    def get(self, build, *sources):
        key = tuple(_tensor_key(t) for t in sources)
        if key != self._key:
            self._value = build()
            self._key = key
        return self._value


class Magi2MultiHeadRouter(nn.Module):
    """``gate`` is ``[num_heads * num_experts, head_dim]``; returned ids are flattened global ids."""

    def __init__(
        self,
        *,
        num_heads: int,
        num_experts: int,
        head_dim: int,
        top_k: int,
        route_scale: float,
        score_func: str = "sigmoid",
        route_norm: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.head_dim = head_dim
        self.top_k = top_k
        self.route_scale = route_scale
        self.score_func = score_func
        self.route_norm = route_norm

        self.gate = nn.Parameter(
            torch.empty(num_heads * num_experts, head_dim, dtype=torch.float32)
        )
        # Aux-loss-free balancing: steers selection only, never the returned weights.
        self.register_buffer(
            "expert_bias",
            torch.zeros(num_heads * num_experts, dtype=torch.float32),
            persistent=True,
        )
        # bf16x3 split of the fp32 gate for the fused CUDA router.
        self._gate_bf16x3 = DerivedWeight()

    def route_ranked(self, tokens: torch.Tensor):
        """Fused CUDA routing that also histograms the experts for the grouped
        GEMMs: ``(ids int32, weights, ranks, counts)``, or None where it does not
        apply. The gate GEMM runs at fp32 precision on bf16x3 terms."""
        if not (
            tokens.is_cuda
            and tokens.dtype == torch.bfloat16
            and self.score_func == "sigmoid"
        ):
            return None
        from sglang.kernels.ops.diffusion import magi2_route_tokens, magi2_split_bf16x3

        gate3 = self._gate_bf16x3.get(lambda: magi2_split_bf16x3(self.gate), self.gate)
        return magi2_route_tokens(
            tokens,
            gate3,
            self.expert_bias,
            self.top_k,
            self.route_scale,
            self.route_norm,
            ROUTE_NORM_EPS,
            torch.int32,
            with_ranks=True,
        )

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows are token-major so a later view collapses the head axis back into the hidden axis."""
        num_tokens = tokens.shape[0]
        heads, experts = self.num_heads, self.num_experts

        with torch.amp.autocast(tokens.device.type, enabled=False):
            per_head = tokens.float().transpose(0, 1)
            gate = self.gate.view(heads, experts, self.head_dim).transpose(1, 2)
            logits = torch.bmm(per_head, gate.float())

        scores = (
            F.softmax(logits, dim=-1)
            if self.score_func == "softmax"
            else logits.sigmoid()
        )

        biased = scores + self.expert_bias.view(heads, 1, experts)
        topk_ids = torch.topk(biased, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(-1, topk_ids)
        if self.route_norm and self.top_k > 1:
            topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
        topk_weights = topk_weights * self.route_scale

        head_offset = (
            torch.arange(heads, device=tokens.device, dtype=topk_ids.dtype) * experts
        )
        topk_ids = topk_ids + head_offset.view(heads, 1, 1)

        topk_ids = topk_ids.transpose(0, 1).reshape(num_tokens * heads, self.top_k)
        topk_weights = topk_weights.transpose(0, 1).reshape(
            num_tokens * heads, self.top_k
        )
        return topk_ids, topk_weights


class Magi2MultiHeadExperts(nn.Module):
    """Weight layout follows sglang's grouped-expert convention, gate half first, so ``fused_experts`` runs unmodified."""

    def __init__(
        self,
        *,
        num_heads: int,
        num_experts_per_head: int,
        head_dim: int,
        intermediate_size: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_experts_per_head = num_experts_per_head
        self.num_local_experts = num_heads * num_experts_per_head
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        if num_experts_per_head > MAX_KERNEL_EXPERTS:
            raise ValueError(
                f"num_experts_per_head ({num_experts_per_head}) exceeds the "
                f"{MAX_KERNEL_EXPERTS}-expert kernel limit even for one head"
            )
        # Balanced, not greedily filled: 4 heads at a 3-head limit run as 2 + 2.
        max_heads = MAX_KERNEL_EXPERTS // num_experts_per_head
        num_calls = -(-num_heads // max_heads)
        self.heads_per_call = -(-num_heads // num_calls)

        self.w13_weight = nn.Parameter(
            torch.empty(self.num_local_experts, 2 * intermediate_size, head_dim)
        )
        self.w2 = nn.Parameter(
            torch.empty(self.num_local_experts, head_dim, intermediate_size)
        )

    def _run_heads(
        self,
        tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        num_experts: int,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            fused_experts,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        topk_output = StandardTopKOutput(
            # The kernel indexes both flat,
            # and a one-head slice of the token-major rows reshapes to a strided view.
            topk_weights=topk_weights.float().contiguous(),
            topk_ids=topk_ids.to(torch.int32).contiguous(),
            router_logits=torch.empty(0, device=tokens.device),
        )
        runner_config = MoeRunnerConfig(
            # Equal counts: ids are already rank-local, so the kernel's expert
            # filter has nothing to drop.
            num_experts=num_experts,
            num_local_experts=num_experts,
            hidden_size=self.head_dim,
            intermediate_size_per_partition=self.intermediate_size,
            top_k=topk_ids.shape[-1],
            activation="silu",
            is_gated=True,
            inplace=False,
            apply_router_weight_on_input=False,
            # The router already applied route_scale; setting this double-applies it.
            routed_scaling_factor=None,
            # w13_weight interleaves gate and up rows for the fused epilogue.
            gate_up_interleaved=True,
            gemm1_alpha=SWIGLU7_ALPHA,
            gemm1_clamp_limit=SWIGLU7_LIMIT,
        )
        return fused_experts(
            tokens.contiguous().bfloat16(),
            w13.bfloat16(),
            w2.bfloat16(),
            topk_output,
            runner_config,
            fuse_swiglu_interleaved=True,
        ).type_as(tokens)

    # Opaque to dynamo: autotuning these GEMMs asks more shared memory than sm90
    # has, so a compiled region containing them fails to build.
    @torch._dynamo.disable()
    def forward(
        self,
        tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.num_heads <= self.heads_per_call:
            return self._run_heads(
                tokens,
                topk_ids,
                topk_weights,
                self.w13_weight,
                self.w2,
                self.num_local_experts,
            )

        num_tokens = tokens.shape[0] // self.num_heads
        tokens_3d = tokens.view(num_tokens, self.num_heads, self.head_dim)
        ids_3d = topk_ids.view(num_tokens, self.num_heads, -1)
        weights_3d = topk_weights.view(num_tokens, self.num_heads, -1)
        out = torch.empty_like(tokens_3d)
        for start in range(0, self.num_heads, self.heads_per_call):
            stop = min(start + self.heads_per_call, self.num_heads)
            out[:, start:stop] = self.run_heads(
                tokens_3d=tokens_3d,
                ids_3d=ids_3d,
                weights_3d=weights_3d,
                start=start,
                stop=stop,
            )
        return out.reshape(-1, self.head_dim)

    def forward_ranked(self, tokens, topk_ids, topk_weights, ranks, counts):
        """All local heads in one call on ids from ``route_ranked``: its histogram
        replaces the align sort, so there is no expert-count limit and no head
        chunking."""
        from sglang.kernels.ops.diffusion import magi2_moe_bf16_ranked

        return magi2_moe_bf16_ranked(
            tokens.contiguous().bfloat16(),
            topk_ids,
            ranks,
            counts,
            topk_weights,
            self.w13_weight.bfloat16(),
            self.w2.bfloat16(),
            SWIGLU7_ALPHA,
            SWIGLU7_LIMIT,
        ).type_as(tokens)

    def run_heads(
        self,
        *,
        tokens_3d: torch.Tensor,
        ids_3d: torch.Tensor,
        weights_3d: torch.Tensor,
        start: int,
        stop: int,
    ) -> torch.Tensor:
        """Heads ``[start, stop)`` of token-major ``[num_tokens, num_heads, *]`` inputs, inside one kernel call's chunk."""
        from sglang.srt.layers.moe.moe_runner.triton_utils import (
            override_config_lookup,
        )

        chunk_start = start - start % self.heads_per_call
        chunk_stop = min(chunk_start + self.heads_per_call, self.num_heads)
        if stop > chunk_stop:
            raise ValueError(
                f"heads [{start}, {stop}) straddle the kernel call that ends at "
                f"head {chunk_stop}"
            )
        per_head = self.num_experts_per_head
        top_k = ids_3d.shape[-1]
        # Experts and row count of the whole chunk, even for part of its heads:
        # a different tile configuration would sum the GEMMs in another order.
        with override_config_lookup(
            num_tokens=tokens_3d.shape[0] * (chunk_stop - chunk_start), top_k=top_k
        ):
            out = self._run_heads(
                # Rows are token-major, so a head slice is dim 1;
                # expert rows are head-major, so the same slice is a row range.
                tokens=tokens_3d[:, start:stop].reshape(-1, self.head_dim),
                # Ids carry the head offset, so rebase them onto the weight slice.
                topk_ids=ids_3d[:, start:stop].reshape(-1, top_k)
                - chunk_start * per_head,
                topk_weights=weights_3d[:, start:stop].reshape(-1, top_k),
                w13=self.w13_weight[chunk_start * per_head : chunk_stop * per_head],
                w2=self.w2[chunk_start * per_head : chunk_stop * per_head],
                num_experts=(chunk_stop - chunk_start) * per_head,
            )
        return out.view(tokens_3d.shape[0], stop - start, self.head_dim)


class Magi2MultiHeadMoE(nn.Module):
    """A rank owns a contiguous run of whole heads, keeping top-k rank-local so no expert score crosses a rank."""

    def __init__(
        self,
        *,
        num_heads: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        route_scale: float,
        score_func: str = "sigmoid",
        route_norm: bool = True,
        ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError(
                f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}"
            )

        self.ep_group = ep_group
        self.ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
        self.ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)

        if num_heads % self.ep_size:
            raise ValueError(
                f"num_heads {num_heads} must be divisible by ep_size "
                f"{self.ep_size}; a rank owns whole heads"
            )

        self.num_heads = num_heads
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.local_num_heads = num_heads // self.ep_size
        self.pipelined = self.ep_size > 1 and envs.SGLANG_DIFFUSION_MAGI2_MOE_PIPELINE

        self.router = Magi2MultiHeadRouter(
            num_heads=self.local_num_heads,
            num_experts=num_experts,
            head_dim=self.head_dim,
            top_k=top_k,
            route_scale=route_scale,
            score_func=score_func,
            route_norm=route_norm,
        )
        self.experts = Magi2MultiHeadExperts(
            num_heads=self.local_num_heads,
            num_experts_per_head=num_experts,
            head_dim=self.head_dim,
            intermediate_size=intermediate_size,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        owned, landing = self.dispatch(hidden_states)
        return self.collect(owned=owned, landing=landing)

    # Opaque to dynamo, like the experts: the router histogram is an atomic side
    # output consumed by the expert sort.
    @torch._dynamo.disable()
    def _ranked_moe(
        self, owned: torch.Tensor, flat: torch.Tensor
    ) -> torch.Tensor | None:
        """Fused routing and grouped expert GEMMs, or None for the unfused path.
        Same math in bf16 with fp32 accumulation, but not the summation order of
        ``fused_experts``, so only requests that allow lossless run it."""
        if not (owned.is_cuda and request_allows("lossless")):
            return None
        from sglang.kernels.ops.diffusion import magi2_moe_ranked_supported

        if not magi2_moe_ranked_supported(
            owned.device, self.head_dim, self.experts.intermediate_size
        ):
            return None
        routed = self.router.route_ranked(owned)
        if routed is None:
            return None
        return self.experts.forward_ranked(flat, *routed)

    def dispatch(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, dist.Work | None]:
        """Trade the sequence shard for a head shard, giving ``[num_tokens * ep_size, local_num_heads, head_dim]``;
        pipelined, it is still in flight on return and ``collect`` takes its handle."""
        heads = hidden_states.view(-1, self.num_heads, self.head_dim)
        if self.ep_size == 1:
            return heads, None

        num_tokens = heads.shape[0]
        # Rank must lead: all_to_all_single splits on the leading axis.
        send = (
            heads.view(num_tokens, self.ep_size, self.local_num_heads, self.head_dim)
            .transpose(0, 1)
            .contiguous()
        )
        recv = torch.empty_like(send)
        # Routing runs on the owning rank, so no routing result feeds this exchange,
        # and the caller's own work can run under it.
        landing = dist.all_to_all_single(
            recv, send, group=self.ep_group, async_op=self.pipelined
        )
        # recv[s] holds rank s's tokens for the heads this rank owns.
        owned = recv.view(
            self.ep_size * num_tokens, self.local_num_heads, self.head_dim
        )
        return owned, landing

    def collect(self, owned: torch.Tensor, landing: dist.Work | None) -> torch.Tensor:
        """Route and run the heads ``dispatch`` gathered, and return every token's heads to its rank."""
        if landing is not None:
            self._wait(landing)
        flat = owned.reshape(-1, self.head_dim)
        out = self._ranked_moe(owned, flat)
        if out is None:
            topk_ids, topk_weights = self.router(owned)
            # The fused call runs every head at once,
            # so only the unfused experts can return one head while the next one runs.
            if self.pipelined:
                return self._run_and_scatter_pipelined(
                    owned=owned, topk_ids=topk_ids, topk_weights=topk_weights
                )
            out = self.experts(flat, topk_ids, topk_weights)
        out = out.view(owned.shape[0], self.local_num_heads, self.head_dim)
        return self._scatter_owned_heads(out, num_tokens=owned.shape[0] // self.ep_size)

    @staticmethod
    @torch._dynamo.disable()
    def _wait(exchange: dist.Work) -> None:
        exchange.wait()

    @torch._dynamo.disable()
    def _run_and_scatter_pipelined(
        self,
        *,
        owned: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """One return exchange per head, each travelling under the next head's GEMMs."""
        total = owned.shape[0]
        num_tokens = total // self.ep_size
        ids_3d = topk_ids.view(total, self.local_num_heads, -1)
        weights_3d = topk_weights.view(total, self.local_num_heads, -1)
        # [head, owning rank, token, head_dim]
        returned = torch.empty(
            (self.local_num_heads, self.ep_size, num_tokens, self.head_dim),
            dtype=owned.dtype,
            device=owned.device,
        )
        exchanges = []
        for head in range(self.local_num_heads):
            out = self.experts.run_heads(
                tokens_3d=owned,
                ids_3d=ids_3d,
                weights_3d=weights_3d,
                start=head,
                stop=head + 1,
            )
            exchanges.append(
                dist.all_to_all_single(
                    returned[head],
                    out.view(self.ep_size, num_tokens, self.head_dim),
                    group=self.ep_group,
                    async_op=True,
                )
            )
        for exchange in exchanges:
            exchange.wait()
        # Ranks own heads in ascending order,
        # so [token, rank, head] flattens to head order 0..H-1.
        return returned.permute(2, 1, 0, 3).reshape(num_tokens, self.hidden_size)

    def _scatter_owned_heads(
        self, out: torch.Tensor, *, num_tokens: int
    ) -> torch.Tensor:
        if self.ep_size == 1:
            return out.reshape(num_tokens, self.hidden_size)

        send = out.view(
            self.ep_size, num_tokens, self.local_num_heads, self.head_dim
        ).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.ep_group)
        # recv[s] is rank s's heads for this rank's tokens; ranks own heads in
        # ascending order, so stacking restores head order 0..H-1.
        return recv.transpose(0, 1).contiguous().reshape(num_tokens, self.hidden_size)
