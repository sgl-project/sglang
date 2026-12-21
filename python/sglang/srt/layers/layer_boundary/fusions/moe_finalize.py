"""Deferred MoE finalize handoff shared by boundary providers."""

from __future__ import annotations

from typing import Callable

import torch

from sglang.srt.layers.layer_boundary.output import DeferredFinalize


class MoeDeferredFinalize(DeferredFinalize, frozen=True):
    """Unfinalized routed output plus the optional shared contribution.

    Supports two deferred payload layouts:
    - Indexed-permuted (FlashInfer TRT-LLM ``FinalizeSum``): ``routed_output``
      has shape ``[num_permuted_rows, H]`` with ``expert_weights [M, K]`` and
      ``permuted_indices [M, K]``.
    - Pre-weighted top-k (Triton ``TopKSum``): ``routed_output`` has shape
      ``[M, K, H]`` with ``expert_weights=None``, ``permuted_indices=None``,
      and ``routed_scaling_factor`` applied after the FP32 expert sum.

    The next layer's fused finalize + AR + add + norm takes it; ``finish`` is
    the MoE's own unfused tail, for any other reader."""

    routed_output: torch.Tensor
    expert_weights: torch.Tensor | None
    permuted_indices: torch.Tensor | None
    gated_shared_output: torch.Tensor | None
    m: int
    finish: Callable[[], torch.Tensor]
    routed_scaling_factor: float = 1.0

    @property
    def is_topk_sum(self) -> bool:
        return self.expert_weights is None and self.permuted_indices is None

    def complete(self) -> torch.Tensor:
        return self.finish()

    @classmethod
    def from_flashinfer(
        cls,
        deferred_output,
        *,
        gated_shared_output: torch.Tensor | None,
        m: int,
        reduce: Callable[[torch.Tensor], torch.Tensor],
    ) -> MoeDeferredFinalize:
        """``reduce`` is the MoE's own sum of its finalized output."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            finalize_flashinfer_trtllm_deferred_output,
        )

        top_k = int(deferred_output.top_k)
        return cls(
            routed_output=deferred_output.gemm2_out.view(
                -1, deferred_output.gemm2_out.shape[-1]
            ),
            expert_weights=deferred_output.expert_weights.view(-1, top_k)[:m],
            permuted_indices=deferred_output.expanded_idx_to_permuted_idx.view(
                -1, top_k
            )[:m],
            gated_shared_output=gated_shared_output,
            m=int(m),
            finish=lambda: reduce(
                finalize_flashinfer_trtllm_deferred_output(
                    deferred_output, gated_shared_output
                )
            ),
        )

    @classmethod
    def from_topk_sum(
        cls,
        partial: torch.Tensor,
        *,
        routed_scaling_factor: float | None = 1.0,
        shared_output: torch.Tensor | None = None,
        reduce: Callable[[torch.Tensor], torch.Tensor],
    ) -> MoeDeferredFinalize:
        """Build a TopKSum handoff from routing-weighted ``[M, K, H]`` expert
        outputs. ``reduce`` is the MoE's own sum of its finalized output."""
        scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)

        def _finish() -> torch.Tensor:
            if partial.shape[0] == 0:
                combined = partial.new_empty((0, partial.shape[2]))
            elif partial.is_cuda:
                from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
                    moe_combine_topk,
                )

                out = torch.empty(
                    (partial.shape[0], partial.shape[2]),
                    device=partial.device,
                    dtype=partial.dtype,
                )
                combined = moe_combine_topk(
                    intermediate_cache3=partial,
                    out_hidden_states=out,
                    routed_scaling_factor=scale,
                    no_combine=False,
                    use_fused_moe_sum_all_reduce=False,
                    _use_intermediate=True,
                )
            else:
                combined = (partial.float().sum(dim=1) * scale).to(partial.dtype)
            if shared_output is not None:
                combined = combined + shared_output
            return reduce(combined)

        return cls(
            routed_output=partial,
            expert_weights=None,
            permuted_indices=None,
            gated_shared_output=shared_output,
            m=int(partial.shape[0]),
            finish=_finish,
            routed_scaling_factor=scale,
        )
