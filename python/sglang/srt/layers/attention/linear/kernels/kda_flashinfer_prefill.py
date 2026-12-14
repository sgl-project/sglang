"""FlashInfer 0.7 CuTe DSL KDA prefill with radix-cache checkpoints."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.kda_input_pack import contiguous_kda_inputs
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def build_flashinfer_kda_checkpoint_plan(
    forward_batch: ForwardBatch,
    metadata: ForwardMetadata,
    device: torch.device,
    chunk_size: int,
) -> None:
    """Plan scheduler-generated tracked boundaries, asserting their validity.

    Host track metadata follows build_prefill_track_plan's unaligned-row order.
    """
    extend_lens = forward_batch.extend_seq_lens_cpu
    track_lens = forward_batch.mamba_track_seqlens_cpu
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    track_mask = forward_batch.mamba_prefill_track_mask_cpu

    checkpoint_counts = [length // chunk_size for length in extend_lens]
    checkpoint_starts = list(accumulate(checkpoint_counts, initial=0))
    # NOTE(kpham-sgl): FlashInfer GDN writes all periodic checkpoints for SGLang
    # to select from; FlashInfer KDA writes only mapped destinations (-1 skips).
    checkpoint_destinations = [-1] * checkpoint_starts[-1]
    num_tracked_checkpoints = 0
    for row, tracked in enumerate(track_mask):
        if not tracked:
            continue
        relative_track_len = track_lens[row] - prefix_lens[row]
        if relative_track_len % chunk_size == 0:
            continue
        completed_chunks = relative_track_len // chunk_size
        assert 0 < completed_chunks <= checkpoint_counts[row], (
            f"Invalid KDA checkpoint metadata: row={row}, "
            f"relative_track_len={relative_track_len}, extend_len={extend_lens[row]}, "
            f"chunk_size={chunk_size}"
        )
        checkpoint_destinations[checkpoint_starts[row] + completed_chunks - 1] = (
            num_tracked_checkpoints
        )
        num_tracked_checkpoints += 1

    assert num_tracked_checkpoints == metadata.track_ssm_h_batch_src.numel(), (
        "KDA checkpoint rows disagree with the prefill tracking metadata"
    )
    metadata.state_checkpoint_cu_starts = torch.tensor(
        checkpoint_starts, dtype=torch.int64, pin_memory=True
    ).to(device, non_blocking=True)
    metadata.num_state_checkpoints = num_tracked_checkpoints
    metadata.state_checkpoint_every_n_tokens = chunk_size
    metadata.state_checkpoint_indices = torch.tensor(
        checkpoint_destinations, dtype=torch.int32, pin_memory=True
    ).to(device, non_blocking=True)


def flashinfer_kda_min_engine_seqs(num_heads: int, device: torch.device) -> int:
    # FlashInfer 0.7.2 selects decomp while nseq * 2 * heads <= SM count.
    # Eager and BCG pad independently to this shared occupancy contract.
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    return sm_count // (2 * num_heads) + 1


class FlashInferKDAPrefillKernel(LinearAttnKernelBase):
    """Execute KDA prefill; FlashInfer validates the tensor contract."""

    uses_state_checkpoints = True
    # FlashInfer memoizes cu_seqlens host contents on tensor identity, but casts an
    # int32 one to a new int64 tensor per call; one int64 tensor per forward hits it.
    wants_int64_query_start_loc = True
    supports_track_state_snapshot = True
    supports_safe_gate = True

    def __init__(self):
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
            raise ValueError("FlashInfer KDA prefill requires SM100, SM103 or SM107")
        from flashinfer import kda

        self._recurrent_kda = kda.recurrent_kda
        # Older FlashInfer installations retain the eager BCG break.
        self.prefill_graph_wrapper_cls = getattr(
            kda, "RecurrentKDAPrefillWrapper", None
        )

    def decode(self, *args, **kwargs):
        raise NotImplementedError("FlashInferKDAPrefillKernel is prefill-only")

    def prewarm_extend(
        self,
        *,
        lower_bound: float,
        state_dtype: torch.dtype,
        enable_checkpoints: bool,
        device: torch.device,
    ) -> None:
        # Head count, token count and checkpoint interval are runtime inputs.
        num_heads, head_dim = 8, 128
        checkpoint_interval = 32
        num_tokens = checkpoint_interval + 1
        q = torch.zeros(
            (1, num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        # Eager extend routes its empty padding rows to slot 0.
        state = q.new_zeros((2, num_heads, head_dim, head_dim), dtype=state_dtype)
        inputs = dict(
            q=q,
            k=q,
            v=q,
            g=q,
            beta=q.new_zeros((1, num_tokens, num_heads)),
            ssm_states=state,
            cache_indices=torch.tensor([1], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor(
                [0, num_tokens], dtype=torch.int64, device=device
            ),
            A_log=q.new_zeros(num_heads, dtype=torch.float32),
            dt_bias=q.new_zeros(num_heads * head_dim, dtype=torch.float32),
            lower_bound=lower_bound,
        )
        self.extend(**inputs)
        if enable_checkpoints:
            self.extend(
                **inputs,
                return_intermediate_states=True,
                track_state=state.new_empty((1, *state.shape[1:]), dtype=torch.float32),
                track_ssm_h_batch_src=torch.zeros(1, dtype=torch.long, device=device),
                state_checkpoint_cu_starts=torch.tensor(
                    [0, 1], dtype=torch.int64, device=device
                ),
                num_state_checkpoints=1,
                state_checkpoint_every_n_tokens=checkpoint_interval,
                state_checkpoint_indices=torch.zeros(
                    1, dtype=torch.int32, device=device
                ),
            )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        query_start_loc_i64: Optional[torch.Tensor] = None,
        forward_metadata: Optional[ForwardMetadata] = None,
        return_intermediate_states: bool = False,
        state_checkpoint_cu_starts: Optional[torch.Tensor] = None,
        num_state_checkpoints: int = 0,
        state_checkpoint_every_n_tokens: int = 0,
        state_checkpoint_indices: Optional[torch.Tensor] = None,
        track_ssm_h_batch_src: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        needs_checkpoint = (
            return_intermediate_states and kwargs.get("track_state") is not None
        )
        checkpoints = (
            ssm_states.new_empty((num_state_checkpoints, *ssm_states.shape[1:]))
            if needs_checkpoint
            else None
        )
        num_tokens = q.shape[1]
        if (
            forward_metadata is not None
            and forward_metadata.flashinfer_kda_cu_seqlens is not None
        ):
            cu_seqlens = forward_metadata.flashinfer_kda_cu_seqlens
            cache_indices = forward_metadata.flashinfer_kda_cache_indices
            state_checkpoint_cu_starts = (
                forward_metadata.flashinfer_kda_checkpoint_cu_starts
            )
        else:
            cu_seqlens = (
                query_start_loc if query_start_loc_i64 is None else query_start_loc_i64
            )
            nseq = cu_seqlens.numel() - 1
            route_seqs = max(
                nseq,
                min(num_tokens, flashinfer_kda_min_engine_seqs(q.shape[2], q.device)),
            )
            if route_seqs > nseq:
                cu_seqlens = torch.cat(
                    (cu_seqlens, cu_seqlens[-1:].expand(route_seqs - nseq))
                )
                # Empty route rows use SGLang's reserved dummy write sink, slot 0.
                cache_indices = torch.cat(
                    (cache_indices, cache_indices.new_zeros(route_seqs - nseq))
                )
                if state_checkpoint_cu_starts is not None:
                    state_checkpoint_cu_starts = torch.cat(
                        (
                            state_checkpoint_cu_starts,
                            state_checkpoint_cu_starts[-1:].expand(route_seqs - nseq),
                        )
                    )
            cu_seqlens = cu_seqlens.to(torch.int64)
            cache_indices = cache_indices.to(torch.int32)
            if forward_metadata is not None:
                forward_metadata.flashinfer_kda_cu_seqlens = cu_seqlens
                forward_metadata.flashinfer_kda_cache_indices = cache_indices
                forward_metadata.flashinfer_kda_checkpoint_cu_starts = (
                    state_checkpoint_cu_starts
                )
        route_seqs = cu_seqlens.numel() - 1
        q, k, v, g, beta = contiguous_kda_inputs(
            q, k, v, g[:, :num_tokens], beta[:, :num_tokens]
        )
        if num_tokens <= route_seqs:
            # Plain prefill requires T > route_seqs; this token is outside every row.
            q, k, v, g, beta = (
                torch.nn.functional.pad(x, (0, 0) * (x.ndim - 2) + (0, 1))
                for x in (q, k, v, g, beta)
            )
        result = self._recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log.reshape(-1).float().contiguous(),
            # FlashInfer's grouped-CTA recurrent kernel (extends with a cached prefix)
            # indexes dt_bias as a flat [H*K] tensor and asserts a unit leading stride.
            dt_bias=dt_bias.reshape(-1).float().contiguous(),
            initial_state=ssm_states,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=cache_indices,
            beta_is_logit=True,
            state_checkpoints=checkpoints,
            checkpoint_cu_starts=(
                state_checkpoint_cu_starts if needs_checkpoint else None
            ),
            checkpoint_state_indices=(
                state_checkpoint_indices if needs_checkpoint else None
            ),
            checkpoint_every_n_tokens=(
                state_checkpoint_every_n_tokens if needs_checkpoint else 0
            ),
            backend="cute-dsl",
        )
        if needs_checkpoint:
            kwargs["track_state"][track_ssm_h_batch_src] = checkpoints.float()
        output = result[0][:, :num_tokens]
        return (output, None) if return_intermediate_states else output
