from abc import ABC, abstractmethod
from typing import Any, Sequence

import torch


class LinearAttnKernelBase(ABC):
    """Abstract base class for linear attention kernel implementations.

    Each concrete implementation wraps a specific kernel (Triton, CuTe DSL, etc.)
    and provides decode/extend/target_verify methods with a unified interface.
    """

    uses_state_checkpoints: bool = False
    # target_verify() writes verify scratch at the rows it is given, whose rows
    # may sit a whole request entry apart (request-unit verify scratch).
    supports_request_scratch: bool = False
    # Left as it is under request-unit verify scratch: the boot check neither
    # refuses nor replaces it (its writes there are not yet handled).
    request_scratch_out_of_scope: bool = False
    # extend() reads query_start_loc_i64, an int64 copy built once per forward.
    wants_int64_query_start_loc: bool = False
    supports_fused_chain_verify: bool = False
    # Opt in only when target-verify kernels honor non-unit token strides.
    supports_strided_target_verify_qkv: bool = False

    # True when extend() computes the gates itself, so the caller may pass
    # g/beta as None and skip the separate gating launch.
    defers_prefill_gates: bool = False

    # True when breakable prefill graphs should capture extend() without being asked: it is
    # not slower there than at an eager break, at any size.
    prefers_prefill_graph: bool = False

    # True when extend() honors the fp32 track snapshot (track_state /
    # track_chunk_idx), natively or by routing tracked batches to a kernel
    # that does. KDAAttnBackend asserts this before allocating the snapshot
    # buffer: a kernel that silently ignores those arguments leaves the buffer
    # unwritten and corrupts prefix-cache restores. Kernels that reject
    # tracked batches loudly (NotImplementedError) keep the default False.
    supports_track_state_snapshot: bool = False

    # True when extend() reads and writes each slot's recurrent state at the
    # pool's own slot pitch, so an envelope-strided pool needs no packed copy.
    extend_honors_slot_pitch: bool = False

    def build_prefill_metadata(
        self, seq_lens_cpu: Sequence[int], *, cu_seqlens: torch.Tensor
    ) -> Any:
        """What extend() takes as ``prefill_metadata`` in every layer of one eager
        forward, built from the host's sequence lengths; None if it takes nothing."""
        return None

    @abstractmethod
    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor: ...

    @abstractmethod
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
        **kwargs,
    ) -> tuple: ...

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support target_verify"
        )
