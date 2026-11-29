"""Speculative target-verify extension of the GDN linear-attention backend.

A speculative algorithm can replace the two state updates of a target verify
with its own kernels (for example kernels for its own draft layout): the
causal conv1d and the gated delta recurrence. Its
``create_linear_attn_verify_extension(state)`` returns a
``LinearAttnVerifyExtension`` for the backend's ``LinearAttnStateLayout``, or
None to keep the backend's kernels.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention


@dataclasses.dataclass(frozen=True)
class LinearAttnStateLayout:
    """The backend's linear-attention state, as an extension sees it."""

    # Conv state width (conv kernel size - 1) and dtype.
    conv_state_len: int
    conv_dtype: torch.dtype
    # Recurrent state dtype and value heads per rank.
    ssm_dtype: torch.dtype
    num_v_heads: int
    # Per-step state snapshots (intermediate_ssm), which the post-verify
    # commit reads, and their shape: (layers, rows, steps, heads, value_dim,
    # key_dim).
    has_state_snapshots: bool
    device: torch.device
    snapshot_shape: tuple[int, ...] = ()
    # Whether ``commit_state`` may commit the accepted state in place of the
    # snapshots: only where nothing else reads them.
    can_commit_state: bool = False


@dataclasses.dataclass(frozen=True)
class LinearAttnVerifyLayout:
    """The draft layout of a target verify with tree links."""

    # [bs, width] tree links, -1 where absent.
    next_token: torch.Tensor
    next_sibling: torch.Tensor
    parent_token: torch.Tensor
    # [bs] state slots and [bs + 1] query starts.
    cache_indices: torch.Tensor
    query_start_loc: torch.Tensor
    width: int


class LinearAttnVerifyExtension:
    """One instance serves the backend for its lifetime. Every method defaults
    to "not handled": the backend then runs its own kernels."""

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        """After the backend sized its CUDA-graph buffers (same arguments)."""

    def begin_forward(
        self, layout: Optional[LinearAttnVerifyLayout], *, in_graph: bool
    ) -> None:
        """After the backend built the metadata of a forward: ``layout`` for
        a target verify with tree links, else None. ``in_graph``: the call is
        recorded into a CUDA graph and runs again on every replay."""

    def reads_strided_inputs(self) -> bool:
        """Whether the current forward's ``conv_update`` and
        ``recurrent_update`` take token-strided views of the input projection
        and of the conv output instead of split copies."""
        return False

    def conv_update(
        self,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        *,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
        intermediate_conv_window: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Target-verify conv1d over ``mixed_qkv``, ``(batch, dim, width)``:
        the conv output in the same layout, or None."""
        return None

    def recurrent_update(
        self,
        layer: RadixLinearAttention,
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Target-verify recurrence: the attention output, or None. It writes
        the per-token states into ``intermediate_states`` like the backend's
        kernel, unless ``commit_state`` commits them."""
        return None

    def commit_state(
        self,
        state: torch.Tensor,
        state_indices: torch.Tensor,
        record_indices: torch.Tensor,
        commit_steps: torch.Tensor,
        parent: torch.Tensor,
    ) -> bool:
        """Commit the accepted recurrent states of a verify this extension
        handled into ``state`` (the pool of every layer) from its own records,
        where the layout allowed it (``can_commit_state``): ``state_indices``
        are the requests' slots, ``record_indices`` their rows in the per-step
        pool, ``commit_steps`` the last accepted step of each and ``parent``
        the tree links. True skips the snapshot scatter of the recurrent
        state. Must not read tensors on the host."""
        return False
