from __future__ import annotations

import logging
from math import ceil
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.ops.attention.fla.beam_replay_layout import (
    GDN_BEAM_REPLAY_WINDOW,
    conv_records_per_state_slot,
    records_per_state_slot,
)
from sglang.srt.beam_search.fork import plan_state_forks
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_memory, get_parallel
from sglang.srt.utils import is_cuda
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.beam_search.batch_tail import BeamTail
    from sglang.srt.beam_search.beam_group import BeamGroup
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.mem_cache.kv.state_storage import StateStorage
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class GdnBeamReplayInputs(msgspec.Struct, frozen=True):
    group_ids: torch.Tensor | None = None
    slots: torch.Tensor | None = None
    window_rows: torch.Tensor | None = None
    conv_replay_rows: torch.Tensor | None = None


class PackedTokBeamReplay:
    """Slot-compressed SSM/GDN + Conv1D beam replay for arbitrary fixed length N.

    - For N <= GDN_BEAM_REPLAY_WINDOW + 2 (N in {3, 4, 5}):
      Retains only the leader's immutable prefill slot (no per-beam checkpoint
      slots and zero state copies), packing all (N - 2) * width rank-1 SSM/GDN
      updates and pre-conv vectors into disjoint slices of temporal slots.
    - For N > GDN_BEAM_REPLAY_WINDOW + 2 (N >= 6):
      Replays up to GDN_BEAM_REPLAY_WINDOW packed SSM/GDN + Conv1D updates
      between periodic in-kernel checkpoint folds (every W + 1 steps),
      eliminating all per-step conv_only state copies.
    """

    def __init__(
        self,
        checkpoints: torch.Tensor,
        ssm_arena: torch.Tensor,
        ssm_per_slot: int,
        conv_arena: torch.Tensor,
        conv_per_slot: int,
        width: int,
        num_record_steps: int,
    ):
        self.checkpoints = checkpoints.to(dtype=torch.int32)
        self.width = width
        self.num_record_steps = num_record_steps
        device = checkpoints.device
        self.rows = torch.arange(width, device=device)
        self.anchor_rows = torch.zeros(width, dtype=torch.int64, device=device)
        rec_idx = torch.arange(num_record_steps * width, device=device)
        self.ssm_records = (
            ssm_arena[rec_idx // ssm_per_slot].to(torch.int32) * ssm_per_slot
            + (rec_idx % ssm_per_slot).to(torch.int32)
        ).view(num_record_steps, width)
        self.conv_records = (
            conv_arena[rec_idx // conv_per_slot].to(torch.int32) * conv_per_slot
            + (rec_idx % conv_per_slot).to(torch.int32)
        ).view(num_record_steps, width)
        self.ssm_history: torch.Tensor | None = None
        self.conv_history: torch.Tensor | None = None

    @staticmethod
    def depth(num_generated: int) -> int:
        return (num_generated - 1) % (GDN_BEAM_REPLAY_WINDOW + 1)

    def _rows_for_decode(
        self,
        group: BeamGroup,
        records: torch.Tensor,
        history: torch.Tensor | None,
    ) -> torch.Tensor:
        depth = self.depth(group.num_generated)
        state_slots = self.checkpoints[self.anchor_rows]
        padding = state_slots.new_full(
            (self.width, GDN_BEAM_REPLAY_WINDOW - depth), -1
        )
        rec_out = (
            records[depth]
            if depth < self.num_record_steps
            and not group.terminal_state_is_read_only()
            else torch.full_like(state_slots, -1)
        )
        return torch.cat(
            (
                state_slots[:, None],
                rec_out[:, None],
                history.transpose(0, 1) if history is not None else padding[:, :0],
                padding,
            ),
            dim=1,
        )

    def window_rows_for_decode(self, group: BeamGroup) -> torch.Tensor:
        return self._rows_for_decode(group, self.ssm_records, self.ssm_history)

    def conv_rows_for_decode(self, group: BeamGroup) -> torch.Tensor:
        return self._rows_for_decode(group, self.conv_records, self.conv_history)

    def advance(
        self, group: BeamGroup, parents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        depth = self.depth(group.num_generated)
        if depth == 0:
            self.ssm_history = None
            self.conv_history = None
        else:
            sel_ssm = self.ssm_records[depth - 1, parents][None, :]
            sel_conv = self.conv_records[depth - 1, parents][None, :]
            self.ssm_history = (
                sel_ssm
                if self.ssm_history is None
                else torch.cat((self.ssm_history[:, parents], sel_ssm), dim=0)
            )
            self.conv_history = (
                sel_conv
                if self.conv_history is None
                else torch.cat((self.conv_history[:, parents], sel_conv), dim=0)
            )
        anchors = self.anchor_rows[parents]
        if depth == GDN_BEAM_REPLAY_WINDOW and not group.terminal_state_is_read_only():
            # A fold writes dense SSM + Conv1D state in-place. Give each child
            # a private checkpoint before the fold kernel runs.
            assert self.checkpoints.numel() == self.width
            self.anchor_rows, src, dst = plan_state_forks(
                slots=self.rows, parents=anchors
            )
            return self.checkpoints[src], self.checkpoints[dst]
        self.anchor_rows = anchors
        return None


def packed_tok_beam_replay_record_steps(max_new_tokens: int) -> int:
    return min(GDN_BEAM_REPLAY_WINDOW, max_new_tokens - 2)


def supports_packed_tok_beam_replay(state: StateStorage) -> bool:
    temporal = state.pool.mamba_cache.temporal
    conv_list = state.pool.mamba_cache.conv
    if not conv_list or temporal.ndim != 5:
        return False
    conv = conv_list[0]
    if conv.ndim != 4 or not temporal[0].is_contiguous():
        return False
    hv, v, k = temporal.shape[-3:]
    conv_dim = conv.shape[-2]
    if (
        (hv * v * k * temporal.element_size()) % conv.element_size() != 0
        or (k * temporal.element_size()) % conv.element_size() != 0
    ):
        return False
    return (
        records_per_state_slot(v, k, temporal.element_size()) >= 2
        and conv_records_per_state_slot(
            hv, v, k, temporal.element_size(), conv_dim, conv.element_size()
        )
        >= 1
    )


def packed_tok_beam_replay_arena_size(
    width: int, num_record_steps: int, state: StateStorage
) -> tuple[int, int, int, int]:
    temporal = state.pool.mamba_cache.temporal
    conv = state.pool.mamba_cache.conv[0]
    hv, v, k = temporal.shape[-3:]
    conv_dim = conv.shape[-2]
    ssm_per_slot = records_per_state_slot(v, k, temporal.element_size())
    conv_per_slot = conv_records_per_state_slot(
        hv, v, k, temporal.element_size(), conv_dim, conv.element_size()
    )
    total_records = num_record_steps * width
    return (
        ceil(total_records / ssm_per_slot),
        ssm_per_slot,
        ceil(total_records / conv_per_slot),
        conv_per_slot,
    )


def resolve_beam_state_optimizations(
    *, model_runner: ModelRunner, state: StateStorage | None, static_storage: bool
) -> tuple[bool, bool]:
    requested_replay = envs.SGLANG_ENABLE_BEAM_GDN_RANK_ONE_REPLAY.get()
    if not (envs.SGLANG_ENABLE_BEAM_TERMINAL_READ_ONLY_STATE.get() or requested_replay):
        return False, False
    read_only = (
        state is not None
        and is_cuda()
        and static_storage
        and get_memory().disable_radix_cache
        and not get_exec().mamba.enable_mamba_extra_buffer
        and not get_exec().overlap.enable_two_batch_overlap
        and get_parallel().attn_cp_size == 1
        and get_parallel().attn_dcp_size == 1
        and _supports_terminal_read_only_state(state=state, model_runner=model_runner)
    )
    if read_only:
        logger.info("Enabled terminal read-only beam state.")
    else:
        logger.warning(
            "Terminal read-only beam state is unsupported by the current "
            "attention backend or cache configuration; using private state."
        )

    replay = (
        requested_replay
        and read_only
        and state is not None
        and _supports_gdn_beam_replay(backend=model_runner.attn_backend, state=state)
    )
    if replay:
        logger.info("Enabled rank-one GDN beam replay.")
        if supports_packed_tok_beam_replay(state):
            logger.info("Enabled slot-compressed recurrent+Conv beam replay.")
    elif requested_replay:
        logger.warning(
            "Rank-one beam replay requires packed Triton GDN and a compatible "
            "static state cache; using the standard state path."
        )
    return read_only, replay


def _linear_decode_backend(backend: AttentionBackend) -> AttentionBackend:
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    if isinstance(backend, HybridAttnBackend):
        backend = backend.decode_backend
    if isinstance(backend, HybridLinearAttnBackend):
        backend = backend.linear_attn_backend
    return backend


def _supports_terminal_read_only_state(
    *, state: StateStorage, model_runner: ModelRunner
) -> bool:
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        Mamba2AttnBackend,
    )
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.layers.attention.mamba.mamba import MambaMixer2
    from sglang.srt.layers.attention.mamba.mamba1 import MambaMixer1

    if (
        state.own_state is not None
        or state.short_conv_pool.enabled
        or state.ngram_pool.enabled
        or state.pool.replayssm_write_pos is not None
    ):
        return False

    linear = _linear_decode_backend(model_runner.attn_backend)
    if type(linear) is GDNAttnBackend:
        return linear.supports_terminal_read_only_state
    if type(linear) is not Mamba2AttnBackend or get_exec().mamba.mamba_backend not in (
        None,
        "triton",
    ):
        return False
    # Mamba-1 shares the Mamba2 backend but does not support masked writeback.
    mixers = [
        module
        for module in model_runner.model.modules()
        if isinstance(module, (MambaMixer1, MambaMixer2))
    ]
    return bool(mixers) and all(type(mixer) is MambaMixer2 for mixer in mixers)


def _supports_gdn_beam_replay(
    *, backend: AttentionBackend, state: StateStorage
) -> bool:
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        Mamba2AttnBackend,
    )
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    linear = _linear_decode_backend(backend)
    if type(linear) is Mamba2AttnBackend:
        if (
            get_exec().mamba.mamba_backend not in (None, "triton")
            or get_exec().mamba.enable_mamba_cache_stochastic_rounding
        ):
            return False
    elif type(linear) is not GDNAttnBackend:
        return False
    temporal = state.pool.mamba_cache.temporal
    v, k = temporal.shape[-2:]
    factor = 4 // temporal.element_size()
    return (
        temporal.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and temporal.stride(-1) == 1
        and temporal.stride(-2) == k
        and temporal.storage_offset() % factor == 0
        and k % factor == 0
        and all(stride % factor == 0 for stride in temporal.stride()[:-1])
        and records_per_state_slot(v, k, temporal.element_size()) >= 2
    )


def build_gdn_beam_replay_inputs(
    *, tail: BeamTail, num_rows: int, device: torch.device
) -> GdnBeamReplayInputs | None:
    inline = [entry for entry in tail.entries if entry.group.use_gdn_beam_replay]
    packed = [
        entry
        for entry in tail.entries
        if entry.group.packed_tok_replay is not None
        and not entry.group.launch_complete()
    ]
    if not inline and not packed:
        return None
    group_ids = slots = window_rows = conv_replay_rows = None
    if inline:
        host_ids = [-1] * num_rows
        inline_slots = []
        for group_id, entry in enumerate(inline):
            kv = entry.group.leader.kv
            assert kv.mamba_pool_idx is not None and kv.beam_mamba_slots is not None
            inline_slots.extend((kv.mamba_pool_idx.view(1), kv.beam_mamba_slots[:1]))
            host_ids[entry.leader_idx] = group_id
            start = tail.num_base_rows + entry.start
            end = tail.num_base_rows + entry.end
            host_ids[start:end] = [group_id] * (end - start)
        group_ids = async_h2d(host_ids, dtype=torch.int32, device=device)
        slots = torch.cat(inline_slots)
    if packed:
        packed_ids = []
        ssm_metadata = []
        conv_metadata = []
        for entry in packed:
            group = entry.group
            packed_ids.append(entry.leader_idx)
            packed_ids.extend(
                range(tail.num_base_rows + entry.start, tail.num_base_rows + entry.end)
            )
            ssm_metadata.append(group.packed_tok_replay.window_rows_for_decode(group))
            conv_metadata.append(group.packed_tok_replay.conv_rows_for_decode(group))
        row_ids = async_h2d(packed_ids, dtype=torch.int64, device=device)
        width = GDN_BEAM_REPLAY_WINDOW + 2
        window_rows = torch.full((num_rows, width), -1, device=device, dtype=torch.int32)
        window_rows.index_copy_(0, row_ids, torch.cat(ssm_metadata))
        conv_replay_rows = torch.full(
            (num_rows, width), -1, device=device, dtype=torch.int32
        )
        conv_replay_rows.index_copy_(0, row_ids, torch.cat(conv_metadata))
    return GdnBeamReplayInputs(group_ids, slots, window_rows, conv_replay_rows)


def build_read_only_state_mask(
    *, tail: BeamTail, num_rows: int, device: torch.device
) -> torch.Tensor | None:
    terminal = [
        entry for entry in tail.entries if entry.group.terminal_state_is_read_only()
    ]
    if not terminal:
        return None
    mask = [False] * num_rows
    for entry in terminal:
        mask[entry.leader_idx] = True
        start = tail.num_base_rows + entry.start
        end = tail.num_base_rows + entry.end
        mask[start:end] = [True] * (end - start)
    return async_h2d(mask, dtype=torch.bool, device=device)
