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


class BeamReplayInputs(msgspec.Struct, frozen=True):
    window_rows: torch.Tensor
    conv_replay_rows: torch.Tensor


class PackedBeamReplayPlan(msgspec.Struct, frozen=True):
    checkpoint_slots: int
    steps: int
    ssm_slots: int
    ssm_per_slot: int
    conv_slots: int
    conv_per_slot: int

    @property
    def member_slots(self) -> int:
        return self.checkpoint_slots + self.ssm_slots + self.conv_slots


class PackedTokBeamReplay:
    """Pack bounded recurrent and Conv1D histories between dense state folds."""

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
        padding = state_slots.new_full((self.width, GDN_BEAM_REPLAY_WINDOW - depth), -1)
        rec_out = (
            records[depth]
            if depth < self.num_record_steps and not group.terminal_state_is_read_only()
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


def _record_capacity(state: StateStorage) -> tuple[int, int] | None:
    temporal = state.pool.mamba_cache.temporal
    conv_list = state.pool.mamba_cache.conv
    if not conv_list or temporal.ndim != 5:
        return None
    conv = conv_list[0]
    if conv.ndim != 4 or not temporal[0].is_contiguous():
        return None
    hv, v, k = temporal.shape[-3:]
    conv_dim = conv.shape[-2]
    if (hv * v * k * temporal.element_size()) % conv.element_size() != 0 or (
        k * temporal.element_size()
    ) % conv.element_size() != 0:
        return None
    ssm_per_slot = records_per_state_slot(v, k, temporal.element_size())
    conv_per_slot = conv_records_per_state_slot(
        hv, v, k, temporal.element_size(), conv_dim, conv.element_size()
    )
    return (
        (ssm_per_slot, conv_per_slot) if ssm_per_slot >= 2 and conv_per_slot else None
    )


def plan_packed_beam_replay(
    *, width: int, max_new_tokens: int, state: StateStorage, fresh_slots: int
) -> PackedBeamReplayPlan | None:
    steps = min(GDN_BEAM_REPLAY_WINDOW, max_new_tokens - 2)
    if steps <= 0 or (capacity := _record_capacity(state)) is None:
        return None
    ssm_per, conv_per = capacity
    checkpoints = width - 1 if max_new_tokens > GDN_BEAM_REPLAY_WINDOW + 2 else 0
    plan = PackedBeamReplayPlan(
        checkpoints,
        steps,
        ceil(steps * width / ssm_per),
        ssm_per,
        ceil(steps * width / conv_per),
        conv_per,
    )
    if checkpoints:
        return plan if fresh_slots + plan.member_slots <= state.slots.size else None
    return plan if plan.member_slots < width - 1 else None


def resolve_beam_state_optimizations(
    *, model_runner: ModelRunner, state: StateStorage | None, static_storage: bool
) -> tuple[bool, bool]:
    replay_env = envs.SGLANG_ENABLE_BEAM_STATE_REPLAY
    if not replay_env.get():
        return False, False
    explicit = replay_env.is_set()
    if not explicit and get_exec().deterministic.enable_deterministic_inference:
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
    elif explicit:
        logger.warning(
            "Terminal read-only beam state is unsupported by the current "
            "attention backend or cache configuration; using private state."
        )

    replay = (
        read_only
        and state is not None
        and _supports_gdn_beam_replay(backend=model_runner.attn_backend, state=state)
        and _record_capacity(state) is not None
    )
    if replay:
        logger.info("Enabled slot-compressed recurrent+Conv beam replay.")
    elif read_only and explicit:
        logger.warning(
            "Packed beam replay requires a compatible recurrent state layout; "
            "only terminal writeback is skipped."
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


def build_beam_replay_inputs(
    *, tail: BeamTail, num_rows: int, device: torch.device
) -> BeamReplayInputs | None:
    ids, ssm, conv = [], [], []
    for entry in tail.entries:
        group = entry.group
        if group.packed_tok_replay is None or group.launch_complete():
            continue
        ids.append(entry.leader_idx)
        ids.extend(
            range(tail.num_base_rows + entry.start, tail.num_base_rows + entry.end)
        )
        ssm.append(group.packed_tok_replay.window_rows_for_decode(group))
        conv.append(group.packed_tok_replay.conv_rows_for_decode(group))
    if not ids:
        return None
    row_ids = async_h2d(ids, dtype=torch.int64, device=device)
    shape = (num_rows, GDN_BEAM_REPLAY_WINDOW + 2)

    def scatter(parts: list[torch.Tensor]) -> torch.Tensor:
        rows = torch.full(shape, -1, device=device, dtype=torch.int32)
        return rows.index_copy_(0, row_ids, torch.cat(parts))

    return BeamReplayInputs(scatter(ssm), scatter(conv))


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
