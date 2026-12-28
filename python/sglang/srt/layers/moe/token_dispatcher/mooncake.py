from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import get_global_tcp_store
from sglang.srt.elastic_ep.elastic_ep import (
    ElasticEPStateManager,
    beat_heartbeat,
    nixl_wired_barrier_via_store,
    read_heartbeats,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.dp_attention import get_is_extend_in_batch
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    CombineInputFormat,
    DispatchOutput,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.token_dispatcher.staged import StagedDispatcher
from sglang.srt.layers.moe.topk import TopKOutput
from sglang.srt.layers.moe.utils import DeepEPMode
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_resources,
    should_use_elastic_mooncake_ep,
)
from sglang.srt.utils import is_xpu
from sglang.srt.utils.device import is_device_stream_capturing

logger = logging.getLogger(__name__)

_FAULT_POLL_INTERVAL_S = 1.0  # Wall clock: captured graph replays run no python.
_FAULT_POLL_SETTLE_S = 30.0  # A width must hold this long before its marks are read.
_FAULT_HEARTBEAT_STALE_S = 10.0  # An unchanged peer tick counts as stopped.

# Calls between refills of the XPU all-ranks-active rows; arbitrary.
_ACTIVE_RANKS_RING_ROWS = 128


class _ActiveRanksRing:
    """All-ranks-active tensors that outlive the receive hooks reading them."""

    def __init__(
        self, *, num_ranks: int, device: str, num_rows: int = _ACTIVE_RANKS_RING_ROWS
    ):
        self._ring = torch.ones((num_rows, num_ranks), dtype=torch.int32, device=device)
        self._rows = self._ring.unbind(0)
        self._next = 0

    def take(self) -> torch.Tensor:
        row = self._rows[self._next]
        self._next = (self._next + 1) % len(self._rows)
        if self._next == 0:
            # The kernels zero a timed-out rank's entry; every row has had its call,
            # and the in-order queue runs this refill after all their readers.
            self._ring.fill_(1)
        return row


def _require_xpu_mooncake_build(built_for: str) -> None:
    """The published wheels are built for CUDA, and Mooncake before v0.3.14 had no
    XPU EP at all; either one otherwise fails deeper in with a torch.cuda call or an
    unexpected keyword argument. `mooncake.ep.DEVICE_TYPE` is absent before v0.3.14."""
    if built_for == "xpu":
        return
    raise RuntimeError(
        f"This Mooncake build has no Intel XPU support (mooncake.ep.DEVICE_TYPE="
        f"{built_for!r}). The published wheels are CUDA-only, so build Mooncake "
        "v0.3.14 or newer from source with -DUSE_XPU=ON -DWITH_EP=ON; see "
        "https://docs.sglang.io/docs/hardware-platforms/xpu"
        "#expert-parallelism-with-mooncake-ep"
    )


class MooncakeDispatchOutput(NamedTuple):
    """Mooncake EP dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    masked_m: torch.Tensor
    expected_m: int

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.DEEPEP_LL


assert isinstance(MooncakeDispatchOutput, DispatchOutput)


class MooncakeCombineInput(NamedTuple):
    """Mooncake EP combine input."""

    pass

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.DEEPEP_LL


assert isinstance(MooncakeCombineInput, CombineInput)


class EPBuffer:
    """Managing facade for the process-wide Mooncake EP buffer; the state
    itself lives on ``ctx.resources``."""

    @classmethod
    def _state(cls):
        from types import SimpleNamespace

        buffers = get_resources().buffers
        state = buffers.get("mooncake_ep_state")
        if state is None:
            state = SimpleNamespace(
                buffer=None,
                hidden_size=None,
                num_max_dispatch_tokens_per_rank=None,
                num_experts=None,
                num_local_experts=None,
                connected_ep_size=None,
                elastic_ep=None,
                scale_to=None,
                dispatch_ep_size=None,
                reuse_graphs=False,
                mask_buffer=None,
                mask_width=None,
                mask_settled_at=0.0,
                mask_cleared=False,
                last_fault_poll=0.0,
                heartbeats={},
                held_marks=set(),
            )
            buffers["mooncake_ep_state"] = state
        return state

    @classmethod
    def _clear_marks(cls, buffer, n: int, live) -> None:
        """Erase wiring marks, keeping retired ranks masked."""
        for rank in range(n):
            if live is not None and not int(live[rank]):
                continue
            try:
                buffer.update_mask_buffer(rank, False)
            except Exception:
                # The local rank and unconnected ranks refuse an unmask.
                logger.debug(
                    "[Elastic EP][mooncake] could not clear the mark on rank %d",
                    rank,
                    exc_info=True,
                )

    @classmethod
    def poll_rank_faults(cls) -> None:
        """Retire transport-marked peers whose heartbeats have stopped."""
        state = cls._state()
        if not state.elastic_ep or state.buffer is None:
            return
        inst = ElasticEPStateManager.instance()
        if inst is None or inst.active_ranks is None:
            return
        # The query synchronizes device work, and a pending resize owns the mask.
        if is_device_stream_capturing(inst.active_ranks.device):
            return
        if ElasticEPStateManager.is_scale_pending():
            return
        n = ElasticEPStateManager.get_data_plane_ep_size()
        if not n or state.connected_ep_size is None:
            return
        width = (state.connected_ep_size, n)
        now = time.monotonic()
        if state.mask_width != width:
            state.mask_width = width
            state.mask_settled_at = now
            state.mask_cleared = False
            state.held_marks.clear()
            # Nobody beats while a scale is pending, so old ticks would all read stale.
            state.heartbeats.clear()
            return
        if state.mask_buffer is None:
            state.mask_buffer = torch.zeros(
                inst.active_ranks.numel(),
                dtype=torch.int32,
                device=inst.active_ranks.device,
            )
        if not state.mask_cleared:
            # A peer that really is gone will be marked again by its next combine.
            if now - state.mask_settled_at < _FAULT_POLL_SETTLE_S:
                return
            cls._clear_marks(state.buffer, n, inst.active_ranks_cpu)
            state.mask_cleared = True
            state.last_fault_poll = now
            return
        if now - state.last_fault_poll < _FAULT_POLL_INTERVAL_S:
            return
        if now - state.last_fault_poll > _FAULT_HEARTBEAT_STALE_S:
            # This rank paused, so every peer tick reads old too: start the window over.
            state.heartbeats.clear()
        state.last_fault_poll = now
        state.buffer.query_mask_buffer(state.mask_buffer)
        marks = state.mask_buffer[:n].tolist()

        beat_heartbeat()
        suspects = [rank for rank in range(n) if marks[rank]]
        for rank, tick in read_heartbeats(suspects).items():
            seen = state.heartbeats.get(rank)
            if seen is None or seen[0] != tick:
                state.heartbeats[rank] = (tick, now)

        marked = sum(marks)
        if marked * 2 >= n:
            logger.warning(
                "[Elastic EP][mooncake] %d of %d ranks masked by the transport; "
                "too many to be peers failing, so retiring none of them",
                marked,
                n,
            )
            return

        for rank in suspects:
            # A mark alone can partition a cohort; the peer must also stop beating.
            _, since = state.heartbeats.get(rank, (0, now))
            if now - since < _FAULT_HEARTBEAT_STALE_S:
                if rank not in state.held_marks:
                    state.held_marks.add(rank)
                    logger.warning(
                        "[Elastic EP][mooncake] rank %d masked by the transport "
                        "but still running; leaving it in the active mask",
                        rank,
                    )
                continue
            logger.warning(
                "[Elastic EP][mooncake] rank %d masked by the transport; "
                "retiring it from the active mask",
                rank,
            )
            inst.active_ranks[rank].zero_()

    @classmethod
    def get_existing_buffer(cls):
        """The already-created buffer (elastic-EP membership refresh)."""
        return cls._state().buffer

    @staticmethod
    def is_elastic_ep_enabled() -> bool:
        parallel = get_parallel()
        return should_use_elastic_mooncake_ep(
            max_ep_size=parallel.max_ep_size,
            elastic_ep_initial_size=parallel.elastic_ep_initial_size,
            tp_size=parallel.tp_size,
        )

    @classmethod
    def on_scale(cls, from_ep_size: int, to_ep_size: int) -> None:
        """Record the scale target; connections are opened lazily on use."""
        state = cls._state()
        state.scale_to = to_ep_size
        if not state.reuse_graphs:
            state.dispatch_ep_size = to_ep_size
        logger.debug(
            "[Elastic EP][mooncake] scheduling rank connections: "
            "old_ep_size=%d new_ep_size=%d",
            from_ep_size,
            to_ep_size,
        )

    @classmethod
    def on_retire(cls, retiree_ranks: list) -> None:
        """Disconnect the connected tail before retirees leave the cohort."""
        state = cls._state()
        connected = state.connected_ep_size or 0
        tail = min(retiree_ranks)
        if stale := [rank for rank in retiree_ranks if rank < connected]:
            cls._disconnect_ranks(state, stale)
        state.connected_ep_size = min(connected, tail)
        state.scale_to = tail
        if state.reuse_graphs:
            cls._mask_unwired(state, retiree_ranks)
        else:
            state.dispatch_ep_size = tail

    @classmethod
    def _mask_unwired(cls, state, ranks: list) -> None:
        # Mask peerless slots so a capacity-wide dispatch does not wait on them.
        if not ranks:
            return
        for rank in ranks:
            try:
                state.buffer.update_mask_buffer(rank, True)
            except Exception:
                # A disconnect may already have masked it; the readback decides.
                logger.debug(
                    "[Elastic EP][mooncake] could not mask rank %d",
                    rank,
                    exc_info=True,
                )
        # The readback syncs, which a capture cannot take.
        inst = ElasticEPStateManager.instance()
        if inst is not None and inst.active_ranks is not None:
            device = inst.active_ranks.device
        elif torch.cuda.is_available() and torch.cuda.is_initialized():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        if is_device_stream_capturing(device):
            return
        width = state.buffer.group_size
        mask = torch.zeros(width, dtype=torch.int32, device=device)
        state.buffer.query_mask_buffer(mask)
        unmasked = [r for r in ranks if r < width and not int(mask[r])]
        if unmasked:
            logger.warning(
                "[Elastic EP][mooncake] ranks %s are still unmasked; a capacity-wide "
                "dispatch will wait on them",
                unmasked,
            )

    @classmethod
    def _disconnect_ranks(cls, state, ranks: list) -> None:
        current_store = get_global_tcp_store()
        if current_store is not None:
            state.buffer.set_tcp_store_group(current_store)
        state.buffer.disconnect_ranks(ranks)

    @classmethod
    def _connect_ranks(cls, state, ranks: list) -> None:
        current_store = get_global_tcp_store()
        if current_store is not None:
            state.buffer.set_tcp_store_group(current_store)
        state.buffer.connect_ranks(ranks)

    @classmethod
    def _update_connections(cls, state, scale_to: int) -> None:
        connected = state.connected_ep_size
        if scale_to < connected:
            cls._disconnect_ranks(state, list(range(scale_to, connected)))
            state.connected_ep_size = scale_to
            if state.reuse_graphs:
                cls._mask_unwired(state, list(range(scale_to, state.buffer.group_size)))
            return
        cls._connect_ranks(state, list(range(connected, scale_to)))
        state.connected_ep_size = scale_to
        nixl_wired_barrier_via_store(scale_to)

    @classmethod
    def get_dispatch_ep_size(cls) -> int:
        state = cls._state()
        if state.dispatch_ep_size is not None:
            return state.dispatch_ep_size
        return ElasticEPStateManager.get_data_plane_ep_size()

    @classmethod
    def get_ep_buffer(
        cls,
        group: dist.ProcessGroup,
        hidden_size: int,
        param_bytes: int,
        deepep_mode: DeepEPMode,
        num_max_dispatch_tokens_per_rank: int = -1,
        num_experts: int = -1,
        num_local_experts: int = -1,
    ):
        state = cls._state()
        if state.buffer is not None:
            if (
                state.elastic_ep
                and state.scale_to is not None
                and state.connected_ep_size is not None
                and state.scale_to != state.connected_ep_size
            ):
                cls._update_connections(state, state.scale_to)
            return state.buffer
        elastic_ep = cls.is_elastic_ep_enabled()
        state.elastic_ep = elastic_ep

        # Lazy import Buffer to avoid creating CUDA context at module import time
        from mooncake.mooncake_ep_buffer import Buffer

        state.hidden_size = hidden_size
        state.num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank
        state.num_experts = num_experts
        state.num_local_experts = num_local_experts

        if deepep_mode.enable_normal():
            raise NotImplementedError(
                "Normal mode is not supported for Mooncake EP yet."
            )
        if deepep_mode.enable_low_latency():
            assert num_max_dispatch_tokens_per_rank != -1
            assert num_experts != -1
            if not elastic_ep:
                assert num_experts % group.size() == 0

        if elastic_ep:
            if not deepep_mode.enable_low_latency():
                raise NotImplementedError(
                    "Elastic Mooncake EP requires low-latency dispatch."
                )
            assert num_local_experts > 0
            rank = dist.get_rank(group)
            world_size = dist.get_world_size(group)
            rank_offset = ElasticEPStateManager.get_ep_join_rank_offset()
            global_rank = rank + rank_offset
            capacity = get_parallel().max_ep_size or world_size
            initial_ep_size = rank_offset + world_size
            if global_rank >= capacity or initial_ep_size > capacity:
                raise ValueError(
                    "Elastic Mooncake EP rank range exceeds --max-ep-size."
                )
            num_rdma_bytes = Buffer.get_rdma_size_hint(
                num_max_dispatch_tokens_per_rank,
                hidden_size,
                capacity,
                capacity * num_local_experts,
            )
            tcp_store = get_global_tcp_store()
            if tcp_store is None:
                raise RuntimeError(
                    "Mooncake EP requires the global TCPStore initialized during "
                    "distributed setup."
                )

            state.buffer = Buffer.create_elastic(
                rank=global_rank,
                tcp_store_group=tcp_store,
            )
            state.buffer.update_memory_buffers(
                num_ranks=capacity,
                num_experts_per_rank=num_local_experts,
                num_rdma_bytes=num_rdma_bytes,
            )
            target_ep_size = max(initial_ep_size, state.scale_to or 0)
            cls._connect_ranks(state, list(range(target_ep_size)))
            state.scale_to = target_ep_size
            state.connected_ep_size = target_ep_size
            state.reuse_graphs = get_exec().moe.elastic_ep_reuse_cuda_graph
            if state.reuse_graphs:
                state.dispatch_ep_size = capacity
                cls._mask_unwired(state, list(range(target_ep_size, capacity)))
            else:
                state.dispatch_ep_size = target_ep_size
            nixl_wired_barrier_via_store(target_ep_size)
            return state.buffer

        num_ep_buffer_bytes = 0
        if deepep_mode.enable_low_latency():
            num_ep_buffer_bytes = Buffer.get_ep_buffer_size_hint(
                num_max_dispatch_tokens_per_rank,
                hidden_size,
                group.size(),
                num_experts,
            )

        state.buffer = Buffer(group, num_ep_buffer_bytes)
        return state.buffer


class _MooncakeEPDispatcherImpl:
    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool,
        num_experts: int,
        num_local_experts: int,
        hidden_size: int,
        params_dtype: torch.dtype,
        return_recv_hook: bool,
        deepep_mode: DeepEPMode,
    ):
        try:
            from mooncake.mooncake_ep_buffer import Buffer  # noqa: F401
        except ImportError:
            raise ImportError(
                "Mooncake EP is not installed. Please install Mooncake package at "
                "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "
                "with EP support to run SGLang with Mooncake EP."
            )
        if is_xpu():
            from mooncake import ep as mooncake_ep

            _require_xpu_mooncake_build(getattr(mooncake_ep, "DEVICE_TYPE", "cuda"))
        self._elastic_ep = EPBuffer.is_elastic_ep_enabled()
        self.group = group
        self.router_topk = router_topk
        self.permute_fusion = permute_fusion
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.params_dtype = params_dtype
        self.return_recv_hook = return_recv_hook
        self.deepep_mode = deepep_mode

        self.params_bytes = 2
        self.num_max_dispatch_tokens_per_rank = (
            envs.SGLANG_MOONCAKE_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        )
        # Mooncake EP dispatch uses FINISHED_SUM_TAG=1024
        # and the logic requires num-tokens-sent-from-one-rank-to-another-rank less than it
        assert self.num_max_dispatch_tokens_per_rank <= 1024

        self.first_execution = True
        self.timeout_us = 10000000
        # The XPU receive hook reads the all-ranks-active tensor after dispatch returns,
        # and the kernels zero the entry of a rank that times out.
        self._uses_active_ranks_ring = is_xpu()
        # Built on the first dispatch: the memory saver pauses tensors made while
        # the model loads, and nothing restores this one on resume.
        self._active_ranks_ring: Optional[_ActiveRanksRing] = None
        # The Intel XPU expert path is a BF16 GEMM (no FP8 masked GEMM).
        self.dispatch_use_fp8 = not is_xpu()
        # On XPU, given the top-k weights at dispatch, the combine sums each
        # token's rows on the expert side, halving its transfers.
        self.dispatch_with_topk_weights = is_xpu()

        self.handle = None

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
        buffer = self._get_buffer()
        topk_ids = topk_ids.to(torch.int64)
        if self._elastic_ep:
            rank_bound = EPBuffer.get_dispatch_ep_size()
            dispatch_num_experts = rank_bound * self.num_local_experts
            expected_m = (
                hidden_states.shape[0] * rank_bound * topk_ids.shape[1]
                + dispatch_num_experts
            ) // dispatch_num_experts
        else:
            expected_m = (
                hidden_states.shape[0] * buffer.group_size * topk_ids.shape[1]
                + self.num_experts
            ) // self.num_experts
        hidden_states, masked_m, event, hook = self._dispatch_core(
            hidden_states,
            topk_ids,
            use_fp8=self.dispatch_use_fp8
            and not envs.SGLANG_MOONCAKE_EP_BF16_DISPATCH.get(),
            # Combine is called with these same weights.
            topk_weights=(
                topk_weights.float().contiguous()
                if self.dispatch_with_topk_weights
                else None
            ),
        )
        return (
            hidden_states,
            topk_ids,
            topk_weights,
            masked_m,
            expected_m,
            event,
            hook,
        )

    def dispatch_b(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        masked_m,
        expected_m,
        event,
        hook,
    ):
        hook() if self.return_recv_hook else event.current_stream_wait()

        get_global_expert_distribution_recorder().on_deepep_dispatch_low_latency(
            masked_m
        )

        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        else:
            hidden_states_scale = None

        return MooncakeDispatchOutput(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            masked_m,
            expected_m,
        )

    def _dispatch_core(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        use_fp8: bool = False,
        topk_weights: Optional[torch.Tensor] = None,
    ):
        buffer = self._get_buffer()
        if self._elastic_ep:
            dispatch_num_experts = (
                EPBuffer.get_dispatch_ep_size() * self.num_local_experts
            )
            result = buffer.dispatch(
                hidden_states,
                topk_ids,
                num_max_dispatch_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
                num_experts=dispatch_num_experts,
                use_fp8=use_fp8,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
            )
        else:
            active_ranks = self._get_active_ranks()
            result = buffer.dispatch(
                hidden_states,
                topk_ids,
                active_ranks,
                self.num_max_dispatch_tokens_per_rank,
                self.num_experts,
                -1 if self.first_execution else self.timeout_us,
                use_fp8=use_fp8,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
                **({} if topk_weights is None else {"topk_weights": topk_weights}),
            )
        packed_recv_hidden, packed_recv_count, self.handle, event, hook = result
        return packed_recv_hidden, packed_recv_count, event, hook

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        hidden_states, event, hook = self._combine_core(
            hidden_states,
            topk_ids,
            topk_weights,
        )
        return hidden_states, event, hook

    def combine_b(self, hidden_states, event, hook):
        hook() if self.return_recv_hook else event.current_stream_wait()
        return hidden_states

    def _combine_core(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        buffer = self._get_buffer()
        if self._elastic_ep:
            combined_hidden_states, event, hook = buffer.combine(
                hidden_states,
                topk_ids,
                topk_weights,
                self.handle,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
            )
        else:
            active_ranks = self._get_active_ranks()
            combined_hidden_states, event, hook = buffer.combine(
                hidden_states,
                topk_ids,
                topk_weights,
                active_ranks,
                -1 if self.first_execution else self.timeout_us,
                self.handle,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
            )
        self.first_execution = False
        self.handle = None
        return combined_hidden_states, event, hook

    def _get_active_ranks(self) -> torch.Tensor:
        elastic_state = ElasticEPStateManager.instance()
        if elastic_state is not None:
            return elastic_state.active_ranks
        if self._uses_active_ranks_ring:
            if self._active_ranks_ring is None:
                self._active_ranks_ring = _ActiveRanksRing(
                    num_ranks=self.group.size(), device="xpu"
                )
            return self._active_ranks_ring.take()
        return torch.ones(self.group.size(), dtype=torch.int32, device="cuda")

    def _get_buffer(self):
        return EPBuffer.get_ep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
            self.num_local_experts,
        )


@dataclass
class _Stage(Enum):
    INITIAL = auto()
    AFTER_DISPATCH_A = auto()
    AFTER_DISPATCH_B = auto()
    AFTER_COMBINE_A = auto()


class MooncakeEPDispatcher(StagedDispatcher):
    _stages = _Stage

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool = False,
        num_experts: int = None,
        num_local_experts: int = None,
        hidden_size: int = None,
        params_dtype: torch.dtype = None,
        deepep_mode: DeepEPMode = DeepEPMode.AUTO,
        async_finish: bool = False,
        return_recv_hook: bool = False,
    ):
        super().__init__()

        self.deepep_mode = deepep_mode

        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher = _MooncakeEPDispatcherImpl(
                group=group,
                router_topk=router_topk,
                permute_fusion=permute_fusion,
                num_experts=num_experts,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                params_dtype=params_dtype,
                return_recv_hook=return_recv_hook,
                deepep_mode=deepep_mode,
            )
        if self.deepep_mode.enable_normal():
            raise NotImplementedError

        self._stage = _Stage.INITIAL

    @property
    def prebuild_pending(self) -> bool:
        return EPBuffer.get_existing_buffer() is None

    def prebuild(self) -> None:
        self._low_latency_dispatcher._get_buffer()

    def _get_impl(self) -> _MooncakeEPDispatcherImpl:
        is_extend_in_batch = get_is_extend_in_batch()
        resolved_deepep_mode = self.deepep_mode.resolve(is_extend_in_batch)
        if resolved_deepep_mode == DeepEPMode.NORMAL:
            raise NotImplementedError
        elif resolved_deepep_mode == DeepEPMode.LOW_LATENCY:
            return self._low_latency_dispatcher
        else:
            raise ValueError(f"Invalid deepep_mode: {self.deepep_mode}")
