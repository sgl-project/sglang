# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A controller that dispatches requests to multiple data parallel workers."""

import faulthandler
import logging
import multiprocessing as mp
import os
import signal
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from multiprocessing.connection import Connection, wait

import psutil
import setproctitle
import zmq

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_rank_to_dp_rank,
    physical_ep_size_to_dp_size,
    validate_matching_attention_topology,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import compute_dp_attention_world_info
from sglang.srt.layers.dsv41_sm90 import (
    dsv41_sm90_on,
    dsv41_sm90_role,
    initialize_dsv41_sm90,
)
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BlockReqInput,
    ElasticDrainClearReq,
    ElasticScaleUpdateReq,
    ProfileReq,
    ScaleElasticEPReqInput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    sock_recv,
    sock_send,
    unwrap_from_pickle,
    wrap_as_pickle,
)
from sglang.srt.managers.load_snapshot import (
    create_load_snapshot_reader,
    sparse_cost_balance_requested,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.mem_cache.hicache_storage import merge_l3_layouts
from sglang.srt.observability.cpu_monitor import start_cpu_monitor_thread
from sglang.srt.observability.req_time_stats import DPControllerReqTimeStats
from sglang.srt.observability.startup_time import aggregate_scheduler_startup_times
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.plugins import load_plugins
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_observability,
    get_parallel,
    get_serving,
    is_control_broadcast_local,
    publish,
)
from sglang.srt.server_args import (
    DP_ATTENTION_HANDSHAKE_PORT_DELTA,
    PortArgs,
    ServerArgs,
)
from sglang.srt.utils import numa_utils
from sglang.srt.utils.common import TypeBasedDispatcher
from sglang.srt.utils.device import local_worker_gpu_id, maybe_reindex_device_id
from sglang.srt.utils.log_utils import configure_logger
from sglang.srt.utils.network import (
    NetworkAddress,
    bind_port,
    get_zmq_socket,
    get_zmq_socket_on_host,
)
from sglang.srt.utils.process import kill_itself_when_parent_died
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.watchdog import Watchdog

logger = logging.getLogger(__name__)

SCHEDULER_PIDS_ARG = "scheduler_pids"


@dataclass(frozen=True)
class WorkerPortHandshake:
    worker_ports: list[int]
    attn_tp_size: int
    attn_cp_size: int


class DPRoutingUnavailable(RuntimeError):
    """No DP worker can take this request; the only failure the event loop absorbs."""


class LoadBalanceMethod(Enum):
    """Load balance method."""

    ROUND_ROBIN = auto()
    FOLLOW_BOOTSTRAP_ROOM = auto()
    TOTAL_REQUESTS = auto()
    TOTAL_TOKENS = auto()

    @classmethod
    def from_str(cls, method: str):
        method = method.upper()
        try:
            return cls[method]
        except KeyError as exc:
            raise ValueError(f"Invalid load balance method: {method}") from exc


def dsv41_counts_in_flight(
    *, load_balance_method: LoadBalanceMethod, elastic_dp: bool
) -> bool:
    """DeepSeek-V4.1 decode: a burst outruns the 20 ms snapshot refresh and stacks
    onto the ranks a stale snapshot shows lightest, past their cap."""
    return (
        dsv41_sm90_on("runtime")
        and dsv41_sm90_role() in ("decode", "mix")
        # Only these methods refresh from snapshots, which retire the counted sends.
        and load_balance_method
        in (LoadBalanceMethod.TOTAL_REQUESTS, LoadBalanceMethod.TOTAL_TOKENS)
        # The budget covers fixed launch ranks only; elastic EP can also drain
        # and redirect slots after DPBudget.dispatch() has counted the send.
        and not elastic_dp
        and (
            not get_context().is_config_namespace_published("exec")
            or get_exec().moe.elastic_ep_backend is None
        )
    )


def _estimated_tokens(req: Req) -> int:
    if req.input_ids is not None:
        return len(req.input_ids)
    embeds = getattr(req, "input_embeds", None)
    return len(embeds) if embeds is not None else 0


class DPBudget:
    # One extra padded request slot costs every rank its dense projections and
    # shared expert for that row; the busiest rank's KV tokens drive FlashMLA and
    # the indexer. Priced off the H20 decode trace: ~3.65 ms/cycle of attention at
    # ~650K KV tokens/rank is ~5.6 ns/token, against ~0.09 ms/cycle for a dense
    # row. Rough, and the only knob that trades the two off -- re-tune per rig.
    KV_SLOT_TOKENS_DEFAULT = 16384
    # KV tokens that cost one request slot under sparse MLA, whose kernel reads a
    # fixed 512 compressed positions plus a 128 window per request, so only the FP4
    # indexer scales with KV. Picked from the H20 DP8 decode trace; re-tune per rig.
    SPARSE_KV_EQUIV_TOKENS_DEFAULT = 262144
    # Tighter DP8 sparse-MLA balance (SGLANG_OPT_DP_SPARSE_TIGHT_BALANCE): raise KV
    # equivalence to 1M tokens and weight waiting conservatively so KV skew cannot
    # widen active (running + in-flight) spread across DP ranks.
    SPARSE_TIGHT_KV_EQUIV_TOKENS_DEFAULT = 1_048_576
    SPARSE_TIGHT_WAITING_WEIGHT_DEFAULT = 0.35

    @staticmethod
    def _env_flag(name: str) -> bool:
        return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _env_int(name: str, default: int, *, minimum: int) -> int:
        raw = os.environ.get(name, "").strip()
        try:
            value = int(raw) if raw else default
        except ValueError:
            value = default
        return max(minimum, value)

    @staticmethod
    def _env_float(name: str, default: float, *, minimum: float) -> float:
        raw = os.environ.get(name, "").strip()
        try:
            value = float(raw) if raw else default
        except ValueError:
            value = default
        # NaN fails both comparisons.
        if not (float("-inf") < value < float("inf")):
            value = default
        return max(minimum, value)

    @staticmethod
    def select_sparse_cost_rank(
        *,
        ranks,
        running,
        waiting,
        in_flight_counts,
        total_tokens,
        estimated_tokens: int,
        req_slack: int,
        kv_equiv_tokens: int,
        slot_penalty: float = 2.5,
        waiting_weight: float = 0.75,
        tight_balance: bool = False,
    ) -> int:
        """The rank whose marginal decode-step cost is lowest, priced in request slots.

        Sparse MLA costs a step per request slot whatever the context length, so the
        count leads and KV tokens only add ``1 / kv_equiv_tokens`` of a slot each.
        A waiting request (prealloc, transfer) counts in full toward admission and
        the committed ceiling, and at ``waiting_weight`` toward the step cost.

        When ``tight_balance`` is enabled, admission filters on active requests
        (``running + in_flight``) within ``req_slack`` of ``min_active`` and augments
        ``raises_active_bucket`` with a continuous ``active - min_active`` anti-straggler
        penalty so DP spread shrinks monotonically whenever KV headroom allows.

        ``running``, ``waiting``, ``in_flight_counts`` and ``total_tokens`` cover
        every rank (the ceilings are global); ``ranks`` holds the ranks that may
        receive the request.
        """
        num_ranks = len(running)
        active = [running[i] + in_flight_counts[i] for i in range(num_ranks)]
        committed = [active[i] + waiting[i] for i in range(num_ranks)]
        eff = [active[i] + waiting_weight * waiting[i] for i in range(num_ranks)]
        score = [eff[i] + total_tokens[i] / kv_equiv_tokens for i in range(num_ranks)]
        candidates = list(ranks)
        min_committed = min(committed[i] for i in candidates)
        if tight_balance:
            min_active = min(active[i] for i in candidates)
            # Keep a committed cap alongside active admission so a rank with a long
            # PD waiting/prealloc queue never accumulates positive-feedback pile-ups.
            admitted = [
                i
                for i in candidates
                if active[i] <= min_active + req_slack
                and committed[i] <= min_committed + req_slack
            ]
            if not admitted:
                admitted = [
                    i for i in candidates if committed[i] <= min_committed + req_slack
                ]
        else:
            min_active = 0
            # A rank whose waiting queue is long runs them all once its Prefill catches
            # up, however small its running batch looks now.
            admitted = [
                i for i in candidates if committed[i] <= min_committed + req_slack
            ]
        active_ceiling = max(active)
        committed_ceiling = max(committed)
        score_ceiling = max(score)

        def marginal_cost(rank: int):
            raises_active_bucket = 1.0 if active[rank] + 1 > active_ceiling else 0.0
            raises_committed_bucket = (
                0.5 if committed[rank] + 1 > committed_ceiling else 0.0
            )
            new_score = (
                eff[rank]
                + 1.0
                + (total_tokens[rank] + estimated_tokens) / kv_equiv_tokens
            )
            score_growth = max(0.0, new_score - score_ceiling)
            if tight_balance:
                active_above_min = float(active[rank] - min_active)
                committed_above_min = float(committed[rank] - min_committed)
                marginal = (
                    slot_penalty
                    * (
                        raises_active_bucket
                        + max(active_above_min, committed_above_min)
                        + raises_committed_bucket
                    )
                    + score_growth
                )
                return (
                    round(marginal, 6),
                    active[rank],
                    committed[rank],
                    round(new_score, 6),
                    total_tokens[rank],
                    rank,
                )
            marginal = (
                slot_penalty * (raises_active_bucket + raises_committed_bucket)
                + score_growth
            )
            # Rounded so float noise cannot order two ranks in the same state.
            return (
                round(marginal, 6),
                round(new_score, 6),
                committed[rank],
                active[rank],
                total_tokens[rank],
                rank,
            )

        return min(admitted, key=marginal_cost)

    @staticmethod
    def select_kv_balanced_rank(
        *,
        ranks,
        active,
        total_reqs,
        total_tokens,
        estimated_tokens: int,
        req_slack: int,
        slot_tokens: int,
    ) -> int:
        """The rank whose marginal decode-step cost is lowest, priced in KV tokens.

        A decode step splits in two: FlashMLA and the indexer scale with the busiest
        rank's KV tokens, while the dense projections and the shared expert scale
        with the request-slot ceiling every attention-DP rank pads up to.
        ``slot_tokens`` is the exchange rate between the two, so one number orders
        both effects.

        ``active`` and ``total_tokens`` cover every rank (both ceilings are global);
        ``ranks`` holds the ranks that may receive the request.
        """
        candidates = list(ranks)
        min_reqs = min(total_reqs[i] for i in candidates)
        # A rank far behind on queue length only queues the request while another
        # rank runs it, however cheap its KV footprint looks.
        admitted = [i for i in candidates if total_reqs[i] <= min_reqs + req_slack]
        slot_ceiling = max(active)
        kv_ceiling = max(total_tokens)

        def marginal_cost(rank: int):
            # The decode grid of a dsv41_sm90 decode role captures every bs in
            # 1..max_bs (generate_decode_cuda_graph_batch_sizes), so one more
            # active request is one more padded slot, on every rank.
            extra_slots = max(0, active[rank] + 1 - slot_ceiling)
            # Hiding under the current straggler costs no attention time at all.
            kv_growth = max(0, total_tokens[rank] + estimated_tokens - kv_ceiling)
            return (
                extra_slots * slot_tokens + kv_growth,
                total_tokens[rank],
                total_reqs[rank],
                rank,
            )

        return min(admitted, key=marginal_cost)

    def __init__(self, num_dp_ranks: int, *, count_in_flight: bool = False):
        self.num_dp_ranks = num_dp_ranks
        self.running_requests = [0] * num_dp_ranks
        self.waiting_requests = [0] * num_dp_ranks
        self.total_requests = [0] * num_dp_ranks
        self.total_tokens = [0] * num_dp_ranks
        self.last_timestamp = [0.0] * num_dp_ranks
        # Count the requests sent to a rank that its last snapshot does not include
        # yet (sent minus the rank's received counter) instead of letting a refresh
        # erase them, and skip ranks at their request cap.
        self.count_in_flight = count_in_flight
        self.bucket_aware = (
            count_in_flight
            and os.environ.get("SGLANG_OPT_DP_DECODE_BUCKET_AWARE", "1") != "0"
        )
        # SGLANG_OPT_DP_KV_BUCKET_BALANCE: rank by marginal step cost (KV tokens of
        # the busiest rank plus the padded request-slot ceiling) instead of by queue
        # length, which long-context decode skews.
        self.kv_bucket_balance = count_in_flight and self._env_flag(
            "SGLANG_OPT_DP_KV_BUCKET_BALANCE"
        )
        self.kv_req_slack = self._env_int("SGLANG_OPT_DP_KV_REQ_SLACK", 4, minimum=0)
        self.kv_slot_tokens = self._env_int(
            "SGLANG_OPT_DP_KV_SLOT_TOKENS", self.KV_SLOT_TOKENS_DEFAULT, minimum=0
        )
        # SGLANG_OPT_DP_SPARSE_COST_BALANCE: rank by committed request count first
        # (running + waiting + in flight), for sparse MLA whose step cost does not
        # follow KV length. Wins over SGLANG_OPT_DP_KV_BUCKET_BALANCE when both are set.
        want_sparse_balance = sparse_cost_balance_requested()
        if want_sparse_balance and not count_in_flight:
            logger.warning(
                "SGLANG_OPT_DP_SPARSE_COST_BALANCE=1 ignored because count_in_flight is "
                "disabled (pass --load-balance-method total_tokens or total_requests)."
            )
        self.sparse_cost_balance = count_in_flight and want_sparse_balance
        self.sparse_tight_balance = (
            self.sparse_cost_balance and envs.SGLANG_OPT_DP_SPARSE_TIGHT_BALANCE.get()
        )
        self.sparse_req_slack = self._env_int(
            "SGLANG_OPT_DP_SPARSE_REQ_SLACK",
            0 if self.sparse_tight_balance else 1,
            minimum=0,
        )
        self.sparse_kv_equiv_tokens = self._env_int(
            "SGLANG_OPT_DP_SPARSE_KV_EQUIV_TOKENS",
            (
                self.SPARSE_TIGHT_KV_EQUIV_TOKENS_DEFAULT
                if self.sparse_tight_balance
                else self.SPARSE_KV_EQUIV_TOKENS_DEFAULT
            ),
            minimum=1024,
        )
        # Both arbitrary: no sweep behind 2.5 slots per raised ceiling or 0.75.
        self.sparse_slot_penalty = self._env_float(
            "SGLANG_OPT_DP_SPARSE_SLOT_PENALTY", 2.5, minimum=0.0
        )
        self.sparse_waiting_weight = self._env_float(
            "SGLANG_OPT_DP_SPARSE_WAITING_WEIGHT",
            (
                self.SPARSE_TIGHT_WAITING_WEIGHT_DEFAULT
                if self.sparse_tight_balance
                else 0.75
            ),
            minimum=0.0,
        )
        # Every policy here spends the request's estimated tokens, so
        # TOTAL_REQUESTS dispatch has to carry them too.
        self.tracks_estimated_tokens = (
            self.bucket_aware or self.kv_bucket_balance or self.sparse_cost_balance
        )
        if self.sparse_cost_balance:
            logger.info(
                "DP dispatch: sparse-MLA count-first%s (req slack %d, %d KV tokens per "
                "request slot, slot penalty %.2f, waiting weight %.2f)%s.",
                " [tight]" if self.sparse_tight_balance else "",
                self.sparse_req_slack,
                self.sparse_kv_equiv_tokens,
                self.sparse_slot_penalty,
                self.sparse_waiting_weight,
                (
                    "; SGLANG_OPT_DP_KV_BUCKET_BALANCE is overridden"
                    if self.kv_bucket_balance
                    else ""
                ),
            )
        elif self.kv_bucket_balance:
            logger.info(
                "DP dispatch: KV-skew-aware (req slack %d, %d KV tokens per padded "
                "request slot).",
                self.kv_req_slack,
                self.kv_slot_tokens,
            )
        self.num_sent = [0] * num_dp_ranks if count_in_flight else None
        self.num_received = [0] * num_dp_ranks if count_in_flight else None
        # Estimated tokens of each in-flight request, oldest first: a socket keeps
        # order, so the oldest sends are the ones a newer snapshot has received.
        self.in_flight_tokens: list[deque[int]] | None = (
            [deque() for _ in range(num_dp_ranks)] if count_in_flight else None
        )
        self.max_running_requests = [0] * num_dp_ranks if count_in_flight else None
        self.pd_queue_slots = (
            [None] * num_dp_ranks if self.sparse_cost_balance else None
        )
        self.decode_kv_headroom = (
            [None] * num_dp_ranks if self.sparse_cost_balance else None
        )

    def update_budget(self, loads):
        """Update budget from shm snapshots, skipping stale reads."""
        for load in loads:
            if load.timestamp == self.last_timestamp[load.dp_rank]:
                continue
            self.last_timestamp[load.dp_rank] = load.timestamp
            self.running_requests[load.dp_rank] = load.num_running_reqs
            self.waiting_requests[load.dp_rank] = load.num_waiting_reqs
            self.total_requests[load.dp_rank] = (
                load.num_running_reqs + load.num_waiting_reqs
            )
            self.total_tokens[load.dp_rank] = load.num_total_tokens
            if self.sparse_cost_balance:
                self.pd_queue_slots[load.dp_rank] = getattr(
                    load, "pd_queue_slots", None
                )
                self.decode_kv_headroom[load.dp_rank] = getattr(
                    load, "decode_kv_headroom", None
                )
            if self.count_in_flight:
                self._retire_received(load)

    def _retire_received(self, load) -> None:
        rank = load.dp_rank
        self.max_running_requests[rank] = load.max_running_requests
        self.num_received[rank] = max(self.num_received[rank], load.num_received_reqs)
        in_flight = self.in_flight_tokens[rank]
        num_in_flight = max(0, self.num_sent[rank] - self.num_received[rank])
        while len(in_flight) > num_in_flight:
            in_flight.popleft()

    def note_sent(self, rank: int, estimated_tokens: int) -> None:
        """Count a request sent to ``rank`` outside ``dispatch`` (routed, health check)."""
        if self.count_in_flight:
            self.num_sent[rank] += 1
            self.in_flight_tokens[rank].append(estimated_tokens)

    def dispatch(self, method: LoadBalanceMethod, estimated_tokens: int = 0):
        if self.count_in_flight and method in (
            LoadBalanceMethod.TOTAL_REQUESTS,
            LoadBalanceMethod.TOTAL_TOKENS,
        ):
            return self._dispatch_counting_in_flight(estimated_tokens)
        if method == LoadBalanceMethod.TOTAL_REQUESTS:
            target_rank = self.total_requests.index(min(self.total_requests))
        elif method == LoadBalanceMethod.TOTAL_TOKENS:
            # Use total_requests as a tie-breaker when total_tokens are equal
            target_rank = min(
                range(self.num_dp_ranks),
                key=lambda i: (self.total_tokens[i], self.total_requests[i]),
            )
        else:
            return None

        # Increment the load of that worker by one as a heuristic
        self.total_requests[target_rank] += 1
        self.total_tokens[target_rank] += estimated_tokens
        return target_rank

    def _dispatch_counting_in_flight(self, estimated_tokens: int) -> int:
        total_reqs_with_inflight = [
            self.total_requests[i] + len(self.in_flight_tokens[i])
            for i in range(self.num_dp_ranks)
        ]
        total_tokens_with_inflight = [
            self.total_tokens[i] + sum(self.in_flight_tokens[i])
            for i in range(self.num_dp_ranks)
        ]
        ranks = range(self.num_dp_ranks)
        if self.sparse_cost_balance:
            # A full PD queue rejects a fresh request. A rank at its running
            # cap can still queue it; consider PD room before the running cap.
            ranks = [
                i
                for i in ranks
                if self.pd_queue_slots[i] is None
                or self.pd_queue_slots[i] > len(self.in_flight_tokens[i])
            ] or ranks
            # Prefer a peer with room to a rank whose prealloc queue would stall.
            ranks = [
                i
                for i in ranks
                if self.decode_kv_headroom[i] is None
                or self.decode_kv_headroom[i].covers(
                    estimated_tokens, self.in_flight_tokens[i]
                )
            ] or ranks
        # A rank at its cap would only queue the request while another has room.
        ranks = [
            i
            for i in ranks
            if not self.max_running_requests[i]
            or total_reqs_with_inflight[i] < self.max_running_requests[i]
        ] or ranks
        if self.sparse_cost_balance:
            target_rank = self.select_sparse_cost_rank(
                ranks=ranks,
                running=self.running_requests,
                waiting=self.waiting_requests,
                in_flight_counts=[len(q) for q in self.in_flight_tokens],
                total_tokens=total_tokens_with_inflight,
                estimated_tokens=estimated_tokens,
                req_slack=self.sparse_req_slack,
                kv_equiv_tokens=self.sparse_kv_equiv_tokens,
                slot_penalty=self.sparse_slot_penalty,
                waiting_weight=self.sparse_waiting_weight,
                tight_balance=self.sparse_tight_balance,
            )
            self.note_sent(target_rank, estimated_tokens)
            return target_rank
        if self.kv_bucket_balance:
            target_rank = self.select_kv_balanced_rank(
                ranks=ranks,
                active=[
                    self.running_requests[i] + len(self.in_flight_tokens[i])
                    for i in range(self.num_dp_ranks)
                ],
                total_reqs=total_reqs_with_inflight,
                total_tokens=total_tokens_with_inflight,
                estimated_tokens=estimated_tokens,
                req_slack=self.kv_req_slack,
                slot_tokens=self.kv_slot_tokens,
            )
            self.note_sent(target_rank, estimated_tokens)
            return target_rank
        if self.bucket_aware:
            # Every attention-DP rank pads to the global maximum. Spend at most
            # one request of queue imbalance to avoid increasing that ceiling.
            active = [
                self.running_requests[i] + len(self.in_flight_tokens[i])
                for i in range(self.num_dp_ranks)
            ]
            max_active = max(active)
            min_reqs = min(total_reqs_with_inflight[i] for i in ranks)
            ranks = [i for i in ranks if total_reqs_with_inflight[i] <= min_reqs + 1]
            loads = [
                (
                    active[i] + 1 > max_active,
                    total_reqs_with_inflight[i],
                    total_tokens_with_inflight[i],
                )
                for i in range(self.num_dp_ranks)
            ]
        else:
            loads = [
                (total_reqs_with_inflight[i], total_tokens_with_inflight[i])
                for i in range(self.num_dp_ranks)
            ]
        target_rank = min(ranks, key=lambda i: loads[i])
        self.note_sent(target_rank, estimated_tokens)
        return target_rank


class DataParallelController:
    """A controller that dispatches requests to multiple data parallel workers."""

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_scheduler_process_func: Callable,
        prelaunched_schedulers: (
            dict[tuple[int, int], tuple[int, Connection]] | None
        ) = None,
    ) -> None:
        # Parse args
        self.server_args = server_args
        self.port_args = port_args
        self.load_balance_method = LoadBalanceMethod.from_str(
            get_parallel().load_balance_method
        )
        self.run_scheduler_process_func = run_scheduler_process_func
        self.prelaunched_schedulers = prelaunched_schedulers

        # Init inter-process communication
        self.context = zmq.Context(1 + get_parallel().num_dp_ranks)
        self.send_to_tokenizer = None
        if get_parallel().node_rank == 0:
            self.recv_from_tokenizer = get_zmq_socket(
                self.context, zmq.PULL, port_args.scheduler_input_ipc_name, False
            )
            # Lets an unroutable request be aborted back to its client.
            self.send_to_tokenizer = get_zmq_socket(
                self.context, zmq.PUSH, port_args.tokenizer_ipc_name, False
            )

        # Dispatch method
        self.round_robin_counter = 0
        self.health_round_robin_counter = 0
        dispatch_lookup = {
            LoadBalanceMethod.ROUND_ROBIN: self.round_robin_scheduler,
            LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM: self.follow_bootstrap_room_scheduler,
            LoadBalanceMethod.TOTAL_REQUESTS: self.total_requests_scheduler,
            LoadBalanceMethod.TOTAL_TOKENS: self.total_tokens_scheduler,
        }
        self.dispatching = dispatch_lookup[self.load_balance_method]
        self.refresh_load_budget_on_dispatch = self.load_balance_method in (
            LoadBalanceMethod.TOTAL_REQUESTS,
            LoadBalanceMethod.TOTAL_TOKENS,
        )

        parallel = get_parallel()
        self.launch_dp_size: int = parallel.num_dp_ranks
        self.attn_replica_size = attn_replica_size()
        if (
            get_exec().moe.elastic_ep_backend is not None
            and parallel.max_ep_size is not None
            and parallel.max_ep_size > parallel.tp_size
        ):
            self.max_dp_size = physical_ep_size_to_dp_size(
                parallel.max_ep_size,
                self.attn_replica_size,
            )
        else:
            self.max_dp_size = parallel.num_dp_ranks
        assert self.max_dp_size >= self.launch_dp_size, (
            f"maximum DP size ({self.max_dp_size}) must be >= "
            f"--dp ({self.launch_dp_size})."
        )

        self.dp_active: list[bool] = [True] * self.launch_dp_size + [False] * (
            self.max_dp_size - self.launch_dp_size
        )

        self.dp_budget = DPBudget(
            get_parallel().num_dp_ranks,
            count_in_flight=dsv41_counts_in_flight(
                load_balance_method=self.load_balance_method,
                elastic_dp=(
                    self.max_dp_size > self.launch_dp_size
                    or getattr(server_args, "elastic_ep_backend", None) is not None
                    or get_exec().moe.elastic_ep_backend is not None
                ),
            ),
        )
        self.load_snapshot_reader = create_load_snapshot_reader(
            port_args,
            caller="DataParallelController",
        )
        self._last_refresh_time = 0.0

        # To protect changing env vars to set CUDA_VISIBLE_DEVICES.
        self.env_lock = threading.Lock()
        self._scheduler_init_info_lock = threading.Lock()
        self._scheduler_init_infos: list[dict] = []

        # Launch data parallel workers
        self.scheduler_procs = []
        self.local_kv_hint_sources = []
        self.local_kv_event_sources = []
        self.workers: list[zmq.Socket | None] = [None] * self.max_dp_size
        self.status: list[bool] = list(self.dp_active)
        self._active_workers: list[int] = list(range(self.launch_dp_size))
        self._active_count_cache: int = self.launch_dp_size
        # Slots draining for a shrink: still sent control messages, but not requests.
        self._draining_slots: set[int] = set()

        if get_parallel().attn_dp_enabled:
            self.launch_dp_attention_schedulers(server_args, port_args)
            # When local control broadcast is enabled, send control messages to
            # every DP group leader (attn_tp_rank=0) so each leader broadcasts
            # within its own attn_tp_group instead of the full tp_group.
            # Otherwise fall back to the original behaviour: send to only the
            # first leader, which then broadcasts over the full tp_group.
            self.control_message_step = (
                1 if is_control_broadcast_local() else get_parallel().tp_size
            )
        else:
            self.launch_dp_schedulers(server_args, port_args)
            self.control_message_step = 1

        self.init_dispatcher()

        self.soft_watchdog = Watchdog.create(
            debug_name="DataParallelController",
            watchdog_timeout=get_device().soft_watchdog_timeout,
            soft=True,
            test_stuck_time=envs.SGLANG_TEST_STUCK_DP_CONTROLLER.get(),
        )

        if get_observability().enable_metrics:
            start_cpu_monitor_thread("data_parallel_controller")

    def _send_to_worker(self, slot: int, obj) -> None:
        if slot not in self._draining_slots:
            sock_send(self.workers[slot], obj)
            return
        # A retiree exits before the DPC learns it left, and a blocking send to its
        # peerless PUSH socket would wedge this loop. A live peer never refuses
        # (SNDHWM=0), so only a departed retiree's message is dropped.
        try:
            sock_send(self.workers[slot], obj, flags=zmq.NOBLOCK)
        except zmq.Again:
            logger.debug("[DPC] retiring slot %d has left; dropped %s", slot, type(obj))

    def send_to_all_workers(self, obj):
        for i, worker in enumerate(self.workers):
            if worker is not None and self.status[i]:
                self._send_to_worker(i, obj)

    def send_control_message(self, obj):
        for i in self._active_workers[:: self.control_message_step]:
            if self.workers[i] is not None:
                self._send_to_worker(i, obj)

    def update_active_ranks(self, ranks: ActiveRanksOutput):
        if len(ranks.status) != self.max_dp_size:
            logger.warning(
                "[DPC] update_active_ranks: status len=%d != max_dp_size=%d; "
                "ignoring update",
                len(ranks.status),
                self.max_dp_size,
            )
            return

        self.status = [
            self.dp_active[i] and bool(ranks.status[i]) for i in range(self.max_dp_size)
        ]
        self._refresh_active_workers()

    def add_elastic_workers(self, slot_offset: int, slot_count: int):
        """Activate a range of pre-bound worker slots."""
        end = slot_offset + slot_count
        if end > self.max_dp_size:
            raise ValueError(
                f"[Elastic EP] add_elastic_workers: slot_offset={slot_offset} + "
                f"slot_count={slot_count} exceeds max_dp_size={self.max_dp_size}. "
                f"Restart with a larger --max-ep-size."
            )

        for slot in range(slot_offset, end):
            if self.dp_active[slot]:
                logger.debug(
                    "[Elastic EP] add_elastic_workers: slot %d already active; "
                    "skipping",
                    slot,
                )
                continue
            assert self.workers[slot] is not None, (
                f"[Elastic EP] add_elastic_workers: slot {slot} was not "
                f"pre-bound at launch; expected a primary-bound PUSH socket."
            )
            self.dp_active[slot] = True
            self.status[slot] = True

        self._refresh_active_workers()
        logger.debug(
            "[Elastic EP] DataParallelController activated slots %s "
            "(active=%d / max=%d)",
            list(range(slot_offset, end)),
            self._active_count_cache,
            self.max_dp_size,
        )

    def remove_elastic_workers(self, slot_offset: int, slot_count: int):
        """Deactivate retired slots, keeping ZMQ sockets bound for a later regrow."""
        end = slot_offset + slot_count
        if end > self.max_dp_size:
            raise ValueError(
                f"remove_elastic_workers: {slot_offset}+{slot_count} > {self.max_dp_size}"
            )
        for slot in range(slot_offset, end):
            self.dp_active[slot] = self.status[slot] = False
        self._refresh_active_workers()

    def _dispatch_elastic_scale_request(self, obj: ScaleElasticEPReqInput) -> None:
        """Forward so retirees start draining, then stop routing new work to them."""
        self.send_control_message(obj)
        if obj.new_ep_size < self._active_count_cache:
            # Retirees are the contiguous tail of the active list.
            self._draining_slots = {
                slot for slot in self._active_workers if slot >= obj.new_ep_size
            }

    def _dispatch_elastic_scale_update(self, msg: ElasticScaleUpdateReq) -> None:
        # Terminal either way: the slots are gone, or the shrink failed and they stay.
        self._draining_slots = set()
        # A failure reaches here only when ranks departed; it carries their slots.
        if msg.direction == "shrink":
            self.remove_elastic_workers(msg.slot_offset, msg.slot_count)
        else:
            self.add_elastic_workers(msg.slot_offset, msg.slot_count)

    def _routable_workers(self) -> list[int]:
        """Active workers that may receive new requests (excludes draining slots)."""
        if not self._draining_slots:
            return self._active_workers
        return [
            slot for slot in self._active_workers if slot not in self._draining_slots
        ]

    def _refresh_active_workers(self) -> None:
        self._active_workers = [
            i for i, active in enumerate(self.dp_active) if active and self.status[i]
        ]
        self._active_count_cache = len(self._active_workers)

    def refresh_load_budget(self):
        # Throttle to at most once per 20ms.  When a burst of requests
        # arrives, dispatching_with_trace() calls this before every
        # dispatch.  Each call reads the latest scheduler snapshot and
        # overwrites the speculative +1 increments that DPBudget.dispatch()
        # added for previously dispatched requests in this burst.  Without
        # throttling, the budget resets to the (stale) scheduler-reported
        # value on every request, causing the entire burst to land on a
        # single DP rank.  The 20ms interval lets the burst complete
        # using speculative counters, then refreshes from the real
        # scheduler load for the next batch.
        now = time.perf_counter()
        if now - self._last_refresh_time < 0.02:
            return
        self._last_refresh_time = now
        self.dp_budget.update_budget(self.load_snapshot_reader.read_all())

    def dispatching_with_trace(self, req: Req, refresh_load_budget: bool = True):
        is_health_check = is_health_check_generate_req(req)
        if (
            not is_health_check
            and refresh_load_budget
            and self.refresh_load_budget_on_dispatch
        ):
            self.refresh_load_budget()

        time_stats = DPControllerReqTimeStats.new_from_obj(
            unwrap_from_pickle(req.time_stats)
        )

        time_stats.set_dp_dispatch_time()
        req.time_stats = wrap_as_pickle(time_stats)
        if is_health_check:
            self.dispatch_health_check(req)
        else:
            self.dispatching(req)
        req.time_stats = time_stats
        req.time_stats.set_dp_dispatch_finish_time()

    def dispatch_batch_generate(self, batch_req: BatchTokenizedGenerateReqInput):
        has_user_request = any(
            not is_health_check_generate_req(req) for req in batch_req
        )
        if has_user_request and self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()
        self._dispatch_batch_items(batch_req)

    def dispatch_batch_embedding(self, batch_req: BatchTokenizedEmbeddingReqInput):
        if self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()
        self._dispatch_batch_items(batch_req)

    def _dispatch_batch_items(self, batch_req) -> None:
        # Per item: the batch has no rid to abort, and one unroutable item must not
        # strand the rest.
        for req in batch_req:
            try:
                self.dispatching_with_trace(req, refresh_load_budget=False)
            except DPRoutingUnavailable as exc:
                logger.warning("[DPC] %s (%s)", exc, type(req).__name__)
                self._abort_undispatchable(req, str(exc))

    def init_dispatcher(self):
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.dispatching_with_trace),
                (TokenizedEmbeddingReqInput, self.dispatching_with_trace),
                (BatchTokenizedGenerateReqInput, self.dispatch_batch_generate),
                (BatchTokenizedEmbeddingReqInput, self.dispatch_batch_embedding),
                (BlockReqInput, self.send_to_all_workers),
                (ProfileReq, self.send_to_all_workers),
                # A scheduler ignores an abort for a rid it has not received yet,
                # so every DP rank gets the abort on the socket its requests use.
                (AbortReq, self.send_to_all_workers),
                (ActiveRanksOutput, self.update_active_ranks),
                (ElasticScaleUpdateReq, self._dispatch_elastic_scale_update),
                (ElasticDrainClearReq, lambda _: self._draining_slots.clear()),
                (ScaleElasticEPReqInput, self._dispatch_elastic_scale_request),
            ]
        )
        self._request_dispatcher.add_fallback_fn(self.send_control_message)

    def launch_dp_schedulers(self, server_args, port_args):
        base_gpu_id = 0

        threads = []
        sockets = []
        ready_events = []
        for dp_rank in range(get_parallel().num_dp_ranks):
            tmp_port_args = PortArgs.init_new(server_args)
            tmp_port_args.tokenizer_ipc_name = port_args.tokenizer_ipc_name
            tmp_port_args.detokenizer_ipc_name = port_args.detokenizer_ipc_name
            tmp_port_args.instance_id = port_args.instance_id

            # This port is checked free in PortArgs.init_new.
            # We hold it first so that the next dp worker gets a different port
            sockets.append(bind_port(tmp_port_args.nccl_port))

            ready_event = threading.Event()
            ready_events.append(ready_event)

            # Create a thread for each worker
            thread = threading.Thread(
                target=self.launch_tensor_parallel_group_thread,
                args=(server_args, tmp_port_args, base_gpu_id, dp_rank, ready_event),
            )
            threads.append(thread)
            base_gpu_id += (
                get_parallel().tp_size
                * get_parallel().pp_size
                * get_device().gpu_id_step
            )

            if get_parallel().node_rank == 0:
                self.workers[dp_rank] = get_zmq_socket(
                    self.context,
                    zmq.PUSH,
                    tmp_port_args.scheduler_input_ipc_name,
                    True,
                )

        # Free all sockets before starting the threads to launch TP workers
        for sock in sockets:
            sock.close()

        # Start all threads
        for thread in threads:
            thread.start()
        for event in ready_events:
            event.wait()

    def launch_tensor_parallel_group_thread(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: int,
        ready_event: threading.Event,
    ):
        self.launch_tensor_parallel_group(server_args, port_args, base_gpu_id, dp_rank)
        ready_event.set()

        # This thread cannot be closed because otherwise the `kill_itself_when_parent_died`
        # function in scheduler.py will kill the scheduler.
        while True:
            time.sleep(30 * 24 * 3600)

    def _broadcast_worker_ports(
        self, server_args: ServerArgs, worker_ports: list[int] | None = None
    ) -> list[int]:
        """Broadcast worker ports from node 0 to all other nodes.

        Node 0 acts as the server, waiting for all other nodes to connect and
        sending them the pre-allocated worker ports. Other nodes act as clients,
        connecting to node 0 to receive their copy of the worker ports.

        Args:
            server_args: Server arguments containing node configuration.
            worker_ports: Pre-allocated worker ports to broadcast.

        Returns:
            List of worker ports (same on all nodes after broadcast).
        """
        is_joiner = get_exec().moe.is_ep_offset_joiner
        if get_parallel().dist_init_addr is None or is_joiner:
            na = NetworkAddress(
                get_serving().host or "127.0.0.1",
                get_serving().port + DP_ATTENTION_HANDSHAKE_PORT_DELTA,
            )
        else:
            na = NetworkAddress.parse(get_parallel().dist_init_addr)
            na = NetworkAddress(na.host, na.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA)
        endpoint = na.to_tcp()

        if get_parallel().node_rank == 0:
            # Node 0: Broadcast worker ports to all other nodes
            return self._broadcast_ports_as_server(
                endpoint, get_parallel().nnodes - 1, worker_ports
            )
        else:
            # Other nodes: Receive worker ports from node 0
            return self._receive_ports_as_client(endpoint).worker_ports

    @staticmethod
    def _make_worker_port_handshake(worker_ports: list[int]) -> WorkerPortHandshake:
        parallel = get_parallel()
        return WorkerPortHandshake(
            worker_ports=worker_ports,
            attn_tp_size=parallel.attn_tp_size,
            attn_cp_size=parallel.attn_cp_size,
        )

    def _broadcast_ports_as_server(
        self, endpoint: str, expected_clients: int, worker_ports: list[int]
    ) -> list[int]:
        """Broadcast worker ports to all client nodes."""
        logger.debug(f"Broadcasting worker ports to {expected_clients} client nodes")
        logger.debug(f"Worker ports: {worker_ports}")
        handshake = self._make_worker_port_handshake(worker_ports)

        rep_socket = get_zmq_socket(self.context, zmq.REP, endpoint, True)

        try:
            connected_clients = 0
            while connected_clients < expected_clients:
                # Wait for client handshake
                client_rank = sock_recv(rep_socket)
                logger.debug(f"Received handshake from node {client_rank}")

                # Send worker ports to client
                sock_send(rep_socket, wrap_as_pickle(handshake))
                connected_clients += 1
                logger.debug(
                    f"Sent worker ports to {connected_clients}/{expected_clients} nodes"
                )

            logger.debug("Worker port broadcast completed")
            return worker_ports
        finally:
            if get_exec().moe.elastic_ep_backend is None:
                rep_socket.close()
            else:
                threading.Thread(
                    target=self._reply_ports_as_server,
                    args=(rep_socket, handshake),
                    daemon=True,
                ).start()

    def _reply_ports_as_server(
        self, rep_socket: zmq.Socket, handshake: WorkerPortHandshake
    ):
        """Serve pre-bound worker ports and topology to elastic joiners."""
        while True:
            try:
                client_rank = sock_recv(rep_socket)
            except Exception:
                logger.exception(
                    "Failed to recv/decode handshake in reply thread; continue"
                )
                continue
            logger.debug(f"Received handshake from node {client_rank}")

            # Send worker ports to client
            sock_send(rep_socket, wrap_as_pickle(handshake))
            logger.debug(f"Sent worker ports to node {client_rank}")

    def _receive_ports_as_client(self, endpoint: str) -> WorkerPortHandshake:
        """Receive worker ports from the server node."""
        logger.debug("Connecting to node 0 to receive worker ports")
        node_rank = get_parallel().node_rank

        req_socket = get_zmq_socket(self.context, zmq.REQ, endpoint, False)
        req_socket.setsockopt(zmq.RCVTIMEO, 600 * 1000)  # 10 minute timeout
        req_socket.setsockopt(zmq.SNDTIMEO, 600 * 1000)

        try:
            # Send handshake with our node rank
            sock_send(req_socket, wrap_as_pickle(str(node_rank)))

            # Receive worker ports
            handshake = sock_recv(req_socket)
            if not isinstance(handshake, WorkerPortHandshake):
                raise RuntimeError("Invalid worker-port handshake from node 0")
            logger.debug(
                f"Received {len(handshake.worker_ports)} worker ports from node 0"
            )
            return handshake
        except zmq.Again:
            logger.error("Timeout waiting for worker ports from node 0")
            raise RuntimeError(
                "Failed to receive worker ports from node 0 within timeout"
            )
        finally:
            req_socket.close()

    def launch_dp_attention_schedulers(
        self, server_args: ServerArgs, port_args: PortArgs
    ):
        if get_parallel().dist_init_addr is None:
            bind_host = "127.0.0.1"
        else:
            bind_host = NetworkAddress.parse(get_parallel().dist_init_addr).host

        worker_ports = []
        if get_exec().moe.is_ep_offset_joiner:
            # Offset joiners connect to their pre-bound primary worker sockets.
            primary = NetworkAddress.parse(get_parallel().dist_init_addr)
            primary_endpoint = NetworkAddress(
                primary.host, primary.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA
            ).to_tcp()
            handshake = self._receive_ports_as_client(primary_endpoint)
            parallel = get_parallel()
            validate_matching_attention_topology(
                primary_attn_tp_size=handshake.attn_tp_size,
                primary_attn_cp_size=handshake.attn_cp_size,
                joining_attn_tp_size=parallel.attn_tp_size,
                joining_attn_cp_size=parallel.attn_cp_size,
            )
            primary_replica_size = handshake.attn_tp_size * handshake.attn_cp_size
            offset = physical_ep_rank_to_dp_rank(
                parallel.ep_join_rank_offset,
                primary_replica_size,
            )
            broadcasted_ports = handshake.worker_ports[
                offset : offset + parallel.num_dp_ranks
            ]
            if len(broadcasted_ports) != parallel.num_dp_ranks:
                raise ValueError(
                    "Primary has insufficient reserved attention-DP worker ports "
                    f"for join offset {parallel.ep_join_rank_offset} "
                    f"(requested {parallel.num_dp_ranks}, got "
                    f"{len(broadcasted_ports)})."
                )
        elif get_parallel().node_rank == 0:
            # Elastic primaries reserve sockets for the maximum DP size.
            bind_count = (
                self.max_dp_size
                if get_exec().moe.elastic_ep_backend is not None
                else get_parallel().num_dp_ranks
            )
            for slot in range(bind_count):
                worker_port, worker_socket = get_zmq_socket_on_host(
                    self.context, zmq.PUSH, host=bind_host, restrict_peers=True
                )
                worker_ports.append(worker_port)
                self.workers[slot] = worker_socket
                logger.debug(
                    "Assigned port %s to worker slot %s on host %s",
                    worker_port,
                    slot,
                    bind_host,
                )
            broadcasted_ports = self._broadcast_worker_ports(server_args, worker_ports)
        else:
            broadcasted_ports = self._broadcast_worker_ports(server_args, None)

        self.launch_tensor_parallel_group(
            server_args, port_args, 0, None, broadcasted_ports
        )

    def launch_tensor_parallel_group(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: int | None,
        worker_ports: list[int] | None = None,
    ):
        if not get_parallel().attn_dp_enabled:
            logger.info(f"Launch DP{dp_rank} starting at GPU #{base_gpu_id}.")

        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
        )

        scheduler_pipe_readers = []

        pp_size_per_node = max(get_parallel().pp_size // get_parallel().nnodes, 1)
        nnodes_per_pp_rank = max(get_parallel().nnodes // get_parallel().pp_size, 1)
        pp_rank_range = range(
            pp_size_per_node * (get_parallel().node_rank // nnodes_per_pp_rank),
            pp_size_per_node * (get_parallel().node_rank // nnodes_per_pp_rank + 1),
        )

        nnodes_per_tp_group = nnodes_per_pp_rank
        tp_size_per_node = get_parallel().tp_size // nnodes_per_tp_group
        if get_exec().moe.is_ep_offset_joiner:
            # Offset joiners enumerate their full local TP span.
            tp_rank_range = range(get_parallel().tp_size)
            tp_size_per_node = get_parallel().tp_size
        else:
            tp_rank_range = range(
                tp_size_per_node * (get_parallel().node_rank % nnodes_per_tp_group),
                tp_size_per_node * (get_parallel().node_rank % nnodes_per_tp_group + 1),
            )

        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                rank_port_args = port_args

                if get_parallel().attn_dp_enabled:
                    # dp attention has different sharding logic
                    _, _, dp_rank, _ = compute_dp_attention_world_info(
                        tp_rank,
                        get_parallel().tp_size,
                        get_parallel().attn_dp_size,
                        get_parallel().attn_cp_size,
                    )
                    # compute zmq ports for this dp rank
                    rank_port_args = PortArgs.init_new(
                        server_args, dp_rank, worker_ports
                    )
                    if get_exec().moe.is_ep_offset_joiner:
                        primary_addr = NetworkAddress.parse(
                            get_parallel().dist_init_addr
                        )
                        primary_port_base = primary_addr.port + 1
                        rank_port_args.tokenizer_ipc_name = NetworkAddress(
                            primary_addr.host, primary_port_base
                        ).to_tcp()
                        rank_port_args.detokenizer_ipc_name = NetworkAddress(
                            primary_addr.host, primary_port_base + 1
                        ).to_tcp()
                    # Data parallelism reuses the tensor parallelism group,
                    # so all dp ranks should use the same nccl port.
                    rank_port_args.nccl_port = port_args.nccl_port
                    rank_port_args.instance_id = port_args.instance_id

                gpu_id = local_worker_gpu_id(
                    get_device().base_gpu_id,
                    get_device().gpu_id_step,
                    tp_size_per_node,
                    tp_rank,
                    pp_rank,
                    pp_size_per_node,
                    dp_gpu_offset=base_gpu_id,
                )
                # Derive the child's EP rank for its display label.
                moe_ep_rank = (
                    tp_rank
                    % (get_parallel().tp_size // get_parallel().moe_dp_size)
                    // (
                        get_parallel().tp_size
                        // get_parallel().moe_dp_size
                        // get_parallel().ep_size
                    )
                )

                # Scheduler internals use local ranks; logs use global ranks.
                offset = get_parallel().ep_join_rank_offset
                dp_offset = physical_ep_rank_to_dp_rank(offset, self.attn_replica_size)
                display_tp_rank = tp_rank + offset
                display_moe_ep_rank = moe_ep_rank + offset
                display_dp_rank = dp_rank + dp_offset if dp_rank is not None else None

                with self.env_lock, maybe_reindex_device_id(gpu_id) as gpu_id:
                    scheduler_args = (
                        server_args,
                        rank_port_args,
                        gpu_id,
                        tp_rank,
                        pp_rank,
                        dp_rank,
                    )
                    display_ranks = (
                        display_tp_rank,
                        display_dp_rank,
                        display_moe_ep_rank,
                    )
                    if self.prelaunched_schedulers is not None:
                        _, reader = self.prelaunched_schedulers[pp_rank, tp_rank]
                        reader.send((scheduler_args, display_ranks))
                    else:
                        reader, writer = mp.Pipe(duplex=False)
                        proc = mp.Process(
                            target=self.run_scheduler_process_func,
                            args=(*scheduler_args, writer, *display_ranks),
                        )
                        with (
                            memory_saver_adapter.configure_subprocess(),
                            numa_utils.configure_subprocess(server_args, gpu_id),
                        ):
                            proc.start()
                        self.scheduler_procs.append(proc)
                scheduler_pipe_readers.append(reader)

        # Wait for model to finish loading
        scheduler_info = []
        for i in range(len(scheduler_pipe_readers)):
            scheduler_info.append(scheduler_pipe_readers[i].recv())

        # Pure-DP TP groups launch concurrently. Their ready replies contain
        # only router sources owned by schedulers on this node.
        hint_sources = [
            source
            for info in scheduler_info
            for source in info.get("kv_hint_sources", [])
        ]
        event_sources = [
            source
            for info in scheduler_info
            for source in info.get("kv_event_sources", [])
        ]
        with self.env_lock:
            # Only a storage backend owning a router source reports any.
            self.local_kv_hint_sources.extend(hint_sources)
            self.local_kv_event_sources.extend(event_sources)

        self._record_scheduler_init_infos(scheduler_info)

    def _record_scheduler_init_infos(self, infos: list[dict]) -> None:
        with self._scheduler_init_info_lock:
            self._scheduler_init_infos.extend(infos)
            self.max_total_num_tokens = infos[0]["max_total_num_tokens"]
            self.max_req_len = infos[0]["max_req_len"]
            self.max_req_input_len = infos[0]["max_req_input_len"]
            self.startup_time = aggregate_scheduler_startup_times(
                info.get("startup_time") for info in self._scheduler_init_infos
            )

    def get_init_info(self) -> dict:
        """Build the parent handshake without dropping or choosing a replica layout."""
        with self._scheduler_init_info_lock:
            init_info = {
                "max_total_num_tokens": self.max_total_num_tokens,
                "max_req_len": self.max_req_len,
                "max_req_input_len": self.max_req_input_len,
                "startup_time": self.startup_time,
            }
            layout = merge_l3_layouts(
                [
                    info.get("hicache_object_layout")
                    for info in self._scheduler_init_infos
                ]
            )
            for info in self._scheduler_init_infos:
                if info.get("router_l3_layout"):
                    init_info["router_l3_layout"] = info["router_l3_layout"]
        if layout is not None:
            init_info["hicache_object_layout"] = layout
        return init_info

    def dispatch_health_check(self, req: Req) -> None:
        # This policy routes by request metadata, not shared load-balancing state.
        if self.load_balance_method == LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM:
            self.follow_bootstrap_room_scheduler(req)
            return

        if self.maybe_external_dp_rank_routing(req):
            return

        # Not a retiring slot: its scheduler may exit before the DPC learns it left.
        active = self._routable_workers()
        if not active:
            raise RuntimeError("No active DP workers are available for health checks.")

        slot = active[self.health_round_robin_counter % len(active)]
        self.health_round_robin_counter = (self.health_round_robin_counter + 1) % len(
            active
        )
        logger.debug(f"Choose worker {slot} for health check")
        # The scheduler counts health checks among the requests it received.
        if self.dp_budget.count_in_flight:
            self.dp_budget.note_sent(slot, _estimated_tokens(req))
        sock_send(self.workers[slot], req)

    def maybe_external_dp_rank_routing(self, req: Req):
        if req.routed_dp_rank is not None:
            rank = req.routed_dp_rank
            if (
                rank < 0
                or rank >= len(self.workers)
                or rank not in self._active_workers
                or rank in self._draining_slots
                or self.workers[rank] is None
            ):
                raise DPRoutingUnavailable(f"DP rank {rank} is not active.")
            logger.debug(f"Direct routing to DP rank {rank}")
            if self.dp_budget.count_in_flight:
                self.dp_budget.note_sent(rank, _estimated_tokens(req))
            sock_send(self.workers[rank], req)
            return True
        return False

    def round_robin_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        active = self._routable_workers()
        if not active:
            raise DPRoutingUnavailable(
                "No active DP workers are available for routing."
            )

        slot = active[self.round_robin_counter % len(active)]
        self.round_robin_counter = (self.round_robin_counter + 1) % len(active)
        logger.debug(f"Choose worker {slot}")
        sock_send(self.workers[slot], req)

    def follow_bootstrap_room_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        if req.bootstrap_room is None:
            # No decode looks it up by room (the Rust frontend assigns none to a
            # request sent straight to a PD server); the scheduler answers or rejects it.
            self.round_robin_scheduler(req)
            return
        target_rank = req.bootstrap_room % len(self.workers)
        sock_send(self.workers[self._redirect_if_draining(target_rank)], req)

    def total_requests_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        estimated_tokens = (
            _estimated_tokens(req) if self.dp_budget.tracks_estimated_tokens else 0
        )
        target_worker = self.dp_budget.dispatch(
            LoadBalanceMethod.TOTAL_REQUESTS, estimated_tokens=estimated_tokens
        )
        sock_send(self.workers[self._redirect_if_draining(target_worker)], req)

    def total_tokens_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        target_worker = self.dp_budget.dispatch(
            LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=_estimated_tokens(req)
        )
        sock_send(self.workers[self._redirect_if_draining(target_worker)], req)

    def _redirect_if_draining(self, slot: int) -> int:
        """Move a pick from the full worker set off a draining slot, round-robin."""
        if slot not in self._draining_slots:
            return slot
        routable = self._routable_workers()
        if not routable:
            raise DPRoutingUnavailable(
                "No active DP workers are available for routing."
            )
        chosen = routable[self.round_robin_counter % len(routable)]
        self.round_robin_counter = (self.round_robin_counter + 1) % len(routable)
        return chosen

    def _abort_undispatchable(self, recv_req, message: str) -> None:
        """Fail the request back to the tokenizer; dropped, its client waits forever."""
        rid = getattr(recv_req, "rid", None)
        if not rid or self.send_to_tokenizer is None:
            return
        try:
            sock_send(self.send_to_tokenizer, AbortReq(rid=rid, abort_message=message))
        except Exception:
            logger.exception("[DPC] could not report rid=%s back to the tokenizer", rid)

    def event_loop(self):
        poller = zmq.Poller()
        poller.register(self.recv_from_tokenizer, zmq.POLLIN)
        watchdog_timeout = get_device().soft_watchdog_timeout
        poll_timeout_ms = 100
        if watchdog_timeout is not None:
            # Wake to feed the watchdog even when requests stop arriving.
            poll_timeout_ms = max(1, min(poll_timeout_ms, int(watchdog_timeout * 500)))

        while True:
            self.soft_watchdog.feed()
            if not poller.poll(poll_timeout_ms):
                continue
            while True:
                self.soft_watchdog.feed()
                try:
                    recv_req = sock_recv(self.recv_from_tokenizer, flags=zmq.NOBLOCK)
                except zmq.ZMQError:
                    break
                try:
                    self._request_dispatcher(recv_req)
                except DPRoutingUnavailable as exc:
                    # Per-request, e.g. a retired-slot pin; other errors still raise.
                    logger.warning("[DPC] %s (%s)", exc, type(recv_req).__name__)
                    self._abort_undispatchable(recv_req, str(exc))


def run_scheduler_process_with_init_pipe(run_scheduler_process_func: Callable, pipe):
    # Unpickling the callable imports the scheduler before waiting for DP setup.
    kill_itself_when_parent_died()
    try:
        scheduler_args, display_ranks = pipe.recv()
        run_scheduler_process_func(*scheduler_args, pipe, *display_ranks)
    finally:
        pipe.close()


def run_data_parallel_controller_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    pipe_writer,
    run_scheduler_process_func: Callable = run_scheduler_process,
    prelaunched_schedulers: dict[tuple[int, int], tuple[int, Connection]] | None = None,
):
    setproctitle.setproctitle("sglang::data_parallel_controller")
    faulthandler.enable()
    kill_itself_when_parent_died()
    parent_process = psutil.Process().parent()

    load_plugins()
    # This process reads the config namespaces before spawning schedulers.
    publish(server_args, role="dp_controller")
    configure_logger(server_args)
    if envs.SGLANG_OPT_DSV41_SM90.get():
        # This process asks the switch too: the dispatch policy.
        initialize_dsv41_sm90(model_config=model_config_of(server_args))
    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        thread_label = "DP Controller"
        if get_disagg().disaggregation_mode == "prefill":
            thread_label = "Prefill DP Controller"
        elif get_disagg().disaggregation_mode == "decode":
            thread_label = "Decode DP Controller"
        trace_set_thread_info(thread_label)

    try:
        controller = DataParallelController(
            server_args, port_args, run_scheduler_process_func, prelaunched_schedulers
        )
        scheduler_pids = (
            [pid for pid, _ in prelaunched_schedulers.values()]
            if prelaunched_schedulers is not None
            else [proc.pid for proc in controller.scheduler_procs if proc is not None]
        )
        init_info = {
            "status": "ready",
            **controller.get_init_info(),
            SCHEDULER_PIDS_ARG: scheduler_pids,
        }
        if controller.local_kv_hint_sources:
            init_info["kv_hint_sources"] = sorted(
                controller.local_kv_hint_sources, key=lambda source: source["dp_rank"]
            )
        # Schedulers report raw event sources only for a storage backend that
        # publishes its own residency.
        if controller.local_kv_event_sources:
            init_info["kv_event_sources"] = sorted(
                controller.local_kv_event_sources, key=lambda source: source["dp_rank"]
            )
        pipe_writer.send(init_info)
        # The primary owns routing for the expanded scheduler set.
        if get_parallel().node_rank == 0 and not get_exec().moe.is_ep_offset_joiner:
            controller.event_loop()
        if prelaunched_schedulers is not None:
            # The launcher owns these processes. Their pipes close when they exit.
            wait([pipe for _, pipe in prelaunched_schedulers.values()])
        for proc in controller.scheduler_procs:
            proc.join()
            logger.error(
                f"Scheduler or DataParallelController {proc.pid} terminated with {proc.exitcode}"
            )
    except Exception:
        logger.error(
            f"DataParallelController hit an exception: {traceback.format_exc()}"
        )
        parent_process.send_signal(signal.SIGQUIT)
