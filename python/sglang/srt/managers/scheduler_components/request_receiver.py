from __future__ import annotations

import logging
import pickle
import secrets
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Sequence,
    Union,
)

import torch
import zmq
from torch.distributed import ReduceOp, all_reduce, barrier

from sglang.srt.disaggregation.utils import prepare_abort
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.distributed.parallel_state import P2PWork, isend_outside_profiler
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    CheckpointReqInput,
    FlushCacheReqInput,
    MMInputsProcessError,
    PreparedRequestBatchWire,
    RequestBatchWire,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    num_input_tokens,
    request_batch_wire,
    sock_recv,
    tokenized_requests,
)
from sglang.srt.managers.load_snapshot import IntakeCounter
from sglang.srt.managers.mm_utils import (
    classify_shm_features,
    discard_shm_features,
    unwrap_shm_features,
)
from sglang.srt.managers.req_types import MultimodalInputs, MultimodalProcessorOutput
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    ShmTagExchange,
    fold_u64,
    get_shm_exchange,
)
from sglang.srt.multimodal.mm_input_validation import MultimodalInputValidator
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_RECV_REQUESTS,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    is_control_broadcast_local,
    uses_multimodal_ipc,
)
from sglang.srt.utils import broadcast_pyobj

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.rust_server.server import RustServer
    from sglang.test.scripted_runtime.scheduler_hook import ScriptedSchedulerHook
    from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
        ScriptedTokenizerRecvProxy,
    )

logger = logging.getLogger(__name__)


def _shm_consensus_groups(parallel) -> List:
    """CPU groups whose ranks open the same SHM segments, in collective order."""
    if parallel.attn_dp_enabled:
        groups = []
        if parallel.attn_tp_size > 1:
            groups.append(parallel.attn_tp_group.cpu_group)
        if parallel.attn_cp_size > 1:
            groups.append(parallel.attn_cp_group.cpu_group)
        return groups
    if parallel.tp_size > 1:
        return [parallel.tp_group.cpu_group]
    return []


def _is_shard_leader(parallel) -> bool:
    return parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0


def _req_broadcast_groups(parallel) -> List:
    """GroupCoordinators carrying a work-request frame from the shard leader."""
    if parallel.attn_dp_enabled:
        groups = []
        if parallel.attn_cp_size > 1 and parallel.attn_tp_rank == 0:
            groups.append(parallel.attn_cp_group)
        if parallel.attn_tp_size > 1:
            groups.append(parallel.attn_tp_group)
        return groups
    if parallel.tp_size > 1:
        return [parallel.tp_group]
    return []


def _pp_peer_rank(parallel, *, stage_delta: int) -> int:
    dp_offset = parallel.attn_dp_rank * parallel.attn_cp_size * parallel.attn_tp_size
    return (
        (parallel.pp_rank + stage_delta) % parallel.pp_size
    ) * parallel.tp_size + dp_offset


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerRequestReceiver:
    recv_from_tokenizer: Union[zmq.Socket, ScriptedTokenizerRecvProxy, RustServer]
    recv_skipper: Any
    input_blocker: Any
    mm_receiver: Any
    model_config: ModelConfig
    max_recv_per_poll: int
    request_retirer: RequestRetirer
    get_last_batch: Callable[[], Any]
    # SGLANG_RUST_SERVER: requests are drained from the embedded Rust
    # listener's ring rather than received over zmq.
    rust_server_mode: bool
    scripted_scheduler_hook: Optional[ScriptedSchedulerHook] = None
    scheduler_stage_metrics: Optional[SchedulerStageMetricsRecorder] = None
    mm_input_validator: Optional[MultimodalInputValidator] = None
    # The generation requests taken in from a TokenizerManager, for the load
    # snapshot; in rust_server_mode the ``RustServer`` counts them instead.
    received: IntakeCounter = field(default_factory=IntakeCounter)
    use_multimodal_ipc: bool = field(default_factory=lambda: uses_multimodal_ipc())
    batch_wire: Any = field(init=False)
    _broadcast_wire: dict[str, Any] = field(init=False)
    _leader_clock_ns: Optional[int] = field(default=None, init=False)

    @property
    def leader_clock_s(self) -> Optional[float]:
        """Latest rank-agreed Stage-0 shard leader monotonic clock (seconds)."""
        ns = self._leader_clock_ns
        return None if ns is None else ns / 1_000_000_000

    def send_pp_reqs(self, reqs: List) -> List[P2PWork]:
        """Relay a stage's requests and leader clock to the next PP stage."""
        parallel = get_parallel()
        if not _is_shard_leader(parallel):
            return []
        clock_ns = self._leader_clock_ns
        assert clock_ns is not None, (
            "leader_clock_ns must be set by recv_requests before PP relay"
        )
        return _pp_send_req_frame(
            reqs,
            clock_ns,
            dst=_pp_peer_rank(parallel, stage_delta=1),
            group=parallel.world_group.cpu_group,
            codec=RequestBatchWire if self.use_multimodal_ipc else pickle,
        )

    def __post_init__(self) -> None:
        if self.use_multimodal_ipc:
            wire = (
                RequestBatchWire if self.rust_server_mode else PreparedRequestBatchWire
            )
            broadcast_wire = {"codec": wire}
        else:
            wire = pickle
            broadcast_wire = {}
        object.__setattr__(self, "batch_wire", wire)
        object.__setattr__(self, "_broadcast_wire", broadcast_wire)

    def recv_limit_reached(self, num_recv_reqs: int) -> bool:
        return self.max_recv_per_poll >= 0 and num_recv_reqs >= self.max_recv_per_poll

    def has_pending(self) -> bool:
        return False

    def wait_for_progress(self) -> None:
        pass

    def close(self) -> None:
        pass

    @scheduler_stage_method(SCHEDULER_STAGE_RECV_REQUESTS)
    def recv_requests(
        self, local_reqs: Optional[List[AbortReq]] = None
    ) -> List[Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput, Any]]:
        """Receive results at tp_rank = 0 and broadcast it to all other TP ranks.

        local_reqs are aborts the caller decided on this rank; they ride the
        same broadcast as the pulled requests.
        """
        return self._recv_requests(local_reqs)

    def _recv_requests(self, local_reqs: Optional[List[AbortReq]]) -> List:
        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.step()

        if self.recv_skipper is not None:
            if not self.recv_skipper.handle(self.get_last_batch()):
                return []

        recv_reqs = self._recv_and_broadcast(local_reqs)

        self._finalize_shm_features(recv_reqs)

        return recv_reqs

    def _recv_and_broadcast(self, local_reqs: Optional[List[AbortReq]]) -> List:
        recv_reqs, clock_ns = self._pull_raw_reqs()
        if recv_reqs and not self.rust_server_mode:
            self._count_received(recv_reqs)
        # Drawn on the first stage's leader, before any other rank sees the requests.
        if recv_reqs is not None and get_parallel().pp_rank == 0:
            _draw_filler_seeds(recv_reqs)

        if self.input_blocker is not None:
            recv_reqs = self.input_blocker.handle(recv_reqs)

        # The encoder-disaggregation receiver rebuilds prompts from the text
        # after the broadcast, so it keeps every request whole.
        if recv_reqs and self.mm_receiver is None:
            _drop_tokenized_input_text(recv_reqs)

        recv_reqs = self._broadcast_reqs_across_ranks(
            recv_reqs, local_reqs, clock_ns=clock_ns
        )

        if get_parallel().pp_rank == 0 or self.use_multimodal_ipc:
            self.unwrap_pickle_wrapper(recv_reqs)

        return self._apply_mm_receiver(recv_reqs)

    def _pull_raw_reqs(self) -> tuple[Optional[List], int]:
        parallel = get_parallel()
        if not _is_shard_leader(parallel):
            return None, 0
        if parallel.pp_rank == 0:
            recv_reqs = []

            # Rust ringbuffer backend: drain the in-process ring fed by the
            # embedded Rust TokenizerManager instead of a zmq socket. Same
            # non-blocking, msgpack-decoded contract as the zmq path below.
            if self.rust_server_mode:
                recv_reqs.extend(self.recv_from_tokenizer.drain(self.max_recv_per_poll))
                return recv_reqs, time.monotonic_ns()

            while True:
                try:
                    if self.recv_limit_reached(len(recv_reqs)):
                        break
                    recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)
                except zmq.ZMQError:
                    break
                recv_reqs.append(recv_req)
            return recv_reqs, time.monotonic_ns()

        return _pp_recv_req_frame(
            src=_pp_peer_rank(parallel, stage_delta=-1),
            group=parallel.world_group.cpu_group,
            codec=self.batch_wire,
        )

    def _count_received(self, recv_reqs: List) -> None:
        """Count the generation requests from a TokenizerManager that it
        counted as sent to this rank (``PushedToRanks``): the ones naming a
        rank, or all with one rank. On the rank that publishes the load
        snapshot, before anything can hold or drop them."""
        count_all = get_parallel().num_dp_ranks == 1
        for recv_req in recv_reqs:
            for req in tokenized_requests(recv_req):
                if count_all or req.routed_dp_rank is not None:
                    self.received.add(num_input_tokens(req))

    def _broadcast_reqs_across_ranks(
        self,
        recv_reqs: Optional[List],
        local_reqs: Optional[List] = None,
        clock_ns: int = 0,
    ) -> List:
        """local_reqs ride the work channel, which is scoped to the ranks
        sharing one waiting queue; the control channel fans out from global
        rank 0 and would overwrite every DP group's aborts but the first.
        """
        local_reqs = local_reqs or []
        parallel = get_parallel()
        groups = _req_broadcast_groups(parallel)
        if parallel.attn_dp_enabled:
            wire = self._broadcast_wire
            if _is_shard_leader(parallel):
                work_reqs, control_reqs = self._split_work_and_control_reqs(recv_reqs)
                work_reqs.extend(local_reqs)
            else:
                work_reqs = None
                control_reqs = None

            work_reqs, clock_ns = _broadcast_req_frame(
                work_reqs, clock_ns, groups=groups, codec=self.batch_wire
            )

            # When dp_attention_local_control_broadcast is enabled, each DP
            # group leader already receives control messages from the DP
            # controller, so we broadcast within attn_tp_group + attn_cp_group
            # instead of the full tp_group.  This avoids an expensive
            # all-ranks gloo sync.
            if is_control_broadcast_local():
                control_reqs = attn_cp_tp_broadcast_pyobj(control_reqs, **wire)
            elif parallel.tp_size != 1:
                tp_group = parallel.tp_group
                control_reqs = broadcast_pyobj(
                    control_reqs,
                    tp_group.rank,
                    tp_group.cpu_group,
                    src=tp_group.ranks[0],
                    **wire,
                )
            recv_reqs = work_reqs + control_reqs
        else:
            if recv_reqs is not None:
                recv_reqs = [*recv_reqs, *local_reqs]
            if groups:
                exchange = get_shm_exchange(
                    group=groups[0].cpu_group,
                    kind="recv",
                    multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
                )
                recv_reqs, clock_ns = _broadcast_req_frame(
                    recv_reqs,
                    clock_ns,
                    groups=groups,
                    codec=self.batch_wire,
                    exchange=exchange,
                )
        object.__setattr__(self, "_leader_clock_ns", clock_ns)
        return recv_reqs

    def unwrap_pickle_wrapper(self, recv_reqs: Optional[List]) -> None:
        if not recv_reqs:
            return

        for req in recv_reqs:
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                req.unwrap_pickle_fields()
            elif isinstance(
                req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
            ):
                for sub_req in req:
                    sub_req.unwrap_pickle_fields()

    def _apply_mm_receiver(self, recv_reqs: List) -> List:
        # Process MM requests under EPD-disaggregation mode
        if (
            get_parallel().pp_rank == 0
            and get_disagg().language_only
            and get_disagg().encoder_transfer_backend
            in ["zmq_to_scheduler", "mooncake"]
        ):
            recv_reqs, abort_reqs = self.mm_receiver.process_waiting_requests(recv_reqs)
            for req, error_msg, error_code in abort_reqs:
                if error_code is None:
                    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                elif isinstance(error_code, HTTPStatus):
                    status_code = error_code
                else:
                    status_code = HTTPStatus(int(error_code))
                prepare_abort(req, error_msg, status_code=status_code)
                self.request_retirer.retire_unadmitted(req)
        return recv_reqs

    def _finalize_shm_features(self, recv_reqs: Optional[List]) -> None:
        """Prepare features and reject malformed inputs before model collectives."""
        if not recv_reqs or not self.model_config.is_multimodal:
            return

        tokenized_reqs = []
        for req in recv_reqs:
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                tokenized_reqs.append(req)
            elif isinstance(
                req,
                (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
            ):
                tokenized_reqs.extend(req.batch)
        if not tokenized_reqs:
            return
        shm, has_oneshot = classify_shm_features(tokenized_reqs)
        if not shm and self.mm_input_validator is None:
            return

        # Validation reads broadcast metadata, so every rank reaches the same
        # verdict; only SHM opening can diverge and needs the rank consensus.
        groups = _shm_consensus_groups(get_parallel()) if shm else []

        # 1. wait until every rank has opened one-shot SHM segments before unlink;
        # cached SHM segments are sender-pinned and never unlinked by receivers
        if groups and has_oneshot:
            for group in groups:
                barrier(group=group)

        # 2. materialize independently so one bad VLM request does not stop the loop
        failed = torch.zeros(len(tokenized_reqs), dtype=torch.int32)
        for index, req in enumerate(tokenized_reqs):
            try:
                if shm:
                    unwrap_shm_features(req)
                if self.mm_input_validator is not None and isinstance(
                    req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)
                ):
                    self.mm_input_validator(req.mm_inputs)
            except Exception:
                logger.exception(
                    "Failed to prepare multimodal features for rid=%s",
                    req.rid,
                )
                discard_shm_features(req)
                failed[index] = 1

        # 3. all ranks reject the same requests before entering model collectives
        for group in groups:
            all_reduce(failed, op=ReduceOp.MAX, group=group)

        error = MMInputsProcessError(
            "Failed to prepare multimodal features on a scheduler rank."
        )
        for index, req in enumerate(tokenized_reqs):
            if failed[index].item():
                discard_shm_features(req)
                if isinstance(
                    req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)
                ):
                    for item in req.mm_inputs.mm_items:
                        item.release_transport_proxies()
                req.mm_inputs = error

    def _split_work_and_control_reqs(self, recv_reqs: List):
        # An AbortReq arrives behind its request on this DP group's own socket;
        # the work channel keeps that order, the broadcast from global rank 0 does not.
        work_reqs, control_reqs = [], []
        for req in recv_reqs:
            if isinstance(
                req,
                (
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                    AbortReq,
                ),
            ) or (
                isinstance(req, (FlushCacheReqInput, CheckpointReqInput))
                and req.pp_probe
            ):
                work_reqs.append(req)
            else:
                control_reqs.append(req)
        return work_reqs, control_reqs


def _draw_filler_seeds(recv_reqs: List) -> None:
    """Give each generate request a filler seed no client can predict or set."""
    for req in recv_reqs:
        if isinstance(req, TokenizedGenerateReqInput):
            tokenized_reqs = [req]
        elif isinstance(req, BatchTokenizedGenerateReqInput):
            tokenized_reqs = req.batch
        else:
            continue
        for tokenized_req in tokenized_reqs:
            # The seeded samplers hash each seed as uint64; any int64 works.
            tokenized_req.filler_seed = secrets.randbits(63)


def _broadcast_req_frame(
    reqs: Optional[List],
    clock_ns: int,
    *,
    groups: Sequence,
    codec=None,
    exchange: Optional[ShmTagExchange] = None,
) -> tuple[List, int]:
    """Broadcast a ``(reqs, clock_ns)`` request frame across ``groups``.

    Serializes once at the initial source and forwards raw bytes across
    multi-hop groups (CP -> TP); empty lists skip the payload broadcast.
    """
    if not groups:
        return (reqs if reqs is not None else []), clock_ns
    assert exchange is None or len(groups) == 1
    wire = codec if codec is not None else request_batch_wire()
    is_initial_src = groups[0].rank == groups[0].ranks[0]
    data: Optional[torch.Tensor] = None
    if is_initial_src and reqs:
        data = torch.frombuffer(bytearray(wire.dumps(reqs)), dtype=torch.uint8)

    for group in groups:
        is_src = group.rank == group.ranks[0]
        if exchange is not None:
            row0 = exchange.allgather(
                [0 if data is None else data.numel(), *fold_u64(clock_ns)]
                if is_src
                else [0, 0, 0]
            )[0]
            size = row0[0]
            clock_ns = row0[1] | (row0[2] << 32)
        else:
            header = (
                torch.tensor(
                    [0 if data is None else data.numel(), clock_ns], dtype=torch.int64
                )
                if is_src
                else torch.empty(2, dtype=torch.int64)
            )
            torch.distributed.broadcast(
                header, src=group.ranks[0], group=group.cpu_group
            )
            size, clock_ns = header.tolist()

        if size == 0:
            data = None
        elif is_src:
            torch.distributed.broadcast(data, src=group.ranks[0], group=group.cpu_group)
        else:
            data = torch.empty(size, dtype=torch.uint8)
            torch.distributed.broadcast(data, src=group.ranks[0], group=group.cpu_group)

    if is_initial_src:
        return (reqs if reqs is not None else []), clock_ns
    return (wire.loads(data.numpy()) if data is not None else []), clock_ns


def _pp_send_req_frame(
    reqs: List,
    clock_ns: int,
    *,
    dst: int,
    group,
    codec,
) -> List[P2PWork]:
    payload = codec.dumps(reqs) if reqs else b""
    header = torch.tensor([len(payload), clock_ns], dtype=torch.int64)
    works = [P2PWork(isend_outside_profiler(header, dst, group=group), header)]
    if payload:
        data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        works.append(P2PWork(isend_outside_profiler(data, dst, group=group), data))
    return works


def _pp_recv_req_frame(*, src: int, group, codec) -> tuple[List, int]:
    header = torch.empty(2, dtype=torch.int64)
    torch.distributed.irecv(header, src=src, group=group).wait()
    size, clock_ns = header.tolist()
    if size == 0:
        return [], clock_ns
    data = torch.empty(size, dtype=torch.uint8)
    torch.distributed.irecv(data, src=src, group=group).wait()
    return codec.loads(data.numpy()), clock_ns


def _drop_tokenized_input_text(recv_reqs: List) -> None:
    """Ranks read only the ids of a tokenized text-only request, so its prompt
    text need not be broadcast."""
    for req in recv_reqs:
        if (
            isinstance(req, TokenizedGenerateReqInput)
            and req.input_ids is not None
            and req.mm_inputs is None
            and not req.need_wait_for_mm_inputs
            and not req.encoder_urls
        ):
            req.input_text = None
