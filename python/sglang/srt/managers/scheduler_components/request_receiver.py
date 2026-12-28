from __future__ import annotations

import pickle
import secrets
import time
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Union,
)

import zmq

from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    CheckpointReqInput,
    FlushCacheReqInput,
    PreparedRequestBatchWire,
    RequestBatchWire,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    num_input_tokens,
    sock_recv,
    tokenized_requests,
)
from sglang.srt.managers.load_snapshot import IntakeCounter
from sglang.srt.managers.mm_utils import has_shm_features
from sglang.srt.managers.scheduler_components.request_frame import (
    EMPTY_HEADER,
    RequestHeader,
    broadcast_req_frame,
    is_shard_leader,
    pp_peer_rank,
    pp_recv_req_frame,
    pp_send_req_frame,
    req_broadcast_groups,
)
from sglang.srt.managers.scheduler_components.shm_tag_exchange import get_shm_exchange
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_RECV_REQUESTS,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import (
    get_parallel,
    is_control_broadcast_local,
    uses_multimodal_ipc,
)
from sglang.srt.utils import broadcast_pyobj

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import P2PWork
    from sglang.srt.managers.scheduler_components.mm_request_processor import (
        MultimodalRequestProcessor,
    )
    from sglang.srt.rust_server.server import RustServer
    from sglang.test.scripted_runtime.scheduler_hook import ScriptedSchedulerHook
    from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
        ScriptedTokenizerRecvProxy,
    )


@dataclass(kw_only=True, slots=True)
class SchedulerRequestReceiver:
    recv_from_tokenizer: Union[zmq.Socket, ScriptedTokenizerRecvProxy, RustServer]
    recv_skipper: Any
    input_blocker: Any
    max_recv_per_poll: int
    get_last_batch: Callable[[], Any]
    # SGLANG_RUST_SERVER: requests are drained from the embedded Rust
    # listener's ring rather than received over zmq.
    rust_server_mode: bool
    mm_request_processor: Optional[MultimodalRequestProcessor] = None
    scripted_scheduler_hook: Optional[ScriptedSchedulerHook] = None
    scheduler_stage_metrics: Optional[SchedulerStageMetricsRecorder] = None
    async_shm_materializer: Optional[Any] = None
    # The generation requests taken in from a TokenizerManager, for the load
    # snapshot; in rust_server_mode the ``RustServer`` counts them instead.
    received: IntakeCounter = field(default_factory=IntakeCounter)
    use_multimodal_ipc: bool = field(default_factory=lambda: uses_multimodal_ipc())
    batch_wire: Any = field(init=False)
    last_header: Optional[RequestHeader] = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.async_shm_materializer is not None:
            self.max_recv_per_poll = self.async_shm_materializer.max_recv_per_poll
        if self.use_multimodal_ipc:
            self.batch_wire = (
                RequestBatchWire if self.rust_server_mode else PreparedRequestBatchWire
            )
        else:
            self.batch_wire = pickle

    @scheduler_stage_method(SCHEDULER_STAGE_RECV_REQUESTS)
    def recv_requests(
        self, local_reqs: Optional[List[AbortReq]] = None
    ) -> List[Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput, Any]]:
        """Receive results at tp_rank = 0 and broadcast it to all other TP ranks.

        local_reqs are aborts the caller decided on this rank; they ride the
        same broadcast as the pulled requests.
        """
        if self.async_shm_materializer is not None:
            return self._recv_requests_async(local_reqs)
        if not self._advance_poll_gate():
            return []

        recv_reqs = self._recv_and_broadcast(local_reqs)

        if self.mm_request_processor is not None:
            self.mm_request_processor.prepare_features(recv_reqs)

        return recv_reqs

    def send_pp_reqs(self, reqs: List) -> List[P2PWork]:
        """Relay a stage's requests and frame header to the next PP stage."""
        parallel = get_parallel()
        if not is_shard_leader(parallel):
            return []
        header = self.last_header
        assert header is not None, (
            "last_header must be set by recv_requests before PP relay"
        )
        return pp_send_req_frame(
            reqs,
            header,
            dst=pp_peer_rank(parallel, stage_delta=1),
            group=parallel.world_group.cpu_group,
            # PP relay re-encodes decoded requests, so it cannot use PreparedRequestBatchWire.
            codec=RequestBatchWire if self.use_multimodal_ipc else pickle,
        )

    def recv_limit_reached(self, num_recv_reqs: int) -> bool:
        return self.max_recv_per_poll >= 0 and num_recv_reqs >= self.max_recv_per_poll

    def has_pending(self) -> bool:
        return (
            self.async_shm_materializer is not None
            and self.async_shm_materializer.has_pending()
        )

    def wait_for_progress(self) -> None:
        if self.async_shm_materializer is not None:
            self.async_shm_materializer.wait_for_progress()

    def close(self) -> None:
        if self.async_shm_materializer is not None:
            self.async_shm_materializer.shutdown()

    def _advance_poll_gate(self) -> bool:
        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.step()
        return self.recv_skipper is None or self.recv_skipper.handle(
            self.get_last_batch()
        )

    def _recv_requests_async(self, local_reqs: Optional[List[AbortReq]]) -> List:
        materializer = self.async_shm_materializer
        ready = materializer.pop_ready()

        if not self._advance_poll_gate() or not materializer.reserve_receive(
            extra_items=len(local_reqs or ())
        ):
            return ready

        try:
            recv_reqs = self._recv_and_broadcast(local_reqs)
            materializer.submit(
                recv_reqs,
                finalize=(
                    self.mm_request_processor.prepare_features
                    if self.mm_request_processor is not None
                    else lambda _reqs: None
                ),
                has_shm=has_shm_features,
            )
            ready = ready + materializer.pop_ready()
        except BaseException:
            materializer.cancel_receive()
            raise

        return ready

    def _recv_and_broadcast(self, local_reqs: Optional[List[AbortReq]]) -> List:
        recv_reqs, header = self._pull_raw_reqs()
        if recv_reqs:
            if not self.rust_server_mode:
                self._count_received(recv_reqs)
            # Drawn on the first stage's leader, before any other rank sees the requests.
            if get_parallel().pp_rank == 0:
                _draw_filler_seeds(recv_reqs)

        # All ranks poll input_blocker's cross-rank barrier (non-leaders pass None).
        if self.input_blocker is not None:
            recv_reqs = self.input_blocker.handle(recv_reqs)

        # The encoder-disaggregation receiver rebuilds prompts from the text
        # after the broadcast, so it keeps every request whole.
        if recv_reqs and (
            self.mm_request_processor is None
            or not self.mm_request_processor.keeps_input_text
        ):
            _drop_tokenized_input_text(recv_reqs)

        recv_reqs = self._broadcast_reqs_across_ranks(
            recv_reqs, local_reqs, header=header
        )

        if get_parallel().pp_rank == 0 or self.use_multimodal_ipc:
            _decode_ipc_fields(recv_reqs)

        if self.mm_request_processor is not None:
            recv_reqs = self.mm_request_processor.process_epd_requests(recv_reqs)
        return recv_reqs

    def _pull_raw_reqs(self) -> tuple[Optional[List], RequestHeader]:
        parallel = get_parallel()
        if not is_shard_leader(parallel):
            return None, EMPTY_HEADER
        if parallel.pp_rank != 0:
            return pp_recv_req_frame(
                src=pp_peer_rank(parallel, stage_delta=-1),
                group=parallel.world_group.cpu_group,
                codec=self.batch_wire,
            )

        # Rust ringbuffer backend: drain the in-process ring fed by the
        # embedded Rust TokenizerManager instead of a zmq socket. Same
        # non-blocking, msgpack-decoded contract as the zmq path below.
        if self.rust_server_mode:
            recv_reqs = list(self.recv_from_tokenizer.drain(self.max_recv_per_poll))
            return recv_reqs, RequestHeader(clock_ns=time.monotonic_ns())

        recv_reqs = []
        while not self.recv_limit_reached(len(recv_reqs)):
            try:
                recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)
            except zmq.ZMQError:
                break
            recv_reqs.append(recv_req)
        return recv_reqs, RequestHeader(clock_ns=time.monotonic_ns())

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
        header: RequestHeader = EMPTY_HEADER,
    ) -> List:
        """local_reqs ride the work channel, which is scoped to the ranks
        sharing one waiting queue; the control channel fans out from global
        rank 0 and would overwrite every DP group's aborts but the first.
        """
        local_reqs = local_reqs or []
        parallel = get_parallel()
        groups = req_broadcast_groups(parallel)
        if parallel.attn_dp_enabled:
            if is_shard_leader(parallel):
                work_reqs, control_reqs = _split_work_and_control_reqs(recv_reqs)
                work_reqs.extend(local_reqs)
            else:
                work_reqs = None
                control_reqs = None

            work_reqs, header = broadcast_req_frame(
                work_reqs, header, groups=groups, codec=self.batch_wire
            )

            # When dp_attention_local_control_broadcast is enabled, each DP
            # group leader already receives control messages from the DP
            # controller, so we broadcast within attn_tp_group + attn_cp_group
            # instead of the full tp_group.  This avoids an expensive
            # all-ranks gloo sync.
            if is_control_broadcast_local():
                control_reqs = attn_cp_tp_broadcast_pyobj(
                    control_reqs, codec=self.batch_wire
                )
            elif parallel.tp_size != 1:
                tp_group = parallel.tp_group
                control_reqs = broadcast_pyobj(
                    control_reqs,
                    tp_group.rank,
                    tp_group.cpu_group,
                    src=tp_group.ranks[0],
                    codec=self.batch_wire,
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
                recv_reqs, header = broadcast_req_frame(
                    recv_reqs,
                    header,
                    groups=groups,
                    codec=self.batch_wire,
                    exchange=exchange,
                )
        self.last_header = header
        return recv_reqs


def _split_work_and_control_reqs(recv_reqs: List) -> tuple[List, List]:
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
            isinstance(req, (FlushCacheReqInput, CheckpointReqInput)) and req.pp_probe
        ):
            work_reqs.append(req)
        else:
            control_reqs.append(req)
    return work_reqs, control_reqs


def _decode_ipc_fields(recv_reqs: List) -> None:
    for req in recv_reqs:
        for sub_req in tokenized_requests(req):
            sub_req.decode_ipc_fields()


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
