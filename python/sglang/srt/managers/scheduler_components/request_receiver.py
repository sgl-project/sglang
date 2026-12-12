from __future__ import annotations

import logging
import pickle
import secrets
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Union,
)

import torch
import zmq
from torch.distributed import ReduceOp, all_reduce, barrier

from sglang.srt.disaggregation.utils import prepare_abort
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    CheckpointReqInput,
    FlushCacheReqInput,
    MMInputsProcessError,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    num_input_tokens,
    sock_recv,
    tokenized_requests,
)
from sglang.srt.managers.load_snapshot import IntakeCounter
from sglang.srt.managers.mm_utils import (
    discard_shm_features,
    has_shm_features,
    unwrap_shm_features,
)
from sglang.srt.managers.req_types import MultimodalInputs, MultimodalProcessorOutput
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    ShmTagExchange,
    get_shm_exchange,
)
from sglang.srt.multimodal.mm_input_validation import MultimodalInputValidator
from sglang.srt.multimodal.transport.cuda_ipc import (
    CudaIpcTensorTransportProxy,
    confirm_proxy_groups_published,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_RECV_REQUESTS,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    is_control_broadcast_local,
)
from sglang.srt.utils import (
    broadcast_pyobj,
    point_to_point_pyobj,
)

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


# Failure codes, all-reduced with MAX across the consensus groups.
_FEATURE_PREPARE_FAILED = 1
_CUDA_IPC_UNPUBLISHED = 2
_FEATURE_ERRORS = {
    _FEATURE_PREPARE_FAILED: MMInputsProcessError(
        "Failed to prepare multimodal features on a scheduler rank."
    ),
    _CUDA_IPC_UNPUBLISHED: MMInputsProcessError(
        "A CUDA IPC input was unreadable or not published in time on a scheduler rank."
    ),
}


def _may_carry_cuda_ipc(req) -> bool:
    return (
        isinstance(req.mm_inputs, MultimodalProcessorOutput)
        or req.positional_embed_overrides is not None
    )


def _cuda_ipc_proxies(req) -> List[CudaIpcTensorTransportProxy]:
    proxies = []
    if isinstance(req.mm_inputs, MultimodalProcessorOutput):
        for item in req.mm_inputs.mm_items:
            proxies.extend(item.cuda_ipc_proxies())
    overrides = req.positional_embed_overrides
    if overrides is not None and isinstance(
        overrides.embeds, CudaIpcTensorTransportProxy
    ):
        proxies.append(overrides.embeds)
    return proxies


def has_cuda_ipc_inputs(recv_reqs: List) -> bool:
    """Whether any request carries a CUDA IPC slice that must be confirmed."""
    for req in recv_reqs:
        if isinstance(
            req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
        ):
            if has_cuda_ipc_inputs(req.batch):
                return True
        elif (
            isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput))
            and _may_carry_cuda_ipc(req)
            and _cuda_ipc_proxies(req)
        ):
            return True
    return False


def _reject_unprepared_request(req, error: MMInputsProcessError) -> None:
    """Release the request's features; every PP stage aborts it from mm_inputs."""
    discard_shm_features(req)
    if isinstance(req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)):
        for item in req.mm_inputs.mm_items:
            item.release_transport_proxies()
    overrides = req.positional_embed_overrides
    if overrides is not None and isinstance(
        overrides.embeds, CudaIpcTensorTransportProxy
    ):
        try:
            overrides.embeds.release_without_reconstruction()
        except Exception:
            # Best effort: the open that failed the request may fail again here.
            logger.exception(
                "Failed to release positional embed overrides for rid=%s", req.rid
            )
        req.positional_embed_overrides = None
    req.mm_inputs = error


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
        recv_reqs = self._pull_raw_reqs()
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

        recv_reqs = self._broadcast_reqs_across_ranks(recv_reqs, local_reqs)

        if get_parallel().pp_rank == 0:
            self.unwrap_pickle_wrapper(recv_reqs)

        return self._apply_mm_receiver(recv_reqs)

    def _pull_raw_reqs(self) -> Optional[List]:
        if get_parallel().pp_rank == 0:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                recv_reqs = []

                # Rust ringbuffer backend: drain the in-process ring fed by the
                # embedded Rust TokenizerManager instead of a zmq socket. Same
                # non-blocking, msgpack-decoded contract as the zmq path below.
                if self.rust_server_mode:
                    recv_reqs.extend(
                        self.recv_from_tokenizer.drain(self.max_recv_per_poll)
                    )
                    return recv_reqs

                while True:
                    try:
                        if self.recv_limit_reached(len(recv_reqs)):
                            break
                        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)
                    except zmq.ZMQError:
                        break
                    recv_reqs.append(recv_req)
            else:
                recv_reqs = None
        else:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                dp_offset = (
                    get_parallel().attn_dp_rank
                    * get_parallel().attn_cp_size
                    * get_parallel().attn_tp_size
                )
                recv_reqs = point_to_point_pyobj(
                    [],
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                    get_parallel().world_group.cpu_group,
                    (get_parallel().pp_rank - 1) * get_parallel().tp_size + dp_offset,
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                )
            else:
                recv_reqs = None
        return recv_reqs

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
        self, recv_reqs: Optional[List], local_reqs: Optional[List] = None
    ) -> List:
        """local_reqs ride the work channel, which is scoped to the ranks
        sharing one waiting queue; the control channel fans out from global
        rank 0 and would overwrite every DP group's aborts but the first.
        """
        local_reqs = local_reqs or []
        if get_parallel().attn_dp_enabled:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                work_reqs, control_reqs = self._split_work_and_control_reqs(recv_reqs)
                work_reqs.extend(local_reqs)
            else:
                work_reqs = None
                control_reqs = None

            work_reqs = attn_cp_tp_broadcast_pyobj(work_reqs)

            # When dp_attention_local_control_broadcast is enabled, each DP
            # group leader already receives control messages from the DP
            # controller, so we broadcast within attn_tp_group + attn_cp_group
            # instead of the full tp_group.  This avoids an expensive
            # all-ranks gloo sync.
            if is_control_broadcast_local():
                control_reqs = attn_cp_tp_broadcast_pyobj(control_reqs)
            elif get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
                control_reqs = broadcast_pyobj(
                    control_reqs,
                    tp_group.rank,
                    tp_group.cpu_group,
                    src=tp_group.ranks[0],
                )
            recv_reqs = work_reqs + control_reqs
        else:
            if recv_reqs is not None:
                recv_reqs = [*recv_reqs, *local_reqs]
            if get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
                exchange = get_shm_exchange(
                    group=tp_group.cpu_group,
                    kind="recv",
                    multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
                )
                if exchange is not None:
                    recv_reqs = _broadcast_via_exchange(
                        recv_reqs, exchange=exchange, tp_group=tp_group
                    )
                else:
                    recv_reqs = broadcast_pyobj(
                        recv_reqs,
                        tp_group.rank,
                        tp_group.cpu_group,
                        src=tp_group.ranks[0],
                    )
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
        """Prepare features and reject malformed or unpublished inputs before
        model collectives."""
        if not recv_reqs:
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
        is_multimodal = self.model_config.is_multimodal
        shm = is_multimodal and has_shm_features(tokenized_reqs)
        validate = is_multimodal and self.mm_input_validator is not None
        # Positional embed overrides ride CUDA IPC whatever the MM transport.
        ipc_proxy_groups = (
            [_cuda_ipc_proxies(req) for req in tokenized_reqs]
            if any(_may_carry_cuda_ipc(req) for req in tokenized_reqs)
            else []
        )
        ipc = any(ipc_proxy_groups)
        if not (shm or validate or ipc):
            return

        # Validation reads broadcast metadata, so every rank reaches the same
        # verdict; SHM opening and CUDA IPC publication can diverge per rank.
        groups = _shm_consensus_groups(get_parallel()) if shm or ipc else []

        # 1. wait until every rank has opened the shared feature segments
        for group in groups if shm else []:
            barrier(group=group)

        # 2. materialize independently so one bad VLM request does not stop the loop
        failed = torch.zeros(len(tokenized_reqs), dtype=torch.int32)
        for index, req in enumerate(tokenized_reqs):
            try:
                if shm and has_shm_features([req]):
                    unwrap_shm_features(req)
                if validate and isinstance(
                    req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)
                ):
                    self.mm_input_validator(req.mm_inputs)
            except Exception:
                logger.exception(
                    "Failed to prepare multimodal features for rid=%s",
                    req.rid,
                )
                discard_shm_features(req)
                failed[index] = _FEATURE_PREPARE_FAILED

        if ipc:
            self._confirm_cuda_ipc_published(
                tokenized_reqs=tokenized_reqs,
                proxy_groups=ipc_proxy_groups,
                failed=failed,
            )

        # 3. all ranks reject the same requests before entering model collectives
        for group in groups:
            all_reduce(failed, op=ReduceOp.MAX, group=group)

        for index, req in enumerate(tokenized_reqs):
            failure = failed[index].item()
            if failure:
                _reject_unprepared_request(req, _FEATURE_ERRORS[failure])

    @staticmethod
    def _confirm_cuda_ipc_published(
        *, tokenized_reqs: List, proxy_groups: List, failed: torch.Tensor
    ) -> None:
        proxy_groups = [
            proxies if not failed[index] else []
            for index, proxies in enumerate(proxy_groups)
        ]
        if not any(proxy_groups):
            return
        # One shared deadline, so a burst of unpublished requests costs one timeout.
        errors = confirm_proxy_groups_published(
            proxy_groups, torch.cuda.current_device()
        )
        for index, error in enumerate(errors):
            if error is not None:
                logger.error(
                    "CUDA IPC input for rid=%s is unusable: %s",
                    tokenized_reqs[index].rid,
                    error,
                )
                failed[index] = _CUDA_IPC_UNPUBLISHED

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


def _broadcast_via_exchange(
    recv_reqs: Optional[List], *, exchange: ShmTagExchange, tp_group
) -> List:
    """Same result as broadcast_pyobj for a request list; the size travels through
    shared memory and only a non-empty payload goes over the cpu group."""
    is_src = tp_group.rank == tp_group.ranks[0]
    payload = pickle.dumps(recv_reqs) if is_src and recv_reqs else b""
    size = exchange.allgather([len(payload)])[0][0]
    if size == 0:
        return recv_reqs if is_src else []
    if is_src:
        data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        torch.distributed.broadcast(
            data, src=tp_group.ranks[0], group=tp_group.cpu_group
        )
        return recv_reqs
    data = torch.empty(size, dtype=torch.uint8)
    torch.distributed.broadcast(data, src=tp_group.ranks[0], group=tp_group.cpu_group)
    return pickle.loads(data.numpy().tobytes())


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
