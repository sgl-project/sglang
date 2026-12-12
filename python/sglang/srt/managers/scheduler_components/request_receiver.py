from __future__ import annotations

import hashlib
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
    Sequence,
    Union,
)

import numpy as np
import torch
import torch.distributed as dist
import zmq
from torch.distributed import ReduceOp, all_reduce, barrier

from sglang.srt.disaggregation.utils import prepare_abort
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct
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

_RAW_FRAME_SALT_BYTES = 16
_FILLER_SEED_MASK = (1 << 63) - 1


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
        if self._can_forward_raw_requests():
            recv_reqs = self._recv_and_broadcast_raw_frames(local_reqs)
        else:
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

    def _can_forward_raw_requests(self) -> bool:
        """All ranks decide identically whether raw ZMQ frames can be broadcast
        directly before decoding."""
        parallel = get_parallel()
        if (
            parallel.pp_size != 1
            or self.rust_server_mode
            or self.input_blocker is not None
            or self.scripted_scheduler_hook is not None
            or envs.SGLANG_TEST_SCRIPTED_RUNTIME.get()
        ):
            return False
        if parallel.attn_dp_enabled:
            return parallel.attn_tp_size > 1 or parallel.attn_cp_size > 1
        return parallel.tp_size > 1

    def _pull_raw_frames(self) -> List[zmq.Frame]:
        frames: List[zmq.Frame] = []
        while not self.recv_limit_reached(len(frames)):
            try:
                frames.append(
                    self.recv_from_tokenizer.recv(flags=zmq.NOBLOCK, copy=False)
                )
            except zmq.ZMQError:
                break
        return frames

    def _pull_and_pack_raw_frames(
        self, local_reqs: Optional[List[AbortReq]]
    ) -> tuple[int, int, Optional[torch.Tensor]]:
        """Pull raw ZMQ frames on a broadcast leader and pack them with any
        local aborts into one contiguous uint8 CPU tensor."""
        frames: List[Any] = self._pull_raw_frames()
        num_pulled = len(frames)
        if local_reqs:
            encode = _raw_frame_encoder()
            frames.extend(encode(req) for req in local_reqs)
        count = len(frames)
        if count == 0:
            return 0, 0, None
        salt = secrets.token_bytes(_RAW_FRAME_SALT_BYTES)
        payload = _pack_raw_frames(frames, salt)
        # Release libzmq message buffers before the blocking collective.
        del frames
        return count, num_pulled, payload

    def _recv_and_broadcast_raw_frames(
        self, local_reqs: Optional[List[AbortReq]]
    ) -> List:
        """Pull raw ZMQ frames on each broadcast leader, broadcast the packed
        byte buffer across peer ranks, then decode in parallel on every rank."""
        parallel = get_parallel()
        if parallel.attn_dp_enabled:
            return self._recv_and_broadcast_raw_frames_dp_attn(parallel, local_reqs)

        tp_group = parallel.tp_group
        is_source = tp_group.rank == tp_group.ranks[0]
        count, num_pulled, payload = (
            self._pull_and_pack_raw_frames(local_reqs) if is_source else (0, 0, None)
        )
        count, num_pulled, payload = _broadcast_raw_buffer(
            tp_group,
            is_source=is_source,
            count=count,
            num_pulled=num_pulled,
            payload=payload,
            shm_kind="recv",
            multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
        )
        if count == 0:
            return []

        salt, recv_reqs = _decode_raw_frames(payload, count)
        pulled_reqs = recv_reqs[:num_pulled]
        if is_source and num_pulled > 0:
            self._count_received(pulled_reqs)
        _assign_filler_seeds_from_salt(pulled_reqs, salt)
        if self.mm_receiver is None:
            _drop_tokenized_input_text(pulled_reqs)
        return recv_reqs

    def _recv_and_broadcast_raw_frames_dp_attn(
        self, parallel, local_reqs: Optional[List[AbortReq]]
    ) -> List:
        """Broadcast raw ZMQ frames within each DP shard (attn-CP then attn-TP),
        decode in parallel, then fan out global control requests if needed."""
        is_shard_leader = parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0
        count, num_pulled, payload = (
            self._pull_and_pack_raw_frames(local_reqs)
            if is_shard_leader
            else (0, 0, None)
        )

        # Match attn_cp_tp_broadcast_pyobj's two-hop order without decoding or
        # re-serializing between the CP and TP hops.
        if parallel.attn_cp_size > 1 and parallel.attn_tp_rank == 0:
            cp_group = parallel.attn_cp_group
            count, num_pulled, payload = _broadcast_raw_buffer(
                cp_group,
                is_source=cp_group.rank == cp_group.ranks[0],
                count=count,
                num_pulled=num_pulled,
                payload=payload,
                shm_kind="rcp",
                multihost=False,
            )
        if parallel.attn_tp_size > 1:
            attn_tp_group = parallel.attn_tp_group
            count, num_pulled, payload = _broadcast_raw_buffer(
                attn_tp_group,
                is_source=attn_tp_group.rank == attn_tp_group.ranks[0],
                count=count,
                num_pulled=num_pulled,
                payload=payload,
                shm_kind="rtp",
                multihost=False,
            )

        if count > 0:
            salt, decoded_reqs = _decode_raw_frames(payload, count)
            pulled_reqs = decoded_reqs[:num_pulled]
            local_decoded = decoded_reqs[num_pulled:]
            if is_shard_leader and num_pulled > 0:
                self._count_received(pulled_reqs)
            _assign_filler_seeds_from_salt(pulled_reqs, salt)
            if self.mm_receiver is None:
                _drop_tokenized_input_text(pulled_reqs)
            work_reqs, shard_control_reqs = self._split_work_and_control_reqs(
                pulled_reqs
            )
            if local_decoded:
                work_reqs.extend(local_decoded)
        else:
            work_reqs = []
            shard_control_reqs = []

        if is_control_broadcast_local():
            return work_reqs + shard_control_reqs

        if parallel.tp_size != 1:
            tp_group = parallel.tp_group
            control_reqs = broadcast_pyobj(
                shard_control_reqs if tp_group.rank == tp_group.ranks[0] else None,
                tp_group.rank,
                tp_group.cpu_group,
                src=tp_group.ranks[0],
            )
        else:
            control_reqs = shard_control_reqs
        return work_reqs + control_reqs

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
        shm = has_shm_features(tokenized_reqs)
        if not shm and self.mm_input_validator is None:
            return

        # Validation reads broadcast metadata, so every rank reaches the same
        # verdict; only SHM opening can diverge and needs the rank consensus.
        groups = _shm_consensus_groups(get_parallel()) if shm else []

        # 1. wait until every rank has opened the shared feature segments
        for group in groups:
            barrier(group=group)

        # 2. materialize independently so one bad VLM request does not stop the loop
        failed = torch.zeros(len(tokenized_reqs), dtype=torch.int32)
        for index, req in enumerate(tokenized_reqs):
            try:
                if has_shm_features([req]):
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
    return pickle.loads(memoryview(data.numpy()))


def _broadcast_raw_buffer(
    group,
    *,
    is_source: bool,
    count: int,
    num_pulled: int,
    payload: Optional[torch.Tensor],
    shm_kind: str,
    multihost: bool,
) -> tuple[int, int, Optional[torch.Tensor]]:
    """Broadcast a packed ``(count, num_pulled, uint8 payload)`` buffer from
    ``group.ranks[0]`` to every rank in ``group``."""
    src = group.ranks[0]
    size = payload.numel() if (is_source and payload is not None) else 0

    exchange = get_shm_exchange(
        group=group.cpu_group,
        kind=shm_kind,
        multihost=multihost,
    )
    if exchange is not None:
        count, num_pulled, size = exchange.allgather([count, num_pulled, size])[0]
    else:
        header = torch.tensor([count, num_pulled, size], dtype=torch.int64)
        dist.broadcast(header, src=src, group=group.cpu_group)
        count, num_pulled, size = header.tolist()

    if count == 0:
        return 0, 0, None

    if not is_source:
        payload = torch.empty(size, dtype=torch.uint8)
    dist.broadcast(payload, src=src, group=group.cpu_group)
    return count, num_pulled, payload


def _raw_frame_encoder() -> Callable[[Any], bytes]:
    if io_struct._USE_PICKLE_IPC:
        return lambda obj: pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return io_struct.msgpack_encode


def _pack_raw_frames(
    frames: Sequence[Union[zmq.Frame, bytes, bytearray, memoryview]], salt: bytes
) -> torch.Tensor:
    """Pack a per-poll CSPRNG salt, uint64 frame lengths, and raw frame bytes
    into one contiguous uint8 CPU tensor."""
    if len(salt) != _RAW_FRAME_SALT_BYTES:
        raise ValueError(f"Expected {_RAW_FRAME_SALT_BYTES}-byte salt, got {len(salt)}")
    buffers = [
        frame.buffer if isinstance(frame, zmq.Frame) else frame for frame in frames
    ]
    lengths = np.asarray([len(buf) for buf in buffers], dtype="<u8")
    payload = np.empty(
        _RAW_FRAME_SALT_BYTES + lengths.nbytes + int(lengths.sum()),
        dtype=np.uint8,
    )
    payload[:_RAW_FRAME_SALT_BYTES] = np.frombuffer(salt, dtype=np.uint8)
    offset = _RAW_FRAME_SALT_BYTES
    payload[offset : offset + lengths.nbytes] = lengths.view(np.uint8)
    offset += lengths.nbytes
    for buf in buffers:
        end = offset + len(buf)
        if end > offset:
            payload[offset:end] = np.frombuffer(buf, dtype=np.uint8)
        offset = end
    return torch.from_numpy(payload)


def _decode_raw_frames(payload: torch.Tensor, count: int) -> tuple[bytes, List[Any]]:
    """Zero-copy slice and decode packed frames directly from the tensor buffer."""
    view = memoryview(payload.numpy())
    salt = bytes(view[:_RAW_FRAME_SALT_BYTES])
    lengths = np.frombuffer(
        view, dtype="<u8", count=count, offset=_RAW_FRAME_SALT_BYTES
    )
    offset = _RAW_FRAME_SALT_BYTES + count * 8
    decode = pickle.loads if io_struct._USE_PICKLE_IPC else io_struct.msgpack_decode
    requests: List[Any] = []
    for length in lengths:
        end = offset + int(length)
        requests.append(decode(view[offset:end]))
        offset = end
    return salt, requests


def _assign_filler_seeds_from_salt(recv_reqs: List, salt: bytes) -> None:
    """Derive identical unpredictable 63-bit filler seeds across ranks from the
    leader's per-poll CSPRNG salt."""
    req_index = 0
    for req in recv_reqs:
        if isinstance(req, TokenizedGenerateReqInput):
            tokenized_reqs = [req]
        elif isinstance(req, BatchTokenizedGenerateReqInput):
            tokenized_reqs = req.batch
        else:
            continue
        for tokenized_req in tokenized_reqs:
            digest = hashlib.blake2b(
                req_index.to_bytes(8, "little"),
                key=salt,
                digest_size=8,
            ).digest()
            tokenized_req.filler_seed = (
                int.from_bytes(digest, "little") & _FILLER_SEED_MASK
            )
            req_index += 1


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
