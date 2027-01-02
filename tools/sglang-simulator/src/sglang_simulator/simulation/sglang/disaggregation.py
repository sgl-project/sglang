"""SGLang PD hooks for simulated KV transfers.

Both modes use SGLang's fake KV transport. OFFLINE gates Decode on its replay
clock. In BLOCKING the Prefill bootstrap server times each send and the Decode
bootstrap server reports concurrent arrivals from all Prefills.
"""

import math
import os
import struct
import threading
import time
from collections import Counter, OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field

import zmq

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.simulation.manager.state import StateManager

# Fixed latency and uncontended data time, in seconds.
_WAVE_TIMES = struct.Struct("!dd")


@dataclass
class _Wave:
    alpha: float
    work: float  # Remaining data time at the uncontended link rate.


@dataclass
class _Room:
    peers: dict = field(default_factory=dict)
    finished: set = field(default_factory=set)
    waves: deque = field(default_factory=deque)
    data_start: float = 0.0
    moving: bool = False
    expires: float = math.inf


class _PrefillLink:
    """One wall clock for all sending ranks of a Prefill instance.

    A Decode reports how many waves are receiving data at its ingress, including
    waves from other Prefills. Advance at the slower endpoint's fair share.
    """

    def __init__(self, send, now, *, per_rank=False):
        self.per_rank = per_rank
        self.send = send
        self.now = now
        self.rooms = OrderedDict()
        self.receiving = {}
        self.active = {}  # Rooms with at least one queued wave.

    def enqueue(self, room, alpha, work):
        state = self.rooms[room]
        if not state.waves:
            self.active[room] = state
            state.data_start = self.now + alpha
        state.waves.append(_Wave(alpha, work))

    def _moving(self, room, state, moving):
        if state.moving != moving:
            state.moving = moving
            self.send(state.peers[b"D"], room, b"on" if moving else b"off")

    def discard(self, room):
        state = self.rooms.pop(room, None)
        if state is not None:
            self._moving(room, state, False)
            self.active.pop(room, None)
        return state

    def complete_if_ready(self, room, state):
        if not state.waves and len(state.finished) == 2:
            for peer in state.peers.values():
                self.send(peer, room, b"ok")
            self.discard(room)

    def advance(self, until):
        """Integrate to a monotonic timestamp, including intervening wave boundaries."""
        while self.active:
            sending = Counter(
                state.peers[b"P"] if self.per_rank else None
                for state in self.active.values()
                if state.moving
            )
            ends = {}
            shares = {}
            for room, state in self.active.items():
                if state.moving:
                    receiving = self.receiving.get(state.peers[b"D"], 0)
                    if receiving:
                        sender = state.peers[b"P"] if self.per_rank else None
                        shares[room] = max(sending[sender], receiving)
                        ends[room] = self.now + state.waves[0].work * shares[room]
                else:
                    ends[room] = state.data_start
            boundary = min(ends.values(), default=math.inf)
            step = min(until, boundary)
            elapsed = step - self.now
            for room, share in shares.items():
                wave = self.active[room].waves[0]
                wave.work = max(0.0, wave.work - elapsed / share)
            self.now = step
            if boundary > until:
                return boundary - until

            for room, end in ends.items():
                if end != boundary:
                    continue
                state = self.active[room]
                if not state.moving and state.waves[0].work > 0:
                    self._moving(room, state, True)
                    continue
                self._moving(room, state, False)
                state.waves.popleft()
                if state.waves:
                    state.data_start = self.now + state.waves[0].alpha
                else:
                    del self.active[room]
                    self.complete_if_ready(room, state)
        self.now = until
        return math.inf


class _FakeBootstrapServer:
    """OFFLINE has no peers. Live workers exchange control frames on fake servers."""

    def __init__(self, **kwargs):
        self.thread = None

    def _listen(self, endpoint, serve):
        from sglang.srt.utils.network import restrict_zmq_peers

        ctx = zmq.Context.instance()
        self.socket = ctx.socket(zmq.ROUTER)
        self.socket.ipv6 = True
        if endpoint.startswith("tcp://"):
            restrict_zmq_peers(ctx, self.socket)
        self.socket.bind(endpoint)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()

    def _send(self, peer, room, status):
        self.socket.send_multipart([peer, room, status])

    def shutdown(self):
        if self.thread is not None:
            self.stop.set()
            self.thread.join()
            self.socket.close(linger=0)


def _room_timeout():
    from sglang.srt.environ import envs

    return max(
        envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.get(),
        envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get(),
    )


def _per_rank_bandwidth():
    from sglang_simulator.simulation.manager import ConfigManager
    from sglang_simulator.simulation.sglang.kv_transfer import resolve_transfer_config

    config = resolve_transfer_config(ConfigManager.get_kv_transfer_config())
    scope = config.get("bandwidth_scope", "instance")
    if scope not in ("instance", "attention_rank"):
        raise ValueError("bandwidth_scope must be 'instance' or 'attention_rank'")
    return scope == "attention_rank"


class _PrefillBootstrapServer(_FakeBootstrapServer):
    def __init__(self, host, port):
        from sglang.srt.utils.network import NetworkAddress

        self.per_rank = _per_rank_bandwidth()
        self._listen(NetworkAddress(host, port).to_tcp(), self._serve)

    def _serve(self):
        link = _PrefillLink(self._send, time.monotonic(), per_rank=self.per_rank)
        aborted = OrderedDict()
        timeout = _room_timeout()

        def abort(room):
            state = link.discard(room)
            if state:
                for peer in state.peers.values():
                    self._send(peer, room, b"failed")
            aborted[room] = link.now + timeout
            aborted.move_to_end(room)

        while not self.stop.is_set():
            now = time.monotonic()
            delay = link.advance(now)
            while link.rooms and next(iter(link.rooms.values())).expires <= now:
                abort(next(iter(link.rooms)))
            while aborted and next(iter(aborted.values())) <= now:
                aborted.popitem(last=False)
            if not self.socket.poll(math.ceil(min(0.1, delay) * 1000)):
                continue
            frames = self.socket.recv_multipart()
            if len(frames) < 3:
                continue
            peer, op, room, *payload = frames
            # The socket wait consumed wall time at the previous rates.
            link.advance(time.monotonic())
            if op == b"load" and len(payload) == 1:
                count = int.from_bytes(payload[0], "big")
                if count:
                    link.receiving[peer] = count
                else:
                    link.receiving.pop(peer, None)
                continue
            if op == b"abort":
                abort(room)
                continue
            if room in aborted:
                self._send(peer, room, b"failed")
                continue
            if op in (b"P", b"D"):
                state = link.rooms.setdefault(room, _Room())
                state.peers[op] = peer
                if len(state.peers) == 2:
                    for participant in state.peers.values():
                        self._send(participant, room, b"ok")
            elif room in link.rooms:
                state = link.rooms[room]
                if (
                    op == b"wave"
                    and peer == state.peers.get(b"P")
                    and len(payload) == 1
                ):
                    if len(payload[0]) != _WAVE_TIMES.size or b"D" not in state.peers:
                        abort(room)
                        continue
                    alpha, work = _WAVE_TIMES.unpack(payload[0])
                    if not all(math.isfinite(v) and v >= 0 for v in (alpha, work)):
                        abort(room)
                        continue
                    link.enqueue(room, alpha, work)
                elif op == b"finish" and peer in state.peers.values():
                    state.finished.add(peer)
                    link.complete_if_ready(room, state)
            else:
                self._send(peer, room, b"failed")
                continue
            if room in link.rooms:
                state.expires = link.now + timeout
                link.rooms.move_to_end(room)


def _decode_endpoint():
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_serving
    from sglang.srt.utils.network import NetworkAddress

    if get_parallel().nnodes > 1:
        host = NetworkAddress.parse(get_parallel().dist_init_addr).host
        return NetworkAddress(host, get_disagg().disaggregation_bootstrap_port).to_tcp()
    # All local DP ranks share this instance's ingress, including independent
    # scheduler processes. Linux abstract IPC is released on process exit.
    return f"ipc://@sglang-sim-decode-{os.getuid()}-{get_serving().host}-{get_serving().port}"


def _connect(endpoint):
    from sglang.srt.utils.network import zmq_connect

    socket = zmq.Context.instance().socket(zmq.DEALER)
    socket.ipv6 = True
    try:
        zmq_connect(socket, endpoint)
    except (ValueError, zmq.ZMQError):
        socket.close(linger=0)
        raise
    return socket


def _try_send(socket, frames):
    try:
        socket.send_multipart(frames, flags=zmq.NOBLOCK)
    except zmq.Again:
        return False
    return True


class _DecodeBootstrapServer(_FakeBootstrapServer):
    """Relay Decode room handshakes and report ingress occupancy to their Prefills."""

    def __init__(self, endpoint):
        self.per_rank = _per_rank_bandwidth()
        self._listen(endpoint, self._serve)

    def _serve(self):
        poller = zmq.Poller()
        poller.register(self.socket, zmq.POLLIN)
        sources = {}
        moving_by_rank = {}
        source_rank = {}
        pending_load = {}
        waiting = OrderedDict()
        timeout = _room_timeout()

        def update_load(key, active):
            moving = moving_by_rank[source_rank[key[0]]]
            if active == (key in moving):
                return
            if active:
                moving.add(key)
            else:
                moving.remove(key)
            count = len(moving).to_bytes(8, "big")
            pending_load[key[0]] = b"\0"
            for source in {source for source, _ in moving}:
                pending_load[source] = count

        try:
            while not self.stop.is_set():
                now = time.monotonic()
                while waiting and next(iter(waiting.values()))[1] <= now:
                    (source, room), (peer, _) = waiting.popitem(last=False)
                    update_load((source, room), False)
                    _try_send(source, [b"abort", room])
                    self._send(peer, room, b"failed")
                # Coalesce ingress updates under backpressure. A disconnected
                # Prefill must never stall handshakes to other Prefills.
                for source in list(pending_load):
                    if _try_send(source, [b"load", b"", pending_load[source]]):
                        del pending_load[source]
                for socket, _ in poller.poll(100):
                    frames = socket.recv_multipart()
                    if socket == self.socket:
                        if len(frames) != 5:
                            continue
                        peer, address, rank, op, room = frames
                        # The same scheduler has a different DEALER per Prefill.
                        # Pool ingress across addresses by rank, keeping load
                        # notifications to a given Prefill distinct per rank.
                        if not self.per_rank:
                            rank = None
                        endpoint = (address, rank)
                        if endpoint not in sources:
                            if not address.startswith(b"tcp://"):
                                self._send(peer, room, b"failed")
                                continue
                            try:
                                source = _connect(address.decode())
                            except (ValueError, zmq.ZMQError):
                                self._send(peer, room, b"failed")
                                continue
                            sources[endpoint] = source
                            source_rank[source] = rank
                            moving_by_rank.setdefault(rank, set())
                            poller.register(source, zmq.POLLIN)
                        source = sources[endpoint]
                        key = (source, room)
                        if op == b"abort":
                            waiting.pop(key, None)
                            update_load(key, False)
                        else:
                            waiting[key] = (peer, now + timeout)
                            waiting.move_to_end(key)
                        if not _try_send(source, [op, room]):
                            waiting.pop(key, None)
                            update_load(key, False)
                            self._send(peer, room, b"failed")
                    elif len(frames) == 2:
                        room, status = frames
                        key = (socket, room)
                        if status in (b"on", b"off"):
                            update_load(key, status == b"on")
                        else:
                            if status == b"failed":
                                update_load(key, False)
                            request = waiting.pop(key, None)
                            if request is not None:
                                self._send(request[0], room, status)
        finally:
            for source in sources.values():
                source.close(linger=0)


class _RoomConnection:
    """One scheduler-owned DEALER per Prefill, optionally through its Decode relay."""

    def __init__(self, address, *, decode, rank):
        self.socket = _connect(_decode_endpoint() if decode else address)
        self.prefix = [address.encode(), str(rank).encode()] if decode else []
        self.pending = {}

    def send(self, op, room, *payload):
        return _try_send(self.socket, [*self.prefix, op, room, *payload])

    def arrive(self, op, room):
        result = self.pending[room] = Future()
        if not self.send(op, room):
            self.pending.pop(room)
            result.set_result(False)
        return result

    def poll(self):
        while self.socket.poll(0):
            room, status = self.socket.recv_multipart()
            result = self.pending.pop(room, None)
            if result is not None:
                result.set_result(status == b"ok")

    def abort(self, room):
        self.pending.pop(room, None)
        self.send(b"abort", room)


def _pp_page_bytes(kv_item_lens, parallel):
    """Bottleneck bytes per page for concurrent, equal-bandwidth PP links."""
    local = sum(kv_item_lens)
    if parallel.pp_size == 1:
        return local
    # All Prefill stages must join at manager initialization with the same
    # transfer config, even stages without KV layers. A per-request gather
    # would stall the pipeline while a later stage waits for its activation.
    return max(parallel.pp_group.all_gather_object(local))


def _wall_clock_endpoints(fake_sender, fake_receiver):
    """Time the same fake sender and receiver used for OFFLINE and for warmup."""
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils.network import NetworkAddress

    class Handoff:
        def connect(self, mgr, address, room, role):
            self.role = role
            self.room = str(room).encode()
            self.matched = False
            self.reply = None
            self.connection = None
            # SGLang reduces native poll results within the attention TP group
            # and aggregates PP stage status onto PP rank 0.
            parallel = get_parallel()
            if parallel.attn_tp_rank == 0 and parallel.pp_rank == 0:
                if address not in mgr.connections:
                    mgr.connections[address] = _RoomConnection(
                        address, decode=role == b"D", rank=parallel.attn_dp_rank
                    )
                self.connection = mgr.connections[address]

        def handoff(self):
            if self.connection is None:
                self.matched = True
                return KVPoll.Success
            if self.reply is None:
                op = b"finish" if self.matched else self.role
                self.reply = self.connection.arrive(op, self.room)
                timeout = (
                    envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT
                    if self.matched
                    else envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT
                )
                self.timeout_at = time.monotonic() + timeout.get()
            self.connection.poll()
            if self.reply.done() and self.reply.result():
                self.matched = True
                self.reply = None
                return KVPoll.Success
            if self.reply.done() or time.monotonic() >= self.timeout_at:
                self.abort()
                return KVPoll.Failed
            return KVPoll.Transferring

        def finish(self):
            state = self.handoff()
            if state != KVPoll.Transferring:
                self.conclude_state = state
            return state

        def abort(self):
            if self.connection is not None and self.conclude_state != KVPoll.Failed:
                self.connection.abort(self.room)
            super().abort()

        def clear(self):
            if self.conclude_state is None:
                self.abort()

        def failure_exception(self):
            raise RuntimeError(
                f"Simulated KV handoff failed for bootstrap room {self.room.decode()}"
            )

    class Sender(Handoff, fake_sender):
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            super().__init__(mgr, bootstrap_addr, bootstrap_room, **kwargs)
            host, port = bootstrap_addr.rsplit(":", 1)
            self.connect(
                mgr, NetworkAddress(host, int(port)).to_tcp(), bootstrap_room, b"P"
            )
            self.wave_index = 0
            self.estimator = mgr.estimator
            self.page_bytes = mgr.page_bytes
            self.peak_send_tokens = 0
            self.handoff_at = None
            if self.estimator is not None and self.estimator.handoff is not None:
                self.handoff_page_size = mgr.kv_args.page_size

        def clear(self):
            super().clear()
            if self.estimator:
                self.estimator.finish_request(str(self.bootstrap_room))

        def abort(self):
            super().abort()
            if self.estimator:
                self.estimator.finish_request(str(self.bootstrap_room))

        def send(self, kv_indices, *args, **kwargs):
            super().send(kv_indices, *args, **kwargs)
            if self.estimator is not None and self.connection is not None:
                if self.estimator.handoff is not None:
                    self.peak_send_tokens = max(
                        self.peak_send_tokens, len(kv_indices) * self.handoff_page_size
                    )
                nbytes = len(kv_indices) * self.page_bytes
                work = nbytes / self.estimator.bandwidth + self.estimator.est_excursion(
                    nbytes, str(self.bootstrap_room), self.wave_index
                )
                if not self.connection.send(
                    b"wave", self.room, _WAVE_TIMES.pack(self.estimator.alpha, work)
                ):
                    self.abort()
                self.wave_index += 1

        def poll(self):
            if self.conclude_state is not None:
                return self.conclude_state
            if not self.matched:
                state = self.handoff()
                if state != KVPoll.Success:
                    return (
                        KVPoll.Bootstrapping if state == KVPoll.Transferring else state
                    )
            if not self.has_sent:
                return super().poll()
            if (
                self.connection is not None
                and self.estimator is not None
                and self.estimator.handoff is not None
            ):
                # The final poll starts after Prefill, even for an early prefix
                # send. Let the existing link run concurrently with this floor.
                now = time.monotonic()
                if self.handoff_at is None:
                    self.handoff_at = now + self.estimator.handoff.delay(
                        self.peak_send_tokens
                    )
                if now < self.handoff_at:
                    self.connection.poll()
                    return KVPoll.Transferring
            return self.finish()

    class Receiver(Handoff, fake_receiver):
        def poll(self):
            if self.conclude_state is not None or not self.has_sent_metadata:
                return super().poll()
            if not self.matched:
                state = self.handoff()
                if state != KVPoll.Success:
                    return state
            return self.finish()

    def create_receiver(mgr, bootstrap_addr, bootstrap_room):
        address = NetworkAddress.parse(bootstrap_addr)
        if address.host == FAKE_BOOTSTRAP_HOST:
            return fake_receiver(mgr, bootstrap_addr, bootstrap_room)
        receiver = Receiver(mgr, bootstrap_addr, bootstrap_room)
        receiver.connect(mgr, address.to_tcp(), bootstrap_room, b"D")
        return receiver

    return Sender, create_receiver


_TRANSPORT_HOOKS_INSTALLED = False


def install_transport_hooks():
    """Called only by the simulator entry point, before the scheduler is imported."""
    global _TRANSPORT_HOOKS_INSTALLED
    if _TRANSPORT_HOOKS_INSTALLED:
        return

    from sglang.srt.disaggregation import utils
    from sglang.srt.distributed.device_communicators import mooncake_transfer_engine

    blocking = Envs.simulation_mode() == "BLOCKING"
    if blocking:
        from sglang.srt.runtime_context import get_disagg

        from sglang_simulator.simulation.manager import ConfigManager
        from sglang_simulator.simulation.sglang.kv_transfer import KVTransferEstimator

        # Decode must skip physical metadata checks and rank discovery for
        # synthetic KV even when the request carries a real bootstrap address.
        original_is_fake = utils._is_fake_transfer

        def is_fake_transfer(req):
            return (
                get_disagg().disaggregation_transfer_backend == "fake"
                or original_is_fake(req)
            )

        utils._is_fake_transfer = is_fake_transfer

    original_get_kv_class = utils.get_kv_class
    original_init = mooncake_transfer_engine.maybe_init_shared_mooncake_transfer_engine
    fake_manager = original_get_kv_class(
        utils.TransferBackend.FAKE, utils.KVClassType.MANAGER
    )

    if blocking:
        sender, receiver = _wall_clock_endpoints(
            original_get_kv_class(utils.TransferBackend.FAKE, utils.KVClassType.SENDER),
            original_get_kv_class(
                utils.TransferBackend.FAKE, utils.KVClassType.RECEIVER
            ),
        )

    class SimulationKVManager(fake_manager):
        # The default early allocation has no deferred bootstrap state or room waiters.
        deferred_bootstrap = None

        def __init__(
            self, args, disaggregation_mode, server_args, is_mla_backend=False
        ):
            if server_args.disaggregation_decode_allocation_policy != "early":
                raise ValueError(
                    "PD simulation requires decode allocation policy 'early'"
                )
            super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
            if blocking:
                self.connections = {}
                if disaggregation_mode.value == "prefill":
                    self.estimator = None
                    self.page_bytes = 0
                    config = ConfigManager.get_kv_transfer_config()
                    if config:
                        from sglang.srt.runtime_context import get_parallel

                        self.page_bytes = _pp_page_bytes(
                            self.kv_args.kv_item_lens, get_parallel()
                        )
                        nominal = (
                            ConfigManager.get_accelerator_info().inter_node_bandwidth_gb
                        )
                        self.estimator = KVTransferEstimator(
                            config, nominal * 1e9 if nominal else None
                        )

    # The fake manager and KV layout are shared. Only live, paired requests
    # need endpoints that gate completion on the wall-clock link model.
    classes = {
        utils.KVClassType.MANAGER: SimulationKVManager,
        utils.KVClassType.BOOTSTRAP_SERVER: (
            _PrefillBootstrapServer if blocking else _FakeBootstrapServer
        ),
    }
    if blocking:
        classes[utils.KVClassType.RECEIVER] = receiver

    def simulated_kv_class(transfer_backend, class_type):
        if (
            blocking
            and class_type == utils.KVClassType.SENDER
            and transfer_backend != utils.TransferBackend.FAKE
        ):
            return sender
        if class_type in classes:
            return classes[class_type]
        return original_get_kv_class(utils.TransferBackend.FAKE, class_type)

    def maybe_init_engine(*, gpu_id):
        from sglang.srt.runtime_context import get_disagg

        if get_disagg().disaggregation_mode in ("prefill", "decode"):
            return
        return original_init(gpu_id=gpu_id)

    utils.get_kv_class = simulated_kv_class
    mooncake_transfer_engine.maybe_init_shared_mooncake_transfer_engine = (
        maybe_init_engine
    )
    if blocking:
        # Import after installing get_kv_class: this module captures the selector.
        from sglang.srt.managers import disagg_service

        start_service = disagg_service.start_disagg_service

        def start_fake_service():
            if get_disagg().disaggregation_mode == "decode":
                return _DecodeBootstrapServer(_decode_endpoint())
            return start_service()

        disagg_service.start_disagg_service = start_fake_service
    _TRANSPORT_HOOKS_INSTALLED = True


class C_PrefillBootstrapQueueHook(BaseHook):
    """Select FakeKVSender on a prefill instance."""

    HOOK_CLASS_NAME = "PrefillBootstrapQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.prefill"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        if Envs.simulation_mode() == "BLOCKING":
            # Native sender selection keeps warmup and unpaired requests local.
            return
        original_create_sender = target.create_sender

        def wrapped_create_sender(self, req, *args, **kwargs):
            from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

            # Scoped to sender selection: the request keeps being scheduled.
            original_host = req.bootstrap_host
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            try:
                created = original_create_sender(self, req, *args, **kwargs)
            finally:
                req.bootstrap_host = original_host
            if req.disagg_kv_sender is not None:
                # Simulated queueing is not paced by the fake sender's wall clock.
                req.disagg_kv_sender.waiting_timeout = float("inf")
            return created

        target.create_sender = wrapped_create_sender


class C_DecodeRetractionHook(BaseHook):
    """Keep the native cpu_tensor retraction lifecycle for simulated KV."""

    HOOK_CLASS_NAME = "Req"
    HOOK_MODULE_NAME = "sglang.srt.managers.req"

    @classmethod
    def hook(cls, target) -> None:
        def offload_kv_cache(self, req_to_token_pool, token_to_kv_pool_allocator):
            from sglang.srt.mem_cache.common import RetractionBackup

            # KV and recurrent payloads live on meta. The scheduler still
            # releases the slots and needs a backup marker to resume the request.
            self.kv.retraction_backup = RetractionBackup()

        def load_kv_cache(self, req_to_token_pool, token_to_kv_pool_allocator):
            assert self.kv.retraction_backup is not None
            self.kv.retraction_backup = None

        target.offload_kv_cache = offload_kv_cache
        target.load_kv_cache = load_kv_cache


class C_DecodeReceiverHook(BaseHook):
    """Select FakeKVReceiver on a decode instance."""

    HOOK_CLASS_NAME = "DecodePreallocQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.decode"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        blocking = Envs.simulation_mode() == "BLOCKING"
        original_add = target.add

        def wrapped_add(self, req, *args, **kwargs):
            from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

            if not blocking or req.bootstrap_host is None:
                req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            return original_add(self, req, *args, **kwargs)

        target.add = wrapped_add


class C_DecodeTransferQueueHook(BaseHook):
    """Gate fake KV completion on the simulator clock."""

    HOOK_CLASS_NAME = "DecodeTransferQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.decode"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        if Envs.simulation_mode() == "BLOCKING":
            # The live receiver gates its native poll on the bootstrap room.
            return
        original_poll_with_metadata_gate = target._poll_with_metadata_gate
        original_poll_with_staging = target._poll_with_staging

        def _gate_polls(polls, decode_reqs):
            from sglang.srt.disaggregation.base.conn import KVPoll

            now = StateManager.get_global_clock()
            for index, (poll, decode_req) in enumerate(zip(polls, decode_reqs)):
                rid = decode_req.req.rid
                done = StateManager.get_pending_transfer_completion(rid)
                if done is None:
                    # ReqList moves requests in directly; register the completion time on first poll.
                    custom = decode_req.req.sampling_params.custom_params or {}
                    simulation = custom.get("simulation") or {}
                    done = max(
                        now,
                        float(simulation.get("created_time", now))
                        + float(simulation.get("kv_xfer_visible_s", 0.0)),
                    )
                    StateManager.set_pending_transfer_completion(rid, done)
                if poll == KVPoll.Success and done is not None and now < done:
                    polls[index] = KVPoll.Transferring
                elif poll in (KVPoll.Success, KVPoll.Failed):
                    StateManager.clear_pending_transfer_completion(rid)
            return polls

        # The polls follow the queue's DecodeRequests; iterating the queue
        # itself yields their Reqs.
        def wrapped_poll_with_metadata_gate(self):
            return _gate_polls(
                original_poll_with_metadata_gate(self), list(self.queue.items())
            )

        def wrapped_poll_with_staging(self):
            return _gate_polls(
                original_poll_with_staging(self), list(self.queue.items())
            )

        target._poll_with_metadata_gate = wrapped_poll_with_metadata_gate
        target._poll_with_staging = wrapped_poll_with_staging
