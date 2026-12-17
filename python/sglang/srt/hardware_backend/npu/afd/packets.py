"""Host actions for CAMP2P and Mega graph replay."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from struct import Struct

HEADER = Struct("!III")
_capture = ContextVar("sglang_afd_capture", default=None)


@contextmanager
def record_packets():
    """Record host actions that NPU graph replay would otherwise skip."""
    recorded = _Replay()
    token = _capture.set(recorded)
    try:
        yield recorded
    finally:
        _capture.reset(token)


def record_mega(link):
    recorded = _capture.get()
    if recorded is None:
        raise RuntimeError("Mega graph needs the NPU graph backend")
    recorded.mega = link


class _Replay:
    def __init__(self):
        self.channel = None
        self.mega = None
        self.data = bytearray()

    def append(self, channel, header):
        if self.channel is not None and self.channel is not channel:
            raise RuntimeError("CAMP2P graph spans independent channels")
        self.channel = channel
        self.data.extend(header)

    def submit(self):
        if self.data:
            self.channel.submit(self.data)

    def finish(self):
        if self.mega is not None:
            self.mega.check_status()


def v2_tbo_lengths(lengths, key, model):
    # MLA updates one FIA per layer in the dense prefix. Sparse layers run
    # the left child then the right child. Split the *padded* host mirror
    # exactly as the graph's two microbatches, including inactive rows.
    middle = len(lengths) // 2
    if not middle:
        raise ValueError("Need two nonempty microbatches for V2 graph overlap")
    dense = model.first_k_dense_replace
    left, right = lengths[:middle], lengths[middle:]
    payload = [{key: lengths} for _ in range(dense)]
    for _ in range(dense, model.num_hidden_layers):
        payload.extend(({key: left}, {key: right}))
    return payload


class Packets:
    def __init__(self, store, rank, sources, shards):
        self.store = store
        self.rank = rank
        self.shard = rank - sources
        self.shards = shards
        self.pending = deque()

    def send(self, rows, layer, capturing):
        header = HEADER.pack(self.rank, rows, layer)
        if capturing:
            recorded = _capture.get()
            if recorded is None:
                raise RuntimeError("CAMP2P graph needs the NPU graph backend")
            recorded.append(self, header)
        else:
            self.submit(header)

    def submit(self, data):
        self.store.queue_push("packet/0", bytes(data))

    def receive_packet(self):
        data = self.store.queue_pop(f"packet/{self.shard}")
        # Sources may race. Only shard zero chooses a total order so all
        # F ranks perform the same collectives, even with an idle source.
        if self.shard == 0:
            for i in range(1, self.shards):
                self.store.queue_push(f"packet/{i}", data)
        return data

    def receive(self):
        if not self.pending:
            self.pending.extend(HEADER.iter_unpack(self.receive_packet()))
        return self.pending.popleft()
