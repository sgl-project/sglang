"""Decode DP-rank binding at prefill completion (serving/rankbind).

Engaged on a PD decode server with attention DP > 1 under
--disaggregation-decode-allocation-policy prefill_complete. The DP controller
registers each request's bootstrap room with its prefill (BOOTSTRAP, the
controller's own endpoint) and holds the request. On the prefill's readiness
message it sends the request to the rank with the fewest rows at that moment;
that rank skips its own BOOTSTRAP (q38_rb_ready) and preallocates at once, so
the destination rank is chosen when the KV is ready, not when the request
arrives. Host only: ZMQ, one cached HTTP lookup per prefill, SHM snapshots.

Room ownership moves to the rank when it publishes destinations: the prefill
then sends Success/Failed to that rank (common/conn.py). A Failed that reaches
the controller for a room it already sent on means the prefill failed before
the rank published destinations; poll() returns its rid so the rank aborts it.
"""

import logging
import time
from collections import OrderedDict, deque
from typing import Dict, List, Optional, Tuple

import requests
import zmq

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

logger = logging.getLogger(__name__)


def rank_bind_engaged(disagg, num_dp_ranks: int) -> bool:
    return (
        disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_allocation_policy == "prefill_complete"
        and num_dp_ranks > 1
    )


class Q38DpPlacer:
    """Fewest rows at the next forward: running + waiting (decode: prealloc,
    transfer, retracted and waiting queues) from each rank's newest load
    snapshot, plus requests sent to that rank after the snapshot's socket poll."""

    def __init__(self, num_ranks: int, margin_s: float = 0.002):
        self.num_ranks = num_ranks
        self.margin_s = margin_s
        self.base = [0] * num_ranks
        self.snap_ts = [0.0] * num_ranks
        self.inflight = [deque() for _ in range(num_ranks)]
        self.rr = 0
        self.placed = 0

    def update(self, loads) -> None:
        for load in loads:
            r = load.dp_rank
            if r >= self.num_ranks or load.timestamp < self.snap_ts[r]:
                continue
            self.snap_ts[r] = load.timestamp
            self.base[r] = load.num_running_reqs + load.num_waiting_reqs
            q, cut = self.inflight[r], load.timestamp - self.margin_s
            while q and q[0] <= cut:
                q.popleft()

    def rows(self, r: int) -> int:
        return self.base[r] + len(self.inflight[r])

    def pick(self, active, now: float) -> int:
        # Ties rotate so equal ranks are filled in turn.
        k = len(active)
        best, best_rows = -1, None
        for i in range(k):
            r = active[(self.rr + i) % k]
            n = self.base[r] + len(self.inflight[r])
            if best_rows is None or n < best_rows:
                best, best_rows = r, n
        self.rr = (self.rr + 1) % k
        self.inflight[best].append(now)
        self.placed += 1
        return best


class Q38RankBinder:
    def __init__(self, num_ranks: int, port_range: Tuple[int, int] = (20000, 32767)):
        self.placer = Q38DpPlacer(num_ranks)
        self.local_ip = get_local_ip_auto()
        self.ctx = zmq.Context()
        self.pull = self.ctx.socket(zmq.PULL)
        if NetworkAddress(self.local_ip, 0).is_ipv6:
            self.pull.setsockopt(zmq.IPV6, 1)
            bind_host = f"tcp://[{self.local_ip}]"
        else:
            bind_host = f"tcp://{self.local_ip}"
        # Below 32768: the cluster's ephemeral range is reserved for clients.
        self.port = self.pull.bind_to_random_port(
            bind_host, min_port=port_range[0], max_port=port_range[1]
        )
        self.push: Dict[str, zmq.Socket] = {}
        self.info: Dict[str, dict] = {}  # bootstrap addr -> prefill parallel info
        self.route: Dict[Tuple[str, int], Optional[str]] = {}  # (addr, dp) -> tcp endpoint
        self.held: Dict[int, Tuple[object, float]] = {}  # room -> (req, hold time)
        self.sent: "OrderedDict[int, str]" = OrderedDict()  # room -> rid, sent ready
        self.sent_cap = 8192
        self.waits = deque(maxlen=256)  # hold -> readiness, s
        self.failed = 0

    def _prefill_endpoint(self, addr: str, room: int, dp_rank: Optional[int]):
        info = self.info.get(addr)
        if info is None:
            r = requests.get(
                f"http://{addr}/route?prefill_dp_rank=-1&prefill_cp_rank=-1"
                f"&target_tp_rank=-1&target_pp_rank=-1",
                timeout=5,
            )
            if r.status_code != 200:
                return None
            info = self.info[addr] = r.json()
        if dp_rank is None:
            if info.get("dp_size", 1) == 1:
                dp_rank = 0
            elif info.get("follow_bootstrap_room"):
                dp_rank = room % info["dp_size"]
            else:
                return None
        key = (addr, dp_rank)
        if key not in self.route:
            r = requests.get(
                f"http://{addr}/route?prefill_dp_rank={dp_rank}&prefill_cp_rank=0"
                f"&target_tp_rank=0&target_pp_rank=0",
                timeout=5,
            )
            self.route[key] = (
                NetworkAddress(r.json()["rank_ip"], r.json()["rank_port"]).to_tcp()
                if r.status_code == 200
                else None
            )
        return self.route[key]

    def hold(self, req) -> bool:
        """Register the room with its prefill and keep the request; False = dispatch now."""
        room = req.bootstrap_room
        if (
            room is None
            or req.bootstrap_host in (None, FAKE_BOOTSTRAP_HOST)
            or is_health_check_generate_req(req)
            or room in self.held
        ):
            return False
        addr = NetworkAddress(req.bootstrap_host, req.bootstrap_port).to_host_port_str()
        try:
            dst = self._prefill_endpoint(addr, room, req.disagg_prefill_dp_rank)
            if dst is None:
                return False
            sock = self.push.get(dst)
            if sock is None:
                sock = self.push[dst] = self.ctx.socket(zmq.PUSH)
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.SNDTIMEO, 5000)
                sock.connect(dst)
            sock.send_multipart(
                [
                    b"BOOTSTRAP",
                    str(room).encode("ascii"),
                    self.local_ip.encode("ascii"),
                    str(self.port).encode("ascii"),
                ]
            )
        except Exception as e:
            logger.warning(f"Q38_RANK_BIND room {room} not held: {e}")
            return False
        self.held[room] = (req, time.monotonic())
        return True

    def mark_sent(self, req) -> None:
        self.sent[req.bootstrap_room] = req.rid
        if len(self.sent) > self.sent_cap:
            self.sent.popitem(last=False)

    def poll(self) -> Tuple[List[Tuple[object, bool]], List[str]]:
        """(request, ready) for every held room the prefill reported on, and the
        rids of sent rooms the prefill failed before their rank took them over."""
        out, aborts = [], []
        while True:
            try:
                msg = self.pull.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                return out, aborts
            # Mooncake status message: room, status, prefill rank[, reason].
            try:
                room, status = int(msg[0]), int(msg[1])
            except (IndexError, ValueError):
                continue
            entry = self.held.pop(room, None)
            if entry is None:
                rid = self.sent.pop(room, None)
                if rid is not None and status == KVPoll.Failed:
                    aborts.append(rid)
                continue
            if status == KVPoll.WaitingForInput:
                self.waits.append(time.monotonic() - entry[1])
                out.append((entry[0], True))
            elif status == KVPoll.Failed:
                self.failed += 1
                out.append((entry[0], False))
            else:
                self.held[room] = entry

    def release(self, rid: str, abort_all: bool) -> list:
        """Held requests an abort names; the caller dispatches them before the abort."""
        rooms = [
            room
            for room, (req, _) in self.held.items()
            if abort_all or req.rid == rid
        ]
        return [self.held.pop(room)[0] for room in rooms]
