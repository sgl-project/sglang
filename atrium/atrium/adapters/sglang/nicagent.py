# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The NIXL agents of an SGLang GPU process: which device a GPU's rail uses, its GID index, and the agent itself,
made under a lock of the node and retried.

Rails: ``ATRIUM_SGL_NIC_DEVICES``: ``a:1|b:1|c:1|d:1`` (item ``rail % n``), or a template with ``{gpu}`` /
``{gpu1}`` (the GPU index, or the index + 1); default: the shared mover's rule (``atrium.mover.nic.rail_devices``); a
name may be a network interface's, which is turned into its RDMA device's (``rdma_device``: interface names follow
the rails on every node, the mlx5 numbers the order the kernel found the cards in). A rail item may list the rail's
plane ports, ``a:1,b:1,...``: the GPU's one agent then stripes over all of them (``atrium.mover.nic.rails_env``).
UCX pairs the lanes by each node's own device order, not by this list's: lane i meets the peer's plane i where every
node numbers its planes in the same order, or where the other planes are unreachable (``UCX_IB_ROCE_LOCAL_SUBNET``).
The rail is the node's GPU index (``physical_gpu``), not the process's CUDA ordinal. ``UCX_IB_GID_INDEX`` is read from
the port (``gid_index``).

Agent creation is serialized per node (``node_lock``: a file lock in ``TRTLLM_ATRIUM_NATIVE_DIR``, which the ranks
of a node must share, else /tmp) and retried: several ranks of one node creating their NIXL agents in the same second
crashed in NIXL's backend creation. A creation that still fails raises ``NicInitError``: the rank is not built and
a decode's process runs as plain SGLang, a prefill server stops (connector.stop_server), the failure logged as
critical."""

import contextlib
import fcntl
import logging
import os
import sys
import time
from typing import Optional

from atrium.mover.nic import NicAgent, rail_devices
from atrium.platform import topology

from .settings import NIC_ENV, NicSettings

__all__ = ["DEFAULT_CONNECT_TIMEOUT_S", "NIC_ENV", "FencedBinding", "NicInitError", "NixlAgent", "arena_numa",
           "gid_index",
           "nic_devices", "nic_port", "node_lock", "physical_gpu", "rdma_device"]

log = logging.getLogger("atrium.sglang.mover")

#: a SGLang rank's NIC connect time-out when CONNECT_TIMEOUT_ENV is not set (the shared mover's default is none)
DEFAULT_CONNECT_TIMEOUT_S = 30.0
IB_SYS = "/sys/class/infiniband"
NET_SYS = "/sys/class/net"


def nic_devices(rail: int) -> str:
    """UCX_NET_DEVICES for this GPU's rail (module doc): its device, or its plane ports."""
    v = NicSettings.read("devices")
    if not v:
        dev = rail_devices(rail)
    elif "|" in v:
        items = [x for x in v.split("|") if x]
        dev = items[int(rail) % len(items)]
    else:
        dev = v.replace("{gpu1}", str(int(rail) % 4 + 1)).replace("{gpu}", str(int(rail) % 4))
    return ",".join(rdma_device(d.strip()) for d in dev.split(",") if d.strip())


def rdma_device(dev: str) -> str:
    """``name:port`` with a network interface's name (``ib_p1r1``) turned into its RDMA device's (``mlx5_0``)."""
    name, _, port = dev.partition(":")
    if not os.path.isdir(os.path.join(IB_SYS, name)):
        try:
            rd = sorted(os.listdir(os.path.join(NET_SYS, name, "device", "infiniband")))
        except OSError:
            rd = []
        if rd:
            return f"{rd[0]}:{port or '1'}"
    return dev


def physical_gpu(device: int) -> int:
    """The node's index of this process's CUDA device ``device``: its CUDA_VISIBLE_DEVICES entry when that is an
    index (a UUID cannot say: ``device``). Rails and NUMA nodes go by it."""
    v = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    return int(v[device]) if int(device) < len(v) and v[int(device)].isdigit() else int(device)


def arena_numa(rail: int) -> int:
    """NUMA node of this GPU's socket: ``ATRIUM_ARENA_NUMA``, else GPUs 0, 1 -> 0 and 2, 3 -> 1 (a four-GPU tray of
    two sockets)."""
    v = NicSettings.read("arena_numa")
    return v if v is not None else (int(rail) % 4) // 2


def nic_port(dev: str, sys_root: str = IB_SYS) -> dict:
    """A device ``name:port`` as sysfs shows it (``atrium.platform.topology.port_facts``)."""
    return topology.port_facts(dev, sys_root)


def gid_index(dev: str, sys_root: str = IB_SYS) -> str:
    """UCX_IB_GID_INDEX for a device: ``ATRIUM_SGL_NIC_GID_INDEX`` when set ("" leaves it to UCX); else the port's, by
    the platform's rule (``atrium.platform.topology.gid_index``: nothing on InfiniBand; on RoCE the RoCE v2 GID with
    the most routable address). For a plane list, the first port's (one index serves every port of the agent, as
    ``topology.ucx_gid_index``)."""
    v = NicSettings.read("gid_index")
    return v if v is not None else topology.gid_index(dev.split(",")[0].strip(), sys_root)


class NicInitError(RuntimeError):
    """The NIXL agent of this rank could not be made (after its retries): the rank is not built."""


@contextlib.contextmanager
def node_lock(timeout_s: Optional[float] = None):
    """One process of the node at a time: an exclusive ``flock`` on ``ATRIUM_SGL_NIC_LOCK`` (default
    ``atrium-nixl-init.lock`` in ``TRTLLM_ATRIUM_NATIVE_DIR``, else in /tmp; "off": no lock). Yields the seconds
    waited, or None when it goes on without the lock: the file cannot be opened, or ``timeout_s``
    (``ATRIUM_SGL_NIC_LOCK_S``, default 120) passed. A holder that dies lets go of it."""
    path = NicSettings.read("lock") or os.path.join(
        NicSettings.read("native_dir") or "/tmp", "atrium-nixl-init.lock")
    if timeout_s is None:
        timeout_s = NicSettings.read("lock_s")
    fd, waited, t0 = None, None, time.monotonic()
    if path != "off":
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    waited = time.monotonic() - t0
                    break
                except OSError:
                    if time.monotonic() - t0 >= timeout_s:
                        log.warning("ATRIUM_SGL mover: no node lock %s after %.0f s; going on without", path, timeout_s)
                        break
                    time.sleep(0.01)
        except OSError as e:
            log.warning("ATRIUM_SGL mover: node lock %s unusable (%r); going on without", path, e)
    try:
        yield waited
    finally:
        if fd is not None:
            if waited is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


@contextlib.contextmanager
def _progress_delay(mod, us: str):
    """While inside, the agent configuration NIXL's Python layer builds takes ``us`` microseconds as the progress
    thread's delay. That layer writes 0 (``pthrDelay``): the UCX backend's progress thread then polls with a zero
    time-out, one core at 100 % per agent for as long as the process lives. With 100 to 10000 no thread of a writing
    rank is busy while idle and its writes are as fast; the transfers are driven by the calls that post and ask for
    their state, not by this thread."""
    api = sys.modules.get(mod.__name__ + "._api")
    bind = getattr(api, "nixlBind", None) if us else None
    base = getattr(bind, "nixlAgentConfig", None)
    if base is None:
        yield False
        return

    class Config(base):
        def __setattr__(self, key, value):
            base.__setattr__(self, key, int(us) if key == "pthrDelay" else value)

    bind.nixlAgentConfig = Config
    try:
        yield True
    finally:
        bind.nixlAgentConfig = base


class FencedBinding:
    """A NIXL agent without STRICT sync as every caller reaches it (``NixlAgent.agent``: the shared mover's calls, the
    notify hub's Python poller, the probes): each of its methods runs under the agent's lock (``agentlock.AgentLock``),
    refused at once (``AgentFenced``) while a connect past its time-out holds the agent; its other attributes are the
    binding's. Nothing else of the process keeps the binding itself."""

    def __init__(self, binding, lock):
        self._binding, self._lock = binding, lock

    def __getattr__(self, name):
        v = getattr(self._binding, name)
        if not callable(v):
            return v
        lock = self._lock

        def call(*args, **kwargs):
            with lock:
                return v(*args, **kwargs)

        self.__dict__[name] = call  # (found directly from now on)
        return call


class NixlAgent(NicAgent):
    """The shared mover's ``NicAgent`` whose NIXL agent is thread-safe (sync mode STRICT): the notify thread polls
    transfer states while the pool thread posts on the same agent (without STRICT in this NIXL, the notify hub polls in
    Python instead). Made through ``NicAgent``'s constructor hook (``make``): under the node lock, with up to
    ``ATRIUM_SGL_NIC_INIT_RETRIES`` (2) more tries, then ``NicInitError``. Its transports: ``ATRIUM_SGL_NIC_TLS``
    (default ``rc,cuda_copy,self``); its GID index: ``gid_index``; its connect time-out: ``CONNECT_TIMEOUT_ENV`` when
    set, else ``DEFAULT_CONNECT_TIMEOUT_S`` (30 s: a peer that died between its hello and the connect must not hold the
    pool thread for good). Everything else (registration, connections, transfers) is ``NicAgent``'s.

    Without STRICT sync the agent is reached only through ``FencedBinding``: every call into it, whoever makes it,
    holds its lock and is refused while a connect past its time-out holds the agent. ``metadata`` then answers what it
    read last (a hello again while the helper runs), unless a registration changed it since."""

    def __init__(self, name: str, net_devices: str, nixl=None, tls: Optional[str] = None):
        self.strict = False
        #: how the agent came up: tries, seconds waited for the node lock (None: without it), seconds to create
        self.init = {"tries": 0, "lock_wait_s": None, "create_s": 0.0}
        self.paced = None
        env_t = NicSettings.read("connect_timeout_s")
        super().__init__(name, net_devices, nixl=nixl,
                         tls=tls or NicSettings.read("tls"), make=self._make,
                         gid_index=gid_index(net_devices),
                         connect_timeout_s=env_t if env_t is not None else DEFAULT_CONNECT_TIMEOUT_S)
        from .agentlock import agent_lock

        # without STRICT sync the agent is not thread-safe: every call into it holds one lock (agentlock.agent_lock),
        # the binding being reached through FencedBinding only. A connect holds it on the thread that runs it: past
        # the caller's time-out its helper still does, and every other call is refused until the helper ends
        self._metadata: Optional[bytes] = None
        if self.strict:
            self.calls = agent_lock(self.agent)
        else:
            fenced = FencedBinding(self.agent, None)
            self.calls = fenced._lock = agent_lock(self.agent, register=True, alias=fenced)
            self.agent = fenced

    def metadata(self) -> bytes:
        """``NicAgent.metadata``; while a connect past its time-out holds the agent, what it read last."""
        fenced = getattr(self.calls, "fenced", None)
        if self._metadata is not None and fenced is not None and fenced():
            return self._metadata
        self._metadata = super().metadata()
        return self._metadata

    def register(self, *args, **kwargs) -> None:
        self._metadata = None  # (a registration changes what the agent's metadata says)
        super().register(*args, **kwargs)

    def deregister(self, *args, **kwargs) -> None:
        self._metadata = None  # a removed registration also changes the metadata
        super().deregister(*args, **kwargs)

    def post(self, *args, **kwargs):
        with self.calls:
            return super().post(*args, **kwargs)

    def state(self, h) -> str:
        """``NicAgent.state``; "PROC" while a connect past its time-out holds the agent (not known: the transfer
        stays its caller's, nothing it covers is released)."""
        from .agentlock import AgentFenced

        try:
            with self.calls:
                return super().state(h)
        except AgentFenced:
            return "PROC"

    def connect(self, key: str, meta: bytes):
        """``NicAgent.connect``; the lock is taken by the thread that runs the connect (``_connect``), not by the
        caller that waits for it: a helper still blocked past the time-out fences the agent until it ends."""
        try:
            return super().connect(key, meta)
        except TimeoutError:
            from .nativepost import isolate

            th = self._blocked.get(key)
            fence = getattr(self.calls, "fence", None)  # (a STRICT agent has no lock to fence)
            if th is not None and th.is_alive() and fence is not None:
                fence(th)
            isolate()  # (the native poster posts nothing on the process's agents either from now on)
            raise

    def _connect(self, key: str, meta: bytes):
        with self.calls:
            return super()._connect(key, meta)

    def release_remote(self, key: str) -> bool:
        from .agentlock import AgentFenced

        try:
            with self.calls:
                return super().release_remote(key)
        except AgentFenced:
            return False

    def _make(self, mod, name: str, env: dict):
        """The NIXL agent: STRICT sync when this NIXL has it, the UCX variables of ``env`` applied while it is made,
        one process of the node at a time, retried."""
        cfg = None
        sync_t = getattr(mod, "nixl_thread_sync_t", None) or getattr(
            sys.modules.get(mod.__name__ + "._api"), "nixl_thread_sync_t", None)
        if sync_t is not None:
            try:
                cfg = mod.nixl_agent_config(backends=["UCX"], sync_mode=sync_t.NIXL_THREAD_SYNC_STRICT)
                self.strict = True
            except TypeError:
                cfg = None
        if cfg is None:
            cfg = mod.nixl_agent_config(backends=["UCX"])
        tries = 1 + NicSettings.read("init_retries")
        err, agent = None, None
        lock_wait_total = 0.0
        for k in range(tries):
            if k:
                time.sleep(0.5 * 4 ** (k - 1))  # 0.5 s, 2 s
            with node_lock() as waited:
                lock_wait_total += waited or 0.0
                saved = {key: os.environ.get(key) for key in env}
                os.environ.update({key: v for key, v in env.items() if v})
                t0 = time.monotonic()
                try:
                    with _progress_delay(mod, NicSettings.read("progress_us")) as self.paced:
                        agent = mod.nixl_agent(name, cfg)
                    err = None
                except Exception as e:  # noqa: BLE001 - tried again, then fatal
                    err = e
                    log.error("ATRIUM_SGL mover: NIXL agent %s on %s: try %d of %d failed: %r", name,
                              env.get("UCX_NET_DEVICES"), k + 1, tries, e)
                finally:
                    for key, v in saved.items():
                        if v is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = v
                self.init = {"tries": k + 1, "lock_wait_s": None if waited is None else round(waited, 3),
                             "lock_wait_total_s": lock_wait_total,
                             "create_s": round(time.monotonic() - t0, 3)}
            if err is None:
                return agent
        msg = (f"ATRIUM_SGL mover: NIXL agent {name} on {env.get('UCX_NET_DEVICES')} could not be made in {tries} "
               f"tries: {err!r}")
        log.critical(msg)
        raise NicInitError(msg)
