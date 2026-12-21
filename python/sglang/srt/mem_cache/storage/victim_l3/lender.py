r"""Decode-node lenders for the victim_l3 tier.

A lender is one process per socket, started by the launcher next to the decode server.
It allocates host memory bound to its socket,
registers it with each listed RDMA device,
and publishes itself in the registry directory.
It exits when its parent exits or when its memory guard trips;
the prefill ranks then see transfer errors and drop its blocks.

    python -m sglang.srt.mem_cache.storage.victim_l3.lender \
        --gib 64 --socket 0 --registry /shared/victim-l3 [--late]

With --late, the lender allocates only after <registry>/go-<hostname> exists,
so that the lend does not overlap the decode server's weight-load memory peak;
the launcher writes that file once decode reports ready.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import glob
import logging
import mmap
import os
import platform
import socket
import sys
import time
import uuid
from typing import Optional

from sglang.srt.mem_cache.storage.victim_l3.registry import (
    LenderInfo,
    atomic_write_json,
    lender_path,
    route_ip,
)

logger = logging.getLogger(__name__)

_RESERVED = 4096  # head of the lend that ranks never write: holds the token
_MPOL_BIND = 2
_MBIND_SYSCALL = {"aarch64": 235, "x86_64": 237}


def _lender_ip(peer: str = "") -> str:
    if peer:
        return route_ip(peer)
    from sglang.srt.utils.network import get_local_ip_auto

    return get_local_ip_auto()


def _mbind(addr: int, length: int, node: int) -> bool:
    nr = _MBIND_SYSCALL.get(platform.machine())
    if nr is None:
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    mask = ctypes.c_ulong(1 << node)
    rc = libc.syscall(
        ctypes.c_long(nr),
        ctypes.c_void_p(addr),
        ctypes.c_ulong(length),
        ctypes.c_int(_MPOL_BIND),
        ctypes.byref(mask),
        ctypes.c_ulong(64),
        ctypes.c_uint(0),
    )
    return rc == 0


def _active_rdma_devices() -> list[str]:
    devs = []
    for d in sorted(glob.glob("/sys/class/infiniband/*")):
        try:
            with open(os.path.join(d, "ports/1/state")) as f:
                state = f.read()
        except OSError:
            continue
        if "ACTIVE" in state:
            devs.append(os.path.basename(d))
    return devs


def _parse_cpulist(text: str) -> set[int]:
    cpus = set()
    for part in text.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            cpus.update(range(int(a), int(b) + 1))
        elif part:
            cpus.add(int(part))
    return cpus


def _socket_cpus(node: int) -> Optional[set[int]]:
    try:
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            return _parse_cpulist(f.read())
    except OSError:
        return None


def _meminfo_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                out[k] = float(v.split()[0]) / 1024
        out["SwapUsed"] = out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0)
    except (OSError, ValueError):
        pass
    return out


def _memory_guard(
    meminfo: dict[str, float],
    min_avail_gib: float,
    max_swap_grow_mib: float,
    swap0: float,
) -> Optional[str]:
    """Why a lender should give its memory back now, or None."""
    avail = meminfo.get("MemAvailable")
    if min_avail_gib > 0 and avail is not None and avail < min_avail_gib * 1024:
        return f"MemAvailable {avail / 1024:.1f} GiB < {min_avail_gib:.0f}"
    grew = meminfo.get("SwapUsed", 0.0) - swap0
    if max_swap_grow_mib > 0 and grew > max_swap_grow_mib:
        return f"swap grew {grew:.0f} MiB"
    return None


def _wait_for_go(registry: str, parent: int) -> bool:
    go = os.path.join(registry, f"go-{socket.gethostname()}")
    logger.info("victim_l3 lender: waiting for %s", go)
    while not os.path.exists(go):
        if parent > 1 and not os.path.exists(f"/proc/{parent}"):
            return False
        time.sleep(1)
    return True


def _allocate(size: int, node: int) -> tuple[mmap.mmap, int, bool]:
    mm = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    bound = _mbind(addr=base, length=size, node=node)
    try:
        mm.madvise(mmap.MADV_HUGEPAGE)
    except (AttributeError, OSError):
        pass
    step = 1 << 30  # first touch in parallel, on this socket
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        list(
            ex.map(
                lambda off: ctypes.memset(base + off, 0, min(step, size - off)),
                range(0, size, step),
            )
        )
    return mm, base, bound


def _start_engines(
    ip: str, devices: list[str], base: int, size: int
) -> tuple[dict, list]:
    from mooncake.engine import TransferEngine

    engines, keep = {}, []
    for dev in devices:
        te = TransferEngine()
        rc = te.initialize(ip, "P2PHANDSHAKE", "rdma", dev)
        if rc != 0:
            logger.error(
                "victim_l3 lender: engine on %s failed rc=%d; skipped", dev, rc
            )
            continue
        rc = te.register_memory(base, size)
        if rc != 0:
            logger.error(
                "victim_l3 lender: register on %s failed rc=%d; skipped", dev, rc
            )
            continue
        engines[dev] = f"{ip}:{te.get_rpc_port()}"
        keep.append(te)
    return engines, keep


def lender_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="victim-l3-lender")
    ap.add_argument("--gib", type=float, required=True)
    ap.add_argument("--socket", type=int, default=0)
    ap.add_argument("--registry", required=True)
    ap.add_argument(
        "--devices", default="", help="comma list; empty: every active device"
    )
    ap.add_argument("--ip", default="")
    ap.add_argument("--parent-pid", type=int, default=0)
    ap.add_argument("--late", action="store_true")
    ap.add_argument("--min-avail-gib", type=float, default=0.0)
    ap.add_argument("--max-swap-grow-mib", type=float, default=0.0)
    a = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s victim-l3-lender %(message)s"
    )
    os.environ.pop("MC_FORCE_MNNVL", None)  # host DRAM cannot use the NVLink transport
    os.environ.setdefault("MC_MS_AUTO_DISC", "0")
    # Any OOM kill takes a lender (the tier fails soft), never a decode rank.
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")
    cpus = _socket_cpus(a.socket)
    if cpus:
        os.sched_setaffinity(0, cpus)
    parent = a.parent_pid or os.getppid()
    if a.late and not _wait_for_go(registry=a.registry, parent=parent):
        return 0
    size = int(a.gib * 2**30) & ~(2**21 - 1)
    t0 = time.time()
    mm, base, bound = _allocate(size=size, node=a.socket)
    token = os.urandom(16)
    ctypes.memmove(base, token, len(token))
    devices = [d for d in a.devices.split(",") if d] or _active_rdma_devices()
    ip = a.ip or _lender_ip()
    engines, keep = _start_engines(ip=ip, devices=devices, base=base, size=size)
    if not engines:
        logger.error("victim_l3 lender: no engine came up; exiting")
        return 3
    os.makedirs(a.registry, mode=0o700, exist_ok=True)
    host = socket.gethostname()
    info = LenderInfo(
        host=host,
        ip=ip,
        socket=a.socket,
        base=base,
        size=size,
        reserved=_RESERVED,
        token=token.hex(),
        engines=engines,
        pid=os.getpid(),
    )
    path = lender_path(registry=a.registry, host=host, socket_id=a.socket)
    atomic_write_json(path=path, obj=info)
    logger.info(
        "victim_l3 lender up: host=%s socket=%d GiB=%.1f mbind=%s touch_s=%.1f engines=%s id=%s",
        host,
        a.socket,
        size / 2**30,
        bound,
        time.time() - t0,
        engines,
        uuid.uuid4().hex[:8],
    )
    swap0 = _meminfo_mib().get("SwapUsed", 0.0)
    low = 0
    try:
        while True:
            time.sleep(5)
            if parent > 1 and not os.path.exists(f"/proc/{parent}"):
                logger.info("victim_l3 lender: parent %d gone; exiting", parent)
                break
            why = _memory_guard(
                meminfo=_meminfo_mib(),
                min_avail_gib=a.min_avail_gib,
                max_swap_grow_mib=a.max_swap_grow_mib,
                swap0=swap0,
            )
            low = low + 1 if why else 0
            if low >= 2:
                logger.warning(
                    "victim_l3 lender: memory guard tripped (%s); exiting", why
                )
                break
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        del keep, mm
    return 0


if __name__ == "__main__":
    sys.exit(lender_main())
