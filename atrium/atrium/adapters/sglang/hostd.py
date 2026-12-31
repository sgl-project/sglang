# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host daemon (``atrium.hostd``, the same arguments) as an SGLang deployment runs it: the node's short host name
in its boot identity, exactly the adapter's four NIC devices as its rails (``nic_devices``; their NUMA nodes from
sysfs), the adapter's GID index for its NIC agents, and the adapter's UCX transports (ATRIUM_SGL_NIC_TLS). It logs the
rails it found and the ones it uses (``ATRIUM_HOSTD_TOPOLOGY``) and each NIC agent's UCX environment
(``ATRIUM_HOSTD_UCX``).

A host daemon (``--numa N`` without ``--device-stage``) first drops the page cache of the files under
ATRIUM_HOSTD_DROP_CACHE (colon-separated paths; unset: nothing) for its NUMA node (hostd/dropcache.py). A daemon whose
arena came up short (``--require-full-arena``, or no room at all) ends before its hello: it starts over, dropping the
page cache again, twice at most.

    python3 -m atrium.adapters.sglang.hostd --numa 0 ...
"""
import json
import os
import sys
from types import SimpleNamespace


def install():
    from atrium.hostd import daemon
    from atrium.mover.nic import NicAgent
    from atrium.platform import topology

    from .nicagent import gid_index, nic_devices

    hostname = daemon.socket.gethostname
    daemon.socket = SimpleNamespace(gethostname=lambda: hostname().split(".")[0])

    # Keep sysfs NUMA discovery, while using exactly the adapter's four devices (without a list of them: the node's).
    discovered = topology.rails()
    devices = tuple(nic_devices(r) for r in range(4))
    selected = topology.Rails(devices, (0, 1, 2, 3), (1, 0, 3, 2),
                              tuple(topology._numa_of("/sys", d) for d in devices), "deployment-explicit")
    print("ATRIUM_HOSTD_TOPOLOGY " + json.dumps({"default_devices": discovered.devices,
          "default_numa": discovered.numa, "devices": selected.devices, "numa": selected.numa}), flush=True)
    topology.rails = lambda environ=None, sys_root="/sys": selected

    original = NicAgent.__init__

    def initialize(self, name, net_devices, *args, **kwargs):
        kwargs.setdefault("gid_index", gid_index(net_devices))
        original(self, name, net_devices, *args, **kwargs)
        print("ATRIUM_HOSTD_UCX " + json.dumps({"name": name, "env": self.env}), flush=True)

    NicAgent.__init__ = initialize
    if "ATRIUM_SGL_NIC_TLS" in os.environ:
        os.environ["TRTLLM_ATRIUM_HOSTD_NIC_TLS"] = os.environ["ATRIUM_SGL_NIC_TLS"]


if __name__ == "__main__":
    roots = [p for p in os.environ.get("ATRIUM_HOSTD_DROP_CACHE", "").split(":") if p]
    if roots and "--device-stage" not in sys.argv:
        from atrium.hostd import dropcache

        dropcache.main(sys.argv[sys.argv.index("--numa") + 1], roots)
    install()
    from atrium.hostd.arena import ArenaEmpty
    from atrium.hostd.daemon import main

    # A short arena (--require-full-arena) ends the daemon before its hello: start over, twice at most.
    try:
        main()
    except (ArenaEmpty, SystemExit) as exc:
        n = int(os.environ.get("ATRIUM_HOSTD_TRY", "1"))
        if not (isinstance(exc, ArenaEmpty) or "arena bytes, populated" in str(exc)) or n >= 3:
            raise
        print(f"ATRIUM_HOSTD_RETRY {n}: {exc}", flush=True)
        os.environ["ATRIUM_HOSTD_TRY"] = str(n + 1)
        os.execv(sys.executable, [sys.executable, "-B", "-m", "atrium.adapters.sglang.hostd", *sys.argv[1:]])
