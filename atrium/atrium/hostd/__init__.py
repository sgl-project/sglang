# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The host daemon: a generation node's host memory in the pool while its GPU processes run without atrium.

With an attention-TP generation instance the main copy of a prompt stays on the context side, and the generation
nodes' host memory only takes the context ranks' demotions (written and read back by them over the NIC). Loading atrium
into the generation GPU processes for that alone costs their decode steps (a pool thread taking the GIL, NIXL progress
threads polling a core each). Instead one host daemon per NUMA node of such a node

- sizes its arena like a rank's (``TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB`` and the other variables of the same name) and
  allocates it on its NUMA node (``arena``);
- registers it with one NIXL agent per rail of that NUMA node, in pieces of at most 2 GiB, without NIXL's progress
  thread (a target of one-sided transfers needs none), and publishes the pieces;
- says hello to the directory service with role ``host`` (``atrium.service.protocol.HOSTD``) and sends a FREE heartbeat
  every second; the service carves the arena whole-head and tells it how (READY ``carve``), and loses it like a worker
  when the heartbeats stop.

It is not on the data path: the context ranks start every transfer and report it to the service; nothing tells the
daemon what its arena holds.

With ``--shared`` (TRTLLM_ATRIUM_HOSTD_SHARED=1) the arena is a memfd the daemon lends to the GPU processes of its node
(shared.py): its read-only descriptor on a Unix socket its hello declares (``hostd_shared``), which a rank of the node
maps and reads over C2C; writes into it stay NIC writes.

The same daemon lends a memory node's host memory (``--no-gpus``: none of its node's GPUs serves the deployment) to an
engine that addresses host arenas by KV buffer: its hello declares ``no_gpus`` and its node's own fabric domain
(``node:<host>``), and the service carves its arena by the ranks' KV buffers (READY ``carve`` "regions", checked to
lie inside the arena). Which writers use it is the operator's policy (``gen_demote_targets``).

    python3 -m atrium.hostd --numa 0            # the service address from TRTLLM_ATRIUM_SERVICE, or --service
"""

from .daemon import HostDaemon, main

__all__ = ["HostDaemon", "main"]
