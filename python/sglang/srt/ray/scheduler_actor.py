# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Ray actor wrapper for SGLang Scheduler."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import ray

from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.runtime_context import SpawnRanks, get_device, publish, spawn_world_rank
from sglang.srt.server_args import PortArgs, ServerArgs

logger = logging.getLogger(__name__)


def resolve_actor_gpu_ids(
    *,
    assigned_gpus: List[str],
    fallback_gpu_id: int,
    cuda_visible_devices: Optional[str],
) -> Tuple[int, int]:
    """Return (physical, local) ids for the actor's first GPU: the physical id is
    its host index (CPU affinity, --numa-node), the local one its CUDA ordinal
    (set_device, automatic NUMA detection, which maps it to NVML itself)."""
    if not assigned_gpus:
        return fallback_gpu_id, fallback_gpu_id
    physical_gpu_id = int(assigned_gpus[0])
    # Ray narrows CUDA_VISIBLE_DEVICES to the actor's GPUs unless
    # RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES is set; torch numbers that view from 0.
    visible = cuda_visible_devices.split(",") if cuda_visible_devices else []
    if str(physical_gpu_id) in visible:
        return physical_gpu_id, visible.index(str(physical_gpu_id))
    return physical_gpu_id, physical_gpu_id


@ray.remote
class SchedulerActor:
    """Ray actor wrapper for SGLang Scheduler.

    Each actor manages one GPU and runs the Scheduler + TpModelWorker stack.
    Ray is used for process lifecycle; ZMQ handles request/response communication.
    """

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        gpu_id: int,
        tp_rank: int,
        pp_rank: int,
        dp_rank: Optional[int],
        dist_init_addr: Optional[str] = None,
    ):
        from sglang.srt.environ import envs
        from sglang.srt.managers.scheduler import (
            Scheduler,
            configure_scheduler_process,
            resolve_spawn_dp_rank,
        )
        from sglang.srt.utils.numa_utils import (
            get_numa_node_if_available,
            numa_bind_to_node,
        )

        # Declared, not copied: Ray deserializes the argument per call, so this
        # record is the actor's own and nothing else in the process holds it.
        # The field stays the operator's input; `PortArgs.init_new` and the bags
        # this actor publishes read the decision.
        if dist_init_addr:
            declare_resolution(
                server_args, "ray.scheduler_actor", dist_init_addr=dist_init_addr
            )

        accelerator_ids = ray.get_runtime_context().get_accelerator_ids()
        physical_gpu_id, local_gpu_id = resolve_actor_gpu_ids(
            assigned_gpus=accelerator_ids.get("GPU", []),
            fallback_gpu_id=gpu_id,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        logger.info(
            f"[TP{tp_rank}] GPU: physical {physical_gpu_id}, device ordinal {local_gpu_id}"
        )

        dp_rank = resolve_spawn_dp_rank(dp_rank)

        # This actor takes the place of run_scheduler_process, which is where
        # a forked scheduler publishes.
        publish(
            server_args,
            role="scheduler",
            ranks=SpawnRanks(
                world_rank=spawn_world_rank(
                    server_args, tp_rank=tp_rank, pp_rank=pp_rank
                ),
                dp_rank=dp_rank,
                gpu_id=local_gpu_id,
            ),
        )

        # Configure worker (logging, process title, etc.)
        configure_scheduler_process(
            server_args, local_gpu_id, host_gpu_id=physical_gpu_id
        )

        # Ray actors can't use the numactl subprocess-wrapping approach
        # (SGLANG_NUMA_BIND_V2's normal path), so bind in-process via libnuma.
        # The V1 path inside configure_scheduler_process already handles
        # SGLANG_NUMA_BIND_V2=False.
        if envs.SGLANG_NUMA_BIND_V2.get():
            numa_node = get_numa_node_if_available(
                server_args, local_gpu_id, host_gpu_id=physical_gpu_id
            )
            if numa_node is not None:
                numa_bind_to_node(numa_node)
                logger.info(
                    f"[TP{tp_rank}] Bound to NUMA node {numa_node} for GPU {physical_gpu_id}"
                )

        # Create scheduler (loads model into GPU, initializes NCCL)
        self.scheduler = Scheduler(
            server_args=server_args,
            port_args=port_args,
        )

        self._tp_rank = tp_rank
        self._pp_rank = pp_rank

    def get_info(self) -> Dict[str, Any]:
        """Return scheduler initialization info for handshake."""
        return self.scheduler.get_init_info()

    def run_event_loop(self) -> None:
        """Run the scheduler's event loop. Blocks until shutdown."""
        try:
            import torch

            # Need to set the GPU id for the event loop for nccl to work
            torch.cuda.set_device(get_device().gpu_id)
            self.scheduler.run_event_loop()
        except Exception as e:
            logger.error(f"Scheduler PP{self._pp_rank} TP{self._tp_rank} crashed: {e}")
            raise
