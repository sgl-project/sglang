# SPDX-License-Identifier: Apache-2.0

"""Scheduler processes that import the runtime while the launcher resolves its arguments.

The imports of a worker take longer than the launcher needs to describe it, and
most of them need nothing from the launcher. A launch that is certain to run
local workers starts them first and sends each its spec when it is known.

A worker takes its environment from the launcher when it starts, and its NUMA
node from its GPU. One that was started for another GPU, or with another
environment than the launcher has in the end, is stopped and the launch starts a
new one. A wrong guess therefore only costs the time until then.

Keep module scope limited to the standard library and import-neutral types: the
launcher imports this module before its own runtime.
"""

import logging
import multiprocessing as mp
import os
import re
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import replace
from importlib.metadata import entry_points
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import NamedTuple

from sglang.multimodal_gen.runtime.managers.worker_bootstrap import (
    SchedulerProcessSpec,
    bootstrap_early_scheduler_process,
)
from sglang.multimodal_gen.runtime.utils.process import hold_nvml
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# NCCL reads the first when it creates a communicator, which a worker does after it
# has its spec. torch reads the second when CUDA is initialized, which the imports of
# a worker do, so the worker passes a changed value to torch itself.
_READ_AFTER_THE_SPEC = frozenset({"NCCL_NVLS_ENABLE", "PYTORCH_CUDA_ALLOC_CONF"})


class EarlyWorker(NamedTuple):
    process: BaseProcess
    reader: Connection
    spec_writer: Connection
    # False if the worker still has to bind itself to its GPU's NUMA node. It
    # creates its CUDA context after that, to get the host memory there.
    numa_settled: bool

    def send_spec(self, name: str, spec: SchedulerProcessSpec) -> None:
        self.process.name = name
        environ = {
            key: value
            for key, value in os.environ.items() - _started_with[0].items()
            if key in _READ_AFTER_THE_SPEC
        }
        # The exit status of a worker that has died tells the launcher why.
        with self.spec_writer, suppress(BrokenPipeError):
            self.spec_writer.send((name, replace(spec, environ=environ)))


_workers: dict[int, EarlyWorker] = {}
_started_with: tuple[dict[str, str], list[int] | None] = ({}, None)


def start_early_workers(
    gpu_ids: Sequence[int], numa_node: list[int] | None = None
) -> None:
    """Start the worker of each local GPU, unless an earlier call has."""
    global _started_with
    if _workers:
        return
    try:
        # Diffusion plugins and external models run in the launcher first and can
        # change what workers inherit.
        if envs.SGLANG_EXTERNAL_MODEL_PACKAGE.get() or any(
            group.startswith("sglang.multimodal_gen.")
            for group in entry_points().groups
        ):
            return
        hold_nvml()
        if _gpu_shares_host_memory():
            return
        from sglang.srt.numa_utils import spawn_on_gpu_numa_node

        context = mp.get_context("spawn")
        _started_with = (dict(os.environ), numa_node)
        for gpu_id in dict.fromkeys(gpu_ids):
            spec_reader, spec_writer = context.Pipe(duplex=False)
            reader, pipe_writer = context.Pipe(duplex=False)
            process = context.Process(
                target=bootstrap_early_scheduler_process,
                args=(spec_reader, pipe_writer, not _workers),
                daemon=True,
            )
            with (
                spec_reader,
                pipe_writer,
                spawn_on_gpu_numa_node(numa_node, gpu_id) as numa_settled,
            ):
                process.start()
            _workers[gpu_id] = EarlyWorker(process, reader, spec_writer, numa_settled)
    except Exception:
        # The launch meets the same problem where it starts its workers.
        logger.debug("Could not start workers early", exc_info=True)
        stop_early_workers()


def _gpu_shares_host_memory() -> bool:
    # NVML reports no memory for such a GPU (DGX Spark). The launcher sets options
    # of the CPU allocator for it, which a process reads when it starts.
    import pynvml

    try:
        pynvml.nvmlInit()
        pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
    except pynvml.NVMLError_NotSupported:
        return True
    except pynvml.NVMLError:
        pass
    return False


def _inherited_state() -> list:
    state = [dict(os.environ), os.getcwd(), sys.path[:], sys.argv[:]]
    with suppress(OSError):  # no procfs
        status = Path("/proc/self/status").read_text()
        state += [
            Path("/proc/self/limits").read_text(),
            re.findall(
                "^(?:Umask|SigBlk|SigIgn|Cpus_allowed|Mems_allowed):.*", status, re.M
            ),
        ]
    return state


@contextmanager
def stop_early_workers_on_change() -> Iterator[None]:
    """Stop the workers if the block changes what a new one would inherit."""
    before = _inherited_state() if _workers else None
    yield
    if _workers and _inherited_state() != before:
        stop_early_workers()


def take_early_workers(
    gpu_ids: Sequence[int], numa_node: list[int] | None
) -> dict[int, EarlyWorker]:
    """Return the workers that can serve ``gpu_ids`` and stop all others."""
    environ, started_numa_node = _started_with
    changed = {
        key
        for key in environ.keys() | os.environ.keys()
        if environ.get(key) != os.environ.get(key)
    } - _READ_AFTER_THE_SPEC
    taken = {}
    if _workers and changed:
        logger.info("Starting the workers again, as these changed: %s", sorted(changed))
    elif numa_node == started_numa_node:
        taken = {gpu: _workers.pop(gpu) for gpu in gpu_ids if gpu in _workers}
    stop_early_workers()
    return taken


def stop_early_workers() -> None:
    for worker in _workers.values():
        worker.process.kill()
        worker.reader.close()
        worker.spec_writer.close()
    _workers.clear()
