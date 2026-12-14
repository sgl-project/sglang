"""On-demand worker telemetry for eager NPU expert paging."""

import os
import resource
from pathlib import Path

import torch


def _layer_transfers(model):
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        executor = getattr(method, "executor", None)
        transfer = getattr(executor, "transfer", None)
        if transfer is not None:
            yield module.layer_id, transfer


def close_npu_paging(model):
    """Drain the worker's submitted DMA and compute readers on graceful shutdown."""
    for _, transfer in _layer_transfers(model):
        transfer.close()


def npu_paging_state(model):
    """Read each layer once, outside the forward path and without synchronizing."""
    layers = {str(i): t.snapshot() for i, t in _layer_transfers(model)}
    if not layers:
        return None

    # The Ascend serving process runs on Linux. Both watermarks cover the
    # process lifetime (including load). read_bytes counts actual storage IO.
    usage = resource.getrusage(resource.RUSAGE_SELF)
    worker = {
        "pid": os.getpid(),
        "major_faults": usage.ru_majflt,
        "rss_peak_bytes": usage.ru_maxrss * 1024,
        "device_allocated_peak_bytes": torch.npu.max_memory_allocated(),
        "device_reserved_peak_bytes": torch.npu.max_memory_reserved(),
    }
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            key, value = line.split(":", 1)
            if key == "read_bytes":
                worker[key] = int(value)
                break
    except OSError:
        pass  # Some containers restrict procfs. Leave an unavailable value absent.
    return {"layers": layers, "worker": worker}
