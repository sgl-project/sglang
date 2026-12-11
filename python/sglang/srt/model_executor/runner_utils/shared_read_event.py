"""Shared-read-done event utilities for graph and eager runners."""

import logging
from typing import Optional

import torch

from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.runtime_context import get_memory, get_observability
from sglang.srt.utils import is_cuda

logger = logging.getLogger(__name__)


def make_external_event(device_module) -> Optional[torch.cuda.Event]:
    """Create a persistent external event, e.g., for CUDA graph capture."""
    if not is_cuda():
        return None
    try:
        return device_module.Event(external=True)
    except TypeError:
        return None


def kv_canary_reads_shared_tables_late() -> bool:
    # The KV canary reads the request table inside the forward, after every read
    # end a backend declares, so a runner publishes none and the barrier is coarse.
    return get_observability().kv_canary != "none"


def maybe_publish_prefill_shared_read_done(
    model_runner, shared_read_ends: SharedReadEnds, device_module
) -> None:
    """Publish prefill read-done at the resolved pre-replay boundary."""
    if shared_read_ends is not SharedReadEnds.PRE_REPLAY:
        return
    if kv_canary_reads_shared_tables_late():
        return
    if not model_runner.spec_algorithm.supports_prefill_shared_read_done():
        return
    # Host and storage offload copy a stashed chunk's KV ordered only behind the
    # schedule stream, so they need the whole-forward barrier unless every such
    # copy waits for the forward stream itself.
    memory = get_memory()
    if memory.enable_lmcache or (
        (memory.enable_hierarchical_cache or memory.hicache_storage_backend is not None)
        and not model_runner.kv_offload_fenced_on_forward_stream
    ):
        return
    logger.info_once(
        "Prefill shared-read-done fastpath active (%s)",
        type(model_runner.attn_backend).__name__,
    )
    read_done = device_module.Event()
    read_done.record()
    model_runner.shared_read_done_event = read_done
