"""Shared helpers for base and extra test modules."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def _pool(*, window: bool):
    pool = SimpleNamespace()
    layer_maps = [("full", None, {0: 0})]
    if window:
        layer_maps.append(("swa", None, {1: 0}))
    pool.layer_router = KVLayerRouter.from_layer_maps(pool, layer_maps)
    return pool


def _mock_runner(
    *,
    active_pool=None,
    is_draft_worker=False,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    allocator_kvcache=None,
):
    runner = MagicMock()
    runner.token_to_kv_pool = active_pool
    runner.is_draft_worker = is_draft_worker
    runner.spec_algorithm = spec_algorithm
    runner.token_to_kv_pool_allocator.get_kvcache.return_value = allocator_kvcache
    return runner
