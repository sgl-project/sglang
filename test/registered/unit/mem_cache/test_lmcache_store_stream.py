import atexit
import importlib.util
import sys
from array import array
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TreeSlot
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


@pytest.fixture
def cache_class():
    metadata = ModuleType("lmcache.integration.sglang.lmcache_mp_metadata")
    metadata.LMCacheExternalFlow = mock.Mock()
    metadata.LMCachePendingStore = mock.Mock()
    connector = ModuleType("lmcache.integration.sglang.unified_lmcache_mp_connector")
    connector.UnifiedLMCacheMPConnector = mock.Mock()
    with mock.patch.dict(
        sys.modules, {metadata.__name__: metadata, connector.__name__: connector}
    ):
        spec = importlib.util.find_spec(
            "sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.LMCacheUnifiedRadixCache


@pytest.mark.parametrize("store_raises", [False, True])
@pytest.mark.parametrize("device_type", ["cuda", "xpu"])
def test_store_orders_indices_and_producer_event_on_forward_stream(
    cache_class, store_raises, device_type
):
    caller = object()
    forward = SimpleNamespace(
        device=torch.device(f"{device_type}:0"), wait_stream=mock.Mock()
    )
    # The Python tree can own CPU indices without allocating accelerator KV.
    cache = cache_class(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            page_size=1,
            tree_slots=(TreeSlot(component="FULL", family=TREE_TOKEN),),
            tree_core_backend="python",
        ),
        model_config=SimpleNamespace(model_path="model"),
        tp_size=1,
        tp_rank=0,
        lmcache_config_file=None,
        forward_stream=forward,
    )
    atexit.unregister(cache.shutdown)
    tokens = array("q", range(256))
    cache.insert(
        InsertParams(key=RadixKey(tokens, cache_salt="salt"), value=torch.arange(256))
    )
    path_device_indices = cache.path_device_indices
    active = [caller]
    sequence = []
    forward.wait_stream.side_effect = lambda stream: sequence.append(("wait", stream))

    @contextmanager
    def select(stream):
        sequence.append(("enter", stream))
        active.append(stream)
        try:
            yield
        finally:
            active.pop()
            sequence.append(("exit", stream))

    def indices(node):
        assert active[-1] is forward, "GPU indices prepared outside producer stream"
        sequence.append(("indices", forward))
        return path_device_indices(node)

    def submit(*args, **kwargs):
        # The connector records the producer event on the current stream.
        assert device_module.current_stream() is forward
        sequence.append(("event", forward))
        if store_raises:
            raise RuntimeError("store failed")
        return object()

    cache.lmcache_connector.chunk_size = 256
    cache.lmcache_connector.get_store_start.return_value = 0
    cache.lmcache_connector.submit_store.side_effect = submit
    device_module = SimpleNamespace(
        current_stream=mock.Mock(side_effect=lambda device=None: active[-1]),
        stream=mock.Mock(side_effect=select),
    )
    req = SimpleNamespace(
        rid="request",
        extra_key=None,
        cache_salt="salt",
        _user_cache_salt="salt",
        media_prefix_identity=None,
    )
    with (
        mock.patch.object(cache, "path_device_indices", side_effect=indices),
        mock.patch.object(
            torch, "get_device_module", return_value=device_module
        ) as get_device_module,
        mock.patch.object(
            torch.cuda,
            "current_stream",
            side_effect=AssertionError("Store must use the producer device backend"),
        ),
    ):
        cache._submit_store(req, tokens)

    forward.wait_stream.assert_called_once_with(caller)
    get_device_module.assert_called_once_with(forward.device)
    assert active == [caller]
    assert [name for name, _ in sequence] == [
        "wait",
        "enter",
        "indices",
        "event",
        "exit",
    ]
    if store_raises:
        assert cache.protected_size() == 0
        assert not cache._pending_stores
        assert not cache._pending_store_counts
    else:
        assert cache.protected_size() == 256
        assert len(cache._pending_stores) == 1
        assert cache._pending_store_counts == {"request": 1}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
