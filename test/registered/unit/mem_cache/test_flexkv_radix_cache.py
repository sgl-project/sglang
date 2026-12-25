"""FlexKV radix cache. The flexkv package is not installed in CI, so its
connector is faked at import; the cache code under test is real."""

import sys
import types
import unittest
from array import array
from unittest import mock

import torch

from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CONNECTOR_MODULE = "sglang.srt.mem_cache.storage.flexkv.flexkv_connector"


class _LayerwiseHostTier:
    """A layerwise FlexKV host tier that holds every token not on device."""

    enable_layerwise = True

    def __init__(self, **_):
        pass

    def register_layer_transfer_counter(self, kvcache):
        pass

    def lookup_kv(self, token_ids, token_mask, handle):
        return 0, int(token_mask.sum())

    def start_load_kv_layerwise(self, handle, slot_mapping):
        return (len(slot_mapping),)

    def check_completed_stores(self):
        return []


def _build_cache(allocator):
    connector = types.ModuleType(_CONNECTOR_MODULE)
    connector.FlexKVConnector = _LayerwiseHostTier
    with (
        mock.patch.dict(sys.modules, {_CONNECTOR_MODULE: connector}),
        mock.patch.object(torch.cuda, "Stream"),
    ):
        from sglang.srt.mem_cache.storage.flexkv.flexkv_radix_cache import (
            FlexKVRadixCache,
        )

        return FlexKVRadixCache(
            params=CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
            ),
            model_config=None,
            server_args=None,
            tp_rank=0,
            tp_size=1,
            dp_rank=None,
            pp_rank=0,
            attn_cp_rank=0,
        )


def _key(tokens):
    return RadixKey(array("q", tokens))


class TestFlexKVLayerwiseLoad(CustomTestCase):
    def test_load_under_pressure_keeps_the_matched_prefix(self):
        """A layerwise load that needs more room than the other cached entries
        hold must not free the prefix it extends: the prefix keeps its slots,
        no lock is left behind, and matching again returns the same length."""
        allocator = TokenToKVPoolAllocator(
            size=16, dtype=torch.float16, device="cpu", kvcache=None, need_sort=False
        )
        cache = _build_cache(allocator)
        cache.insert(InsertParams(key=_key(range(200, 206)), value=allocator.alloc(6)))
        prefix, prefix_slots = list(range(100, 106)), allocator.alloc(6)
        cache.insert(InsertParams(key=_key(prefix), value=prefix_slots))
        prompt = prefix + list(range(300, 308))

        result = cache.match_prefix(MatchPrefixParams(key=_key(prompt)))

        self.assertEqual(result.device_prefix_len, len(prompt))
        slots = cache.path_device_indices(result.last_device_node).tolist()
        self.assertEqual(slots[: len(prefix)], prefix_slots.tolist())
        self.assertEqual(cache.protected_size(), 0)
        free_slots = allocator.alloc(allocator.available_size()).tolist()
        self.assertFalse(set(slots) & set(free_slots))
        again = cache.match_prefix(MatchPrefixParams(key=_key(prompt)))
        self.assertEqual(again.device_prefix_len, len(prompt))


if __name__ == "__main__":
    unittest.main()
