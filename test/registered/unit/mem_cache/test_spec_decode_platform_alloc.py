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

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import schedule_batch as schedule_batch_module
from sglang.srt.mem_cache import allocation
from sglang.srt.platforms.interface import SRTPlatform

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSpecDecodePlatformAlloc(CustomTestCase):
    def setUp(self):
        self.tree_cache = Mock()
        self.tree_cache.token_to_kv_pool_allocator.page_size = 4
        self.req_to_token_pool = Mock(row_width=8)
        self.reqs = [Mock(), Mock()]
        self.kwargs = dict(
            reqs=self.reqs,
            req_pool_indices=Mock(),
            cur_kv_lens=Mock(),
            cur_kv_lens_cpu=Mock(),
            nxt_kv_lens=Mock(),
            nxt_kv_lens_cpu=Mock(),
            num_needed_tokens=3,
            batch=SimpleNamespace(hisparse_coordinator=None),
        )
        self.kwargs["nxt_kv_lens_cpu"].tolist.return_value = [4, 4]
        self.platform = SimpleNamespace(
            get_spec_decode_alloc_fn=Mock(return_value=None)
        )
        self.paged_alloc = Mock()
        self.token_alloc = Mock()
        self.writer = Mock()
        for patcher in (
            patch.object(allocation, "current_platform", self.platform),
            patch.object(allocation, "ALLOC_EXTEND_FUNCS", {"cpu": self.paged_alloc}),
            patch.object(allocation, "_device_type", return_value="cpu"),
            patch.object(allocation, "get_last_loc", return_value=Mock()),
            patch.object(allocation, "alloc_token_slots", self.token_alloc),
            patch.object(allocation, "assign_req_to_token_pool_func", self.writer),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def allocate(self):
        allocation.alloc_for_spec_decode(
            self.tree_cache, self.req_to_token_pool, **self.kwargs
        )

    def assert_bookkeeping(self):
        for req in self.reqs:
            req.kv.allocate_spec_decode.assert_called_once_with(4)

    def test_default_hooks(self):
        self.assertIsNone(SRTPlatform().get_spec_decode_alloc_fn())
        with SRTPlatform().swa_eviction_scope(self.kwargs["batch"]):
            pass

    def test_platform_handles_allocation(self):
        platform_alloc = Mock(return_value=True)
        self.platform.get_spec_decode_alloc_fn.return_value = platform_alloc
        self.allocate()
        platform_alloc.assert_called_once_with(
            self.tree_cache, self.req_to_token_pool, **self.kwargs
        )
        self.paged_alloc.assert_not_called()
        self.token_alloc.assert_not_called()
        self.writer.assert_not_called()
        self.assert_bookkeeping()

    def test_platform_declines_allocation(self):
        platform_alloc = Mock(return_value=False)
        self.platform.get_spec_decode_alloc_fn.return_value = platform_alloc
        self.allocate()
        platform_alloc.assert_called_once_with(
            self.tree_cache, self.req_to_token_pool, **self.kwargs
        )
        self.paged_alloc.assert_called_once()
        self.writer.assert_called_once()
        self.assert_bookkeeping()

    def test_default_path_for_both_page_sizes(self):
        for page_size in (1, 4):
            with self.subTest(page_size=page_size):
                self.tree_cache.token_to_kv_pool_allocator.page_size = page_size
                self.paged_alloc.reset_mock()
                self.token_alloc.reset_mock()
                self.writer.reset_mock()
                self.allocate()
                if page_size == 1:
                    self.token_alloc.assert_called_once_with(self.tree_cache, 3)
                    self.paged_alloc.assert_not_called()
                    out_cache_loc = self.token_alloc.return_value
                else:
                    self.paged_alloc.assert_called_once()
                    self.token_alloc.assert_not_called()
                    out_cache_loc = self.paged_alloc.return_value
                self.writer.assert_called_once_with(
                    self.kwargs["req_pool_indices"],
                    self.req_to_token_pool.req_to_token,
                    self.kwargs["cur_kv_lens"],
                    self.kwargs["nxt_kv_lens"],
                    out_cache_loc,
                    len(self.reqs),
                )

    def test_zero_tokens_skips_platform_allocation(self):
        platform_alloc = Mock(return_value=True)
        self.platform.get_spec_decode_alloc_fn.return_value = platform_alloc
        self.kwargs["num_needed_tokens"] = 0
        self.allocate()
        self.platform.get_spec_decode_alloc_fn.assert_not_called()
        platform_alloc.assert_not_called()
        self.paged_alloc.assert_not_called()
        self.token_alloc.assert_not_called()
        self.writer.assert_not_called()
        self.assert_bookkeeping()


class TestSwaEvictionScope(CustomTestCase):
    def setUp(self):
        self.batch = schedule_batch_module.ScheduleBatch.__new__(
            schedule_batch_module.ScheduleBatch
        )
        self.batch.tree_cache = Mock()
        self.batch.tree_cache.supports_swa.return_value = True
        self.batch.tree_cache.window_sub_pools.return_value = ["window"]
        self.batch.forward_mode = Mock()
        self.batch.forward_mode.is_decode.return_value = True
        self.batch._window_eviction_trigger = Mock(return_value=(lambda req: True, 1))
        self.batch.reqs = [SimpleNamespace(decode_batch_idx=1, kv=Mock(), seqlen=8)]
        self.events = []
        self.batch.token_to_kv_pool_allocator = SimpleNamespace(
            free_group_begin=lambda: self.events.append("begin"),
            free_group_end=lambda: self.events.append("end"),
        )
        self.batch._evict_swa = Mock(
            side_effect=lambda *a, **kw: self.events.append("free")
        )
        self.enterContext(
            schedule_batch_module.envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False)
        )
        self.enterContext(
            schedule_batch_module.envs.SGLANG_SWA_EVICTION_INTERVAL.override(1)
        )

        @contextmanager
        def scope(batch):
            self.assertIs(batch, self.batch)
            self.events.append("enter")
            try:
                yield
            finally:
                self.events.append("exit")

        self.platform = SimpleNamespace(swa_eviction_scope=Mock(side_effect=scope))

    def test_scope_brackets_free_group(self):
        with patch.object(schedule_batch_module, "current_platform", self.platform):
            self.batch.maybe_evict_swa()
        self.platform.swa_eviction_scope.assert_called_once_with(self.batch)
        self.assertEqual(self.events, ["enter", "begin", "free", "end", "exit"])

    def test_scope_not_entered_without_swa(self):
        self.batch.tree_cache.supports_swa.return_value = False
        with patch.object(schedule_batch_module, "current_platform", self.platform):
            self.batch.maybe_evict_swa()
        self.platform.swa_eviction_scope.assert_not_called()
        self.assertEqual(self.events, [])

    def test_scope_exits_on_error(self):
        self.batch._evict_swa.side_effect = RuntimeError("eviction failed")
        with (
            patch.object(schedule_batch_module, "current_platform", self.platform),
            self.assertRaisesRegex(RuntimeError, "eviction failed"),
        ):
            self.batch.maybe_evict_swa()
        self.assertEqual(self.events, ["enter", "begin", "exit"])


if __name__ == "__main__":
    unittest.main()
