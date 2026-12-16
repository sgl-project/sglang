"""Unit tests for UniBoost decode time-slicing (decode_preemption.py)."""

import unittest
from array import array
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.decode_preemption import PrefixReleaseBudget, is_preemptible
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch, preempt_decode
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 64
MAX_NEW = 8192  # above the clip, so every reserve is CLIP * ratio


def _req(rid, *, input_len, output_len=0, device_prefix=0, queued_at=None, ids=None):
    req = Req(
        rid,
        "",
        array("q", ids if ids is not None else [1] * input_len),
        SamplingParams(max_new_tokens=MAX_NEW),
    )
    req.output_ids.extend([2] * output_len)
    req.prefix_len = device_prefix
    if queued_at is not None:
        req.time_stats.wait_queue_entry_time = queued_at
    return req


def _edge(parent, tokens, refs=1):
    node = TreeNode()
    node.parent = parent
    node.key = node.value = range(tokens)
    node.lock_ref = refs
    return node


def _running(rid, *, input_len, output_len, shared_node=None):
    req = _req(rid, input_len=input_len, output_len=output_len)
    shared = len(shared_node.key) if shared_node is not None else 0
    parent = shared_node if shared_node is not None else TreeNode()
    req.last_node = _edge(parent, input_len - shared)
    req.kv.cache_protected_len = input_len
    req.kv.kv_allocated_len = input_len + output_len
    return req


class TestReleasedTokens(CustomTestCase):
    def test_a_prefix_another_running_request_locks_is_not_freed(self):
        tree = RadixCache.create_simulated()
        shared = 1_000 * PAGE
        parent = _edge(tree.root_node, shared, refs=2)
        victim = _running("v", input_len=100_000, output_len=4_000, shared_node=parent)
        stays = _running("s", input_len=80_000, output_len=10, shared_node=parent)
        budget = PrefixReleaseBudget(tree)
        self.assertEqual(budget.release(victim), 104_000 - shared)
        self.assertEqual(budget.release(stays), 80_010)
        self.assertEqual(parent.lock_ref, 2)

    def test_unified_cache_accounts_for_full_locks_by_node_id(self):
        cache = UnifiedRadixCache(
            params=CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=PAGE,
                tree_core_backend="python",
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        key = RadixKey(array("q", range(PAGE)))
        cache.insert(InsertParams(key=key, value=torch.arange(PAGE)))
        match = cache.match_prefix(MatchPrefixParams(key=key))
        node_id = match.last_device_node
        self.assertIsInstance(node_id, int)
        self.assertEqual(PrefixReleaseBudget(cache).retain_prefix(node_id), PAGE)

        cache.inc_lock_ref(node_id)
        cache.inc_lock_ref(node_id)
        victim = _running("v", input_len=PAGE, output_len=4)
        victim.last_node = node_id
        budget = PrefixReleaseBudget(cache)
        self.assertEqual(budget.release(victim), 4)
        self.assertEqual(budget.release(victim), PAGE + 4)
        self.assertEqual(PrefixReleaseBudget(cache).retain_prefix(node_id), 0)

    def test_distinct_cache_namespaces_do_not_share_locks(self):
        for extra_key, cache_salt in (("other-lora", None), (None, "other-salt")):
            with self.subTest(extra_key=extra_key, cache_salt=cache_salt):
                tree = RadixCache.create_simulated(page_size=PAGE)
                ids = array("q", range(PAGE))
                for key in (
                    RadixKey(ids),
                    RadixKey(ids, extra_key=extra_key, cache_salt=cache_salt),
                ):
                    tree.insert(InsertParams(key=key, value=torch.arange(PAGE)))
                    node = tree.match_prefix(
                        MatchPrefixParams(key=key)
                    ).last_device_node
                    tree.inc_lock_ref(node)
                victim = _running("v", input_len=PAGE, output_len=4)
                victim.last_node = node
                self.assertEqual(PrefixReleaseBudget(tree).release(victim), PAGE + 4)


class TestIsPreemptible(CustomTestCase):
    def test_quantum_doubles_per_release_and_the_cap_ends_releases(self):
        # Progress guarantee: after k releases a request must decode
        # quantum * 2**k tokens since its latest admission before the next,
        # and max_per_req releases end it.
        r = _running("r", input_len=200_000, output_len=3_000)
        kw = dict(quantum_tokens=512, max_per_req=2)
        r.num_preemptions = 1
        r.preempt_resume_output_len = 3_000 - 1_023  # 1023 < 512 << 1
        self.assertFalse(is_preemptible(r, **kw))
        r.preempt_resume_output_len = 3_000 - 1_024
        self.assertTrue(is_preemptible(r, **kw))
        r.num_preemptions = 2  # == max_per_req
        r.preempt_resume_output_len = 0
        self.assertFalse(is_preemptible(r, **kw))

    def test_decode_preemption_requires_cacheable_output_kv(self):
        """A released decode must be able to reuse its output KV on resume."""
        for skip_insert, reasoning_tokens, strip_thinking, bidir_len, eligible in (
            (True, 0, False, -1, False),
            (False, 4, True, -1, False),
            (False, 4, False, -1, True),
            (False, 0, True, -1, True),
            (False, 0, False, 0, False),
        ):
            with (
                self.subTest(
                    skip_insert=skip_insert,
                    reasoning_tokens=reasoning_tokens,
                    strip_thinking=strip_thinking,
                    bidir_len=bidir_len,
                ),
                get_context().override_server_args(strip_thinking_cache=strip_thinking),
            ):
                req = _running("r", input_len=PAGE, output_len=8)
                req.skip_radix_cache_insert = skip_insert
                req.reasoning_tokens = reasoning_tokens
                req.bidir_prefix_len = bidir_len
                self.assertEqual(
                    is_preemptible(req, quantum_tokens=4, max_per_req=2), eligible
                )

    def test_streaming_session_turn_is_not_preemptible(self):
        kw = dict(quantum_tokens=512, max_per_req=2)
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                r = _running("r", input_len=1_000, output_len=3_000)
                r.session = Session(capacity_of_str_len=1, streaming=streaming)
                self.assertEqual(is_preemptible(r, **kw), not streaming)


class TestPreemptDecodeRelease(CustomTestCase):
    def test_release_checkpoints_into_the_tree_and_keeps_the_output(self):
        # The point of preempting instead of retracting: the KV is checkpointed
        # into the radix tree, so the request resumes from its own cache; OOM
        # retraction drops the uncached tail.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        keep = _running("keep", input_len=10, output_len=5)
        victim = _running("victim", input_len=10, output_len=7)
        victim.kv.req_pool_idx = 3  # decoding: holds a KV row
        tree_cache = object()
        retirer = RequestRetirer(
            tree_cache=tree_cache,
            beam_coordinator=Mock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=Mock(),
            send_abort_output=Mock(),
            stream_output=Mock(),
        )
        batch = ScheduleBatch(reqs=[keep, victim])
        batch.filter_batch = Mock()

        def _release(req, tree_cache, *, checkpoint):
            req.kv.req_pool_idx = None  # what freeing the row does

        with patch.object(
            request_retirer, "release_kv_cache", side_effect=_release
        ) as rel:
            preempted = preempt_decode(
                batch=batch, indices=(1,), request_retirer=retirer
            )
        rel.assert_called_once_with(victim, tree_cache, checkpoint=True)
        self.assertEqual(preempted, [victim])
        batch.filter_batch.assert_called_once_with(keep_indices=[0])
        self.assertTrue(victim.is_retracted)
        self.assertEqual(victim.retraction_count, 1)
        self.assertEqual(len(victim.output_ids), 7)


if __name__ == "__main__":
    unittest.main()
