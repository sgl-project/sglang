"""Unit tests for UniBoost decode time-slicing (decode_preemption.py)."""

import unittest
from array import array
from unittest.mock import Mock, patch

from sglang.srt.managers.decode_preemption import is_preemptible, released_tokens
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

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


def _running(rid, *, input_len, output_len, shared_prefix=0):
    """A decoding request whose prompt is in the tree and locked by it. Its
    prompt is its own token ids, except the first shared_prefix tokens, which
    every request built with shared_prefix shares."""
    own = abs(hash(rid)) % 1_000_000 * 1_000_000
    ids = [*range(shared_prefix), *range(own, own + input_len - shared_prefix)]
    req = _req(rid, input_len=input_len, output_len=output_len, ids=ids)
    req.kv.cache_protected_len = input_len
    req.kv.kv_allocated_len = input_len + output_len
    return req


class TestReleasedTokens(CustomTestCase):
    def test_a_prefix_another_running_request_locks_is_not_freed(self):
        # Releasing a decode frees only what nothing else locks: a prefix shared
        # with a request that keeps running stays locked in the tree.
        shared = 1_000 * PAGE
        victim = _running(
            "v", input_len=100_000, output_len=4_000, shared_prefix=shared
        )
        stays = _running("s", input_len=80_000, output_len=10, shared_prefix=shared)
        self.assertEqual(released_tokens(victim, [], PAGE), 104_000)
        self.assertEqual(released_tokens(victim, [stays], PAGE), 104_000 - shared)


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
        batch = ScheduleBatch.__new__(ScheduleBatch)
        batch.reqs = [keep, victim]
        batch.filter_batch = Mock()

        def _release(req, tree_cache, *, checkpoint):
            req.kv.req_pool_idx = None  # what freeing the row does

        with patch.object(
            request_retirer, "release_kv_cache", side_effect=_release
        ) as rel:
            preempted = batch.preempt_decode((1,), retirer)
        rel.assert_called_once_with(victim, tree_cache, checkpoint=True)
        self.assertEqual(preempted, [victim])
        batch.filter_batch.assert_called_once_with(keep_indices=[0])
        self.assertTrue(victim.is_retracted)
        self.assertEqual(victim.retraction_count, 1)
        self.assertEqual(len(victim.output_ids), 7)


if __name__ == "__main__":
    unittest.main()
