"""Unit tests for --enable-swa-tail-window-protection
(srt/mem_cache/unified_cache/swa_tail_window.py and its hooks in
UnifiedRadixCache and SWAComponent), on a FULL+SWA write-back cache over the
Python TreeCore: which nodes get marked, how marks are thinned, and how the
device and host SWA eviction walks treat a marked window.
"""

import functools
import logging
import unittest
from array import array
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from sglang.srt.managers.req import Req
from sglang.srt.mem_cache import kv_cache_builder, unified_radix_cache
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache import swa_tail_window
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components import swa as swa_component
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import prepare_server_args
from sglang.test import hicache_write_back_fixtures as fixtures
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.hicache_write_back_fixtures import (
    PAGE,
    insert_hybrid_seq,
    match_seq,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

SWA, FULL = ComponentType.SWA, ComponentType.FULL
# Two pages; a marked window reaches WINDOW + PAGE tokens above its node's end.
WINDOW = 2 * PAGE


def _cache(*, protect, swa=True, swa_host_tokens=64 * PAGE, session=False):
    """A write-back cache on the Python TreeCore, built through the fixture
    with --enable-swa-tail-window-protection set as kv_cache_builder sets it."""
    params = functools.partial(
        CacheInitParams,
        enable_swa_tail_window_protection=protect,
        enable_session_radix_cache=session,
    )
    with patch.object(fixtures, "CacheInitParams", params):
        if not swa:
            return fixtures.write_back_cache(
                "python", device_tokens=64 * PAGE, host_tokens=64 * PAGE
            )[0]
        return fixtures.hybrid_write_back_cache(
            "python",
            device_tokens=64 * PAGE,
            swa_device_tokens=64 * PAGE,
            host_tokens=64 * PAGE,
            swa_host_tokens=swa_host_tokens,
            sliding_window=WINDOW,
        )[0]


def _req(tokens):
    return Req("r", "", array("q", tokens), SamplingParams())


def _match_for_request(cache, tokens):
    return cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", tokens)), req=_req(tokens))
    )


def _node(cache, node_id):
    return cache.tree_core.node_by_id(node_id)


def _chain(cache, *, tokens, start):
    """Insert one sequence in steps of `tokens`, so each step is one node;
    returns the node ids from the root down."""
    seq = []
    ids = []
    for step in range(len(tokens)):
        seq = seq + [start + len(seq) + i for i in range(tokens[step])]
        insert_hybrid_seq(cache, cache.token_to_kv_pool_allocator, seq)
        ids.append(match_seq(cache, seq).last_device_node)
    return seq, ids


def _marked(cache, ids):
    return [_node(cache, i).swa_tail_protected for i in ids]


class TestResolution(CustomTestCase):
    def setUp(self):
        # prepare_server_args reconfigures the root logger.
        root = logging.getLogger()
        saved = (list(root.handlers), root.level)

        def restore():
            root.handlers = saved[0]
            root.setLevel(saved[1])

        self.addCleanup(restore)

    def test_applies_to_a_python_core_cache_with_a_window(self):
        with self.assertNoLogs(unified_radix_cache.logger, level=logging.WARNING):
            self.assertTrue(_cache(protect=True).swa_tail_window_protection)
            self.assertFalse(_cache(protect=False).swa_tail_window_protection)

    def test_a_cache_without_a_window_warns_and_ignores_it(self):
        with self.assertLogs(unified_radix_cache.logger, level=logging.WARNING) as logs:
            cache = _cache(protect=True, swa=False)
        self.assertFalse(cache.swa_tail_window_protection)
        self.assertIn("keeps no sliding-window KV", "\n".join(logs.output))

    def test_the_cache_builder_passes_the_flag(self):
        """build_kv_cache hands the server flag to the cache it builds."""

        class Built(Exception):
            pass

        def params(**kwargs):
            raise Built(kwargs)

        for flag in (False, True):
            with self.subTest(flag=flag):
                memory = MagicMock(
                    enable_swa_tail_window_protection=flag, disable_radix_cache=False
                )
                stubs = [
                    patch.object(kv_cache_builder, name)
                    for name in (
                        "get_parallel",
                        "get_disagg",
                        "get_schedule",
                        "get_exec",
                        "get_dp_tp_group",
                        "get_resolved_model_impl",
                        "uses_ssm_state",
                        "is_deepseek_dsa",
                        "kv_storage_of",
                        "swa_gates_tree_prefix_match",
                        "resolve_decode_retraction_backup",
                        "_enable_media_prefix_tree",
                    )
                ]
                stubs.append(
                    patch.object(kv_cache_builder, "get_memory", return_value=memory)
                )
                stubs.append(patch.object(kv_cache_builder, "CacheInitParams", params))
                tp_worker = MagicMock(is_hybrid_swa=False)
                tp_worker.get_memory_pool.return_value = (
                    MagicMock(),
                    MagicMock(),
                    MagicMock(),
                )
                with ExitStack() as stack, self.assertRaises(Built) as built:
                    for stub in stubs:
                        stack.enter_context(stub)
                    kv_cache_builder.build_kv_cache(
                        server_args=MagicMock(),
                        model_config=MagicMock(is_multimodal=False),
                        tp_worker=tp_worker,
                        page_size=PAGE,
                        spec_algorithm=MagicMock(),
                        enable_metrics=False,
                        enable_kv_cache_events=False,
                        enable_hierarchical_cache=True,
                    )
                kwargs = built.exception.args[0]
                self.assertIs(kwargs["enable_swa_tail_window_protection"], flag)

    def test_flag_parses_and_defaults_to_off(self):
        server_args = prepare_server_args(
            ["--model-path", "dummy", "--enable-swa-tail-window-protection"]
        )
        self.assertTrue(server_args.enable_swa_tail_window_protection)
        server_args = prepare_server_args(["--model-path", "dummy"])
        self.assertFalse(server_args.enable_swa_tail_window_protection)


class TestMarks(CustomTestCase):
    def test_a_request_match_marks_its_deepest_node(self):
        for protect in (False, True):
            with self.subTest(protect=protect):
                cache = _cache(protect=protect)
                seq, (prompt, leaf) = _chain(cache, tokens=[WINDOW, WINDOW], start=100)
                # A match without a request (a probe) marks nothing.
                match_seq(cache, seq[:WINDOW])
                self.assertEqual(_marked(cache, [prompt, leaf]), [False, False])
                result = _match_for_request(cache, seq[:WINDOW])
                self.assertEqual(result.best_match_node, prompt)
                self.assertEqual(_marked(cache, [prompt, leaf]), [protect, False])

    def test_a_match_that_ends_on_host_marks_the_host_node(self):
        """The mark goes on the deepest matched node, which may hold its KV
        only on host, not on the last node still on the device."""
        cache = _cache(protect=True)
        seq, (prompt, leaf) = _chain(cache, tokens=[WINDOW, WINDOW], start=100)
        cache.evict(EvictParams(num_tokens=WINDOW))
        cache.writing_check(write_back=True)
        result = _match_for_request(cache, seq)
        self.assertEqual(
            (result.last_device_node, result.best_match_node, result.host_hit_length),
            (prompt, leaf, WINDOW),
        )
        self.assertEqual(_marked(cache, [prompt, leaf]), [False, True])

    def test_checkpoints_mark_prompt_ends_and_chunks_not_decoded_output(self):
        """A checkpoint that reaches at most one token past the prompt marks
        the node it leaves the request on; one into decoded output does not."""
        cache = _cache(protect=True)
        seq, ids = _chain(cache, tokens=[WINDOW] * 3, start=100)
        prompt_len = 2 * WINDOW
        req = _req(seq[:prompt_len])
        for up_to, node, marked in (
            (WINDOW, ids[0], True),  # a prefill chunk frontier
            (prompt_len + 1, ids[1], True),  # the prompt end
            (prompt_len + 2, ids[2], False),  # decoded output
        ):
            with self.subTest(up_to=up_to):

                def checkpoint(req, *, up_to, node=node, **kwargs):
                    req.last_node = node

                with patch.object(cache, "_checkpoint_into_tree", checkpoint):
                    cache.checkpoint_into_tree(req, up_to=up_to)
                self.assertEqual(_node(cache, node).swa_tail_protected, marked)

    def test_marks_along_a_chain_are_thinned_to_the_spacing(self):
        """A new mark unmarks the nearest marked ancestor when the next marked
        one is within the spacing of the new mark, unless that ancestor is a
        fork point."""
        cache = _cache(protect=True)
        seq, ids = _chain(cache, tokens=[WINDOW] * 4, start=100)
        # A branch off ids[1] makes it a fork point.
        fork = seq[: 2 * WINDOW] + [9000 + i for i in range(WINDOW)]
        insert_hybrid_seq(cache, cache.token_to_kv_pool_allocator, fork)
        req = _req(seq)

        def mark(index):
            def checkpoint(req, *, up_to, **kwargs):
                req.last_node = ids[index]

            with patch.object(cache, "_checkpoint_into_tree", checkpoint):
                cache.checkpoint_into_tree(req, up_to=(index + 1) * WINDOW)

        with patch.object(swa_tail_window, "TAIL_SPACING_TOKENS", 2 * WINDOW):
            mark(0)
            mark(1)
            self.assertEqual(_marked(cache, ids), [True, True, False, False])
            # ids[0] is 2 * WINDOW above ids[2]'s end, but ids[1] forks.
            mark(2)
            self.assertEqual(_marked(cache, ids), [True, True, True, False])
            # ids[1] is 2 * WINDOW above ids[3]'s end: ids[2] goes.
            mark(3)
            self.assertEqual(_marked(cache, ids), [True, True, False, True])

    def test_a_split_keeps_the_mark_on_the_suffix(self):
        """The suffix keeps the marked node's end; the new prefix node ends
        elsewhere and is not marked."""
        cache = _cache(protect=True)
        seq, (marked,) = _chain(cache, tokens=[2 * WINDOW], start=100)
        _match_for_request(cache, seq)
        self.assertTrue(_node(cache, marked).swa_tail_protected)
        branch = seq[:WINDOW] + [9000 + i for i in range(WINDOW)]
        insert_hybrid_seq(cache, cache.token_to_kv_pool_allocator, branch)
        prefix = match_seq(cache, seq[:WINDOW]).last_device_node
        suffix = match_seq(cache, seq).last_device_node
        self.assertNotEqual(prefix, suffix)
        self.assertEqual(_marked(cache, [prefix, suffix]), [False, True])

    def test_a_window_reaches_window_plus_one_page_above_its_mark(self):
        cache = _cache(protect=True)
        _, ids = _chain(cache, tokens=[PAGE] * 5, start=100)
        _node(cache, ids[4]).swa_tail_protected = True
        component = cache.tree_core.component_of(TREE_WINDOW)
        # ids[k] ends (4 - k) pages above the mark; the reach is 3 pages.
        self.assertEqual(
            [
                swa_tail_window.holds_tail_window(_node(cache, i), component)
                for i in ids
            ],
            [False, False, True, True, True],
        )


class _TwoPromptChains:
    """Prompts of one window, each with a locked continuation below it, so
    SWA eviction takes the prompts' windows as internal tombstones."""

    def __init__(self, cache, *, count, back_up_full):
        self.cache = cache
        self.prompts = []
        for c in range(count):
            seq, (prompt, leaf) = _chain(
                cache, tokens=[WINDOW, WINDOW], start=10_000 * (c + 1)
            )
            self.prompts.append((seq[:WINDOW], prompt))
            if back_up_full:
                tree_core = cache.tree_core
                tree_core.commit_backup(
                    prompt, cache.full_kv_pool_host.alloc(WINDOW), {}
                )
                tree_core.mark_write_through_pending([prompt], prompt)
                tree_core.finish_write_through([prompt], prompt)
            cache.inc_lock_ref(leaf)

    def mark(self, *indices):
        for i in indices:
            _match_for_request(self.cache, self.prompts[i][0])

    def touch(self, i):
        match_seq(self.cache, self.prompts[i][0])

    def evict_device_windows(self):
        """Evict one window's worth per prompt; returns the SWA tokens freed."""
        result = self.cache.evict(
            EvictParams(window_num_tokens={"swa": len(self.prompts) * WINDOW})
        )
        self.cache.writing_check(write_back=True)
        self.cache.sanity_check()
        return result.window_num_tokens_evicted["swa"]

    def windows(self, tier):
        out = []
        for _, prompt in self.prompts:
            data = _node(self.cache, prompt).component_data[SWA]
            out.append(
                (data.value if tier == "device" else data.host_value) is not None
            )
        return out


class TestEviction(CustomTestCase):
    def test_device_eviction_backs_up_a_marked_window_whose_full_kv_is_on_host(self):
        """Without the mark, a window whose node's Full KV is already on host
        is dropped from the device without a host copy."""
        for protect in (False, True):
            with self.subTest(protect=protect):
                chains = _TwoPromptChains(
                    _cache(protect=protect), count=2, back_up_full=True
                )
                chains.mark(0)
                chains.evict_device_windows()
                self.assertEqual(chains.windows("device"), [False, False])
                self.assertEqual(chains.windows("host"), [protect, False])

    def test_session_aware_eviction_keeps_its_own_order(self):
        """With --enable-session-radix-cache the walks ignore the marks: a
        marked window whose Full KV is on host is dropped without a copy."""
        chains = _TwoPromptChains(
            _cache(protect=True, session=True), count=2, back_up_full=True
        )
        chains.mark(0)
        self.assertEqual(
            _marked(chains.cache, [p for _, p in chains.prompts]), [True, False]
        )
        self.assertEqual(chains.evict_device_windows(), 2 * WINDOW)
        self.assertEqual(chains.windows("host"), [False, False])

    def test_host_eviction_passes_over_a_marked_window(self):
        for protect in (False, True):
            with self.subTest(protect=protect):
                chains = _TwoPromptChains(
                    _cache(protect=protect), count=2, back_up_full=False
                )
                chains.mark(0)
                chains.touch(1)
                chains.evict_device_windows()
                self.assertEqual(chains.windows("host"), [True, True])
                self.assertEqual(chains.cache.evict_host(WINDOW, SWA), WINDOW)
                # The older window goes unless it is marked.
                self.assertEqual(chains.windows("host"), [protect, not protect])

    def test_marked_windows_are_spared_up_to_their_share_of_the_host_pool(self):
        """The host walk spares marked windows only while they total less than
        HOST_SKIP_POOL_FRACTION of the host pool; past it, and once only marked
        windows are left, it evicts them."""
        for count, host_tokens, kept in (
            # 0.6 x 16 = 9 tokens, more than one window: both are spared and
            # the second pass evicts the oldest.
            (2, 2 * WINDOW, [False, True]),
            # 0.6 x 24 = 14 tokens: two windows are spared, the third goes.
            (3, 3 * WINDOW, [True, True, False]),
            # 0.6 x 256 covers all three: the second pass evicts the oldest.
            (3, 64 * PAGE, [False, True, True]),
        ):
            with self.subTest(host_tokens=host_tokens):
                chains = _TwoPromptChains(
                    _cache(protect=True, swa_host_tokens=host_tokens),
                    count=count,
                    back_up_full=False,
                )
                chains.mark(*range(count))
                chains.evict_device_windows()
                self.assertEqual(chains.windows("host"), [True] * count)
                self.assertEqual(chains.cache.evict_host(WINDOW, SWA), WINDOW)
                self.assertEqual(chains.windows("host"), kept)
                chains.cache.sanity_check()

    def _failing_policy(self):
        return patch.object(
            swa_component, "holds_tail_window", side_effect=RuntimeError("boom")
        )

    def _warnings(self, logs, where):
        return [line for line in logs.output if f"{where} failed" in line]

    def test_a_failing_policy_check_on_device_falls_back_to_the_stock_eviction(self):
        """The device walk logs one warning, keeps the tree consistent and
        evicts all it was asked to, without backing up the marked window."""
        chains = _TwoPromptChains(_cache(protect=True), count=2, back_up_full=True)
        chains.mark(0)
        with (
            self._failing_policy(),
            self.assertLogs(unified_radix_cache.logger, level=logging.WARNING) as logs,
        ):
            evicted = chains.evict_device_windows()
        self.assertEqual(evicted, 2 * WINDOW)
        self.assertEqual(chains.windows("device"), [False, False])
        # No window went to host: the marked one was not backed up.
        self.assertEqual(chains.windows("host"), [False, False])
        self.assertEqual(len(self._warnings(logs, "device eviction")), 1)

    def test_a_failing_policy_check_affects_only_its_node(self):
        """After one check fails, the same walk still protects the next marked
        window."""
        chains = _TwoPromptChains(_cache(protect=True), count=2, back_up_full=True)
        chains.mark(0, 1)
        checks = []

        def fail_first(node, component):
            checks.append(node.id)
            if len(checks) == 1:
                raise RuntimeError("boom")
            return swa_tail_window.holds_tail_window(node, component)

        with (
            patch.object(swa_component, "holds_tail_window", fail_first),
            self.assertLogs(unified_radix_cache.logger, level=logging.WARNING),
        ):
            self.assertEqual(chains.evict_device_windows(), 2 * WINDOW)
        self.assertEqual(len(checks), 2)
        self.assertEqual(chains.windows("host"), [False, True])

    def test_a_failing_policy_check_on_host_falls_back_to_the_stock_eviction(self):
        """The host walk logs one warning and evicts the oldest window, marked
        or not, as without the policy."""
        chains = _TwoPromptChains(_cache(protect=True), count=2, back_up_full=False)
        chains.mark(0)
        chains.touch(1)
        chains.evict_device_windows()
        with (
            self._failing_policy(),
            self.assertLogs(unified_radix_cache.logger, level=logging.WARNING) as logs,
        ):
            self.assertEqual(chains.cache.evict_host(WINDOW, SWA), WINDOW)
        self.assertEqual(chains.windows("host"), [False, True])
        self.assertEqual(len(self._warnings(logs, "host eviction")), 1)
        chains.cache.sanity_check()

    def test_a_backup_that_writes_nothing_settles_pending_acks(self):
        """With protection on, a node backup that commits nothing still returns
        with no write ack pending, so its caller may free device state."""
        chains = _TwoPromptChains(_cache(protect=True), count=1, back_up_full=False)
        cache = chains.cache
        ((_, prompt),) = chains.prompts
        backup = cache._execute_and_commit_kv_backup

        def writes_then_reports_nothing(*args, **kwargs):
            backup(*args, **kwargs)
            self.assertTrue(cache.ongoing_write_through)
            return None

        with patch.object(
            cache, "_execute_and_commit_kv_backup", writes_then_reports_nothing
        ):
            self.assertFalse(cache.backup_node_for_write_back(prompt))
        self.assertFalse(cache.ongoing_write_through)
        cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
