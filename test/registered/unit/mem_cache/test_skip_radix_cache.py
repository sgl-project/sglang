"""Unit tests for per-request ``skip_radix_cache`` prefix-match bypass."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from pydantic import TypeAdapter, ValidationError

from sglang.srt.entrypoints.api_contract import generate_contract_error
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ResponsesRequest,
)
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchResult
from sglang.srt.mem_cache.common import match_kv_cache, touch_waiting_prefix
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _make_req(
    token_ids: list[int],
    *,
    rid: str = "req-0",
    skip_radix_cache: bool = False,
) -> Req:
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", token_ids),
        sampling_params=SamplingParams(max_new_tokens=4),
        skip_radix_cache=skip_radix_cache,
    )


class TestSkipRadixCacheIoStruct(CustomTestCase):
    def test_single_normalization_and_validation(self):
        req_default = GenerateReqInput(text="hello")
        req_default.normalize_batch_and_arguments()
        self.assertFalse(req_default.skip_radix_cache)

        req_true = GenerateReqInput(text="hello", skip_radix_cache=True)
        req_true.normalize_batch_and_arguments()
        self.assertTrue(req_true.skip_radix_cache)

        req_none = GenerateReqInput(text="hello", skip_radix_cache=None)
        req_none.normalize_batch_and_arguments()
        self.assertFalse(req_none.skip_radix_cache)

        for bad in ([True], 1, "true"):
            with self.subTest(bad=bad):
                req = GenerateReqInput(text="hello", skip_radix_cache=bad)
                with self.assertRaisesRegex(ValueError, "skip_radix_cache"):
                    req.normalize_batch_and_arguments()

    def test_batch_normalization_parallel_expansion_and_getitem(self):
        req_scalar = GenerateReqInput(
            text=["a", "b"],
            skip_radix_cache=True,
        )
        req_scalar.normalize_batch_and_arguments()
        self.assertEqual(req_scalar.skip_radix_cache, [True, True])
        self.assertTrue(req_scalar[0].skip_radix_cache)
        self.assertTrue(req_scalar[1].skip_radix_cache)

        req_list = GenerateReqInput(
            text=["a", "b"],
            sampling_params={"n": 2},
            skip_radix_cache=[False, True],
        )
        req_list.normalize_batch_and_arguments()
        self.assertEqual(req_list.skip_radix_cache, [False, True, False, True])
        self.assertEqual(
            [req_list[i].skip_radix_cache for i in range(4)],
            [False, True, False, True],
        )

        req_none = GenerateReqInput(text=["a", "b"], skip_radix_cache=None)
        req_none.normalize_batch_and_arguments()
        self.assertEqual(req_none.skip_radix_cache, [False, False])

        with self.assertRaisesRegex(ValueError, "length of skip_radix_cache"):
            GenerateReqInput(
                text=["a", "b"], skip_radix_cache=[True]
            ).normalize_batch_and_arguments()

        for bad_list in ([True, 1], [False, None], [True, "false"]):
            with self.subTest(bad_list=bad_list):
                with self.assertRaisesRegex(ValueError, "boolean"):
                    GenerateReqInput(
                        text=["a", "b"], skip_radix_cache=bad_list
                    ).normalize_batch_and_arguments()

    def test_rejects_session_combination(self):
        for kwargs in (
            {"session_id": "sess-1", "skip_radix_cache": True},
            {"session_params": {"id": "sess-1"}, "skip_radix_cache": True},
            {
                "text": ["a", "b"],
                "session_id": "sess-1",
                "skip_radix_cache": [False, True],
            },
        ):
            with self.subTest(kwargs=kwargs):
                params = {"text": "hello", **kwargs}
                with self.assertRaisesRegex(ValueError, "session_id or session_params"):
                    GenerateReqInput(**params).normalize_batch_and_arguments()

        req_ok = GenerateReqInput(
            text="hello", session_id="sess-1", skip_radix_cache=False
        )
        req_ok.normalize_batch_and_arguments()
        self.assertFalse(req_ok.skip_radix_cache)

    def test_tokenized_ipc_msgpack_roundtrip(self):
        obj = TokenizedGenerateReqInput(
            rid="rid-skip",
            input_text="hi",
            input_ids=array("q", [1, 2, 3]),
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=2),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            input_embeds=None,
            skip_radix_cache=True,
        )
        decoded = msgpack_decode(msgpack_encode(obj))
        self.assertIsInstance(decoded, TokenizedGenerateReqInput)
        self.assertTrue(decoded.skip_radix_cache)

    def test_openai_protocols_accept_skip_radix_cache(self):
        comp = CompletionRequest(model="m", prompt="hi", skip_radix_cache=True)
        chat = ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            skip_radix_cache=True,
        )
        resp = ResponsesRequest(model="m", input="hi", skip_radix_cache=True)
        self.assertTrue(comp.skip_radix_cache)
        self.assertTrue(chat.skip_radix_cache)
        self.assertTrue(resp.skip_radix_cache)
        self.assertFalse(CompletionRequest(model="m", prompt="hi").skip_radix_cache)
        with self.assertRaises(ValidationError):
            CompletionRequest(model="m", prompt="hi", skip_radix_cache="true")
        with self.assertRaises(ValidationError):
            ChatCompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                skip_radix_cache=1,
            )
        adapter = TypeAdapter(GenerateReqInput)
        parsed = adapter.validate_python({"text": "hi", "skip_radix_cache": True})
        self.assertTrue(parsed.skip_radix_cache)
        with self.assertRaises(ValidationError):
            adapter.validate_python({"text": "hi", "skip_radix_cache": "true"})
        self.assertIsNone(
            generate_contract_error({"text": "hi", "skip_radix_cache": True})
        )
        self.assertIsNone(
            generate_contract_error(
                {"text": ["a", "b"], "skip_radix_cache": [False, True]}
            )
        )


class TestSkipRadixCacheMatching(CustomTestCase):
    def test_populated_radix_cache_hit_vs_skip(self):
        prompt = list(range(10, 26))
        for page_size in (1, 4):
            with self.subTest(page_size=page_size):
                tree = RadixCache.create_simulated(page_size=page_size)
                tree.insert(InsertParams(key=RadixKey(token_ids=array("q", prompt))))

                cached_req = _make_req(prompt, rid="cached", skip_radix_cache=False)
                cached_req.init_next_round_input(tree)
                self.assertGreater(cached_req.prefix_len, 0)
                self.assertIsNot(cached_req.last_node, tree.root_node)

                skip_req = _make_req(prompt, rid="skip", skip_radix_cache=True)
                skip_req.init_next_round_input(tree)
                self.assertEqual(skip_req.prefix_len, 0)
                self.assertEqual(skip_req.host_hit_length, 0)
                self.assertEqual(skip_req.num_matched_prefix_tokens, 0)
                self.assertIs(skip_req.last_node, tree.root_node)
                self.assertIs(skip_req.last_host_node, tree.root_node)

                # Subsequent normal request still hits the intact radix cache.
                after_req = _make_req(prompt, rid="after", skip_radix_cache=False)
                after_req.init_next_round_input(tree)
                self.assertEqual(after_req.prefix_len, cached_req.prefix_len)

    def test_match_kv_cache_disables_external_probe_and_uses_empty_key(self):
        seen_params = []

        class _SpyTreeCache:
            def window_reprefill_tail_tokens(self, req=None):
                return 0

            def match_prefix(self, params):
                seen_params.append(params)
                return MatchResult(
                    device_prefix_len=0,
                    last_device_node="root",
                    last_host_node="root",
                    best_match_node="root",
                    host_hit_length=0,
                )

        req = _make_req([1, 2, 3, 4, 5], skip_radix_cache=True)
        match_kv_cache(req, _SpyTreeCache(), probe_external=True)

        self.assertEqual(len(seen_params), 1)
        self.assertEqual(len(seen_params[0].key), 0)
        self.assertFalse(seen_params[0].probe_external)
        self.assertEqual(req.prefix_len, 0)
        self.assertEqual(req.num_matched_prefix_tokens, 0)

    def test_touch_waiting_prefix_is_noop_when_skipped(self):
        tree = MagicMock()
        tree.window_reprefill_tail_tokens.return_value = 0

        skip_req = _make_req([1, 2, 3, 4], skip_radix_cache=True)
        touch_waiting_prefix(skip_req, tree)
        tree.touch_prefix.assert_not_called()

        normal_req = _make_req([1, 2, 3, 4], skip_radix_cache=False)
        touch_waiting_prefix(normal_req, tree)
        tree.touch_prefix.assert_called_once()

    def test_chunked_continuation_preserves_prefix_and_retract_keeps_skip(self):
        prompt = list(range(100, 120))
        tree = RadixCache.create_simulated()
        tree.insert(InsertParams(key=RadixKey(token_ids=array("q", prompt))))

        req = _make_req(prompt, rid="chunked-skip", skip_radix_cache=True)
        req.init_next_round_input(tree)
        self.assertEqual(req.prefix_len, 0)

        # Simulate first chunk completion advancing prefix_len; continuation
        # calls init_next_round_input() without tree_cache.
        req.prefix_len = 8
        req.init_next_round_input()
        self.assertEqual(req.prefix_len, 8)

        # Simulate decode + retraction: re-admission must still bypass cache.
        req.output_ids.extend([200, 201])
        req.reset_for_retract()
        req.init_next_round_input(tree)
        self.assertEqual(req.prefix_len, 0)
        self.assertIs(req.last_node, tree.root_node)

    def test_uninitialized_req_stub_defaults_to_false(self):
        stub = Req.__new__(Req)
        self.assertFalse(stub.skip_radix_cache)


class TestSkipRadixCachePlannerAndPrefetch(CustomTestCase):
    def _make_planner(self):
        tree = RadixCache.create_simulated()
        return SchedulePlanner(
            "lpm",
            tree,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def test_in_batch_prefix_caching_does_not_deprioritize_skip_requests(self):
        shared_prompt = list(range(1, 80))

        # Baseline: two normal cold requests sharing a prefix deprioritize the second.
        planner = self._make_planner()
        n1 = _make_req(shared_prompt, rid="n1", skip_radix_cache=False)
        n2 = _make_req(shared_prompt, rid="n2", skip_radix_cache=False)
        self.assertEqual(planner._compute_prefix_matches([n1, n2]), {"n2"})

        # Normal + skip (either order) and skip + skip must never deprioritize.
        for pair in (
            (
                _make_req(shared_prompt, rid="n", skip_radix_cache=False),
                _make_req(shared_prompt, rid="s", skip_radix_cache=True),
            ),
            (
                _make_req(shared_prompt, rid="s", skip_radix_cache=True),
                _make_req(shared_prompt, rid="n", skip_radix_cache=False),
            ),
            (
                _make_req(shared_prompt, rid="s1", skip_radix_cache=True),
                _make_req(shared_prompt, rid="s2", skip_radix_cache=True),
            ),
        ):
            with self.subTest(rids=(pair[0].rid, pair[1].rid)):
                self.assertEqual(planner._compute_prefix_matches(list(pair)), set())

    def test_scheduler_prefetch_and_linker_ingress_skip(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_unified_cache_external_linker = True
        scheduler.enable_hicache_storage = True
        scheduler.enable_lmcache = False
        scheduler.tree_cache = MagicMock()
        scheduler.tree_cache.linker = MagicMock()

        skip_req = _make_req([1, 2, 3, 4], skip_radix_cache=True)
        scheduler._prefetch_kvcache(skip_req)
        scheduler.tree_cache.linker.prefetch.assert_not_called()

        # _can_batch_linker_ingress_request must reject skip_radix_cache=True.
        scheduler._linker_ingress_pending = []
        scheduler.spec_algorithm = SimpleNamespace(is_dflash_family=lambda: False)
        scheduler.dllm_config = None
        scheduler.transfer_backend = None

        recv_req = SimpleNamespace(
            rid="rid-1",
            session_params=None,
            session_id=None,
            mm_inputs=None,
            input_embeds=None,
            positional_embed_overrides=None,
            skip_radix_cache=True,
            return_sampling_mask=False,
            sampling_params=SimpleNamespace(
                json_schema=None, regex=None, ebnf=None, structural_tag=None
            ),
            bootstrap_room=1,
        )
        self.assertFalse(scheduler._can_batch_linker_ingress_request(recv_req))

    def test_unified_cache_linker_prefetch_skips_lookup(self):
        wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        wrapper.load_mode = "prefetch"
        wrapper.prefetches = {}
        wrapper.cache = RadixCache.create_simulated()
        wrapper.cache_linker = MagicMock()

        req = _make_req([1, 2, 3, 4, 5, 6, 7, 8], skip_radix_cache=True)
        wrapper.prefetch(req)
        wrapper.cache_linker.submit_lookup.assert_not_called()
        wrapper.cache_linker.lookup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
