"""Unit tests for finishing fully cached block-bidirectional state prefills."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req, is_bidir_state_prefill
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
    InsertParams,
    MatchResult,
)
from sglang.srt.mem_cache.common import match_bidir_state_on_device
from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionTracker
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.weight_versions import WeightVersionSpan
from sglang.test.scheduler_test_utils import leaving_retirer

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

STATE = list(range(10, 74))
STATE_OTHER = list(range(200, 264))


def _req(
    prompt,
    bidir_prefix_len,
    *,
    rid="r",
    max_new_tokens=0,
    return_logprob=False,
    return_hidden_states=False,
    return_pooled_hidden_states=False,
    token_indices_to_pool=None,
    return_routed_experts=False,
    return_indexer_topk=False,
    return_sampling_mask=False,
    session=None,
    input_embeds=None,
    positional_embed_overrides=None,
):
    sampling_params = SamplingParams(max_new_tokens=max_new_tokens)
    sampling_params.normalize(None)
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=sampling_params,
        return_logprob=return_logprob,
        return_hidden_states=return_hidden_states,
        return_pooled_hidden_states=return_pooled_hidden_states,
        token_indices_to_pool=token_indices_to_pool,
        return_routed_experts=return_routed_experts,
        return_indexer_topk=return_indexer_topk,
        return_sampling_mask=return_sampling_mask,
        session=session,
        input_embeds=input_embeds,
        positional_embed_overrides=positional_embed_overrides,
        bidir_prefix_len=bidir_prefix_len,
    )
    req.time_stats.set_wait_queue_entry_time()
    return req


class _StubTreeCache:
    def __init__(self, cached_by_extra_key, *, disable=False):
        self.disable = disable
        self._cached = cached_by_extra_key
        self.calls = []
        self.finished = []

    def window_reprefill_tail_tokens(self, req) -> int:
        return 0

    def match_prefix(self, params) -> MatchResult:
        self.calls.append(params)
        device_len, host_len = self._cached.get(params.key.extra_key, (0, 0))
        device_len = min(device_len, len(params.key))
        host_len = min(host_len, max(0, len(params.key) - device_len))
        node = params.key.extra_key if device_len > 0 else None
        return MatchResult(
            device_prefix_len=device_len,
            last_device_node=node,
            last_host_node=node,
            best_match_node=node,
            host_hit_length=host_len,
            full_kv_hit_length=device_len + host_len,
        )

    def finish(self, handle, outcome) -> None:
        self.finished.append((handle, outcome))


class TestBidirStatePrefill(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_state_prefill_detection_accepts_only_pure_state_prefills(self):
        self.assertTrue(_req(STATE, len(STATE)).is_bidir_state_prefill())

        with_output = _req(STATE, len(STATE))
        with_output.output_ids.append(1)
        with_beam = _req(STATE, len(STATE))
        with_beam.beam_group = object()
        with_grammar = _req(STATE, len(STATE))
        with_grammar.grammar = object()
        with_grammar_key = _req(STATE, len(STATE))
        with_grammar_key.grammar_key = ("json", "{}")

        rejected = {
            "question": _req(STATE + [5, 6, 7], len(STATE)),
            "generates": _req(STATE, len(STATE), max_new_tokens=1),
            "logprobs": _req(STATE, len(STATE), return_logprob=True),
            "hidden_states_bool": _req(STATE, len(STATE), return_hidden_states=True),
            "hidden_states_last": _req(STATE, len(STATE), return_hidden_states="last"),
            "pooled_hidden_states": _req(
                STATE, len(STATE), return_pooled_hidden_states=True
            ),
            "token_indices_to_pool": _req(STATE, len(STATE), token_indices_to_pool=[0]),
            "routed_experts": _req(STATE, len(STATE), return_routed_experts=True),
            "indexer_topk": _req(STATE, len(STATE), return_indexer_topk=True),
            "sampling_mask": _req(STATE, len(STATE), return_sampling_mask=True),
            "session": _req(STATE, len(STATE), session=SimpleNamespace(streaming=True)),
            "input_embeds": _req(STATE, len(STATE), input_embeds=[[0.1]]),
            "positional_embed_overrides": _req(
                STATE, len(STATE), positional_embed_overrides=object()
            ),
            "zero_boundary": _req([], 0),
            "causal": _req(STATE, -1),
            "output_ids": with_output,
            "beam_group": with_beam,
            "grammar": with_grammar,
            "grammar_key": with_grammar_key,
        }
        for name, req in rejected.items():
            with self.subTest(name):
                self.assertFalse(req.is_bidir_state_prefill())

    def test_match_bidir_state_on_device_checks_full_device_hit_without_mutating_req(
        self,
    ):
        req = _req(STATE, len(STATE))
        cache = _StubTreeCache({req.extra_key: (len(STATE), 0)})
        match_result = match_bidir_state_on_device(req, cache)
        self.assertIsNotNone(match_result)
        self.assertEqual(match_result.device_prefix_len, len(STATE))
        self.assertEqual(match_result.last_device_node, req.extra_key)
        self.assertEqual(len(cache.calls), 1)
        params = cache.calls[0]
        self.assertEqual(len(params.key), len(STATE))
        self.assertEqual(params.key.extra_key, req.extra_key)
        self.assertFalse(params.cow_mamba)
        self.assertFalse(params.probe_external)
        self.assertIsNone(params.req)
        self.assertEqual(req.prefix_len, 0)

    def test_match_bidir_state_on_device_rejects_partial_host_disabled_and_forced_miss(
        self,
    ):
        req = _req(STATE, len(STATE))
        for name, cache in (
            ("partial_device", _StubTreeCache({req.extra_key: (len(STATE) - 1, 0)})),
            ("host_only", _StubTreeCache({req.extra_key: (0, len(STATE))})),
            (
                "split_device_and_host",
                _StubTreeCache({req.extra_key: (len(STATE) // 2, len(STATE) // 2)}),
            ),
            (
                "disabled",
                _StubTreeCache({req.extra_key: (len(STATE), 0)}, disable=True),
            ),
        ):
            with self.subTest(name):
                self.assertIsNone(match_bidir_state_on_device(req, cache))
                self.assertEqual(req.prefix_len, 0)
                if name == "disabled":
                    self.assertEqual(cache.calls, [])

        cache = _StubTreeCache({req.extra_key: (len(STATE), 0)})
        with patch(
            "sglang.srt.mem_cache.common.envs.SGLANG_RADIX_FORCE_MISS.get",
            return_value=True,
        ):
            self.assertIsNone(match_bidir_state_on_device(req, cache))
        self.assertEqual(cache.calls, [])

    def _scheduler(self, tree_cache, *, kv_weight_version_tracker=None):
        class _StubScheduler:
            disaggregation_mode = Scheduler.disaggregation_mode
            _finish_cached_state_prefill = Scheduler._finish_cached_state_prefill
            _finish_cached_bidir_state_prefills = (
                Scheduler._finish_cached_bidir_state_prefills
            )

            def __init__(self):
                self.tree_cache = tree_cache
                self.kv_weight_version_tracker = kv_weight_version_tracker
                self.waiting_queue = IndexedReqList(
                    ListKind.WAITING, track=is_bidir_state_prefill
                )
                self.streamed = []
                self.request_retirer = leaving_retirer()
                self.output_streamer = SimpleNamespace(
                    stream_output=lambda reqs, return_logprob: self.streamed.append(
                        (list(reqs), return_logprob)
                    )
                )

        return _StubScheduler()

    def test_scheduler_finishes_only_cached_state_prefills(self):
        cached = _req(STATE, len(STATE), rid="cached")
        cold = _req(STATE_OTHER, len(STATE_OTHER), rid="cold")
        question = _req(STATE + [5, 6], len(STATE), rid="question")
        cache = _StubTreeCache({cached.extra_key: (len(STATE), 0)})
        s = self._scheduler(cache)
        move([cached, cold, question], s.waiting_queue)

        s._finish_cached_bidir_state_prefills()

        self.assertEqual(list(s.waiting_queue), [cold, question])
        self.assertEqual(s.waiting_queue.tracked(), (cold,))
        self.assertEqual(cached.cached_tokens, len(STATE))
        self.assertEqual(cached.cached_tokens_device, len(STATE))
        self.assertEqual(cached.cached_tokens_host, 0)
        self.assertEqual(cached.cached_tokens_storage, 0)
        self.assertEqual(cached.prefix_len, len(STATE))
        self.assertEqual(cached.num_matched_prefix_tokens, len(STATE))
        self.assertIsInstance(cached.finished_reason, FINISH_LENGTH)
        self.assertEqual(cached.finished_reason.length, 0)
        self.assertGreater(cached.time_stats.forward_entry_time, 0.0)
        self.assertEqual(
            cached.time_stats.prefill_finished_time,
            cached.time_stats.forward_entry_time,
        )
        self.assertEqual(
            cached.time_stats.completion_time, cached.time_stats.forward_entry_time
        )
        self.assertEqual(
            cache.finished,
            [(cached.cache_request_handle, CacheRequestOutcome.ABORT)],
        )
        s.request_retirer.release.assert_called_once_with(cached, checkpoint=False)
        self.assertEqual(s.streamed, [([cached], False)])
        self.assertIsNone(cold.finished_reason)
        self.assertIsNone(question.finished_reason)

    def test_scheduler_preserves_prefill_weight_versions_from_matched_cache_slots(self):
        cached = _req(STATE, len(STATE), rid="cached")
        cold = _req(STATE_OTHER, len(STATE_OTHER), rid="cold")
        state_slots = torch.arange(10, 10 + len(STATE), dtype=torch.int64)
        extra_slots = torch.tensor([90, 91], dtype=torch.int64)
        tracker = KvWeightVersionTracker(
            num_slots=100,
            device="cpu",
            req_to_token_pool=None,
        )
        split = len(STATE) // 2
        tracker.record(slot_indices=state_slots[:split], version="v0")
        tracker.record(slot_indices=state_slots[split:], version="v1")
        cache = RadixCache.create_simulated()
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", STATE + [5, 6]), extra_key=cached.extra_key),
                value=torch.cat([state_slots, extra_slots]),
            )
        )
        s = self._scheduler(cache, kv_weight_version_tracker=tracker)
        move([cached, cold], s.waiting_queue)

        s._finish_cached_bidir_state_prefills()

        self.assertEqual(
            cached.prefill_weight_versions,
            [
                WeightVersionSpan(version="v0", start=0, end=split),
                WeightVersionSpan(version="v1", start=split, end=len(STATE)),
            ],
        )
        self.assertIsNone(cold.prefill_weight_versions)
        self.assertEqual(list(s.waiting_queue), [cold])

    def test_scheduler_skips_waiting_queue_scan_without_bidir_state_prefills(self):
        causal = _req(STATE, -1, rid="causal")
        question = _req(STATE + [5, 6], len(STATE), rid="question")
        state_prefill = _req(STATE_OTHER, len(STATE_OTHER), rid="state")
        cache = _StubTreeCache({state_prefill.extra_key: (len(STATE_OTHER), 0)})
        s = self._scheduler(cache)
        move([causal, question], s.waiting_queue)
        self.assertFalse(s.waiting_queue.has_tracked)
        self.assertEqual(s.waiting_queue.tracked(), ())

        with (
            patch.object(
                IndexedReqList,
                "__iter__",
                side_effect=AssertionError("waiting_queue should not be scanned"),
            ),
            patch.object(
                IndexedReqList,
                "tracked",
                side_effect=AssertionError("should exit before copying tracked()"),
            ),
            patch(
                "sglang.srt.managers.scheduler.current_disaggregation_mode",
                side_effect=AssertionError("should exit before mode check"),
            ),
        ):
            s._finish_cached_bidir_state_prefills()
        self.assertEqual(cache.calls, [])

        # Once a state prefill leaves the waiting queue, tracking returns to empty.
        move([state_prefill], s.waiting_queue)
        self.assertTrue(s.waiting_queue.has_tracked)
        self.assertEqual(s.waiting_queue.tracked(), (state_prefill,))
        move([state_prefill], KeyedReqList(ListKind.PREFILL_LAUNCHED))
        self.assertFalse(s.waiting_queue.has_tracked)
        self.assertEqual(s.waiting_queue.tracked(), ())
        with (
            patch.object(
                IndexedReqList,
                "__iter__",
                side_effect=AssertionError("waiting_queue should not be scanned"),
            ),
            patch(
                "sglang.srt.managers.scheduler.current_disaggregation_mode",
                side_effect=AssertionError("should exit before mode check"),
            ),
        ):
            s._finish_cached_bidir_state_prefills()
        self.assertEqual(cache.calls, [])

    def test_scheduler_skips_under_pd_or_pp(self):
        for name, disagg, pp_size, disable in (
            ("pd_prefill", DisaggregationMode.PREFILL, 1, False),
            ("pd_decode", DisaggregationMode.DECODE, 1, False),
            ("pp", DisaggregationMode.NULL, 2, False),
            ("disabled_cache", DisaggregationMode.NULL, 1, True),
        ):
            with self.subTest(name):
                req = _req(STATE, len(STATE), rid=name)
                cache = _StubTreeCache(
                    {req.extra_key: (len(STATE), 0)}, disable=disable
                )
                s = self._scheduler(cache)
                move([req], s.waiting_queue)
                with (
                    patch(
                        "sglang.srt.managers.scheduler.current_disaggregation_mode",
                        return_value=disagg,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler.get_parallel",
                        return_value=SimpleNamespace(pp_size=pp_size),
                    ),
                    patch.object(
                        IndexedReqList,
                        "tracked",
                        side_effect=AssertionError(
                            "should exit before reading tracked()"
                        ),
                    ),
                ):
                    s._finish_cached_bidir_state_prefills()
                self.assertEqual(list(s.waiting_queue), [req])
                self.assertEqual(cache.calls, [])
                self.assertEqual(s.streamed, [])


if __name__ == "__main__":
    unittest.main()
