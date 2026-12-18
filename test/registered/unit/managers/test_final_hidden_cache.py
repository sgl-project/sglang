"""Exact prompt-end hidden cache: isolation, eligibility and sample-only routing."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.final_hidden_cache import FinalHiddenCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def request(ids, *, salt=None, **params):
    sampling = SamplingParams(**({"temperature": 0, "max_new_tokens": 1} | params))
    sampling.normalize(None)
    req = Req(
        rid="test",
        origin_input_text="",
        origin_input_ids=array("q", ids),
        sampling_params=sampling,
        vocab_size=128,
        cache_salt=salt,
    )
    req.extend_end = len(ids)
    return req


class TestFinalHiddenCache(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.cache = FinalHiddenCache(2)
        self.a, self.b = request([1, 2]), request([2, 1])
        self.rows = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
        self.cache.remember(ScheduleBatch(reqs=[self.a, self.b]), self.rows)

    def test_exact_identity_and_ownership(self):
        self.rows.zero_()
        row = self.cache.lookup(request([1, 2]))
        torch.testing.assert_close(row, torch.tensor([[0.0, 1.0]]))
        self.assertEqual(row.untyped_storage().nbytes(), 8)
        for ids in ([1], [1, 2, 3], [3, 2]):
            self.assertIsNone(self.cache.lookup(request(ids)))
        self.assertIsNone(self.cache.lookup(request([1, 2], salt="tenant-b")))
        other = request([1, 2])
        other.extra_key = "different"
        self.assertIsNone(self.cache.lookup(other))

    def test_lru_and_invalidation(self):
        self.cache.lookup(self.a)
        self.cache.remember(ScheduleBatch(reqs=[request([3])]), self.rows[:1])
        self.assertIsNone(self.cache.lookup(self.b))
        self.assertIsNotNone(self.cache.lookup(self.a))
        self.cache.clear()
        self.assertIsNone(self.cache.lookup(self.a))

    def test_weight_update_without_version_invalidates(self):
        scheduler = SimpleNamespace(final_hidden_cache=self.cache)
        Scheduler.record_weight_version_change(scheduler, new_version=None)
        self.assertIsNone(self.cache.lookup(self.a))

    def test_middle_chunk_and_batch_alignment(self):
        self.cache.clear()
        batch = ScheduleBatch(reqs=[self.a, self.b])
        batch.chunked_req = self.a
        self.cache.remember(batch, self.rows)
        self.assertIsNone(self.cache.lookup(self.a))
        torch.testing.assert_close(self.cache.lookup(self.b), self.rows[1:])
        batch.chunked_req = None
        self.a.extend_end = 1
        self.cache.remember(batch, self.rows)
        self.assertIsNone(self.cache.lookup(self.a))
        self.a.extend_end = 2
        self.cache.remember(batch, self.rows[:1])
        self.assertIsNone(self.cache.lookup(self.a))

    def test_fallback(self):
        for kwargs in (
            dict(max_new_tokens=2),
            dict(temperature=0.7),
            dict(logit_bias={"1": 5}),
            dict(presence_penalty=1.0),
        ):
            self.assertIsNone(self.cache.lookup(request([1, 2], **kwargs)))
        for field in (
            "return_logprob",
            "return_hidden_states",
            "session_id",
            "lora_id",
            "input_embeds",
            "grammar",
            "skip_radix_cache_insert",
            "return_sampling_mask",
            "multimodal_inputs",
            "to_finish",
        ):
            req = request([1, 2])
            setattr(req, field, True)
            self.assertIsNone(self.cache.lookup(req), field)

    def test_rejects_model_that_suppresses_tokens_after_projection(self):
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", disable_overlap_schedule=True)
        )
        scheduler = Mock(
            is_generation=True,
            disaggregation_mode=DisaggregationMode.NULL,
            disable_radix_cache=False,
            enable_lora=False,
            uocr_runtime=None,
        )
        scheduler.spec_algorithm.is_none.return_value = True
        scheduler.model_config.is_encoder_decoder = False
        runner = scheduler.tp_worker.model_runner
        runner.forward_observer = None
        runner.sampling_observer = None
        runner.canary_manager = None
        model = runner.model
        model.suppress_token_ids = [42, 43]
        model.logits_processor.retain_final_hidden = False
        with envs.SGLANG_FINAL_HIDDEN_CACHE_ENTRIES.override(2):
            with self.assertRaisesRegex(ValueError, "suppress_token_ids"):
                Scheduler._init_final_hidden_cache(scheduler)
            self.assertFalse(model.logits_processor.retain_final_hidden)
            model.suppress_token_ids = []
            self.assertIsInstance(
                Scheduler._init_final_hidden_cache(scheduler), FinalHiddenCache
            )

    def test_hit_uses_head_and_no_kv(self):
        processor = Mock()
        processor._get_logits.side_effect = lambda h, head, *a, **kw: h @ head
        processor.project_cached_hidden = LogitsProcessor.project_cached_hidden.__get__(
            processor
        )
        model = SimpleNamespace(
            logits_processor=processor,
            lm_head=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        )
        scheduler = Mock(final_hidden_cache=self.cache)
        scheduler.tp_worker.model_runner.model = model
        req = request([1, 2])
        self.assertTrue(Scheduler._finish_final_hidden_hit(scheduler, req))
        self.assertEqual(list(req.output_ids), [2])
        self.assertTrue(req.finished())
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(req.cached_tokens, 2)
        scheduler.request_retirer.release.assert_called_once_with(req, checkpoint=False)
        scheduler.output_streamer.stream_output.assert_called_once_with([req], False)
        self.assertFalse(Scheduler._finish_final_hidden_hit(scheduler, request([9])))
        processor._get_logits.assert_called_once()


if __name__ == "__main__":
    unittest.main()
