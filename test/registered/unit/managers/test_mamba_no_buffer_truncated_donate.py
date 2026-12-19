import unittest
from array import array
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import KeyedReqList, ListKind
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.scheduler_test_utils import release_only_retirer

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _make_processor(
    supports_mamba: bool = True, request_retirer=None
) -> SchedulerBatchResultProcessor:
    metrics_reporter = MagicMock()
    metrics_reporter.num_generated_tokens = 0
    metrics_reporter.forward_ct_decode = 0
    tree_cache = SimpleNamespace(
        supports_mamba=lambda: supports_mamba,
        request_mamba_only=False,
        page_size=1,
        lease_checkpoint_state_slots=lambda reqs: nullcontext(),
    )
    return SchedulerBatchResultProcessor(
        is_generation=True,
        model_config=SimpleNamespace(
            think_end_ids=None, self_opened_think_start_ids=None
        ),
        token_to_kv_pool_allocator=MagicMock(),
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        beam_coordinator=MagicMock(),
        request_retirer=(
            request_retirer
            if request_retirer is not None
            else release_only_retirer(tree_cache=tree_cache)
        ),
        req_to_token_pool=None,
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=metrics_reporter,
        draft_worker=None,
        model_worker=MagicMock(),
        logprob_result_processor=None,
        output_streamer=MagicMock(),
        abort_request=lambda *args, **kwargs: None,
        still_in_batch=lambda req: True,
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
    )


def _make_req(
    prompt_len: int = 8,
    committed_len: int = 16,
    reasoning_tokens: int = 4,
    extra_buffer: bool = False,
) -> Req:
    sampling_params = SamplingParams(max_new_tokens=32)
    sampling_params.normalize(None)
    req = Req(
        rid="req-57563",
        origin_input_text="",
        origin_input_ids=array("q", range(1, prompt_len + 1)),
        sampling_params=sampling_params,
        vocab_size=128,
    )
    req.output_ids.extend(range(100, 100 + max(0, committed_len - prompt_len)))
    req.reasoning_tokens = reasoning_tokens
    req.kv.kv_committed_len = committed_len
    req.kv.mamba_pool_idx = torch.tensor(3, dtype=torch.int64)
    if extra_buffer:
        req.kv.mamba_ping_pong_track_buffer = torch.tensor([5, -1], dtype=torch.int64)
    else:
        req.kv.mamba_ping_pong_track_buffer = None
    return req


class TestMambaNoBufferTruncatedDonate(unittest.TestCase):
    def test_no_buffer_strip_thinking_cache_rejects_truncated_non_spec_req(self):
        """Regression for #57563: non-speculative no_buffer + strip_thinking_cache
        must not donate post-generation live state under a truncated prompt key."""
        processor = _make_processor(supports_mamba=True)
        req = _make_req(prompt_len=8, committed_len=16, reasoning_tokens=8)
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor([99]),
            num_correct_drafts_per_req_cpu=None,
        )
        with get_context().override_server_args(strip_thinking_cache=True):
            self.assertEqual(req.owned_kv_len(), 8)
            self.assertFalse(processor._mamba_can_cache_finished_req(req, result, 0))

    def test_no_buffer_prompt_only_pd_rejects_truncated_non_spec_req(self):
        processor = _make_processor(supports_mamba=True)
        req = _make_req(prompt_len=8, committed_len=14, reasoning_tokens=0)
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor([99]),
            num_correct_drafts_per_req_cpu=None,
        )
        with get_context().override_server_args(
            disaggregation_decode_radix_cache_prompt_only=True
        ):
            self.assertEqual(req.owned_kv_len(), 8)
            self.assertFalse(processor._mamba_can_cache_finished_req(req, result, 0))

    def test_no_buffer_untruncated_and_extra_buffer_allowed(self):
        processor = _make_processor(supports_mamba=True)
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor([99]),
            num_correct_drafts_per_req_cpu=None,
        )
        req_untruncated = _make_req(prompt_len=8, committed_len=8, reasoning_tokens=1)
        req_extra = _make_req(
            prompt_len=8, committed_len=16, reasoning_tokens=8, extra_buffer=True
        )
        with get_context().override_server_args(strip_thinking_cache=True):
            self.assertTrue(
                processor._mamba_can_cache_finished_req(req_untruncated, result, 0)
            )
            self.assertTrue(
                processor._mamba_can_cache_finished_req(req_extra, result, 0)
            )

    def test_mixed_prefill_finish_sets_skip_radix_cache_insert(self):
        """A decoding request finishing inside process_batch_result_prefill must
        also honor _mamba_can_cache_finished_req."""
        released = []
        processor = _make_processor(
            supports_mamba=True,
            request_retirer=SimpleNamespace(
                release=lambda r, *, checkpoint: released.append(
                    (r.rid, r.skip_radix_cache_insert, checkpoint)
                )
            ),
        )
        req = _make_req(prompt_len=8, committed_len=15, reasoning_tokens=7)
        req.sampling_params.max_new_tokens = len(req.output_ids) + 1
        batch = ScheduleBatch(
            reqs=[req],
            forward_mode=ForwardMode.MIXED,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            token_to_kv_pool_allocator=MagicMock(),
        )
        batch.decoding_reqs = [req]
        batch.prefix_lens = [15]
        batch.extend_lens = [1]
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor([42]),
            num_correct_drafts_per_req_cpu=None,
        )
        with get_context().override_server_args(strip_thinking_cache=True):
            processor.process_batch_result_prefill(batch, result)
        self.assertTrue(req.finished())
        self.assertTrue(req.skip_radix_cache_insert)
        self.assertEqual(released, [(req.rid, True, True)])

    def test_mamba_component_refuses_truncated_no_buffer_donate_and_releases(self):
        """Cache-boundary guard: MambaComponent.prepare_for_caching_req must
        never donate live no_buffer state under a key shorter than kv_committed_len,
        and cleanup must release the slot without leaking."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        released_reqs = []
        settled_slots = []

        class _FakeStorage:
            def quantizes_checkpoints(self, sub_pool):
                return False

            def settle_replay(self, *, sub_pool, slot):
                settled_slots.append(int(slot.item()))
                return 0

            def release_state(self, sub_pool, req, keep=None):
                released_reqs.append(req.rid)

        comp = MambaComponent.__new__(MambaComponent)
        comp.cache = SimpleNamespace(enable_mamba_extra_buffer=False)
        comp.host_only_checkpoint = False
        comp._state = lambda: (_FakeStorage(), "mamba")

        # Truncated finish (token_ids_len=8 < kv_committed_len=16): must return 0
        # and leave insert_params.mamba_value unset.
        req_trunc = _make_req(prompt_len=8, committed_len=16, reasoning_tokens=8)
        req_trunc.kv.mamba_pool_idx = torch.tensor(7, dtype=torch.int64, device=device)
        params_trunc = InsertParams()
        cache_len = comp.prepare_for_caching_req(
            req=req_trunc,
            insert_params=params_trunc,
            token_ids_len=8,
            is_finished=True,
        )
        self.assertEqual(cache_len, 0)
        self.assertIsNone(params_trunc.mamba_value)
        self.assertEqual(settled_slots, [7])
        comp.cleanup_after_caching_req(
            req_trunc, is_finished=True, insert_result=None, insert_params=params_trunc
        )
        self.assertEqual(released_reqs, [req_trunc.rid])

        # Exact-length finish (token_ids_len == kv_committed_len == 16): normal donate.
        req_exact = _make_req(prompt_len=8, committed_len=16, reasoning_tokens=0)
        req_exact.kv.mamba_pool_idx = torch.tensor(9, dtype=torch.int64, device=device)
        params_exact = InsertParams()
        cache_len_exact = comp.prepare_for_caching_req(
            req=req_exact,
            insert_params=params_exact,
            token_ids_len=16,
            is_finished=True,
        )
        self.assertEqual(cache_len_exact, 16)
        self.assertIsNotNone(params_exact.mamba_value)
        self.assertEqual(int(params_exact.mamba_value.item()), 9)


if __name__ == "__main__":
    unittest.main()
