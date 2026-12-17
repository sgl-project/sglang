"""Tests dLLM KV reuse and committed-token boundaries."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

from sglang.srt.dllm.algorithm.joint_threshold import JointThreshold
from sglang.srt.dllm.algorithm.low_confidence import LowConfidence
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocation import alloc_for_extend
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeAllocator:
    state = None  # no recurrent state
    storage = None  # static pools

    def __init__(self, base=1000, page_size=1):
        self.base = base
        self.page_size = page_size
        self.alloc_calls = []
        self.extend_calls = []

    def available_size(self):
        return 1 << 30

    def get_extend_allocation_demand(
        self,
        prefix_lens_cpu,
        seq_lens_cpu,
        *,
        conservative_num_tokens,
        shard_size,
    ):
        return conservative_num_tokens

    def alloc(self, need_size):
        self.alloc_calls.append(need_size)
        return torch.arange(self.base, self.base + need_size, dtype=torch.int64)

    def alloc_extend(
        self,
        prefix_lens,
        prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        last_loc,
        extend_num_tokens,
        **kwargs,
    ):
        self.extend_calls.append(
            {
                "extend_num_tokens": extend_num_tokens,
                "seq_lens_cpu": seq_lens_cpu.tolist(),
            }
        )
        return torch.arange(self.base, self.base + extend_num_tokens, dtype=torch.int64)


class _FakeTreeCache:
    def __init__(self, allocator, req_to_token_pool=None):
        self.page_size = allocator.page_size
        self.token_to_kv_pool_allocator = allocator
        self.req_to_token_pool = req_to_token_pool

    def supports_prefix_sharing(self):
        return False

    def maybe_hand_to_session(self, req):
        pass

    def prefix_device_indices(self, req):
        return req.tree_prefix


def _make_req(rid, prefix, block_size, *, req_pool_idx=None, reuse=False):
    return SimpleNamespace(
        rid=rid,
        tree_prefix=torch.tensor(prefix, dtype=torch.int32),
        prefix_len=len(prefix),
        dllm_incomplete_ids=array("q", range(block_size)) if reuse else array("q"),
        kv=ReqKvInfo(
            req_pool_idx=req_pool_idx,
            kv_committed_len=len(prefix) if req_pool_idx is not None else 0,
            kv_allocated_len=(
                len(prefix) + block_size if req_pool_idx is not None else 0
            ),
        ),
    )


def _remove_allocated_req_slots(pool, *reqs):
    for req in reqs:
        if req.kv.req_pool_idx in pool.free_slots:
            pool.free_slots.remove(req.kv.req_pool_idx)


def _make_batch(pool, allocator, reqs, extend_lens):
    seq_lens_cpu = torch.tensor(
        [req.prefix_len + extend_len for req, extend_len in zip(reqs, extend_lens)],
        dtype=torch.int64,
    )
    return SimpleNamespace(
        device="cpu",
        reqs=reqs,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=allocator,
        tree_cache=_FakeTreeCache(allocator),
        hisparse_coordinator=None,
        prefix_lens=[req.prefix_len for req in reqs],
        extend_lens=extend_lens,
        seq_lens=seq_lens_cpu,
        seq_lens_cpu=seq_lens_cpu,
        extend_num_tokens=sum(extend_lens),
        maybe_evict_swa=lambda: None,
        is_dllm=lambda: True,
    )


def _seed_retained_block(pool, req, values):
    prefix_len = req.prefix_len
    pool.req_to_token[req.kv.req_pool_idx, :prefix_len] = req.tree_prefix
    pool.req_to_token[req.kv.req_pool_idx, prefix_len : prefix_len + len(values)] = (
        torch.tensor(values, dtype=torch.int32)
    )


class TestDllmFdfoKvReuse(unittest.TestCase):
    def setUp(self):
        self.block_size = 4
        self.pool = ReqToTokenPool(
            size=8, row_width=64, device="cpu", enable_memory_saver=False
        )
        override = get_context().override_server_args(
            attention_backend="torch_native", dcp_size=1
        )
        override.install()
        self.addCleanup(override.restore)

    def test_alloc_for_extend_mixed_reuse_allocates_only_fresh_and_writes_rows(self):
        allocator = _FakeAllocator(base=200)
        reused = _make_req(
            "reuse", [10, 11, 12, 13], self.block_size, req_pool_idx=1, reuse=True
        )
        fresh = _make_req("fresh", [20, 21, 22, 23], self.block_size)
        _remove_allocated_req_slots(self.pool, reused)
        _seed_retained_block(self.pool, reused, [100, 101, 102, 103])

        batch = _make_batch(self.pool, allocator, [reused, fresh], [4, 4])
        out, _, req_pool_indices_cpu = alloc_for_extend(batch)

        self.assertEqual(allocator.alloc_calls, [4])
        # Allocation order is not semantically meaningful (ReqToTokenPool.alloc
        # picks whichever free slot is cheapest to pop), so only pin the
        # reused row's index and that the fresh row got a different, real slot.
        self.assertEqual(req_pool_indices_cpu[0].item(), 1)
        fresh_idx = req_pool_indices_cpu[1].item()
        self.assertNotEqual(fresh_idx, 1)
        self.assertEqual(out.tolist(), [100, 101, 102, 103, 200, 201, 202, 203])
        self.assertEqual(self.pool.req_to_token[1, 4:8].tolist(), [100, 101, 102, 103])
        self.assertEqual(
            self.pool.req_to_token[fresh_idx, 4:8].tolist(), [200, 201, 202, 203]
        )
        self.assertEqual(reused.kv.kv_allocated_len, 8)
        self.assertEqual(fresh.kv.kv_allocated_len, 8)

    def test_alloc_for_extend_all_reuse_allocates_nothing(self):
        allocator = _FakeAllocator(base=900)
        req0 = _make_req(
            "r0", [1, 2, 3, 4], self.block_size, req_pool_idx=1, reuse=True
        )
        req1 = _make_req(
            "r1", [5, 6, 7, 8], self.block_size, req_pool_idx=2, reuse=True
        )
        _remove_allocated_req_slots(self.pool, req0, req1)
        _seed_retained_block(self.pool, req0, [300, 301, 302, 303])
        _seed_retained_block(self.pool, req1, [400, 401, 402, 403])

        batch = _make_batch(self.pool, allocator, [req0, req1], [4, 4])
        out, _, req_pool_indices_cpu = alloc_for_extend(batch)

        self.assertEqual(allocator.alloc_calls, [])
        self.assertEqual(req_pool_indices_cpu.tolist(), [1, 2])
        self.assertEqual(out.tolist(), [300, 301, 302, 303, 400, 401, 402, 403])

    def test_alloc_for_extend_paged_mixed_reuse_skips_reused_rows(self):
        allocator = _FakeAllocator(base=500, page_size=4)
        reused = _make_req(
            "reuse", [10, 11, 12, 13], self.block_size, req_pool_idx=1, reuse=True
        )
        fresh = _make_req("fresh", [20, 21, 22, 23], self.block_size)
        _remove_allocated_req_slots(self.pool, reused)
        _seed_retained_block(self.pool, reused, [100, 101, 102, 103])

        batch = _make_batch(self.pool, allocator, [reused, fresh], [4, 4])
        out, _, req_pool_indices_cpu = alloc_for_extend(batch)

        # See test_alloc_for_extend_mixed_reuse_allocates_only_fresh_and_writes_rows:
        # allocation order is not semantically meaningful.
        self.assertEqual(req_pool_indices_cpu[0].item(), 1)
        self.assertNotEqual(req_pool_indices_cpu[1].item(), 1)
        self.assertEqual(out.tolist(), [100, 101, 102, 103, 500, 501, 502, 503])
        self.assertEqual(
            allocator.extend_calls,
            [{"extend_num_tokens": 4, "seq_lens_cpu": [4, 8]}],
        )

    def test_alloc_for_extend_rejects_partial_retained_block_reuse(self):
        allocator = _FakeAllocator(base=700)
        reused = _make_req(
            "reuse", [10, 11, 12, 13], self.block_size, req_pool_idx=1, reuse=True
        )
        _remove_allocated_req_slots(self.pool, reused)
        _seed_retained_block(self.pool, reused, [100, 101, 102, 103])

        batch = _make_batch(self.pool, allocator, [reused], [2])
        with self.assertRaisesRegex(RuntimeError, "full block"):
            alloc_for_extend(batch)


class TestDllmFdfoResolvedBlockKeepsRow(unittest.TestCase):
    def test_resolved_block_keeps_row_until_next_block(self):
        """A resolved FDFO block used to hand its row back to the pool while the
        request kept running. An abort before the next block then skipped
        release_kv_cache (it only runs for row holders), leaking the request's
        tree lock and any KV the tree does not own."""
        pool = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        req = SimpleNamespace(
            dllm_incomplete_ids=array("q"),
            is_dllm_prefill=lambda: False,
            kv=ReqKvInfo(kv_allocated_len=8, kv_committed_len=8),
        )
        pool.alloc([req])
        row = req.kv.req_pool_idx
        scheduler = SimpleNamespace(
            dllm_config=SimpleNamespace(
                first_done_first_out_mode=True,
                requires_separate_context_encoding=False,
            ),
            req_to_token_pool=pool,
            stash_chunked_request=Mock(),
        )

        SchedulerDllmMixin.finish_dllm_forward(scheduler, req)

        scheduler.stash_chunked_request.assert_called_once_with(req)
        self.assertTrue(req.kv.holds_kv)
        self.assertEqual(req.kv.req_pool_idx, row)
        self.assertNotIn(row, pool.free_slots)


class TestCausalPrefixAcceptance(unittest.TestCase):
    def test_accepted_prefix_is_emitted_and_only_rejected_kv_pages_are_freed(self):
        cases = ((1, False), (2, False), (3, False), (4, False), (2, True))
        for accepted, finishes in cases:
            with self.subTest(accepted=accepted, finishes=finishes):
                config = DllmConfig(
                    algorithm="NemotronLinearSpec",
                    algorithm_config={},
                    block_size=4,
                    mask_id=0,
                    max_running_requests=1,
                    first_done_first_out_mode=True,
                    requires_separate_context_encoding=True,
                    retains_causal_prefix=True,
                )
                req = Req(
                    rid="prefix",
                    origin_input_text="",
                    origin_input_ids=array("q", range(10)),
                    sampling_params=SamplingParams(
                        temperature=0, max_new_tokens=accepted if finishes else 64
                    ),
                    dllm_config=config,
                    vocab_size=64,
                )
                req.full_untruncated_fill_ids = array("q", range(10)) + array(
                    "q", [0] * 4
                )
                req.extend_end = 14
                req.sampling_params.normalize(None)
                req.dllm_phase = DllmReqPhase.STAGING_DECODE
                req.kv = ReqKvInfo(
                    req_pool_idx=1, kv_allocated_len=14, kv_committed_len=14
                )
                scheduler = SchedulerDllmMixin()
                scheduler.dllm_config = config
                scheduler.stash_chunked_request = Mock()
                scheduler.metrics_reporter = SimpleNamespace(
                    num_generated_tokens=0, report_prefill_stats=Mock()
                )
                scheduler.model_config = SimpleNamespace(context_len=128)
                output = Mock()
                scheduler.output_streamer = SimpleNamespace(stream_output=output.stream)
                scheduler.request_retirer = SimpleNamespace(release=output.release)
                scheduler.token_to_kv_pool_allocator = SimpleNamespace(
                    page_size=4,
                    free_segment=Mock(),
                    free_group_begin=Mock(),
                    free_group_end=Mock(),
                )
                table = torch.arange(64).view(4, 16)
                scheduler.req_to_token_pool = SimpleNamespace(req_to_token=table)
                state = {"seed": 7, "started": False, "steps": 0}
                batch = SimpleNamespace(
                    reqs=[req],
                    batch_size=lambda: 1,
                    forward_mode=ForwardMode.DLLM_EXTEND,
                    return_logprob=False,
                    prefill_stats=None,
                    dp_cooperation_info=None,
                )
                result = SimpleNamespace(
                    copy_done=None,
                    next_token_ids=[[1, 2, 3, 4]],
                    accept_length_per_req_cpu=[accepted],
                    dllm_algo_state=[state],
                    can_run_cuda_graph=False,
                )
                with get_context().override_server_args(disable_overlap_schedule=True):
                    scheduler.process_batch_result_dllm(batch, result)
                self.assertEqual(list(req.output_ids), [1, 2, 3, 4][:accepted])
                self.assertEqual(len(req.full_untruncated_fill_ids), 10 + accepted)
                self.assertEqual(req.extend_end, 10 + accepted)
                self.assertIs(req.dllm_algo_state, state)
                if finishes:
                    self.assertEqual(
                        output.mock_calls,
                        [
                            call.stream(batch.reqs, False),
                            call.release(req, checkpoint=False),
                        ],
                    )
                    continue
                output.release.assert_not_called()
                scheduler.finish_dllm_forward(req)
                self.assertEqual(req.kv.kv_committed_len, 10 + accepted)
                self.assertEqual(req.kv.req_pool_idx, 1)
                free = scheduler.token_to_kv_pool_allocator.free_segment
                if accepted in (1, 2):
                    free.assert_called_once()
                    torch.testing.assert_close(free.call_args.args[0], table[1, 12:14])
                    self.assertEqual(free.call_args.kwargs["start_pos"], 12)
                else:
                    free.assert_not_called()


class TestDllmCommittedTokens(unittest.TestCase):
    @staticmethod
    def make_req(prompt, output=()):
        req = Req(
            rid="committed-tokens",
            origin_input_text="",
            origin_input_ids=array("q", prompt),
            sampling_params=SamplingParams(max_new_tokens=16, temperature=0),
            vocab_size=128,
            dllm_config=DllmConfig("LowConfidence", {}, 4, 99, 4),
        )
        req.output_ids.extend(output)
        return req

    def test_cache_lookup_stops_before_partial_prompt_and_synthetic_masks(self):
        # A different request legitimately cached these literal mask IDs. Only
        # the first complete block belongs to this request's committed prefix.
        cache = RadixCache.create_simulated(page_size=4)
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 3, 4, 5, 99, 99, 99])),
                value=torch.arange(8),
            )
        )
        req = self.make_req([1, 2, 3, 4, 5])
        req.init_next_round_input(cache)
        self.assertEqual(req.prefix_len, 4)
        self.assertEqual(req.dllm_block_offset, 4)
        self.assertFalse(req.is_dllm_prefill())
        self.assertFalse(req.dllm_has_literal_mask)
        self.assertEqual(list(req.full_untruncated_fill_ids[4:8]), [5, 99, 99, 99])

    def test_retraction_reencodes_committed_outputs_before_denoising(self):
        req = self.make_req([1, 99, 2], [7, 99, 8, 9, 10])
        req.reset_for_retract()
        req.init_next_round_input()
        self.assertEqual(list(req.output_ids), [7, 99, 8, 9, 10])
        self.assertTrue(req.dllm_has_literal_mask)
        self.assertTrue(req.is_dllm_prefill())
        # The second complete block consists of already-emitted output tokens.
        req.prefix_len = 4
        req.determine_dllm_phase()
        self.assertTrue(req.is_dllm_prefill())
        req.prefix_len = 8
        req.determine_dllm_phase()
        self.assertFalse(req.is_dllm_prefill())

    def test_repeated_denoise_passes_do_not_subtract_cache_hits(self):
        req = self.make_req([1, 2, 3, 4, 5])
        req._init_fill_ids_for_dllm()
        req.prefix_len = 4
        req.extend_end = 8
        req.already_computed = 8
        req.cached_tokens = 4
        req._cache_breakdown_computed = True
        batch = ScheduleBatch(
            reqs=[req],
            device="cpu",
            dllm_config=req.dllm_config,
            model_config=SimpleNamespace(is_encoder_decoder=False, vocab_size=128),
        )
        execution = SimpleNamespace(
            features=SimpleNamespace(enable_encoder_swa_bounded_replay=False),
            mamba=SimpleNamespace(enable_mamba_extra_buffer=False),
        )
        # Allocation is a collaborator; exercise the scheduler's
        # real cache accounting on two revisits of the same fixed-size block.
        with (
            patch(
                "sglang.srt.managers.schedule_batch.get_exec", return_value=execution
            ),
            patch(
                "sglang.srt.managers.schedule_batch.alloc_for_extend",
                return_value=(torch.arange(4), torch.tensor([0]), torch.tensor([0])),
            ),
        ):
            for _ in range(2):
                batch.prepare_for_extend()
                self.assertEqual(req.cached_tokens, 4)

    def test_literal_prompt_masks_are_preserved_and_not_emitted(self):
        class Runner:
            def forward(self, batch, **kwargs):
                logits = torch.zeros(4, 16)
                logits[:, 7] = 20
                return SimpleNamespace(
                    logits_output=SimpleNamespace(full_logits=logits),
                    can_run_graph=False,
                )

        for cls, vectorized in (
            (LowConfidence, False),
            (JointThreshold, False),
            (JointThreshold, True),
        ):
            for fdfo in (False, True):
                with self.subTest(
                    algorithm=cls.__name__, vectorized=vectorized, fdfo=fdfo
                ):
                    algorithm = cls(
                        DllmConfig(
                            cls.__name__,
                            {"vectorized_decoding": vectorized},
                            4,
                            15,
                            1,
                            fdfo,
                        )
                    )
                    batch = SimpleNamespace(
                        batch_size=1,
                        input_ids=torch.tensor([15, 2, 15, 15]),
                        dllm_prompt_mask=torch.tensor([[True, True, False, False]]),
                    )
                    states = None
                    for _ in range(32):
                        _, output, accepted, states, _ = algorithm.run(
                            Runner(), batch, states
                        )
                        self.assertEqual(batch.input_ids[:2].tolist(), [15, 2])
                        if not fdfo or accepted == [4]:
                            break
                    else:
                        self.fail("denoising did not finish")
                    self.assertEqual(batch.input_ids.tolist(), [15, 2, 7, 7])
                    if not fdfo:
                        self.assertEqual(output[0].tolist(), [7, 7])


if __name__ == "__main__":
    unittest.main()
