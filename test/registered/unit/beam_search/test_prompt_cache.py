"""Exercise beam completion and radix insertion on CPU with synthetic logits."""

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.logits_capture import BeamLogitsCapture
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _DenseModelConfig:
    hf_config = SimpleNamespace()
    model_path = ""
    vocab_size = 32
    revision = None
    is_draft_model = False
    is_encoder_decoder = False


class TestBeamPromptCache(CustomTestCase):
    def test_only_clean_finishes_leave_a_reusable_prompt(self):
        with get_context().override_server_args(
            page_size=1,
            strip_thinking_cache=False,
            disaggregation_mode="null",
            pp_size=1,
            enable_hisparse=False,
            enable_hierarchical_cache=False,
            speculative_algorithm=None,
        ):
            for mode in ("finish", "opt_out", "discard", "abort", "disabled"):
                with self.subTest(mode=mode):
                    self._finish_and_probe(mode)

    def _finish_and_probe(self, mode):
        allocator = TokenToKVPoolAllocator(
            size=64, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
        pool = ReqToTokenPool(
            size=4, row_width=32, device="cpu", enable_memory_saver=False
        )
        tree = RadixCache(
            CacheInitParams(
                disable=mode == "disabled",
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
            )
        )
        coord = BeamCoordinator(
            model_config=_DenseModelConfig,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            dllm_enabled=False,
            max_req_len=32,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            tree_cache=tree,
            future_map=SimpleNamespace(stash=lambda *_: None),
        )
        coord._use_fast_vocab_selection = False
        prompt = array("q", [5, 6, 7])
        req = Req("leader", "", prompt, SamplingParams(beam_width=2, max_new_tokens=2))
        req.skip_radix_cache_insert = mode == "opt_out"
        recv = SimpleNamespace(
            session_params=None,
            return_logprob=False,
            return_hidden_states=False,
            return_sampling_mask=False,
            return_routed_experts=False,
        )
        self.assertIsNone(coord.validate_and_init(req, recv))
        req.init_next_round_input(tree)
        req.lock = tree.lock(req.last_node)
        row = coord._storage().acquire([req])[0]
        pool.write((row, slice(0, len(prompt))), allocator.alloc(len(prompt)))
        req.kv.set_row_len(len(prompt))

        # A prefill and one decode step share the prompt and own two suffix slots.
        logits = torch.arange(32, dtype=torch.float).view(1, -1)
        out = SimpleNamespace(
            beam=BeamLogitsCapture(leader_logits=logits, tail_logits=logits)
        )
        coord.select_leader_prefill(req, 0, out)
        coord.commit_prefill(req)
        group = req.beam_group
        pool.write((group.all_rows, len(prompt)), allocator.alloc(2).int())
        req.kv.allocate_decode(1)
        batch = SimpleNamespace(
            beam_tail=BeamTail(1, [BeamTailEntry(group, 0, 0, 1)]), forward_iter=1
        )
        coord.select_and_relay_decode(batch, out)
        self.assertTrue(req.skip_radix_cache_insert)
        if mode == "abort":
            req.request_finish(FINISH_ABORT())
        elif mode == "discard":
            req.request_discard(FINISH_ABORT())
        coord.commit_decode([req], 1)
        release_kv_cache(req, tree, checkpoint=True)

        # Include the winning token and a lookahead token to expose any cached suffix.
        probe = Req("probe", "", prompt + array("q", [31, 1]), SamplingParams())
        probe.init_next_round_input(tree)
        expected = len(prompt) if mode == "finish" else 0
        self.assertEqual(probe.prefix_len, expected)
        self.assertEqual(tree.evictable_size(), expected)
        self.assertEqual(allocator.available_size() + expected, allocator.size)
        self.assertEqual(pool.available_size(), pool.size)
        tree.evict(EvictParams(num_tokens=allocator.size))
        self.assertEqual(allocator.available_size(), allocator.size)


if __name__ == "__main__":
    unittest.main()
