"""Exercise a real GaaD worker on CPU with scripted target logits."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import xgrammar as xg

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import gaad_worker, ngram_worker, spec_utils
from sglang.srt.speculative.gaad_worker import GaaDWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

AB = 256
VOCAB = [bytes([k]) for k in range(256)] + [b"ab"]
WIDTH = 6


class TestGaaDWorker(CustomTestCase):
    def setUp(self):
        self.compiler = xg.GrammarCompiler(
            xg.TokenizerInfo(VOCAB, stop_token_ids=127), max_threads=1
        )
        self.target = MagicMock()
        runner = self.target.model_runner
        runner.max_running_requests = 4
        runner.sampling_pipeline = SamplingPipeline(sampler=MagicMock(), watermark=None)
        self.target.get_memory_pool.return_value = (None, None, None)
        spec = NS(
            speculative_num_steps=WIDTH - 1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=WIDTH,
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
        )
        self.enterContext(
            patch.object(ngram_worker, "get_schedule", return_value=NS(page_size=1))
        )
        self.enterContext(
            patch.object(ngram_worker, "get_device", return_value=NS(device="cpu"))
        )
        self.enterContext(patch.object(ngram_worker, "get_spec", return_value=spec))
        self.enterContext(
            patch("sglang.srt.speculative.eagle_utils.get_spec", return_value=spec)
        )
        self.enterContext(patch.object(ngram_worker, "set_time_batch"))
        self.enterContext(patch.object(ngram_worker, "prepare_mamba_track_for_verify"))
        self.enterContext(patch.object(spec_utils, "mambaish_config", return_value={}))
        pool = runner.token_to_kv_pool.layer_router.part_view.return_value
        pool.verify_scratch_by_request_unit = False
        pool.replayssm_spec_fold = False
        pool.replayssm_is_mamba2 = False
        pool.replayssm_cache_base = None
        self.update = runner.attn_backend.update_mamba_state_after_mtp_verify
        args = ServerArgs(
            model_path="dummy", device="cpu", speculative_algorithm="GAAD"
        )
        worker = SpeculativeAlgorithm.GAAD.create_worker(args)
        self.assertIs(worker, GaaDWorker)
        self.worker = worker(args, 0, 0, self.target)
        self.worker.alloc_memory_pool()
        self.assertIsNone(self.worker.draft_worker)
        self.assertFalse(hasattr(self.worker, "ngram_corpus"))

    def grammar(self, regex="zabcdef[xy]"):
        ctx = self.compiler.compile_regex(regex)
        g = XGrammarGrammar(xg.GrammarMatcher(ctx), len(VOCAB), ctx, 127)
        g.accept_token(ord("z"))
        return g

    def batch(self, grammars):
        bs = len(grammars)
        info = SamplingBatchInfo.greedy(bs, vocab_size=len(VOCAB), device="cpu")
        info.grammars = grammars if any(grammars) else None
        info.facts = SamplingFacts(
            all_greedy=True, any_greedy=True, grammar=any(grammars)
        )
        seq = torch.arange(9, 9 - bs, -1)
        return NS(
            reqs=[
                NS(output_ids=[ord("z")], sampling_params=NS(max_new_tokens=32))
                for _ in grammars
            ],
            req_pool_indices=torch.arange(bs - 1, -1, -1),
            seq_lens=seq,
            seq_lens_cpu=seq,
            req_to_token_pool=NS(
                req_to_token=torch.arange(128, dtype=torch.int32).reshape(4, 32)
            ),
            forward_mode=ForwardMode.DECODE,
            device="cpu",
            sampling_info=info,
            return_logprob=False,
            return_hidden_states=False,
            spec_info=None,
            out_cache_loc=None,
            input_ids=None,
            mamba_track_indices=None,
            hisparse_coordinator=None,
            beam_tail=None,
        )

    def test_row_budget_reorder_and_padding(self):
        g = self.grammar()
        batch = self.batch([g, self.grammar("z[xy]")])
        batch.reqs[0].sampling_params.max_new_tokens = 4
        toks, mask = self.worker._prepare_draft_tokens(batch)
        self.assertEqual(toks.reshape(2, 3).tolist(), [[122, AB, 99], [122, 0, 0]])
        nxt, sibling = ngram_worker._derive_tree_links(mask, 2, 3)
        self.assertEqual(nxt.tolist(), [[1, 2, -1], [-1] * 3])
        self.assertTrue(sibling.eq(-1).all())
        batch.reqs.reverse()
        batch.sampling_info.grammars.reverse()
        batch.reqs[0].output_ids = [80]
        toks, mask = self.worker._prepare_draft_tokens(batch)
        self.assertEqual(toks.reshape(2, 3)[:, 0].tolist(), [80, 122])
        self.assertEqual(toks[4], AB)
        # One output token left: it belongs to the target's bonus.
        batch.reqs[1].sampling_params.max_new_tokens = 2
        self.assertEqual(
            self.worker._prepare_draft_tokens(batch)[0].tolist(), [80, 122]
        )
        self.assertEqual(g.accepted_tokens, [122])

    def test_unknown_cuda_backend_uses_fixed_width(self):
        self.worker.device = "cuda"  # Only host planning runs here.
        batch = self.batch([None, self.grammar("z[xy]")])
        tokens, mask = self.worker._prepare_draft_tokens(batch)
        self.assertEqual(tokens.size, 2 * WIDTH)
        nxt, _ = ngram_worker._derive_tree_links(mask, 2, WIDTH)
        self.assertTrue(nxt.eq(-1).all())

    def test_mixed_batch_resumes_after_plain_request_leaves(self):
        g = self.grammar()
        mixed = self.batch([None, g])
        with patch.object(gaad_worker, "plan_grammar_draft") as plan:
            tokens, mask = self.worker._prepare_draft_tokens(mixed)
            plan.assert_not_called()
        self.assertEqual(tokens.tolist(), [122, 122])
        self.assertIsNone(mask)
        tokens, _ = self.worker._prepare_draft_tokens(self.batch([g]))
        self.assertEqual(tokens.tolist(), [122, AB, *b"cdef"])

    def test_cuda_mixed_drafts_keep_plain_rows_unreachable(self):
        self.worker.device = "cuda"
        self.worker._cuda_dynamic_width = True
        batch = self.batch([None, self.grammar("zabc[xy]"), None])
        tokens, mask = self.worker._prepare_draft_tokens(batch)
        self.assertEqual(tokens.tolist(), [122, 0, 0, 122, AB, 99, 122, 0, 0])
        children, siblings = ngram_worker._derive_tree_links(mask, 3, 3)
        self.assertEqual(children.tolist(), [[-1] * 3, [1, 2, -1], [-1] * 3])
        self.assertTrue(siblings.eq(-1).all())
        no_jump = self.batch([None, self.grammar("z[xy]")])
        _, mask = self.worker._prepare_draft_tokens(no_jump)
        self.assertIsNone(mask)

    def test_mixed_verify_budget_counts_roots_and_excludes_pure_grammar(self):
        self.worker.device = "cuda"
        self.worker._cuda_dynamic_width = True
        self.target.model_runner.decode_cuda_graph_runner = NS(gaad_causal_verify=True)
        mixed = self.batch([None, self.grammar()])
        mixed.return_logprob = True
        pure = self.batch([self.grammar(), self.grammar()])
        with patch.object(gaad_worker, "_MIXED_VERIFY_TOKEN_BUDGET", 7):
            tokens, mask = self.worker._prepare_draft_tokens(mixed)
            self.assertEqual(tokens.size, 6)
            self.assertEqual(mask.size, 18)
            self.assertGreater(self.worker._prepare_draft_tokens(pure)[0].size, 7)
        with patch.object(gaad_worker, "_MIXED_VERIFY_TOKEN_BUDGET", 1):
            tokens, mask = self.worker._prepare_draft_tokens(mixed)
            self.assertEqual(tokens.size, 2)
            self.assertIsNone(mask)

    def test_packed_mixed_budget_preserves_chains_inside_short_graph_grid(self):
        self.worker.device = "cuda"
        self.worker._cuda_dynamic_width = True
        runner = self.target.model_runner
        runner.decode_cuda_graph_runner = NS(gaad_causal_verify=True)
        runner.model_config.is_multimodal = False
        for bs, hidden, expected in [(32, False, WIDTH), (32, True, 4), (33, False, 3)]:
            batch = self.batch([self.grammar("zabcdefghij[xy]")] + [None] * (bs - 1))
            batch.return_hidden_states = hidden
            tokens, mask = self.worker._prepare_draft_tokens(batch)
            self.assertEqual(tokens.size, bs * expected)
            self.assertEqual(mask.size, bs * expected**2)

    def test_compact_graph_uses_original_kv_slots_and_restores_tree_logits(self):
        self.target.model_runner.decode_cuda_graph_runner = NS(gaad_causal_verify=True)
        self.target.model_runner.model_config.is_multimodal = False
        batch = self.batch([None, self.grammar(), None, self.grammar()])
        batch.return_hidden_states = False
        tokens = batch.input_ids = torch.arange(16)
        slots = batch.out_cache_loc = torch.arange(100, 116)
        info = batch.spec_info = NS(draft_token_num=4, positions=tokens + 20)
        mask = np.eye(4, dtype=bool)[None].repeat(4, axis=0)
        mask[1] = np.tri(4, dtype=bool)
        mask[3, 1, 0] = True
        self.worker.staged_tree_parts = (mask, tokens.numpy())
        expected = torch.tensor([0, 4, 5, 6, 7, 8, 12, 13])

        def forward(packed, pp_proxy_tensors, is_verify):
            self.assertTrue(is_verify)
            self.assertEqual(packed.spec_info.draft_token_num, 2)
            self.assertEqual(
                packed.spec_info.gaad_query_offsets.tolist(), [0, 1, 5, 6, 8]
            )
            torch.testing.assert_close(packed.input_ids, expected)
            torch.testing.assert_close(packed.out_cache_loc, expected + 100)
            torch.testing.assert_close(packed.spec_info.positions, expected + 20)
            return NS(
                logits_output=LogitsProcessorOutput(next_token_logits=expected[:, None])
            )

        self.target.forward_batch_generation.side_effect = forward
        result = self.worker._forward_verify(batch, None)
        restored = result.logits_output.next_token_logits.view(-1)
        torch.testing.assert_close(restored[expected], expected)
        self.assertIs(batch.spec_info, info)
        self.assertIs(batch.input_ids, tokens)
        self.assertIs(batch.out_cache_loc, slots)
        self.assertEqual(info.draft_token_num, 4)
        self.assertFalse(hasattr(info, "gaad_query_offsets"))
        self.target.forward_batch_generation.side_effect = None
        for field in ("return_logprob", "return_hidden_states"):
            with patch.object(batch, field, True):
                self.worker._forward_verify(batch, None)
                self.assertIs(
                    self.target.forward_batch_generation.call_args.args[0], batch
                )

    def test_packed_rows_round_up_without_crossing_request_boundaries(self):
        rng = np.random.default_rng(42)
        for bs in (1, 3, 8, 17, 32):
            for width in range(2, 9):
                lengths = rng.integers(1, width + 1, bs)
                mask = np.arange(width)[None, :, None] < lengths[:, None, None]
                mask = mask & np.tri(width, dtype=bool)
                mask |= np.eye(width, dtype=bool)
                child, sibling = self.worker._host_tree_links(mask, bs, width)
                links = ngram_worker._derive_tree_links(mask, bs, width)
                torch.testing.assert_close(child, links[0])
                torch.testing.assert_close(sibling, links[1])
                plan = gaad_worker._pack_chains(mask, bs, width)
                if plan is None:
                    self.assertTrue(width == 2 or lengths.sum() > bs * (width - 1))
                    continue
                bucket, take, undo, ptr = plan
                self.assertEqual(take.size, bs * bucket)
                self.assertEqual(ptr[-1], take.size)
                self.assertTrue(np.all(np.diff(ptr) >= lengths))
                self.assertTrue(np.all(undo < take.size))
                for i, n in enumerate(lengths):
                    row = take[ptr[i] : ptr[i + 1]]
                    self.assertTrue(np.all(row // width == i))
                    start = i * width
                    np.testing.assert_array_equal(
                        take[undo[start : start + n]], np.arange(start, start + n)
                    )

    def test_overlap_gathers_last_accepted_root_after_reorder_and_reuse(self):
        from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
        from sglang.srt.speculative.ngram_info import NgramVerifyInput

        batch = self.batch([None, None])
        relay = FutureMap(
            device=torch.device("cpu"),
            spec_algo=SpeculativeAlgorithm.GAAD,
            req_to_token_pool=batch.req_to_token_pool,
        )
        prev = NgramVerifyInput(
            draft_token_num=WIDTH,
            future_indices=torch.tensor([3, 1]),
            new_seq_lens=batch.seq_lens,
            accept_tokens=torch.tensor(
                [11, 12, 0, 0, 0, 0, 21, 22, 23, 0, 0, 0], dtype=torch.int32
            ),
            accept_lens=torch.tensor([2, 3], dtype=torch.int32),
        )
        relay.stash(prev.future_indices, RelayPayload.from_ngram(prev))
        batch.spec_info = prev
        prev.future_indices = torch.tensor([1, 3])
        relay._resolve_spec_extras(batch)
        tokens, _ = self.worker._prepare_draft_tokens(batch)
        dst = torch.empty(2, dtype=torch.long)
        self.worker._stage_draft_tokens(batch, tokens, dst)
        self.assertEqual(dst.tolist(), [23, 12])

        # Reuse the first request slot after a one-token prefill result.
        relay.stash(
            torch.tensor([1]),
            RelayPayload(
                bonus_tokens=None,
                accept_tokens=torch.tensor([[87, 0, 0, 0, 0, 0]], dtype=torch.int32),
                accept_lens=torch.ones(1, dtype=torch.int32),
            ),
        )
        relay._resolve_spec_extras(batch)
        self.worker._stage_draft_tokens(batch, tokens, dst)
        self.assertEqual(dst.tolist(), [87, 12])

    def test_grammar_only_forces_early_retirement_when_present(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        batch = NS(has_grammar=False, spec_algorithm=SpeculativeAlgorithm.GAAD)
        self.assertFalse(ScheduleBatch.grammar_needs_sync(batch))
        batch.has_grammar = True
        self.assertTrue(ScheduleBatch.grammar_needs_sync(batch))

    def test_cuda_backend_selection(self):
        # Plan on the host without allocating any CUDA tensors.
        self.worker.device = "cuda"
        runner = self.worker.model_runner
        runner.model_config.is_encoder_decoder = False
        runner.use_mla_backend = runner.is_hybrid_swa = False
        batch = self.batch([self.grammar("zabc[xy]")])
        with (
            patch.object(gaad_worker, "mambaish_config", return_value=None) as hybrid,
            patch.object(
                gaad_worker, "get_parallel", return_value=NS(tp_size=1)
            ) as parallel,
        ):

            def check(backend, width):
                runner.decode_attention_backend_str = backend
                runner.prefill_attention_backend_str = backend
                self.worker.__dict__.pop("_cuda_dynamic_width", None)
                tokens, _ = self.worker._prepare_draft_tokens(batch)
                self.assertEqual(tokens.size, width)

            for name in ("fa3", "fa4", "flashinfer", "torch_native", "triton"):
                check(name, 3)
            check("trtllm_mha", WIDTH)
            runner.use_mla_backend = True
            check("flashinfer", WIDTH)
            runner.use_mla_backend = False
            hybrid.return_value = {}
            check("triton", WIDTH)
            hybrid.return_value = None
            parallel.return_value.tp_size = 2
            check("fa3", WIDTH)

    @unittest.skipUnless(ngram_worker._is_cpu, "requires CPU speculative kernels")
    def test_cuda_plain_decode_reuses_reserved_slots(self):
        batch = self.batch([None, self.grammar()])
        batch.return_logprob = True
        batch.spec_info = NS(draft_token_num=WIDTH)
        old_lens = batch.seq_lens
        self.target.forward_batch_generation.return_value = NS(
            logits_output=LogitsProcessorOutput(
                next_token_logits=torch.zeros(2, len(VOCAB)),
                next_token_logprobs=torch.tensor([-0.3, -0.5]),
            ),
            next_token_ids=torch.tensor([65, 97]),
            can_run_cuda_graph=False,
        )
        with patch.object(ngram_worker, "_is_cpu", False):
            result = self.worker.forward_batch_generation(batch)
        self.assertTrue(batch.forward_mode.is_decode())
        self.assertIsNone(batch.spec_info)
        self.assertEqual(batch.out_cache_loc.tolist(), [41, 8])
        self.assertEqual(old_lens.tolist(), [9, 8])
        self.assertEqual(batch.seq_lens_cpu.tolist(), [10, 9])
        self.assertEqual(batch.orig_seq_lens.tolist(), [10, 9])
        self.assertEqual(result.new_seq_lens.tolist(), [10, 9])
        self.assertEqual(result.next_draft_input.accept_tokens.numel(), 2 * WIDTH)
        self.assertEqual(result.logits_output.next_token_logprobs.shape, (2, 1))
        self.assertEqual(result.speculative_output_stride, 1)
        self.update.assert_not_called()

    @unittest.skipUnless(ngram_worker._is_cpu, "requires CPU speculative kernels")
    def test_compact_cuda_prefix_mask(self):
        batch = self.batch([self.grammar("zabc[xy]"), self.grammar("z[xy]")])
        batch.seq_lens = batch.seq_lens_cpu = torch.tensor([2, 5])
        with patch.object(ngram_worker, "_is_cpu", False):
            self.worker._prepare_for_speculative_decoding(batch)
        spec = batch.spec_info
        self.assertEqual(spec.draft_token_num, 3)
        self.assertEqual(spec.custom_mask.numel(), 39)
        left = spec.custom_mask[:15].view(3, 5)
        right = spec.custom_mask[15:].view(3, 8)
        self.assertTrue(left[:, :2].all() and right[:, :5].all())
        torch.testing.assert_close(
            left[:, 2:], torch.ones(3, 3, dtype=torch.bool).tril()
        )
        torch.testing.assert_close(right[:, 5:], torch.eye(3, dtype=torch.bool))

    def test_causal_verify_respects_backend_and_overlap_requirements(self):
        from sglang.srt.managers import overlap_utils

        target = NS(needs_cpu_seq_lens=False)
        overlap = NS(enable_two_batch_overlap=False)
        with (
            patch.object(overlap_utils, "get_exec", return_value=NS(overlap=overlap)),
            patch.object(
                overlap_utils, "get_spec", return_value=NS(speculative_algorithm="GAAD")
            ),
        ):
            needs_cpu = overlap_utils.decide_needs_cpu_seq_lens
            self.assertTrue(needs_cpu((target,)))
            self.assertFalse(needs_cpu((target,), causal_verify=True))
            with patch.object(
                overlap_utils,
                "get_spec",
                return_value=NS(speculative_algorithm="NGRAM"),
            ):
                self.assertTrue(needs_cpu((target,), causal_verify=True))
            target.needs_cpu_seq_lens = True
            self.assertTrue(needs_cpu((target,), causal_verify=True))
            target.needs_cpu_seq_lens = False
            overlap.enable_two_batch_overlap = True
            self.assertTrue(needs_cpu((target,), causal_verify=True))

    @unittest.skipUnless(ngram_worker._is_cpu, "requires CPU speculative kernels")
    def test_causal_verify_keeps_grammar_links_without_a_prefix_mask(self):
        self.target.model_runner.decode_cuda_graph_runner = NS(gaad_causal_verify=True)
        batch = self.batch([self.grammar("zabc[xy]"), self.grammar("z[xy]")])
        batch.seq_lens_cpu = None
        logits = torch.zeros(2, 3, len(VOCAB))
        logits[:, :, 0] = 99
        logits[0, 0, AB] = 50
        self.target.forward_batch_generation.return_value = NS(
            logits_output=LogitsProcessorOutput(next_token_logits=logits.flatten(0, 1)),
            can_run_cuda_graph=False,
        )
        with patch.object(ngram_worker, "_is_cpu", False):
            result = self.worker.forward_batch_generation(batch)
        self.assertIsNone(batch.spec_info.custom_mask)
        self.assertEqual(result.accept_lens.tolist(), [3, 1])
        self.assertEqual(result.new_seq_lens.tolist(), [12, 9])
        plain = self.batch([None])
        plain.seq_lens_cpu = None
        with patch.object(ngram_worker, "_is_cpu", False):
            self.worker._prepare_for_speculative_decoding(plain)
        self.assertIsNone(plain.seq_lens_cpu)
        self.assertEqual(plain.seq_lens.tolist(), [10])

    def test_graph_replay_requires_captured_width(self):
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner as graphs
        from sglang.srt.speculative.ngram_info import NgramVerifyInput

        graph = MagicMock()
        graph.model_runner.spec_algorithm = SpeculativeAlgorithm.GAAD
        graph.ragged_verify_mode = graph.disable_padding = False
        graph.is_encoder_decoder = graph.enable_two_batch_overlap = False
        graph.require_mlp_sync = graph.require_mlp_tp_gather = False
        graph.captured_req_width = WIDTH
        graph.max_bs = 4
        batch = NS(batch_size=2, beam=None, replace_embeds=None)
        with patch.object(graphs, "megakernel_can_run_graph", return_value=True):
            for width in (1, 3, WIDTH):
                batch.spec_info = (
                    NgramVerifyInput(draft_token_num=width, custom_mask=torch.ones(2))
                    if width > 1
                    else None
                )
                batch.input_ids = torch.zeros(2 * width, dtype=torch.long)
                self.assertEqual(
                    graphs.DecodeCudaGraphRunner.can_run_graph(graph, batch),
                    width == WIDTH,
                )

    def test_flash_attention_read_width(self):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.speculative.ngram_info import NgramVerifyInput

        backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
        backend.topk = 1
        backend.speculative_num_draft_tokens = WIDTH
        spec = NgramVerifyInput(draft_token_num=3, custom_mask=torch.ones(2))
        self.assertEqual(
            backend._spec_read_seq_len_delta(ForwardMode.TARGET_VERIFY, spec), 3
        )
        self.assertEqual(backend._spec_read_seq_len_delta(ForwardMode.DECODE, None), 0)
        self.assertEqual(backend.speculative_num_draft_tokens, WIDTH)

    def test_reasoning_and_sampling(self):
        wrapped = ReasonerGrammarObject(self.grammar(), think_end_ids=[63])
        wrapped.maybe_init_reasoning(True)
        batch = self.batch([wrapped])
        self.assertEqual(self.worker._prepare_draft_tokens(batch)[0].tolist(), [122])
        wrapped.maybe_init_reasoning(False)
        self.assertEqual(self.worker._prepare_draft_tokens(batch)[0][1], AB)
        batch.sampling_info.facts = SamplingFacts(grammar=True)
        self.assertEqual(self.worker._prepare_draft_tokens(batch)[0].tolist(), [122])

    def test_torch_native_verify_attention(self):
        batch = self.batch([self.grammar(), None])
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.spec_algorithm = SpeculativeAlgorithm.GAAD
        batch.encoder_lens = None
        runner = self.target.model_runner
        runner.req_to_token_pool = batch.req_to_token_pool
        router = runner.token_to_kv_pool.layer_router
        router.routes_to.return_value = False
        cache = router.read.return_value
        cache.key.return_value = torch.zeros(128, 1, 2)
        cache.value.return_value = (
            torch.arange(128).float()[:, None, None].expand(-1, 1, 2)
        )
        backend = TorchNativeAttnBackend(runner)
        layer = NS(
            tp_q_head_num=1,
            tp_k_head_num=1,
            qk_head_dim=2,
            v_head_dim=2,
            layer_id=0,
            scaling=1.0,
            is_cross_attention=False,
            sliding_window_size=None,
            attn_type=AttentionType.DECODER,
        )
        decode = self.enterContext(
            patch.object(
                backend,
                "_run_sdpa_forward_decode",
                wraps=backend._run_sdpa_forward_decode,
            )
        )
        for width in (WIDTH, 3, 1):
            batch.spec_info = NS(draft_token_num=width)
            backend.init_forward_metadata(batch)
            out = backend.forward_extend(
                torch.zeros(2 * width, 2), None, None, layer, batch, save_kv_cache=False
            )
            # Zero scores average the visible KV slots, including this query.
            steps = torch.arange(width)
            expected = torch.cat([32 + (9 + steps) / 2, (8 + steps) / 2])
            torch.testing.assert_close(out, expected[:, None].expand(-1, 2))
        decode.assert_called_once()
        batch.forward_mode = ForwardMode.EXTEND
        backend.init_forward_metadata(batch)
        self.assertIsNone(backend.forward_metadata)

    @unittest.skipUnless(ngram_worker._is_cpu, "requires CPU speculative kernels")
    def test_compact_output_and_fixed_relay(self):
        batch = self.batch(
            [self.grammar("zabc[xy]"), self.grammar("z[xy]"), self.grammar("zab[xy]")]
        )
        batch.return_logprob = True
        batch.top_logprobs_nums = [2] * 3
        batch.token_ids_logprobs = [None] * 3
        raw = torch.zeros(3, 3, len(VOCAB))
        raw[:, :, 0] = 99
        raw[0, 0, AB] = raw[2, 0, AB] = 50
        self.target.forward_batch_generation.return_value = NS(
            logits_output=LogitsProcessorOutput(next_token_logits=raw.flatten(0, 1)),
            can_run_cuda_graph=False,
        )
        result = self.worker.forward_batch_generation(batch)
        self.assertEqual(result.speculative_output_stride, 3)
        self.assertEqual(result.speculative_num_draft_tokens, WIDTH)
        self.assertEqual(result.accept_lens.tolist(), [3, 1, 2])
        self.assertEqual(result.new_seq_lens.tolist(), [12, 9, 9])
        self.assertEqual(result.next_token_ids.numel(), 9)
        self.assertEqual(result.logits_output.next_token_logprobs.shape, (3, 3))
        self.assertEqual(result.logits_output.next_token_top_logprobs_idx.shape, (9, 2))
        self.assertEqual(
            batch.spec_info.retrieve_index.tolist(), [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        )
        self.assertEqual(
            self.update.call_args.kwargs["last_correct_step_indices"].tolist(),
            [2, 0, 1],
        )
        relay = result.next_draft_input
        relay.filter_batch(torch.tensor([2, 0]))
        # Merge a single-root round into the compact round and reorder.
        self.target.forward_batch_generation.return_value = NS(
            logits_output=LogitsProcessorOutput(
                next_token_logits=torch.zeros(1, len(VOCAB))
            ),
            next_token_ids=torch.tensor([65], dtype=torch.int32),
            can_run_cuda_graph=False,
        )
        short = self.worker.forward_batch_generation(self.batch([None]))
        relay.merge_batch(short.next_draft_input)
        relay.filter_batch(torch.tensor([2, 0, 1]))
        self.assertEqual(relay.new_seq_lens.tolist(), [10, 9, 12])
        self.assertEqual(relay.accept_lens.tolist(), [1, 2, 3])
        rows = relay.accept_tokens.view(3, WIDTH)
        self.assertEqual(rows[0, 0].item(), 65)
        self.assertEqual(rows[1, :2].tolist(), [AB, 120])
        self.assertEqual(rows[2, :3].tolist(), [AB, 99, 120])

    @unittest.skipUnless(ngram_worker._is_cpu, "requires CPU speculative kernels")
    def test_reject_after_matching_prefix(self):
        grammar = self.grammar("zqabcd[xy]")
        batch = self.batch([grammar])
        raw = torch.zeros(5, len(VOCAB))  # root, q, ab, c, d
        raw[0, ord("q")] = raw[1, ord("a")] = 50
        self.target.forward_batch_generation.return_value = NS(
            logits_output=LogitsProcessorOutput(next_token_logits=raw),
            can_run_cuda_graph=False,
        )
        result = self.worker.forward_batch_generation(batch)
        self.assertEqual(batch.input_ids[:3].tolist(), [122, 113, AB])
        self.assertEqual(result.next_token_ids[:2].tolist(), list(b"qa"))
        self.assertEqual(result.accept_lens.tolist(), [2])
        self.assertEqual(result.new_seq_lens.tolist(), [11])
        self.assertEqual(
            self.update.call_args.kwargs["last_correct_step_indices"].tolist(), [1]
        )
        self.assertEqual(grammar.accepted_tokens, [122])

    @unittest.skipUnless(ngram_worker._is_cpu, "requires CPU speculative kernels")
    def test_commit_after_rejection(self):
        a, b = self.grammar(), self.grammar()
        batch = self.batch([a, b, self.grammar(r"z[\x00xy]")])
        raw = torch.zeros((3, WIDTH, len(VOCAB)))
        # Zero wins on the third row. It must not match the padding.
        raw[:, :, 0] = 99
        raw[0, 0, AB] = 50
        raw[1, 0, ord("a")] = 50
        self.target.forward_batch_generation.return_value = NS(
            logits_output=LogitsProcessorOutput(next_token_logits=raw.flatten(0, 1)),
            can_run_cuda_graph=False,
        )
        result = self.worker.forward_batch_generation(batch)
        self.assertEqual(result.accept_lens.tolist(), [6, 1, 1])
        self.assertEqual(result.new_seq_lens.tolist(), [15, 9, 8])
        self.assertEqual(
            self.update.call_args.kwargs["last_correct_step_indices"].tolist(),
            [5, 0, 0],
        )
        self.assertEqual(batch.out_cache_loc.view(3, WIDTH)[:, 0].tolist(), [73, 40, 7])
        self.assertEqual(a.accepted_tokens, [122])
        self.assertEqual(b.accepted_tokens, [122])
        predictions = result.next_token_ids.view(3, WIDTH)
        self.assertEqual(predictions[0].tolist(), [AB, *b"cdefx"])
        self.assertEqual(predictions[1:, 0].tolist(), [97, 0])
        # The target split 'ab'. Retry from 'a' at the rejected slot.
        b.accept_token(97)
        batch.reqs[1].output_ids.append(97)
        batch.seq_lens = result.new_seq_lens
        self.worker._prepare_for_speculative_decoding(batch)
        self.assertEqual(batch.input_ids.view(3, WIDTH)[1].tolist(), list(b"abcdef"))
        self.assertEqual(batch.out_cache_loc.view(3, WIDTH)[1, 0].item(), 41)

    @unittest.skipUnless(ngram_worker._is_cpu, "requires CPU speculative kernels")
    def test_cpu_root_only_uses_normal_sampling(self):
        batch = self.batch([None, self.grammar("z[xy]")])
        self.target.forward_batch_generation.return_value = NS(
            logits_output=LogitsProcessorOutput(
                next_token_logits=torch.zeros(2, len(VOCAB))
            ),
            next_token_ids=torch.tensor([65, 120]),
            can_run_cuda_graph=False,
        )
        with patch.object(
            ngram_worker, "reconstruct_indices_from_tree_mask_func"
        ) as rebuild:
            result = self.worker.forward_batch_generation(batch)
            rebuild.assert_not_called()
        self.assertIsNone(self.worker.staged_tree_parts)
        self.assertEqual(batch.spec_info.positions.tolist(), [9, 8])
        self.assertEqual(batch.spec_info.retrieve_index.tolist(), [[0], [1]])
        self.assertEqual(batch.out_cache_loc.tolist(), [41, 8])
        self.assertNotIn(
            "is_verify", self.target.forward_batch_generation.call_args.kwargs
        )
        self.assertEqual(result.new_seq_lens.tolist(), [10, 9])
        self.assertEqual(result.accept_lens.tolist(), [1, 1])
        self.assertEqual(result.speculative_output_stride, 1)
        self.assertEqual(result.next_token_ids.tolist(), [65, 120])
        self.assertEqual(batch.input_ids.tolist(), [122, 122])
        self.assertEqual(
            self.update.call_args.kwargs["last_correct_step_indices"].tolist(), [0, 0]
        )


if __name__ == "__main__":
    unittest.main()
