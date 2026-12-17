"""Exercise a real GaaD worker on CPU with scripted target logits."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import torch
import xgrammar as xg

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import gaad_planner, ngram_worker, spec_utils
from sglang.srt.speculative.gaad_worker import GaaDWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

AB = 256
VOCAB = [bytes([k]) for k in range(256)] + [b"ab"]
WIDTH = 6


requires_jumps = unittest.skipUnless(
    gaad_planner._XGRAMMAR_SUPPORTS_TOKEN_JUMPS, "requires XGrammar token jumps"
)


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
        args = ServerArgs(
            model_path="dummy",
            device="cpu",
            speculative_algorithm="GAAD",
            speculative_num_steps=WIDTH - 1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=WIDTH,
        )
        self.enterContext(
            patch.multiple(
                ngram_worker,
                get_schedule=lambda: NS(page_size=1),
                get_device=lambda: NS(device="cpu"),
                get_spec=lambda: args,
                set_time_batch=MagicMock(),
                prepare_mamba_track_for_verify=MagicMock(),
            )
        )
        self.enterContext(
            patch("sglang.srt.speculative.eagle_utils.get_spec", return_value=args)
        )
        self.enterContext(patch.object(spec_utils, "mambaish_config", return_value={}))
        pool = runner.token_to_kv_pool.layer_router.part_view.return_value
        pool.verify_scratch_by_request_unit = False
        pool.replayssm_spec_fold = False
        pool.replayssm_is_mamba2 = False
        pool.replayssm_cache_base = None
        self.update = runner.attn_backend.update_mamba_state_after_mtp_verify
        worker = SpeculativeAlgorithm.GAAD.create_worker(args)
        self.assertIs(worker, GaaDWorker)
        self.worker = worker(args, 0, 0, self.target)
        self.worker.alloc_memory_pool()
        self.assertIsNone(self.worker.draft_worker)
        self.worker.clear_cache_pool()

    def grammar(self, regex="zabcdef[xy]"):
        ctx = self.compiler.compile_regex(regex)
        g = XGrammarGrammar(xg.GrammarMatcher(ctx), len(VOCAB), ctx, 127)
        g.accept_token(ord("z"))
        return g

    def batch(self, grammars, mode=ForwardMode.DECODE):
        bs = len(grammars)
        info = SamplingBatchInfo.greedy(bs, vocab_size=len(VOCAB), device="cpu")
        info.grammars = grammars if any(grammars) else None
        info.facts = SamplingFacts(
            all_greedy=True, any_greedy=True, grammar=any(grammars)
        )
        seq = torch.arange(9, 9 - bs, -1)
        return NS(
            reqs=[
                NS(
                    output_ids=[ord("z")] if mode.is_decode() else [],
                    origin_input_ids_unpadded=[55, 66],
                    sampling_params=NS(max_new_tokens=32),
                )
                for _ in grammars
            ],
            req_pool_indices=torch.arange(bs - 1, -1, -1),
            seq_lens=seq,
            seq_lens_cpu=seq,
            req_to_token_pool=NS(
                req_to_token=torch.arange(128, dtype=torch.int32).reshape(4, 32)
            ),
            forward_mode=mode,
            chunked_req=None,
            device="cpu",
            sampling_info=info,
            gaad_decode_only=False,
            return_logprob=False,
            return_hidden_states=False,
            spec_info=None,
            out_cache_loc=None,
            input_ids=None,
            mamba_track_indices=None,
        )

    def test_inactive_grammar_and_rejected_model_draft(self):
        args = dict(
            target_vocab_size=len(VOCAB), max_draft_tokens=3, remaining_tokens=4
        )
        inactive = BaseGrammarObject()
        self.assertFalse(inactive.can_plan_draft())
        self.assertIsNone(inactive.plan_draft(**args, draft_tokens=b"!"))

        grammar = self.grammar("z[xy]")
        self.assertTrue(grammar.can_plan_draft())
        draft = grammar.plan_draft(**args, draft_tokens=b"!")
        self.assertEqual(draft.tokens, ())
        self.assertEqual(draft.num_model_tokens, 0)
        self.assertEqual(grammar.accepted_tokens, [ord("z")])

    @requires_jumps
    def test_row_budget_and_padding(self):
        """Reserve the bonus slot and leave padding disconnected from each root."""
        batch = self.batch([self.grammar(), BaseGrammarObject()])
        batch.reqs[0].sampling_params.max_new_tokens = 4
        tokens, mask = self.worker._prepare_draft_tokens(batch)
        self.assertEqual(tokens.reshape(2, WIDTH)[0, :3].tolist(), [122, AB, 99])
        children, siblings = ngram_worker._derive_tree_links(mask, 2, WIDTH)
        self.assertEqual(children.tolist(), [[1, 2, -1, -1, -1, -1], [-1] * WIDTH])
        self.assertTrue(siblings.eq(-1).all())
        batch.reqs[0].sampling_params.max_new_tokens = 2
        self.assertIsNone(self.worker._prepare_draft_tokens(batch)[1])
        batch.reqs[0].sampling_params.max_new_tokens = 4
        batch.sampling_info.facts = SamplingFacts(grammar=True)
        self.assertIsNone(self.worker._prepare_draft_tokens(batch)[1])

    @requires_jumps
    def test_mixed_decode_does_not_disable_later_grammar_drafts(self):
        grammar = self.grammar()
        batch = self.batch([None, grammar])
        runner = self.worker.model_runner.decode_cuda_graph_runner
        runner.has_decode_bucket.return_value = True
        batch.gaad_decode_only = self.worker.decode_only(batch, pending_grammar=False)
        self.assertTrue(batch.gaad_decode_only)
        roots, mask = self.worker._prepare_draft_tokens(batch)
        self.assertIsNone(mask)
        self.assertEqual(roots.tolist(), [122, 122])
        self.assertEqual(grammar.accepted_tokens, [122])
        runner.has_decode_bucket.return_value = False
        batch.gaad_decode_only = self.worker.decode_only(batch, pending_grammar=False)
        self.assertIsNotNone(self.worker._prepare_draft_tokens(batch)[1])
        batch = self.batch([grammar])
        batch.gaad_decode_only = self.worker.decode_only(batch, pending_grammar=True)
        self.assertIsNone(self.worker._prepare_draft_tokens(batch)[1])
        batch.gaad_decode_only = self.worker.decode_only(batch, pending_grammar=False)
        self.assertIsNotNone(self.worker._prepare_draft_tokens(batch)[1])

    def test_defer_only_mixed_decode_until_sampling(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.managers.tp_worker import TpModelWorker

        batch = self.batch([None, self.grammar()])
        batch.spec_algorithm = SpeculativeAlgorithm.GAAD
        batch.has_grammar = True
        batch.num_prefill_rows = lambda: 0
        for req, grammar in zip(batch.reqs, batch.sampling_info.grammars):
            req.grammar = grammar
        worker = NS(enable_spec=True, sampling_barrier=MagicMock())
        self.assertTrue(ScheduleBatch.grammar_needs_sync(batch))
        self.assertFalse(TpModelWorker._samples_behind_barrier(worker, batch, batch))
        batch.gaad_decode_only = True
        self.assertFalse(ScheduleBatch.grammar_needs_sync(batch))
        self.assertTrue(TpModelWorker._samples_behind_barrier(worker, batch, batch))
        batch.reqs.pop(0)
        self.assertTrue(ScheduleBatch.grammar_needs_sync(batch))

    def test_cpu_lengths_return_when_verification_resumes(self):
        from sglang.srt.managers.overlap_utils import FutureMap

        batch = self.batch([None, self.grammar()])
        batch.spec_info = NS(future_indices=torch.tensor([1, 0]))
        relay = NS(
            publish_ready=None,
            fwd_prepare_d2h_stream=None,
            needs_cpu_seq_lens=True,
            new_seq_lens_buf=torch.tensor([8, 9]),
        )
        batch.gaad_decode_only = True
        FutureMap.resolve_seq_lens_cpu(relay, batch)
        self.assertEqual(batch.seq_lens.tolist(), [9, 8])
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertIsNone(batch.seq_lens_sum)
        relay.new_seq_lens_buf = torch.tensor([9, 10])
        batch.gaad_decode_only = False
        FutureMap.resolve_seq_lens_cpu(relay, batch)
        self.assertEqual(batch.seq_lens_cpu.tolist(), [10, 9])
        self.assertEqual(batch.seq_lens_sum, 19)

    def test_mixed_prefill_uses_last_accepted_tokens_and_matching_kv_slots(self):
        from sglang.srt.managers import overlap_utils

        batch = self.batch([None, None, self.grammar()], ForwardMode.MIXED)
        relay = overlap_utils.FutureMap(
            device=torch.device("cpu"),
            spec_algo=SpeculativeAlgorithm.GAAD,
            req_to_token_pool=batch.req_to_token_pool,
        )
        batch.spec_algorithm = SpeculativeAlgorithm.GAAD
        batch.prefill_input_ids_cpu = torch.tensor([18, 19])
        batch.mix_running_indices = torch.tensor([3, 1])
        batch.prefix_lens = [0, 6, 5]
        batch.out_cache_loc = torch.tensor([11, 12, 0, 0])
        relay.new_seq_lens_buf[batch.mix_running_indices] = torch.tensor([10, 7])
        relay.stash(
            torch.tensor([1, 3]),
            overlap_utils.RelayPayload(
                bonus_tokens=None,
                accept_tokens=torch.tensor(
                    [[21, 0, 0], [31, 32, 33]], dtype=torch.int32
                ),
                accept_lens=torch.tensor([1, 3], dtype=torch.int32),
            ),
        )
        relay.output_tokens_buf.fill_(-1)
        with patch.object(
            overlap_utils, "get_schedule", return_value=NS(launches_before_result=True)
        ):
            overlap_utils.resolve_forward_inputs(batch, relay)
        self.assertEqual(batch.input_ids.tolist(), [18, 19, 33, 21])
        self.assertEqual(batch.seq_lens.tolist(), [9, 11, 8])
        self.assertEqual(batch.prefix_lens, [0, 10, 7])
        self.assertEqual(batch.out_cache_loc.tolist(), [11, 12, 106, 39])

    def test_overlap_gathers_last_accepted_root_after_reorder_and_reuse(self):
        """Read the last accepted token from the current relay slot."""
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
        fresh = NgramVerifyInput(
            new_seq_lens=batch.seq_lens[:1],
            draft_token_num=WIDTH,
            accept_tokens=torch.tensor([87, 0, 0, 0, 0, 0], dtype=torch.int32),
            accept_lens=torch.ones(1, dtype=torch.int32),
        )
        relay.stash(torch.tensor([1]), RelayPayload.from_ngram(fresh))
        relay._resolve_spec_extras(batch)
        self.worker._stage_draft_tokens(batch, tokens, dst)
        self.assertEqual(dst.tolist(), [87, 12])

    def test_torch_native_verify_attention(self):
        """Each position attends to its own prefix and the preceding draft tokens."""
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
        batch.spec_info = NS(draft_token_num=WIDTH)
        backend.init_forward_metadata(batch)
        out = backend.forward_extend(
            torch.zeros(2 * WIDTH, 2), None, None, layer, batch, save_kv_cache=False
        )
        # With zero scores each query averages just the KV slots it can see.
        steps = torch.arange(WIDTH)
        expected = torch.cat([32 + (9 + steps) / 2, (8 + steps) / 2])
        torch.testing.assert_close(out, expected[:, None].expand(-1, 2))

    def test_prefill_then_decode_without_drafts(self):
        """Prefill bypasses the corpus and seeds a single-token decode in reserved slots."""
        grammar = self.grammar("z[xy]")
        grammar.rollback(1)
        batch = self.batch([None, grammar], ForwardMode.EXTEND)
        target = self.target.forward_batch_generation.return_value
        target.can_run_cuda_graph = False
        target.next_token_ids = torch.tensor([65, 122])
        target.logits_output = LogitsProcessorOutput(
            next_token_logits=torch.zeros(2, len(VOCAB))
        )
        prefill = self.worker.forward_batch_generation(batch)
        self.assertIsNone(prefill.speculative_output_stride)
        batch.spec_info = prefill.next_draft_input
        for req, token in zip(batch.reqs, prefill.next_token_ids.tolist()):
            req.output_ids.append(token)
        grammar.accept_token(batch.reqs[1].output_ids[-1])
        batch.forward_mode = ForwardMode.DECODE
        batch.return_logprob = True
        old_lens = batch.seq_lens
        batch.seq_lens_cpu = None
        target.next_token_ids = torch.tensor([66, 120])
        target.logits_output.next_token_logprobs = torch.tensor([-0.3, -0.5])
        with patch.object(ngram_worker, "_is_cpu", False):
            result = self.worker.forward_batch_generation(batch)
        self.assertEqual(batch.input_ids.tolist(), [65, 122])
        self.assertTrue(batch.forward_mode.is_decode())
        self.assertIsNone(batch.spec_info)
        self.assertEqual(batch.out_cache_loc.tolist(), [41, 8])
        self.assertEqual(old_lens.tolist(), [9, 8])
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertEqual(batch.orig_seq_lens.tolist(), [10, 9])
        self.assertEqual(result.new_seq_lens.tolist(), [10, 9])
        relayed = result.next_draft_input.accept_tokens.view(2, WIDTH)
        self.assertEqual(relayed[:, 0].tolist(), [66, 120])
        self.assertEqual(result.logits_output.next_token_logprobs.shape, (2, 1))
        self.assertEqual(result.speculative_output_stride, 1)
        self.update.assert_not_called()

    @requires_jumps
    @unittest.skipUnless(ngram_worker._is_cpu, "requires CPU speculative kernels")
    def test_commit_after_rejection(self):
        """Verify full, rejected, padded and partially accepted drafts in one batch."""
        grammars = [
            self.grammar(),
            self.grammar(),
            self.grammar(r"z[\x00xy]"),
            self.grammar("zqabcd[xy]"),
        ]
        batch = self.batch(grammars)
        raw = torch.zeros((4, WIDTH, len(VOCAB)))
        # Zero wins on the third row. It must not match the padding.
        raw[:, :, 0] = 99
        raw[0, 0, AB] = 50
        raw[1, 0, ord("a")] = 50
        raw[3, 0, ord("q")] = raw[3, 1, ord("a")] = 50
        self.target.forward_batch_generation.return_value = NS(
            logits_output=LogitsProcessorOutput(next_token_logits=raw.flatten(0, 1)),
            can_run_cuda_graph=False,
        )
        result = self.worker.forward_batch_generation(batch)
        self.assertEqual(result.accept_lens.tolist(), [6, 1, 1, 2])
        self.assertEqual(result.new_seq_lens.tolist(), [15, 9, 8, 8])
        self.assertEqual(
            self.update.call_args.kwargs["last_correct_step_indices"].tolist(),
            [5, 0, 0, 1],
        )
        self.assertEqual(
            batch.out_cache_loc.view(4, WIDTH)[:, 0].tolist(), [105, 72, 39, 6]
        )
        for grammar in grammars:
            self.assertEqual(grammar.accepted_tokens, [122])
        predictions = result.next_token_ids.view(4, WIDTH)
        self.assertEqual(predictions[0].tolist(), [AB, *b"cdefx"])
        self.assertEqual(predictions[1:3, 0].tolist(), [97, 0])
        self.assertEqual(batch.input_ids.view(4, WIDTH)[3, 2].item(), AB)
        self.assertEqual(predictions[3, :2].tolist(), list(b"qa"))
        # The target split 'ab'. Retry from 'a' at the rejected slot.
        grammars[1].accept_token(97)
        batch.reqs[1].output_ids.append(97)
        batch.seq_lens = result.new_seq_lens
        self.worker._prepare_for_speculative_decoding(batch)
        self.assertEqual(batch.input_ids.view(4, WIDTH)[1].tolist(), list(b"abcdef"))
        self.assertEqual(batch.out_cache_loc.view(4, WIDTH)[1, 0].item(), 73)


if __name__ == "__main__":
    unittest.main()
