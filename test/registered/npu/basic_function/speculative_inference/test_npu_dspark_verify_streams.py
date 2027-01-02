import unittest
from types import SimpleNamespace

import torch

from sglang.srt.kv_canary.runner.future_tensor import DelayedDeviceHostHandler
from sglang.srt.managers.overlap_utils import FutureRelayBuffers
from sglang.srt.models.dspark import DSparkDraftMixin
from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
    BlockAcceptEstimateRecorder,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    DsparkDraftSampler,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
    _is_current_stream_capturing,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")


class _Draft:
    write_target_hidden_kv = DSparkDraftMixin.write_target_hidden_kv

    def _fused_kv_write_bundle(self, pool):
        return None

    def _stacked_ctx_kv_params(self):
        return {}

    def precompute_ctx_kv(self, *, target_hidden, positions, stacked):
        return (target_hidden + positions[:, None],)


class _Epilogue(DsparkVerifyEpilogue):
    def _accept(self, **kwargs):
        return self.accept_lens_buf

    def _commit_engram_history(self, candidates, *args):
        self.out_tokens_buf.copy_(candidates)
        return True


class TestDsparkVerifyStreams(unittest.TestCase):
    def test_projection_handoff_and_capture(self):
        received = {}
        runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
            token_to_kv_pool=None,
        )
        injector = SimpleNamespace(
            draft_model=_Draft(),
            draft_model_runner=runner,
            swa_ring_size=None,
            inject_target_hidden=lambda **kw: received.update(kw),
        )
        executor = TargetVerifyExecutor(
            target_worker=SimpleNamespace(model_runner=runner),
            gamma=1,
            verify_num_draft_tokens=2,
            model_runner=runner,
            kv_injector=injector,
            tp_sync=None,
        )
        positions = torch.tensor([[2, 3]], device="npu")
        hidden = torch.ones((2, 8), device="npu")
        args = dict(
            logits_output=SimpleNamespace(hidden_states=hidden),
            verify_window=SimpleNamespace(
                positions_2d=positions,
                draft_ring_locs=positions,
                verify_cache_loc_2d=positions,
            ),
            bs=1,
            run_compact=False,
        )
        executor.begin_commit_projection(**args)
        executor.commit_hidden(
            **args, batch=None, layout=None, hidden_strided=None, commit_lens=None
        )
        (kv,) = received["precomputed_ctx_kv"]
        torch.testing.assert_close(kv, hidden + positions.view(-1, 1))
        self.assertIsNone(executor._pending_commit_kv)

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            executor.begin_commit_projection(**args)
            output = hidden + 1
        self.assertIsNone(executor._pending_commit_kv)
        hidden.fill_(4)
        graph.replay()
        torch.testing.assert_close(output, hidden + 1)

    def test_engram_commit_is_folded_only_in_capture(self):
        epilogue = _Epilogue(
            max_bs=1, verify_num_draft_tokens=2, device="npu", tp_sync=None
        )
        batch = SimpleNamespace(
            batch_size=1,
            input_ids=torch.tensor([1, 2], device="npu"),
            req_pool_indices=torch.tensor([0], device="npu"),
            seq_lens=torch.tensor([4], device="npu"),
        )
        out = SimpleNamespace(next_token_logits=torch.zeros(2, 8, device="npu"))
        epilogue._static_epilogue(out, batch)
        self.assertFalse(epilogue.folds_engram_commit)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            epilogue._static_epilogue(out, batch)
        self.assertTrue(epilogue.folds_engram_commit)
        batch.input_ids.add_(2)
        graph.replay()
        torch.testing.assert_close(epilogue.out_tokens_buf[0], batch.input_ids)

    def test_relay_requires_buffers_before_capture(self):
        rows = torch.tensor([1], device="npu")
        epilogue = DsparkVerifyEpilogue(
            max_bs=1,
            verify_num_draft_tokens=2,
            device="npu",
            tp_sync=None,
            commit_ctx=CommitInjectCtx(
                draft_model=None,
                block_pos_offsets=rows,
                resolve_pool=None,
                resolve_req_to_token=None,
            ),
        )
        relay = FutureRelayBuffers(req_pool_size=2, device="npu")
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            with self.assertRaisesRegex(AssertionError, "warmup"):
                epilogue._scatter_future_relay(rows, 1)
            epilogue.future_relay = relay
            epilogue._scatter_future_relay(rows, 1)
        epilogue.new_seq_lens_buf.fill_(5)
        epilogue.bonus_buf.fill_(9)
        graph.replay()
        self.assertEqual(relay.new_seq_lens[1].item(), 5)
        self.assertEqual(relay.output_tokens[1].item(), 9)

    def test_draft_logits_require_warmup(self):
        sampler = DsparkDraftSampler(
            model=SimpleNamespace(
                markov_head=SimpleNamespace(
                    vocab_shard=None, step_logits_dtype=lambda dt: dt
                ),
                lm_head=SimpleNamespace(org_vocab_size=8),
                sample_from_anchor=False,
                confidence_head=None,
            ),
            gamma=1,
            max_bs=1,
            device="npu",
            noise=None,
            tp_sync=None,
            greedy_draft=True,
            sampling_params_table=None,
        )
        logits = torch.ones(1, 8, device="npu")
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            with self.assertRaises(AssertionError):
                sampler._step_logits(logits)
            output = logits.clone()
        self.assertIsNone(sampler.step_logits)
        buf = sampler._step_logits(logits)
        self.assertEqual(buf.shape, (1, 1, 8))
        logits.fill_(3)
        graph.replay()
        torch.testing.assert_close(output, logits)

    def test_delayed_recorder_skips_capture(self):
        recorder = BlockAcceptEstimateRecorder(path="", gamma=1, device="npu")
        recorder._delayed = DelayedDeviceHostHandler(d2h_stream=torch.npu.Stream())
        logits = torch.ones(2, 8, device="npu")
        row = torch.ones(1, dtype=torch.int32, device="npu")

        def observe():
            recorder.observe_verify_step(
                forward_ct=1,
                rids=["r"],
                draft_tokens=row[:, None],
                corrected_logits=None,
                draft_temperatures=row,
                greedy_mask=row,
                target_logits=logits,
                target_temperatures=row,
                truncated_sampling_mask=None,
                logits_adjustments_are_noop=False,
                correct_len=row,
                cap_trim_lens=row,
                bonus=row,
                prefix_lens=row,
                layout=None,
            )

        observe()
        self.assertEqual(recorder._skipped_step_ct, 1)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            self.assertTrue(_is_current_stream_capturing(logits.device))
            observe()
            output = logits.clone()
        self.assertFalse(_is_current_stream_capturing(logits.device))
        self.assertEqual(recorder._skipped_step_ct, 1)
        logits.fill_(3)
        graph.replay()
        torch.testing.assert_close(output, logits)


if __name__ == "__main__":
    unittest.main()
