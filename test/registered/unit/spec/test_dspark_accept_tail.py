import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

BS, STRIDE, VOCAB = 3, 5, 50


class _RecordingTpSync:
    def __init__(self):
        self.calls = []

    def sync(self, site, values):
        self.calls.append((site, values.clone()))
        return values


def _greedy_inputs():
    torch.manual_seed(0)
    candidates = torch.randint(0, VOCAB, (BS, STRIDE))
    target_predict = torch.randint(0, VOCAB, (BS, STRIDE))
    # Rows match the drafts for 0, 2 and all positions.
    target_predict[1, :2] = candidates[1, 1:3]
    target_predict[2, :-1] = candidates[2, 1:]
    logits = torch.randn(BS * STRIDE, VOCAB)
    logits.scatter_(1, target_predict.view(-1, 1), 100.0)
    prefix_lens = torch.tensor([7, 11, 13], dtype=torch.int64)
    return candidates, logits, prefix_lens


class TestAcceptTailParity(CustomTestCase):
    def _run(self, simulated_num_correct_drafts, verify_lens):
        candidates, logits, prefix_lens = _greedy_inputs()
        draft_tokens = candidates[:, 1:].contiguous()

        graph_sync = _RecordingTpSync()
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=graph_sync,
            simulated_num_correct_drafts=simulated_num_correct_drafts,
        )
        epilogue._accept(
            candidates=candidates,
            logits=logits,
            draft_tokens=draft_tokens,
            seq_lens=prefix_lens,
            cutoff_verify_lens=verify_lens,
        )
        graph = epilogue.read_accept(BS)

        eager_sync = _RecordingTpSync()
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(model_type="test")
                )
            ),
            random_seed=0,
        )
        executor = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            model_runner=None,
            kv_injector=None,
            tp_sync=eager_sync,
            simulated_num_correct_drafts=simulated_num_correct_drafts,
        )
        eager = executor.accept_and_finalize(
            folded_accept=False,
            bs=BS,
            verify_ids_2d=candidates,
            target_logits=logits,
            draft_block=DraftBlockResult(
                draft_tokens=draft_tokens,
                corrected_logits=None,
                greedy_mask=torch.ones(BS, dtype=torch.bool),
                temperatures=torch.ones(BS),
                greedy_draft=True,
            ),
            sampling_info=SamplingBatchInfo.greedy(BS, vocab_size=VOCAB, device="cpu"),
            draft_input=None,
            layout=None
            if verify_lens is None
            else SimpleNamespace(verify_lens=verify_lens),
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
        )

        got, want = msgspec.structs.asdict(graph), msgspec.structs.asdict(eager)
        for field, value in want.items():
            self.assertTrue(
                torch.equal(got[field].cpu().long(), value.cpu().long()), field
            )
        self.assertEqual(
            [site for site, _ in graph_sync.calls],
            [SpecTpSyncSite.DSPARK_ACCEPT_GRAPH] * 3,
        )
        self.assertEqual(
            [site for site, _ in eager_sync.calls],
            [SpecTpSyncSite.DSPARK_ACCEPT_GREEDY] * 3,
        )
        for (_, graph_values), (_, eager_values) in zip(
            graph_sync.calls, eager_sync.calls
        ):
            self.assertTrue(torch.equal(graph_values, eager_values))

    def test_graph_accept_matches_eager_greedy(self):
        # Row 1 has a 2-token budget, so its 2 correct drafts are capped to 1.
        ragged = torch.tensor([STRIDE, 2, 3], dtype=torch.int64)
        for simulated in (None, 1):
            for verify_lens in (None, ragged):
                with self.subTest(simulated=simulated, ragged=verify_lens is not None):
                    simulated_num_correct_drafts = (
                        None if simulated is None else torch.tensor([simulated])
                    )
                    self._run(simulated_num_correct_drafts, verify_lens)

    @unittest.skipUnless(is_cuda(), "Requires NVIDIA CUDA graph capture")
    @torch.inference_mode()
    def test_capture_and_replay_with_query_only_slots(self):
        capacity, slots, width, tier = 32, 60, 8, 256
        device = torch.device("cuda")

        def epilogue():
            return DsparkVerifyEpilogue(
                max_bs=capacity,
                verify_num_draft_tokens=width,
                device=device,
                tp_sync=SimpleNamespace(sync=lambda *_: None),
            )

        actual, reference = epilogue(), epilogue()
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False),
            ragged_verify_mode=True,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=slots,
            input_ids=torch.zeros(tier, dtype=torch.int64, device=device),
            seq_lens=torch.arange(slots, dtype=torch.int64, device=device) + 100,
            req_pool_indices=torch.arange(slots, dtype=torch.int64, device=device),
        )
        out = LogitsProcessorOutput(
            next_token_logits=torch.zeros(tier, 64, device=device),
            hidden_states=torch.zeros(tier, 8, device=device),
        )

        def stage(n, offset):
            lengths = [1 + (i + offset) % width for i in range(n)]
            lens = torch.tensor(lengths, dtype=torch.int64, device=device)
            live_tokens = sum(lengths)
            for ep in (actual, reference):
                ep.begin_step(lens, armed=False)
                ep.draft_tokens_buf.zero_()
            # Real payload is a sequence of independently accepted candidates.
            # Poison the ghost suffix differently on each replay.
            batch.input_ids.fill_(63 - offset)
            out.next_token_logits.fill_(float(100 + offset))
            out.hidden_states.fill_(float(-100 - offset))
            pos = 0
            for i, length in enumerate(lengths):
                ids = (torch.arange(width, device=device) + i + offset) % 64
                batch.input_ids[pos : pos + length].copy_(ids[:length])
                out.next_token_logits[pos : pos + length].zero_()
                out.next_token_logits[pos : pos + length].scatter_(
                    1, ((ids[:length] + 1) % 64).view(-1, 1), 10.0
                )
                out.hidden_states[pos : pos + length].fill_(float(i + offset))
                for ep in (actual, reference):
                    ep.draft_tokens_buf[i * (width - 1) : (i + 1) * (width - 1)].copy_(
                        ids[1:]
                    )
                pos += length
            return live_tokens

        stage(capacity, 0)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            actual.capture_hook(runner, out, batch, tier)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual.capture_hook(runner, out, batch, tier)

        for n, offset in ((capacity, 1), (19, 2), (capacity, 3)):
            with self.subTest(live_requests=n, offset=offset):
                live = stage(n, offset)
                # No graph-only rows or query-only tokens in the oracle.
                reference(
                    compact_logits=out.next_token_logits[:live],
                    compact_hidden=out.hidden_states[:live],
                    input_ids=batch.input_ids[:live],
                    seq_lens=batch.seq_lens[:n],
                    req_pool_indices=batch.req_pool_indices[:n],
                    bs=n,
                )
                graph.replay()
                torch.cuda.synchronize()
                for field in ("strided_logits", "strided_hidden"):
                    torch.testing.assert_close(
                        getattr(actual, field)[: n * width],
                        getattr(reference, field)[: n * width],
                        atol=0,
                        rtol=0,
                    )
                got = msgspec.structs.asdict(actual.read_accept(n))
                want = msgspec.structs.asdict(reference.read_accept(n))
                for field, value in want.items():
                    torch.testing.assert_close(
                        got[field], value, atol=0, rtol=0, msg=field
                    )


class TestNativeStaticCommit(CustomTestCase):
    def test_static_commit_is_immediate_gated_and_preserves_inkling_state(self):
        candidates, logits, prefix_lens = _greedy_inputs()
        for bs in (1, BS):
            for armed in (False, True):
                for folds_draft in (False, True):
                    with self.subTest(bs=bs, armed=armed, folds_draft=folds_draft):
                        full = SimpleNamespace(key="full", write=None)
                        runner = SimpleNamespace(
                            runner_ids=SimpleNamespace(space=lambda _: full)
                        )
                        injector = SimpleNamespace(
                            model_runner=runner,
                            draft_model_runner=runner,
                            swa_ring_size=32,
                            inject_target_hidden=Mock(),
                        )
                        draft = SimpleNamespace(
                            folds_static_verify_commit=folds_draft,
                            store_verify_commit=Mock(),
                        )
                        pool = SimpleNamespace(
                            set_swa_key_buffer_radix_fused_norm_rope=object()
                        )
                        epilogue = DsparkVerifyEpilogue(
                            max_bs=BS,
                            verify_num_draft_tokens=STRIDE,
                            device="cpu",
                            tp_sync=_RecordingTpSync(),
                            commit_ctx=CommitInjectCtx(
                                draft_model=draft,
                                block_pos_offsets=torch.arange(STRIDE),
                                resolve_pool=lambda: pool,
                                resolve_req_to_token=lambda: None,
                                kv_injector=injector,
                            ),
                        )
                        verify_lens = torch.tensor([STRIDE, 0, STRIDE])[:bs]
                        epilogue.begin_step(verify_lens, armed=armed)
                        batch = SimpleNamespace(
                            batch_size=bs,
                            input_ids=candidates[:bs].reshape(-1),
                            seq_lens=prefix_lens[:bs],
                            req_pool_indices=torch.tensor([2, 0, 7])[:bs],
                            out_cache_loc=torch.arange(bs * STRIDE),
                            positions=torch.arange(bs * STRIDE),
                        )
                        out = SimpleNamespace(
                            next_token_logits=logits[: bs * STRIDE],
                            hidden_states=torch.randn(bs * STRIDE, 4),
                        )
                        epilogue._static_epilogue(out, batch)
                        injector.inject_target_hidden.assert_called_once()
                        writes = injector.inject_target_hidden.call_args.kwargs
                        self.assertIs(writes["target_hidden"], out.hidden_states)
                        self.assertIs(writes["cache_loc"], batch.out_cache_loc)
                        self.assertIs(writes["positions"], batch.positions)
                        self.assertTrue(writes["state_slot"].is_contiguous())
                        expected = torch.tensor([1, 0, STRIDE])[:bs] * int(armed)
                        self.assertTrue(torch.equal(writes["commit_lens"], expected))
                        self.assertTrue(
                            torch.equal(
                                writes["state_slot"].view(bs, STRIDE)[:, 0],
                                batch.req_pool_indices,
                            )
                        )
                        self.assertEqual(
                            draft.store_verify_commit.call_count, int(folds_draft)
                        )
                        if folds_draft:
                            stored = draft.store_verify_commit.call_args.kwargs
                            self.assertIs(stored["verify_hidden"], out.hidden_states)
                            self.assertTrue(torch.equal(stored["valid"], expected > 0))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestSimBonusSharedLength(CustomTestCase):
    def test_a_stride_0_view_of_the_shared_length_reads_like_a_full_tensor(self):
        """The simulated bonus takes the one shared length as expand(bs) of its [1]
        buffer (no copy in the graph); the partials equal those of a [bs] tensor."""
        from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
            simulated_bonus_partials_graph,
        )

        bs, rows = 8, 6
        shared = torch.tensor([2], dtype=torch.int64, device="cuda")
        args = dict(
            target_logits=torch.randn(bs * rows, 9000, device="cuda"),
            temperatures=torch.ones(bs, device="cuda"),
            seed=torch.tensor([77], dtype=torch.int32, device="cuda"),
            bs=bs,
            rows_per_request=rows,
        )
        view = simulated_bonus_partials_graph(correct_len=shared.expand(bs), **args)
        full = simulated_bonus_partials_graph(correct_len=shared.repeat(bs), **args)
        self.assertTrue(torch.equal(view[0], full[0]))
        self.assertTrue(torch.equal(view[1], full[1]))

    def test_write_simulated_step_packed_h2d_matches_fill(self):
        """Packed pinned-ring H2D writes match the two-fill_ path across >8 steps."""
        device = torch.device("cuda")
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(model_type="test")
                )
            ),
            random_seed=42,
        )
        tp_sync = _RecordingTpSync()

        sim_step_raw = torch.zeros((4,), dtype=torch.int32, device=device)
        packed_correct = sim_step_raw[:2].view(torch.int64)
        packed_seed = sim_step_raw[2:3]
        packed_epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device=device,
            tp_sync=tp_sync,
            simulated_num_correct_drafts=packed_correct,
            simulate_fold=True,
            sim_seed_buf=packed_seed,
        )
        packed_exec = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            model_runner=None,
            kv_injector=None,
            tp_sync=tp_sync,
            verify_epilogue=packed_epilogue,
            simulate_acc_len=3.51,
            simulated_num_correct_drafts=packed_correct,
            sim_step_raw=sim_step_raw,
        )
        self.assertIsNotNone(packed_exec._sim_step_host_slots)

        ref_correct = torch.zeros((1,), dtype=torch.int64, device=device)
        ref_epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device=device,
            tp_sync=tp_sync,
            simulated_num_correct_drafts=ref_correct,
            simulate_fold=True,
        )
        ref_exec = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            model_runner=None,
            kv_injector=None,
            tp_sync=tp_sync,
            verify_epilogue=ref_epilogue,
            simulate_acc_len=3.51,
            simulated_num_correct_drafts=ref_correct,
        )
        self.assertIsNone(ref_exec._sim_step_host_slots)

        seen_lens = set()
        for _ in range(20):
            packed_exec.begin_simulated_step()
            ref_exec.begin_simulated_step()
            torch.cuda.synchronize()
            self.assertEqual(
                int(packed_exec._simulated_num_correct_drafts.item()),
                int(ref_exec._simulated_num_correct_drafts.item()),
            )
            self.assertEqual(
                int(packed_epilogue.sim_seed_buf.item()),
                int(ref_epilogue.sim_seed_buf.item()),
            )
            seen_lens.add(int(packed_exec._simulated_num_correct_drafts.item()))
        self.assertGreater(len(seen_lens), 1)


if __name__ == "__main__":
    unittest.main()
