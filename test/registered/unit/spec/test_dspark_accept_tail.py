import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.srt.eplb.expert_distribution import ExpertDistributionMetrics
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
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

    def enabled(self, site):
        return True

    def sync(self, site, values):
        self.calls.append((site, values.clone()))
        return values


class _NoSiteTpSync(_RecordingTpSync):
    def enabled(self, site):
        return False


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
    def _run(self, simulated_num_correct_drafts, verify_lens, inputs=None):
        candidates, logits, prefix_lens = _greedy_inputs() if inputs is None else inputs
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
        return graph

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

    def test_simulated_bonus_preserves_nan_and_tie_selection(self):
        candidates, logits, prefix_lens = _greedy_inputs()
        correct = 1
        rows = logits.view(BS, STRIDE, VOCAB)
        rows[:, correct].fill_(-1)
        rows[0, correct, [13, 7]] = float("nan")
        rows[1, correct, [9, 2]] = 100
        rows[2, correct, [17, 4]] = float("inf")
        result = self._run(
            torch.tensor([correct]), None, inputs=(candidates, logits, prefix_lens)
        )
        torch.testing.assert_close(result.bonus_tokens, torch.tensor([7, 2, 4]))


class _NoSiteTpSync(_RecordingTpSync):
    def enabled(self, site):
        return False


class TestTargetVerifyMetrics(CustomTestCase):
    def test_target_verify_preserves_expert_metrics(self):
        """DSpark verification must retain the target's expert balancedness sample."""
        metrics = ExpertDistributionMetrics(
            forward_pass_id=7,
            eplb_balancedness=torch.tensor(1.25),
            gpu_physical_count_sum=torch.tensor(12),
            reset_server_log_history=False,
        )
        target_out = GenerationBatchResult(expert_distribution_metrics=metrics)
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(model_type="deepseek_v41")
                )
            ),
            forward_batch_generation=lambda **kwargs: target_out,
        )
        executor = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            model_runner=None,
            tp_sync=_NoSiteTpSync(),
        )
        forward_batch = SimpleNamespace(mark_forward_metadata_ready=lambda: None)
        verify_input = SimpleNamespace(
            live_seq_lens_cpu=torch.tensor([10]),
            prepare_for_verify=lambda *args, **kwargs: (forward_batch, None),
        )

        result = executor._forward_prepared_verify(
            batch=SimpleNamespace(),
            verify_input=verify_input,
            seq_lens_cpu_backup=verify_input.live_seq_lens_cpu,
            seq_lens_sum_backup=10,
        )

        self.assertIs(result.expert_distribution_metrics, metrics)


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


def _cpu_static_accept_tail_ref(
    *,
    candidates,
    target_predict,
    seq_lens,
    verify_lens,
    gate,
    correct_len_out,
    bonus_out,
    cap_trim_lens_out,
    commit_lens_out,
    new_seq_lens_out,
    out_tokens_out,
    simulated_correct_len=None,
    bonus_parts=None,
    gated_commit_lens_out=None,
    block_accept_lens_out=None,
    req_pool_indices=None,
    future_seq_lens_out=None,
    future_tokens_out=None,
):
    bs, stride = candidates.shape
    gamma = stride - 1
    target = target_predict.view(bs, stride)
    matches = (candidates[:, 1:] == target[:, :gamma]).to(torch.int32)
    correct = (
        simulated_correct_len.repeat(bs).to(torch.int32)
        if simulated_correct_len is not None
        else matches.cumprod(dim=1).sum(dim=1).to(torch.int32)
    )
    rows = torch.arange(bs, device=candidates.device)
    if bonus_parts is not None:
        part_val, part_idx, vocab = bonus_parts
        top = part_val[:bs].max(dim=1, keepdim=True).values
        sentinel = torch.full_like(part_idx[:bs], vocab)
        bonus = (
            torch.where(part_val[:bs] == top, part_idx[:bs], sentinel)
            .min(dim=1)
            .values.to(torch.int64)
        )
    else:
        bonus = target[rows, correct.long()].to(torch.int64)
    commit = correct + 1
    new_seq = seq_lens[:bs] + commit.to(seq_lens.dtype)
    correct_len_out[:bs].copy_(correct)
    bonus_out[:bs].copy_(bonus)
    cap_trim_lens_out[:bs].zero_()
    commit_lens_out[:bs].copy_(commit)
    new_seq_lens_out[:bs].copy_(new_seq)
    if block_accept_lens_out is not None:
        block_accept_lens_out[:bs].copy_(commit)
    if req_pool_indices is not None:
        slots = req_pool_indices[:bs].long()
        future_seq_lens_out[slots] = new_seq.to(future_seq_lens_out.dtype)
        future_tokens_out[slots] = bonus.to(future_tokens_out.dtype)
    tokens = torch.zeros((bs, stride), dtype=torch.int64, device=candidates.device)
    keep = torch.arange(gamma, device=candidates.device)[None, :] < correct[:, None]
    tokens[:, :gamma] = torch.where(keep, candidates[:, 1:].to(torch.int64), 0)
    tokens.scatter_(1, correct.long()[:, None], bonus[:, None])
    out_tokens_out[:bs].copy_(tokens)
    if gated_commit_lens_out is not None:
        gated = torch.minimum(commit, verify_lens[:bs].to(torch.int32)) * gate
        gated_commit_lens_out[:bs].copy_(gated)


class TestFusedStaticAcceptTail(CustomTestCase):
    def _verify_batch(self, candidates, prefix_lens, req_pool_indices=None):
        return SimpleNamespace(
            batch_size=BS,
            input_ids=candidates.reshape(-1),
            seq_lens=prefix_lens,
            req_pool_indices=(
                torch.tensor([1, 3, 5])
                if req_pool_indices is None
                else req_pool_indices
            ),
            out_cache_loc=torch.arange(BS * STRIDE),
            positions=torch.arange(BS * STRIDE),
        )

    def _verify_out(self, logits):
        return SimpleNamespace(
            next_token_logits=logits,
            hidden_states=torch.randn(BS * STRIDE, 4),
        )

    def test_fused_tail_matches_separate_ops_and_writes_block_lengths_and_relay(self):
        from sglang.srt.speculative.dspark_components import dspark_verify as verify_mod

        candidates, logits, prefix_lens = _greedy_inputs()
        with patch.object(
            verify_mod,
            "_load_npu_static_accept_tail",
            return_value=_cpu_static_accept_tail_ref,
        ):
            for simulated in (None, 1):
                with self.subTest(simulated=simulated):
                    sim = None if simulated is None else torch.tensor([simulated])
                    batch = self._verify_batch(candidates, prefix_lens)
                    out = self._verify_out(logits)

                    separate = DsparkVerifyEpilogue(
                        max_bs=BS + 2,
                        verify_num_draft_tokens=STRIDE,
                        device="cpu",
                        tp_sync=_NoSiteTpSync(),
                        simulated_num_correct_drafts=sim,
                        fused_accept_tail=False,
                        post_fold=True,
                    )
                    separate.block_accept_lens_buf = torch.full(
                        (BS + 2,), -17, dtype=torch.int32
                    )
                    separate.future_relay = SimpleNamespace(
                        new_seq_lens=torch.full((8,), -17, dtype=torch.int64),
                        output_tokens=torch.full((8,), -17, dtype=torch.int64),
                    )
                    separate._static_epilogue(out, batch)

                    fused = DsparkVerifyEpilogue(
                        max_bs=BS + 2,
                        verify_num_draft_tokens=STRIDE,
                        device="cpu",
                        tp_sync=_NoSiteTpSync(),
                        simulated_num_correct_drafts=sim,
                        fused_accept_tail=True,
                        post_fold=True,
                    )
                    self.assertTrue(fused._fused_accept_tail)
                    fused.block_accept_lens_buf = torch.full(
                        (BS + 2,), -17, dtype=torch.int32
                    )
                    fused.future_relay = SimpleNamespace(
                        new_seq_lens=torch.full((8,), -17, dtype=torch.int64),
                        output_tokens=torch.full((8,), -17, dtype=torch.int64),
                    )
                    fused._static_epilogue(out, batch)

                    got = msgspec.structs.asdict(fused.read_accept(BS))
                    want = msgspec.structs.asdict(separate.read_accept(BS))
                    for field, value in want.items():
                        self.assertTrue(
                            torch.equal(got[field].cpu().long(), value.cpu().long()),
                            field,
                        )
                    torch.testing.assert_close(
                        fused.block_accept_lens_buf[:BS],
                        fused.read_accept(BS).accept_lens,
                    )
                    torch.testing.assert_close(
                        fused.block_accept_lens_buf[BS:],
                        torch.full((2,), -17, dtype=torch.int32),
                    )
                    torch.testing.assert_close(
                        fused.future_relay.new_seq_lens,
                        separate.future_relay.new_seq_lens,
                    )
                    torch.testing.assert_close(
                        fused.future_relay.output_tokens,
                        separate.future_relay.output_tokens,
                    )

    def test_fused_tail_gates_kv_commit_lengths_across_open_and_closed_steps(self):
        from sglang.srt.speculative.dspark_components import dspark_verify as verify_mod

        candidates, logits, prefix_lens = _greedy_inputs()
        recorded_commit_lens = []

        class _RecordingKvInjector:
            draft_kv_ring = None
            swa_ring_size = None

            def inject_target_hidden(self, *, commit_lens, **_kwargs):
                recorded_commit_lens.append(commit_lens.clone())

        commit_ctx = verify_mod.CommitInjectCtx(
            draft_model=SimpleNamespace(folds_static_verify_commit=False),
            block_pos_offsets=torch.arange(STRIDE),
            resolve_pool=lambda: SimpleNamespace(
                set_swa_key_buffer_radix_fused_norm_rope=object()
            ),
            resolve_req_to_token=lambda: torch.zeros((8, 1), dtype=torch.int32),
            kv_injector=_RecordingKvInjector(),
        )
        with patch.object(
            verify_mod,
            "_load_npu_static_accept_tail",
            return_value=_cpu_static_accept_tail_ref,
        ):
            epilogue = DsparkVerifyEpilogue(
                max_bs=BS + 2,
                verify_num_draft_tokens=STRIDE,
                device="cpu",
                tp_sync=_NoSiteTpSync(),
                commit_ctx=commit_ctx,
                fused_accept_tail=True,
            )
        self.assertTrue(epilogue._fused_accept_tail)
        self.assertTrue(epilogue.folds_static_commit)

        verify_lens = torch.tensor([STRIDE, STRIDE, 0], dtype=torch.int64)
        batch = self._verify_batch(candidates, prefix_lens)
        out = self._verify_out(logits)

        # Open gate with one padded row (verify_len=0), then closed gate reusing the same buffer.
        epilogue.begin_step(verify_lens, armed=True)
        epilogue._static_epilogue(out, batch)
        epilogue.begin_step(verify_lens, armed=False)
        epilogue._static_epilogue(out, batch)

        self.assertEqual(len(recorded_commit_lens), 2)
        self.assertTrue(
            torch.equal(
                recorded_commit_lens[0], torch.tensor([1, 3, 0], dtype=torch.int32)
            )
        )
        self.assertTrue(
            torch.equal(
                recorded_commit_lens[1], torch.tensor([0, 0, 0], dtype=torch.int32)
            )
        )

    def test_fused_tail_simulate_fold_uses_bonus_parts_for_bonus_and_relay(self):
        from sglang.srt.speculative.dspark_components import dspark_verify as verify_mod

        candidates, logits, prefix_lens = _greedy_inputs()
        # Partial winners deliberately differ from every row's argmax at slot 1
        # while staying strictly below VOCAB (19), with ties broken to the smaller ID.
        argmax_ids = logits.view(BS, STRIDE, -1)[:, 1].argmax(dim=-1).to(torch.int64)
        expected_bonus = (argmax_ids + 1) % 10
        part_val = torch.tensor([[1.0, 5.0, 5.0, 0.0]]).expand(BS, -1).contiguous()
        part_idx = torch.stack(
            [
                expected_bonus + 8,
                expected_bonus + 3,
                expected_bonus,
                expected_bonus + 4,
            ],
            dim=1,
        ).to(torch.int32)
        slots = torch.tensor([1, 3, 5], dtype=torch.int64)

        with (
            patch.object(
                verify_mod,
                "_load_npu_static_accept_tail",
                return_value=_cpu_static_accept_tail_ref,
            ),
            patch.object(
                verify_mod,
                "simulated_bonus_partials_graph",
                return_value=(part_val, part_idx),
            ) as mock_partials,
        ):
            epilogue = DsparkVerifyEpilogue(
                max_bs=BS + 2,
                verify_num_draft_tokens=STRIDE,
                device="cpu",
                tp_sync=_NoSiteTpSync(),
                simulated_num_correct_drafts=torch.tensor([1], dtype=torch.int64),
                simulate_fold=True,
                fused_accept_tail=True,
                post_fold=True,
            )
            epilogue.future_relay = SimpleNamespace(
                new_seq_lens=torch.full((8,), -17, dtype=torch.int64),
                output_tokens=torch.full((8,), -17, dtype=torch.int64),
            )
            epilogue._static_epilogue(
                self._verify_out(logits),
                self._verify_batch(candidates, prefix_lens, req_pool_indices=slots),
            )

        mock_partials.assert_called_once()
        accept = epilogue.read_accept(BS)
        self.assertTrue(torch.equal(accept.bonus_tokens, expected_bonus))
        self.assertTrue(
            torch.equal(epilogue.future_relay.output_tokens[slots], expected_bonus)
        )
        self.assertTrue(
            torch.equal(epilogue.future_relay.new_seq_lens[slots], prefix_lens + 2)
        )

    def test_missing_sgl_kernel_npu_op_disables_fused_tail(self):
        from sglang.srt.speculative.dspark_components import dspark_verify as verify_mod

        with patch.object(
            verify_mod, "_load_npu_static_accept_tail", return_value=None
        ):
            epilogue = DsparkVerifyEpilogue(
                max_bs=BS,
                verify_num_draft_tokens=STRIDE,
                device="cpu",
                tp_sync=_NoSiteTpSync(),
                fused_accept_tail=True,
            )
        self.assertFalse(epilogue._fused_accept_tail)
        candidates, logits, prefix_lens = _greedy_inputs()
        epilogue._static_epilogue(
            self._verify_out(logits), self._verify_batch(candidates, prefix_lens)
        )
        self.assertTrue(
            torch.equal(
                epilogue.read_accept(BS).accept_lens,
                torch.tensor([1, 3, 5], dtype=torch.int32),
            )
        )

    def test_accept_site_broadcast_disables_fused_tail(self):
        from sglang.srt.speculative.dspark_components import dspark_verify as verify_mod

        sync = _RecordingTpSync()
        with patch.object(
            verify_mod,
            "_load_npu_static_accept_tail",
            return_value=_cpu_static_accept_tail_ref,
        ):
            epilogue = DsparkVerifyEpilogue(
                max_bs=BS,
                verify_num_draft_tokens=STRIDE,
                device="cpu",
                tp_sync=sync,
                fused_accept_tail=True,
            )
        self.assertFalse(epilogue._fused_accept_tail)
        candidates, logits, prefix_lens = _greedy_inputs()
        epilogue._static_epilogue(
            self._verify_out(logits), self._verify_batch(candidates, prefix_lens)
        )
        self.assertEqual(
            [site for site, _ in sync.calls], [SpecTpSyncSite.DSPARK_ACCEPT_GRAPH] * 3
        )


class TestNpuStaticAcceptTailSelection(CustomTestCase):
    def test_npu_opt_in_is_limited_to_arch35_static_dsv41(self):
        from sglang.srt.environ import envs
        from sglang.srt.speculative.dspark_components import dspark_worker_v2 as worker

        hardware = ModuleType("sglang.srt.hardware_backend.npu.utils")
        hardware.is_npu_arch35 = lambda: True
        with patch.dict(sys.modules, {hardware.__name__: hardware}):
            with patch.object(worker, "_is_npu", True):
                with envs.SGLANG_NPU_DSV41_FUSED_ACCEPT_TAIL.override(""):
                    self.assertFalse(
                        worker._fused_static_accept_tail_enabled(dsv41_static=True)
                    )
                with envs.SGLANG_NPU_DSV41_FUSED_ACCEPT_TAIL.override(True):
                    self.assertTrue(
                        worker._fused_static_accept_tail_enabled(dsv41_static=True)
                    )
                    self.assertFalse(
                        worker._fused_static_accept_tail_enabled(dsv41_static=False)
                    )
                    hardware.is_npu_arch35 = lambda: False
                    self.assertFalse(
                        worker._fused_static_accept_tail_enabled(dsv41_static=True)
                    )
                    hardware.is_npu_arch35 = lambda: True
                with envs.SGLANG_NPU_DSV41_FUSED_ACCEPT_TAIL.override(False):
                    self.assertFalse(
                        worker._fused_static_accept_tail_enabled(dsv41_static=True)
                    )
            with patch.object(worker, "_is_npu", False):
                with envs.SGLANG_NPU_DSV41_FUSED_ACCEPT_TAIL.override(True):
                    self.assertFalse(
                        worker._fused_static_accept_tail_enabled(dsv41_static=True)
                    )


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
