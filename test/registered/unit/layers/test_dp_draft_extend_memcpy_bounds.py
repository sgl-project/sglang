"""Regression tests for issue #56751: DP-attention draft-extend logprob counts
and ``memcpy_triton`` buffer bounds."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton
from sglang.srt.layers.dp_attention import memcpy_cpu
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.managers.scheduler_components.dp_attn import (
    MLPSyncBatchInfo,
    _update_gather_batch,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestMemcpyTritonBounds(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gather_and_scatter_clamp_to_buffer_bounds(self):
        device = torch.device("cuda")
        hidden = 2048

        # Gather (offset_src=False): sz=1024 > src.shape[0]=1 must only copy row 0
        # into dst[1] without reading past src or corrupting dst[2:].
        local_hidden = torch.arange(hidden, device=device, dtype=torch.bfloat16).view(
            1, hidden
        )
        gathered = torch.zeros((1025, hidden), device=device, dtype=torch.bfloat16)
        offset = torch.tensor(1, device=device, dtype=torch.int64)
        sz = torch.tensor(1024, device=device, dtype=torch.int64)
        memcpy_triton(gathered, local_hidden, 0, offset, sz, False)
        torch.testing.assert_close(gathered[1], local_hidden[0])
        self.assertTrue(bool((gathered[0] == 0).all().item()))
        self.assertTrue(bool((gathered[2:] == 0).all().item()))

        # Scatter (offset_src=True): sz=1024 > dst.shape[0]=1 must only write dst[0]
        # without writing past dst.
        vocab = 248320
        global_logits = torch.zeros((1025, vocab), device=device, dtype=torch.float32)
        global_logits[1].fill_(2.5)
        local_logits = torch.zeros((1, vocab), device=device, dtype=torch.float32)
        memcpy_triton(local_logits, global_logits, 0, offset, sz, True)
        self.assertTrue(bool((local_logits[0] == 2.5).all().item()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_parity_with_memcpy_cpu_on_edge_cases(self):
        device = torch.device("cuda")
        for offset_src in (False, True):
            for dst_rows, src_rows, off, sz_val in (
                (8, 3, 2, 3),
                (8, 3, 6, 5),  # offset + sz exceeds dst (or src)
                (2, 8, 7, 4),  # offset + sz exceeds src (or dst)
                (4, 4, 4, 2),  # offset == rows -> 0 rows copied
                (4, 4, 10, 2),  # offset > rows -> 0 rows copied
                (4, 4, -2, 3),  # negative offset -> no-op
                (4, 4, 1, 0),  # sz == 0 -> no-op
                (4, 4, 1, -3),  # negative sz -> no-op
                (0, 4, 0, 2),  # empty dst -> no-op
                (4, 0, 0, 2),  # empty src -> no-op
            ):
                with self.subTest(
                    offset_src=offset_src,
                    dst_rows=dst_rows,
                    src_rows=src_rows,
                    off=off,
                    sz=sz_val,
                ):
                    src_cpu = torch.arange(src_rows * 17, dtype=torch.float32).view(
                        src_rows, 17
                    )
                    dst_cpu = torch.full((dst_rows, 17), -1.0, dtype=torch.float32)
                    dst_gpu = dst_cpu.to(device)
                    src_gpu = src_cpu.to(device)
                    memcpy_triton(
                        dst_gpu,
                        src_gpu,
                        0,
                        torch.tensor(off, device=device, dtype=torch.int64),
                        torch.tensor(sz_val, device=device, dtype=torch.int64),
                        offset_src,
                    )
                    if off >= 0 and sz_val > 0:
                        memcpy_cpu(dst_cpu, src_cpu, 0, off, sz_val, offset_src)
                    torch.testing.assert_close(dst_gpu.cpu(), dst_cpu)


class TestDPDraftExtendLogprobCounts(unittest.TestCase):
    def test_mlp_sync_info_propagates_global_batch_sizes(self):
        info = MLPSyncBatchInfo(
            num_dp_ranks=2,
            tp_size=1,
            cp_size=1,
            num_tokens=1024,
            num_tokens_for_logprob=1024,
            can_run_decode_cuda_graph=False,
            can_run_draft_cuda_graph=False,
            can_run_prefill_cuda_graph=True,
            is_extend_in_batch=True,
            local_can_run_tbo=False,
            local_forward_mode=ForwardMode.EXTEND.value,
            batch_size=2,
        )
        local = info._get_local_tensor(device="cpu")
        fallback = info._get_fallback_tensor(device="cpu")
        self.assertEqual(local.numel(), fallback.numel())
        # The profiler hold flag and the request count must use separate slots.
        peer = replace(info, batch_size=1, num_tokens_for_logprob=1)
        rows = torch.stack([local, peer._get_local_tensor(device="cpu")])
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(active_ranks_cpu=torch.ones(2, dtype=torch.int64))
        )
        with (
            patch.object(dp_attn, "get_parallel", return_value=parallel),
            patch.object(
                dp_attn,
                "exchange_sync_rows",
                side_effect=lambda output, local, group: output.copy_(rows.flatten()),
            ),
        ):
            parallel.tp_group.active_ranks_cpu[1] = 0
            info.all_gather(device="cpu", group=object())
            self.assertEqual(info.global_batch_sizes, [2, 0])
            self.assertTrue(info.any_profiler_decode_hold)

            parallel.tp_group.active_ranks_cpu[1] = 1
            info.all_gather(device="cpu", group=object())
            self.assertFalse(info.any_profiler_decode_hold)
            self.assertEqual(info.global_batch_sizes, [2, 1])

        batch = SimpleNamespace(
            global_num_tokens=None,
            global_num_tokens_for_logprob=None,
            global_num_tokens_for_draft_logprob=None,
            draft_global_num_tokens=None,
            draft_global_num_tokens_for_logprob=None,
        )
        _update_gather_batch(
            batch, info, require_mlp_tp_gather=True, draft_require_mlp_tp_gather=True
        )
        self.assertEqual(batch.global_num_tokens_for_logprob, [1024, 1])
        self.assertEqual(batch.global_num_tokens_for_draft_logprob, [2, 1])
        self.assertEqual(batch.draft_global_num_tokens_for_logprob, [2, 1])

    def test_coordination_plan_uses_draft_logprob_counts_for_draft_extend(self):
        plan = DPSpecPrefillCoordinationPlan(
            counts=[1024, 2],
            logprob_counts=[1024, 2],
            prefills=torch.tensor([1, 0]),
            draft_width=1,
            verify_width=4,
            draft_logprob_counts=[1, 2],
        )
        self.assertEqual(plan.phase_counts("target"), ([1024, 8], [1024, 8]))
        self.assertEqual(plan.phase_counts("draft_extend"), ([1024, 8], [1, 8]))

    def test_run_draft_extend_for_prefill_aligns_dp_logprob_counts(self):
        worker = object.__new__(EagleDraftWorker)
        worker.speculative_algorithm = SimpleNamespace(is_standalone=lambda: False)
        worker.seed_dsa_topk_from_draft_extend = False
        worker.use_fused_draft_sample = False
        worker.topk = 1
        worker.draft_runner = MagicMock()
        worker._draft_canary_ctx = lambda fb: MagicMock()

        captured = {}

        def fake_forward(fb):
            captured["return_logprob"] = fb.return_logprob
            captured["logprob_cpu"] = list(fb.global_num_tokens_for_logprob_cpu)
            captured["logprob_gpu"] = fb.global_num_tokens_for_logprob_gpu.tolist()
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=torch.zeros((1, 16)),
                    hidden_states=torch.zeros((1, 8)),
                )
            )

        worker.draft_runner.forward.side_effect = fake_forward

        fake_fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            return_logprob=True,
            global_num_tokens_for_logprob_cpu=[1, 1024],
            global_num_tokens_for_logprob_gpu=torch.tensor(
                [1, 1024], dtype=torch.int64
            ),
            mm_input_embeds=None,
            spec_info=None,
        )
        batch = SimpleNamespace(
            spec_info=None,
            dp_spec_prefill_coordination_applied=False,
            global_num_tokens_for_draft_logprob=[1, 1],
            sampling_info=SimpleNamespace(
                temperatures=torch.zeros((1, 1)),
                top_ks=None,
                sampling_seeds=None,
            ),
            seq_lens=torch.tensor([1024]),
        )

        with (
            patch(
                "sglang.srt.speculative.eagle_worker_v2.ForwardBatch.init_new",
                return_value=fake_fb,
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.maybe_detect_nan",
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.maybe_detect_inf",
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.get_spec",
                return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.renorm_draft_probs",
                return_value=torch.full((1, 16), 1 / 16),
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.EagleDraftInput",
                side_effect=lambda **kw: SimpleNamespace(**kw),
            ),
        ):
            worker._run_draft_extend_for_prefill(
                batch,
                target_hidden_states=torch.zeros((1024, 8)),
                next_token_ids=torch.tensor([5]),
                mm_input_embeds=None,
            )

        self.assertFalse(captured["return_logprob"])
        self.assertEqual(captured["logprob_cpu"], [1, 1])
        self.assertEqual(captured["logprob_gpu"], [1, 1])


if __name__ == "__main__":
    unittest.main()
